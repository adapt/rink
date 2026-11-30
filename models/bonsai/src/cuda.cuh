// One CTA projects eight rows. Warps split the input in 128-element scale
// groups; the two halves of an m16n8k16 tile can compute gate and up together.
DEV uint ternary_half_pair(uint codes) {
    uint encoded=0x64006400u | (codes & 3u) | ((codes & 12u) << 14);
    uint pair;
    asm("sub.f16x2 %0,%1,%2;" : "=r"(pair) : "r"(encoded),"r"(0x64016401u));
    return pair;
}

// One 8-row x 128-column tile holds exactly one pair of words per lane.
// The two words contain the low and high nibbles consumed by eight MMA steps.
DEV uint2 ternary_words(const uint* w,uint row,uint cols,uint k,uint quad,bool tiled) {
    uint index=tiled ? ((row/8)*(cols/128)+k/128)*32+(row%8)*4+quad
                     : (row*cols+k)/32+quad;
    return reinterpret_cast<const uint2*>(w)[index];
}
DEV uint2 ternary_nibbles(uint2 words,uint step,uint quad,bool tiled) {
    if(tiled) return uint2(words.x>>(4*step),words.y>>(4*step));
    uint codes=__shfl_sync(0xffffffff,words[step%2],step/2,4)>>(quad*4);
    return uint2(codes,codes>>16);
}

template<bool Fused>
DEV void bonsai_tensor_mv(const uint* wg,const half* sg,const uint* wu,const half* su,
                          const half* x,half* out,uint cols,uint rows,bool tiled) {
    __shared__ float parts[4][8][2];
    uint lane=threadIdx.x&31, warp=threadIdx.x/32, row=blockIdx.x*8+lane/4, quad=lane%4;
    float gate=0.f,up=0.f;
    for(uint k=warp*128;k<cols;k+=4*128) {
        uint2 g=0,u=0;
        if(row<rows) {
            g=ternary_words(wg,row,cols,k,quad,tiled);
            if(Fused) u=ternary_words(wu,row,cols,k,quad,tiled);
        }
        float g0=0,g1=0,u0=0,u1=0;
        #pragma unroll
        for(uint w=0;w<8;++w) {
            uint2 gb=ternary_nibbles(g,w,quad,tiled);
            uint2 ub=Fused?ternary_nibbles(u,w,quad,tiled):uint2(0);
            const uint* inputs=reinterpret_cast<const uint*>(x+k+16*w);
            uint a0=ternary_half_pair(gb.x),a2=ternary_half_pair(gb.y);
            uint a1=Fused?ternary_half_pair(ub.x):0,a3=Fused?ternary_half_pair(ub.y):0;
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(g0),"+f"(g1),"+f"(u0),"+f"(u1)
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(inputs[quad]),"r"(inputs[4+quad]));
        }
        if(row<rows && quad==0) {
            gate+=g0*float(sg[(row*cols+k)/128]);
            if(Fused) up+=u0*float(su[(row*cols+k)/128]);
        }
    }
    if(quad==0) {
        parts[warp][lane/4][0]=gate;
        if(Fused) parts[warp][lane/4][1]=up;
    }
    __syncthreads();
    if(threadIdx.x<8) {
        uint r=threadIdx.x, output=blockIdx.x*8+r;
        if(output<rows) {
            float v=(parts[0][r][0]+parts[1][r][0])+(parts[2][r][0]+parts[3][r][0]);
            if(Fused) {
                float b=(parts[0][r][1]+parts[1][r][1])+(parts[2][r][1]+parts[3][r][1]);
                v=float(half(v)); b=float(half(b));
                v=(v/(1.f+expf(-v)))*b;
            }
            out[output]=half(v);
        }
    }
}

// Each warp computes complete 16x8 tensor-core tiles directly from the
// checkpoint's 2-bit words. Four adjacent lanes own one packed weight row.
// The FP16 weight and activation roundings match the shared prefill kernel.
DEV void bonsai_mma8(float (&sum)[4],uint a0,uint a1,uint b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(sum[0]),"+f"(sum[1]),"+f"(sum[2]),"+f"(sum[3])
        : "r"(a0),"r"(a1),"r"(b));
}

DEV uint scaled_ternary_pair(uint codes,uint scale) {
    uint values=ternary_half_pair(codes), product;
    asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(product) : "r"(values),"r"(scale));
    return product;
}

template<uint M,bool Fused>
DEV void bonsai_tensor_mm(const uint* wg,const half* sg,const uint* wu,const half* su,
                          const half* x,half* out,uint cols,uint rows,uint batch,bool tiled) {
    constexpr uint N=Fused?32:64, RM=M/32, RN=N/16;
    uint warp=threadIdx.x/32,lane=threadIdx.x%32,g=lane/4,t=lane%4;
    uint tiles=(rows+N-1)/N, row0=blockIdx.x%tiles*N+(warp%2)*8;
    uint token0=blockIdx.x/tiles*M+(warp/2)*16;
    float gate[RM][RN][4]={}, up[RM][RN][4]={};
    for(uint base=0;base<cols;base+=128) {
        uint2 gc[RN],uc[RN];
        uint gs[RN],us[RN];
        #pragma unroll
        for(uint n=0;n<RN;n++) {
            uint row=row0+16*n+g, idx=(row*cols+base)/16;
            gc[n]=row<rows?ternary_words(wg,row,cols,base,t,tiled):uint2(0);
            gs[n]=row<rows?uint(sg[idx/8].bits)*0x10001u:0;
            if(Fused) {
                uc[n]=row<rows?ternary_words(wu,row,cols,base,t,tiled):uint2(0);
                us[n]=row<rows?uint(su[idx/8].bits)*0x10001u:0;
            }
        }
        #pragma unroll
        for(uint w=0;w<8;w++) {
            uint a[RM][2][2];
            #pragma unroll
            for(uint m=0;m<RM;m++) {
                #pragma unroll
                for(uint h=0;h<2;h++) {
                    uint token=token0+32*m+8*h+g;
                    if(token<batch) {
                        const uint* src=reinterpret_cast<const uint*>(x+token*cols+base+w*16);
                        a[m][h][0]=src[t]; a[m][h][1]=src[t+4];
                    } else a[m][h][0]=a[m][h][1]=0;
                }
            }
            #pragma unroll
            for(uint n=0;n<RN;n++) {
                uint2 gb=ternary_nibbles(gc[n],w,t,tiled);
                uint g0=scaled_ternary_pair(gb.x,gs[n]),g1=scaled_ternary_pair(gb.y,gs[n]);
                uint u0=0,u1=0;
                if(Fused) {
                    uint2 ub=ternary_nibbles(uc[n],w,t,tiled);
                    u0=scaled_ternary_pair(ub.x,us[n]); u1=scaled_ternary_pair(ub.y,us[n]);
                }
                #pragma unroll
                for(uint m=0;m<RM;m++) {
                    bonsai_mma8(gate[m][n],a[m][0][0],a[m][1][0],g0);
                    bonsai_mma8(gate[m][n],a[m][0][1],a[m][1][1],g1);
                    if(Fused) {
                        bonsai_mma8(up[m][n],a[m][0][0],a[m][1][0],u0);
                        bonsai_mma8(up[m][n],a[m][0][1],a[m][1][1],u1);
                    }
                }
            }
        }
    }
    for(uint m=0;m<RM;m++) for(uint n=0;n<RN;n++) for(uint j=0;j<4;j++) {
        uint token=token0+32*m+(j/2)*8+g,row=row0+16*n+2*t+j%2;
        if(token<batch && row<rows) {
            float v=gate[m][n][j];
            if(Fused) { v=float(half(v)); v=(v/(1.f+expf(-v)))*float(half(up[m][n][j])); }
            out[token*rows+row]=half(v);
        }
    }
}

// One CUDA block reads a partition for all six query heads of a KV head.
// Score and denominator reductions keep the scalar kernel's FP32 order.
template<bool Paged,class P>
DEV void bonsai_grouped_attention(const half* q,const half* keys,const half* values,
                                  float* out,const uint* pages,const P& p) {
    constexpr uint H=6,D=256;
    __shared__ float scores[H][256];
    uint parts=p.u[0],heads=p.u[2],kv_heads=p.u[3],size=p.u[7];
    uint item=cuda_cache_group(blockIdx.x,parts),part=item%parts,kh=(item/parts)%kv_heads;
    uint query=item/(parts*kv_heads),token=p.u[5]+query,first=part*size;
    uint length=first<p.u[4]+token?min(size,p.u[4]+token-first):0;
    uint row0=first,row1=first+128;
    if(Paged && length)row0=(pages[first/128]*128)+(first%128);
    if(Paged && length>128)row1=pages[(first+128)/128]*128;
    uint tid=threadIdx.x,warp=tid/32,lane=tid%32,stride=kv_heads*D;
    const half* queries=q+(token*heads+kh*H)*D;
    float query_values[H][D/32];
    #pragma unroll
    for(uint h=0;h<H;h++)for(uint j=0;j<D/32;j++)query_values[h][j]=float(queries[h*D+32*j+lane]);
    for(uint t=warp;t<size;t+=8){
        float sums[H]={};
        if(t<length){
            uint at=((t<128?row0+t:row1+t-128)*kv_heads+kh)*D;
            #pragma unroll
            for(uint j=0;j<D/32;j++){
                float key=float(keys[at+32*j+lane]);
                #pragma unroll
                for(uint h=0;h<H;h++)sums[h]+=key*query_values[h][j];
            }
        }
        #pragma unroll
        for(uint h=0;h<H;h++){
            float score=t<length?simd_sum(sums[h])*p.f[0]:-INFINITY;
            if(lane==0)scores[h][t]=score;
        }
    }
    __syncthreads();
    uint dest=((query*heads+kh*H)*parts+part)*(D+2);
    if(warp<H){
        float mx=-INFINITY;
        for(uint t=lane;t<size;t+=32)mx=fmaxf(mx,scores[warp][t]);
        mx=simd_max(mx);
        float partial[4];
        #pragma unroll
        for(uint s=0;s<4;s++){
            uint t=32*s+lane;float sum=0;
            for(;t<size;t+=128){
                float v=t<length?expf(scores[warp][t]-mx):0.f;
                scores[warp][t]=v;sum+=v;
            }
            partial[s]=simd_sum(sum);
        }
        if(lane==0){
            uint offset=dest+warp*parts*(D+2);
            out[offset+D]=mx;out[offset+D+1]=(partial[0]+partial[1])+(partial[2]+partial[3]);
        }
    }
    __syncthreads();
    float sums[H]={};
    for(uint page=0;page<(length+127)/128;page++){
        uint n=min(128u,length-page*128),row=page?row1:row0;
        const half* v=values+(row*kv_heads+kh)*D+tid;
        for(uint t=0;t<n;t++){
            float val=float(v[t*stride]);
            #pragma unroll
            for(uint h=0;h<H;h++)sums[h]+=val*scores[h][page*128+t];
        }
    }
    #pragma unroll
    for(uint h=0;h<H;h++)out[dest+h*parts*(D+2)+tid]=sums[h];
}
