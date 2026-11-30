// Small controller projections expose fewer rows than Ampere SMs. Spread
// each row across a block and reduce eight warp partials in shared memory.
DEV void cuda_bf16_row(float* y,const uchar* weights,const float* input,uint cols,uint rows) {
    __shared__ float partials[8];
    uint row=blockIdx.x,tid=threadIdx.x,lane=tid%32;
    if(row>=rows) return;
    const ushort* w=reinterpret_cast<const ushort*>(weights)+row*cols;
    float a=0.f,b=0.f,c=0.f,d=0.f;
    for(uint i=4*tid;i<cols;i+=4*blockDim.x) {
        uint2 packed=*reinterpret_cast<const uint2*>(w+i);
        a=fmaf(__uint_as_float(packed.x<<16),input[i],a);
        b=fmaf(__uint_as_float(packed.x&0xffff0000u),input[i+1],b);
        c=fmaf(__uint_as_float(packed.y<<16),input[i+2],c);
        d=fmaf(__uint_as_float(packed.y&0xffff0000u),input[i+3],d);
    }
    float sum=simd_sum((a+b)+(c+d));
    if(lane==0) partials[tid/32]=sum;
    __syncthreads();
    if(tid<32) {
        sum=simd_sum(tid<blockDim.x/32?partials[tid]:0.f);
        if(tid==0) y[row]=sum;
    }
}

// For short prompt tiles, directly load the warp's registers. Four lanes share
// the packed weights for one output row. The table already includes the exact
// expert scale, so this retains the FP32 weight values used by decode.
template<class P>
DEV void cuda_expert_tile(float* y,const uchar* w,const uchar* scales,const float* x,
                          const uint* groups,const uint* tiles,const float* table,const P& p) {
    uint warp=threadIdx.x/32,lane=threadIdx.x%32,g=lane/4,t=lane%4;
    uint rows=p.u[0],cols=p.u[1],row_tiles=(rows+31)/32,tile=blockIdx.x/row_tiles;
    if(tile>=tiles[0]) return;
    uint expert=tiles[1+2*tile],first=tiles[2+2*tile],stride=p.u[5]+1;
    uint count=groups[expert*stride],row0=(blockIdx.x%row_tiles)*32+warp*8;
    bool token_valid=first+g<count,row_valid=row0+g<rows;
    uint slot=token_valid?groups[expert*stride+1+first+g]:0;
    const float* input=x+(p.u[4]?slot:slot/p.u[2])*cols;
    uint index=(expert*rows+row0+g)*cols;
    simdgroup_float8x8 c=make_filled_simdgroup_matrix<float,8,8>(0);
    for(uint k=0;k<cols;k+=8) {
        simdgroup_float8x8 a,b;
        a.a[0]=token_valid?input[k+t]:0; a.a[1]=token_valid?input[k+t+4]:0;
        uint bits=row_valid?*reinterpret_cast<const uint*>(w+(index+k)/2):0;
        const float* lut=table+expert*4096+(row_valid?uint(scales[(index+k)/16])*16:0);
        bits>>=4*t;
        b.b[0]=row_valid?lut[bits&15]:0; b.b[1]=row_valid?lut[(bits>>16)&15]:0;
        simdgroup_multiply_accumulate(c,a,b,c);
    }
    if(token_valid) for(uint j=0;j<2;++j) {
        uint row=row0+2*t+j;
        if(row<rows) y[slot*rows+row]=c.c[j];
    }
}

DEV float weight(const uchar*,uint,uint);
template<class P>
DEV void cuda_dense_tile(float* y,const uchar* w,const float* x,const P& p) {
    uint lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
    uint rows=p.u[0],cols=p.u[1],batch=p.u[3],row_tiles=(rows+31)/32;
    uint row0=(blockIdx.x%row_tiles)*32+(warp%4)*8;
    uint token=(blockIdx.x/row_tiles)*16+(warp/4)*8+g;
    uint row=row0+g;
    simdgroup_float8x8 c=make_filled_simdgroup_matrix<float,8,8>(0);
    for(uint k=0;k<cols;k+=8) {
        simdgroup_float8x8 a,b;
        for(uint j=0;j<2;++j) {
            uint col=k+t+4*j;
            a.a[j]=(token<batch && col<cols)?x[p.u[4]+token*cols+col]:0;
            b.b[j]=(row<rows && col<cols)?weight(w,row*cols+col,p.u[2]):0;
        }
        if(p.u[2]==0) {
            simdgroup_multiply_accumulate(c,a,b,c);
        } else {
            // BF16 and FP16 weights are exactly representable in TF32.
            float main[2],low[2];
            split_input_product(main,low,a.a[0],a.a[1],tf32(b.b[0]),tf32(b.b[1]));
            c.c[0]+=main[0]+low[0]; c.c[1]+=main[1]+low[1];
        }
    }
    if(token<batch) for(uint j=0;j<2;++j) {
        uint col=row0+2*t+j;
        if(col<rows) y[token*rows+col]=c.c[j];
    }
}

// A block shares 32 token rows and 64 BF16 weight rows. Split each input
// into two TF32 operands once per tile and keep the original K=8 rounding.
DEV void cuda_bf16_mm(float* y,const ushort* w,const float* x,uint rows,uint cols,uint batch) {
    constexpr uint M=32,N=64,K=32,S=36;
    __shared__ uint high[M][S],low[M][S],weight_tile[N][S];
    uint tid=threadIdx.x,warp=tid/32,lane=tid%32,g=lane/4,t=lane%4;
    uint tiles=(rows+N-1)/N,row0=blockIdx.x%tiles*N,token0=blockIdx.x/tiles*M;
    float sums[2][4][2]={};
    for(uint base=0;base<cols;base+=K) {
        #pragma unroll
        for(uint i=tid*4;i<M*K;i+=128*4) {
            uint r=i/K,k=i%K;float4 a=0;
            if(token0+r<batch) a=*reinterpret_cast<const float4*>(x+(token0+r)*cols+base+k);
            #pragma unroll
            for(uint j=0;j<4;j++) {
                uint h=tf32(a[j]); high[r][k+j]=h; low[r][k+j]=tf32(a[j]-__uint_as_float(h));
            }
        }
        #pragma unroll
        for(uint i=tid*4;i<N*K;i+=128*4) {
            uint r=i/K,k=i%K;uint2 b=0;
            if(row0+r<rows) b=*reinterpret_cast<const uint2*>(w+(row0+r)*cols+base+k);
            weight_tile[r][k]=b.x<<16; weight_tile[r][k+1]=b.x&0xffff0000u;
            weight_tile[r][k+2]=b.y<<16; weight_tile[r][k+3]=b.y&0xffff0000u;
        }
        __syncthreads();
        #pragma unroll
        for(uint k=0;k<K;k+=8) {
            #pragma unroll
            for(uint m=0;m<2;m++) {
                uint arow=16*(warp/2)+8*m+g;
                uint h0=high[arow][k+t],h1=high[arow][k+t+4];
                uint l0=low[arow][k+t],l1=low[arow][k+t+4];
                #pragma unroll
                for(uint n=0;n<4;n++) {
                    uint brow=32*(warp%2)+8*n+g;float main[2],residual[2];
                    split_tf32_tile(main,residual,h0,l0,h1,l1,weight_tile[brow][k+t],weight_tile[brow][k+t+4]);
                    sums[m][n][0]+=main[0]+residual[0]; sums[m][n][1]+=main[1]+residual[1];
                }
            }
        }
        __syncthreads();
    }
    for(uint m=0;m<2;m++) for(uint n=0;n<4;n++) for(uint j=0;j<2;j++) {
        uint tok=token0+16*(warp/2)+8*m+g,row=row0+32*(warp%2)+8*n+2*t+j;
        if(tok<batch && row<rows)y[tok*rows+row]=sums[m][n][j];
    }
}

// Eight routed tokens share 128 output rows. Stage this expert's dequantization
// table once, then reuse each input fragment across four weight fragments.
template<class P>
DEV void cuda_expert_mm128(float* y,const uchar* w,const uchar* scales,const float* x,
                           const uint* groups,const uint* tiles,const float* table,const P& p) {
    __shared__ __align__(16) float values[4096];
    uint lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
    uint rows=p.u[0],cols=p.u[1],blocks=(rows+127)/128,tile=blockIdx.x/blocks;
    if(tile>=tiles[0])return;
    uint expert=tiles[1+tile*2],first=tiles[2+tile*2],stride=p.u[5]+1;
    for(uint i=threadIdx.x*4;i<4096;i+=128*4)
        *reinterpret_cast<float4*>(values+i)=*reinterpret_cast<const float4*>(table+expert*4096+i);
    __syncthreads();
    uint count=groups[expert*stride],slot=first+g<count?groups[expert*stride+1+first+g]:0;
    const float* input=x+(p.u[4]?slot:slot/p.u[2])*cols;
    uint row0=(blockIdx.x%blocks)*128+warp*32;
    float sums[4][2]={};
    for(uint base=0;base<cols;base+=32) {
        uint words[4],scale_pair[4];
        #pragma unroll
        for(uint n=0;n<4;n++) {
            uint row=row0+8*n+g,index=(expert*rows+row)*cols+base;
            words[n]=row<rows?reinterpret_cast<const uint*>(w+index/2)[t]:0;
            scale_pair[n]=row<rows?*reinterpret_cast<const ushort*>(scales+index/16):0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++) {
            simdgroup_float8x8 a;
            a.a[0]=first+g<count?input[base+8*j+t]:0;
            a.a[1]=first+g<count?input[base+8*j+t+4]:0;
            #pragma unroll
            for(uint n=0;n<4;n++){
                uint bits=__shfl_sync(0xffffffff,words[n],j,4)>>(4*t);
                uint scale=(scale_pair[n]>>(8*(j/2)))&255u;
                simdgroup_float8x8 b,c;
                b.b[0]=values[scale*16+(bits&15)]; b.b[1]=values[scale*16+((bits>>16)&15)];
                c.c[0]=sums[n][0]; c.c[1]=sums[n][1];
                simdgroup_multiply_accumulate(c,a,b,c);
                sums[n][0]=c.c[0]; sums[n][1]=c.c[1];
            }
        }
    }
    if(first+g<count) for(uint n=0;n<4;n++) for(uint j=0;j<2;j++){
        uint row=row0+8*n+2*t+j;
        if(row<rows)y[slot*rows+row]=sums[n][j];
    }
}

// One aligned load fetches four BF16 weights per lane. Keep the CUDA
// reference's four ordered products and its warp reduction for each row.
template<uint Cols>
DEV void cuda_bf16_mv(float* y,const ushort* weights,const float* x,uint rows) {
    uint row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(row>=rows)return;
    float sum=0;
    #pragma unroll
    for(uint k=lane*4;k<Cols;k+=128){
        uint a,b;float x0,x1,x2,x3;
        asm("ld.global.v2.u32 {%0,%1},[%2];" : "=r"(a),"=r"(b) : "l"(weights+row*Cols+k));
        asm("ld.global.v4.f32 {%0,%1,%2,%3},[%4];" : "=f"(x0),"=f"(x1),"=f"(x2),"=f"(x3) : "l"(x+k));
        float v=__uint_as_float(a<<16)*x0+__uint_as_float(a&0xffff0000u)*x1;
        v+=__uint_as_float(b<<16)*x2; v+=__uint_as_float(b&0xffff0000u)*x3;
        sum+=v;
    }
    sum=simd_sum(sum);if(lane==0)y[row]=sum;
}
