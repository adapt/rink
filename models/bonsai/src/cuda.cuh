// One CTA projects eight rows. Warps split the input in 128-element scale
// groups; the two halves of an m16n8k16 tile can compute gate and up together.
DEV uint ternary_half_pair(uint codes) {
    uint encoded=0x64006400u | (codes & 3u) | ((codes & 12u) << 14);
    uint pair;
    asm("sub.f16x2 %0,%1,%2;" : "=r"(pair) : "r"(encoded),"r"(0x64016401u));
    return pair;
}

template<bool Fused>
DEV void bonsai_tensor_mv(const uint* wg,const half* sg,const uint* wu,const half* su,
                          const half* x,half* out,uint cols,uint rows) {
    __shared__ float parts[4][8][2];
    uint lane=threadIdx.x&31, warp=threadIdx.x/32, row=blockIdx.x*8+lane/4, quad=lane%4;
    float gate=0.f,up=0.f;
    for(uint k=warp*128;k<cols;k+=4*128) {
        uint index=(row*cols+k)/16+quad*2;
        uint2 g=0,u=0;
        if(row<rows) {
            g=*reinterpret_cast<const uint2*>(wg+index);
            if(Fused) u=*reinterpret_cast<const uint2*>(wu+index);
        }
        float g0=0,g1=0,u0=0,u1=0;
        #pragma unroll
        for(uint w=0;w<8;++w) {
            uint gb=__shfl_sync(0xffffffff,g[w&1],w/2,4)>>(quad*4);
            uint ub=Fused?__shfl_sync(0xffffffff,u[w&1],w/2,4)>>(quad*4):0;
            const uint* inputs=reinterpret_cast<const uint*>(x+k+16*w);
            uint a0=ternary_half_pair(gb),a2=ternary_half_pair(gb>>16);
            uint a1=Fused?ternary_half_pair(ub):0,a3=Fused?ternary_half_pair(ub>>16):0;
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
