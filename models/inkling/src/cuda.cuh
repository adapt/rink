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
            uint a0=tf32(a.a[0]),a1=tf32(a.a[1]),b0=tf32(b.b[0]),b1=tf32(b.b[1]);
            float v=0,z=0;
            mma_tf32(v,z,tf32(a.a[0]-__uint_as_float(a0)),tf32(a.a[1]-__uint_as_float(a1)),b0,b1);
            float main0=0,main1=0;
            mma_tf32(main0,main1,a0,a1,b0,b1);
            c.c[0]+=main0+v; c.c[1]+=main1+z;
        }
    }
    if(token<batch) for(uint j=0;j<2;++j) {
        uint col=row0+2*t+j;
        if(col<rows) y[token*rows+col]=c.c[j];
    }
}
