// Warp and tensor-core implementation of the shared model kernel primitives.
// Self-contained so NVRTC can compile without a host C++ compiler or SDK headers.
#define DEV __device__ __forceinline__
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
// Process a KV partition across all query rows and heads before moving to
// the next partition. Grouped-query heads can reuse keys and values in L2.
DEV uint cuda_cache_group(uint group,uint parts) {
    if(parts<32) return group;
    uint rows=gridDim.x/parts;
    return (group%rows)*parts+group/rows;
}
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
#ifndef NAN
#define NAN __int_as_float(0x7fc00000)
#endif

struct Float16 {
    ushort bits;
    Float16() = default;
    DEV Float16(float value) { asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value)); }
    DEV Float16& operator+=(Float16 other) { return *this=Float16(float(*this)+float(other)); }
    DEV operator float() const {
        float value;
        asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
        return value;
    }
};
#define half Float16

template<class T, int N> struct Components;
template<class T> struct Components<T, 2> { T x,y; };
template<class T> struct Components<T, 3> { T x,y,z; };
template<class T> struct Components<T, 4> { T x,y,z,w; };
template<class T> struct Packed4 { T element[4]; };

template<class T, int N> struct alignas(sizeof(T) * (N == 3 ? 4 : N)) Vec : Components<T,N> {
    Vec() = default;
    template<class U> DEV Vec(U value) { for (int i=0;i<N;++i) (*this)[i]=T(value); }
    template<class U> DEV explicit Vec(const Vec<U,N>& v) {
        for (int i=0;i<N;++i) (*this)[i]=T(v[i]);
    }
    template<class U> DEV explicit Vec(const Packed4<U>& v) {
        static_assert(N==4, "packed load must have four components");
        for (int i=0;i<4;++i) (*this)[i]=T(v.element[i]);
    }
    template<class A, class B, class... Rest> DEV Vec(A a, B b, Rest... rest) {
        static_assert(sizeof...(Rest)+2 == N, "invalid vector dimension");
        T values[N] = {T(a), T(b), T(rest)...};
        for (int i=0;i<N;++i) (*this)[i]=values[i];
    }
    DEV T& operator[](int i) { return reinterpret_cast<T*>(this)[i]; }
    DEV T operator[](int i) const { return reinterpret_cast<const T*>(this)[i]; }
#define RINK_BINARY(OP) friend DEV Vec operator OP(Vec a, Vec b) { \
        for (int i=0;i<N;++i) a[i]=a[i] OP b[i]; return a; }
    RINK_BINARY(+) RINK_BINARY(-) RINK_BINARY(*) RINK_BINARY(/)
    RINK_BINARY(>>) RINK_BINARY(<<) RINK_BINARY(&)
#undef RINK_BINARY
#define RINK_COMPARE(OP) friend DEV Vec<bool,N> operator OP(Vec a, Vec b) { \
        Vec<bool,N> out; for (int i=0;i<N;++i) out[i]=a[i] OP b[i]; return out; }
    RINK_COMPARE(>) RINK_COMPARE(<) RINK_COMPARE(==)
#undef RINK_COMPARE
    DEV Vec& operator*=(Vec b) { return *this=*this*b; }
    DEV Vec& operator+=(Vec b) { return *this=*this+b; }
};
using F2=Vec<float,2>; using F3=Vec<float,3>; using F4=Vec<float,4>;
using U2=Vec<uint,2>; using U4=Vec<uint,4>; using H4=Vec<half,4>; using C4=Vec<uchar,4>;
#define float2 F2
#define float3 F3
#define float4 F4
#define uint2 U2
#define uint4 U4
#define half4 H4
#define uchar4 C4
#define ulong2 U2
using packed_float4=Packed4<float>;
using packed_half4=Packed4<half>;
using packed_ushort4=Packed4<ushort>;

template<class V,class T> DEV V as_type(T x) {
    static_assert(sizeof(V)==sizeof(T), "bit cast size mismatch");
    V y; memcpy(&y,&x,sizeof(y)); return y;
}
template<class T,int N> DEV float rink_dot(Vec<T,N> a, Vec<T,N> b) {
    float s=0; for(int i=0;i<N;++i) s+=float(a[i])*float(b[i]); return s;
}
#define dot(a,b) rink_dot(a,b)
template<int N> DEV bool all(Vec<bool,N> x) { for(int i=0;i<N;++i) if(!x[i]) return false; return true; }
template<class T,int N> DEV Vec<T,N> select(Vec<T,N> a,Vec<T,N> b,Vec<bool,N> mask) {
    for(int i=0;i<N;++i) if(mask[i]) a[i]=b[i]; return a;
}
template<class T> DEV T clamp(T x,T lo,T hi) { return min(max(x,lo),hi); }
template<int N> DEV Vec<float,N> exp(Vec<float,N> x) { for(int i=0;i<N;++i) x[i]=expf(x[i]); return x; }
template<int N> DEV Vec<float,N> max(Vec<float,N> a,Vec<float,N> b) {
    for(int i=0;i<N;++i) a[i]=fmaxf(a[i],b[i]); return a;
}
#define threadgroup_barrier(flags) __syncthreads()
#define simd_any(v) __any_sync(__activemask(),(v))
#define simd_shuffle_xor(v,delta) __shfl_xor_sync(__activemask(),(v),(delta))
template<class T> DEV T simd_sum(T x) {
    for(int d=16;d;d>>=1) x+=__shfl_xor_sync(0xffffffff,x,d); return x;
}
template<class T> DEV T simd_min(T x) {
    for(int d=16;d;d>>=1) x=min(x,__shfl_xor_sync(0xffffffff,x,d)); return x;
}
template<class T> DEV T simd_max(T x) {
    for(int d=16;d;d>>=1) x=max(x,__shfl_xor_sync(0xffffffff,x,d)); return x;
}
template<class T,int N> DEV Vec<T,N> simd_sum(Vec<T,N> x) {
    for(int i=0;i<N;++i) x[i]=simd_sum(x[i]); return x;
}
template<class T,int N> DEV Vec<T,N> simd_max(Vec<T,N> x) {
    for(int i=0;i<N;++i) x[i]=simd_max(x[i]); return x;
}
DEV uint simd_prefix_exclusive_sum(uint value) {
    uint s=value;
    for(int d=1;d<32;d*=2) { uint v=__shfl_up_sync(0xffffffff,s,d); if((threadIdx.x&31)>=d) s+=v; }
    return s-value;
}

// One warp owns an 8x8 result. Each lane holds two FP32 accumulator elements.
// The lower eight rows of the Ampere m16n8k8 instruction are discarded.
// Operand roles specialize at each inlined call, eliminating unused loads.
struct simdgroup_float8x8 { float a[2],b[2],c[2]; };
struct simdgroup_half8x8 { uint a,b; };
template<class T,int M,int N> DEV simdgroup_float8x8 make_filled_simdgroup_matrix(float value) {
    simdgroup_float8x8 m; m.c[0]=m.c[1]=value; return m;
}
DEV void simdgroup_load(simdgroup_float8x8& m,const float* p,uint stride,U2 origin=U2(0),bool trans=false) {
    uint row=(threadIdx.x&31)/4, k=threadIdx.x%4;
    for(uint j=0;j<2;++j) {
        uint col=k+4*j;
        m.a[j]=p[trans?col*stride+row:row*stride+col];
        m.b[j]=p[trans?row*stride+col:col*stride+row];
    }
}
DEV void simdgroup_load(simdgroup_half8x8& m,const half* p,uint stride,U2 origin=U2(0),bool trans=false) {
    uint row=(threadIdx.x&31)/4,col=(threadIdx.x%4)*2;
    uint a0=p[trans?col*stride+row:row*stride+col].bits;
    uint a1=p[trans?(col+1)*stride+row:row*stride+col+1].bits;
    uint b0=p[trans?row*stride+col:col*stride+row].bits;
    uint b1=p[trans?row*stride+col+1:(col+1)*stride+row].bits;
    m.a=a0|(a1<<16); m.b=b0|(b1<<16);
}
DEV void simdgroup_store(const simdgroup_float8x8& m,float* p,uint stride) {
    uint i=((threadIdx.x&31)/4)*stride+(threadIdx.x%4)*2;
    p[i]=m.c[0]; p[i+1]=m.c[1];
}
DEV void simdgroup_multiply_accumulate(simdgroup_float8x8& dst,const simdgroup_half8x8& a,
                                       const simdgroup_half8x8& b,const simdgroup_float8x8& c) {
    float x=c.c[0],y=c.c[1],unused0,unused1;
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,0}, {%5}, {%0,%1,0f00000000,0f00000000};"
        : "+f"(x),"+f"(y),"=f"(unused0),"=f"(unused1) : "r"(a.a),"r"(b.b));
    dst.c[0]=x; dst.c[1]=y;
}
DEV uint tf32(float x) { uint u; asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(u) : "f"(x)); return u; }
// The two eight-row halves of an Ampere tile can share the same weight
// fragment. Compute the main input product and its rounding correction in
// one instruction, keeping independent FP32 accumulators.
DEV void split_tf32_tile(float (&main)[2],float (&low)[2],uint hi0,uint lo0,uint hi1,uint lo1,uint b0,uint b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0f00000000,0f00000000,0f00000000,0f00000000};"
        : "=f"(main[0]),"=f"(main[1]),"=f"(low[0]),"=f"(low[1])
        : "r"(hi0),"r"(lo0),"r"(hi1),"r"(lo1),"r"(b0),"r"(b1));
}
DEV void split_input_product(float (&main)[2],float (&low)[2],
                             float x0,float x1,uint b0,uint b1) {
    uint hi0=tf32(x0),hi1=tf32(x1);
    uint lo0=tf32(x0-__uint_as_float(hi0)),lo1=tf32(x1-__uint_as_float(hi1));
    split_tf32_tile(main,low,hi0,lo0,hi1,lo1,b0,b1);
}
DEV void mma_tf32(float& x,float& y,uint a0,uint a1,uint b0,uint b1) {
    float unused0,unused1;
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,0,%5,0}, {%6,%7}, {%0,%1,0f00000000,0f00000000};"
        : "+f"(x),"+f"(y),"=f"(unused0),"=f"(unused1) : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
}
DEV void simdgroup_multiply_accumulate(simdgroup_float8x8& dst,const simdgroup_float8x8& a,
                                       const simdgroup_float8x8& b,const simdgroup_float8x8& c) {
    uint b0=tf32(b.b[0]),b1=tf32(b.b[1]);
    float main[2],low[2];
    split_input_product(main,low,a.a[0],a.a[1],b0,b1);
    mma_tf32(low[0],low[1],tf32(a.a[0]),tf32(a.a[1]),
             tf32(b.b[0]-__uint_as_float(b0)),tf32(b.b[1]-__uint_as_float(b1)));
    // Tensor cores truncate partial sums. Accumulate completed K tiles in
    // FP32 with round-to-nearest, including the input residual products.
    dst.c[0]=c.c[0]+(main[0]+low[0]); dst.c[1]=c.c[1]+(main[1]+low[1]);
}
