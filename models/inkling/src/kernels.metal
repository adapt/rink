// Inkling 2 Mini text decoder. Float32 accumulation and activations.
// ABI: output at 0, inputs at 1..14, Params at 15. Each kernel states its dimensions.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Params { uint u[16]; float f[16]; };
float weight(device const uchar* w, uint i, uint dtype) {
    if (dtype == 0) return ((device const float*)w)[i];
    if (dtype == 1) return as_type<float>(uint(((device const ushort*)w)[i]) << 16);
    return float(((device const half*)w)[i]);
}
float fp8(uchar v) {
    uint e=(v>>3)&15, m=v&7;
    float a = e == 0 ? float(m)*0.001953125f : as_type<float>(((e+120)<<23)|(m<<20));
    if(e==15 && m==7) a=NAN;
    return v&128 ? -a : a;
}
float scale8(uchar v) { return as_type<float>(v ? uint(v)<<23 : 0x00400000u); }
float4 weight4(device const uchar* w, uint i, uint dtype) {
    if(dtype==0)return float4(*((device const packed_float4*)(w+4*i)));
    if(dtype==1)return as_type<float4>(uint4(*((device const packed_ushort4*)(w+2*i)))<<16);
    return float4(*((device const packed_half4*)(w+2*i)));
}
kernel void copy_vec(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    if(i<p.u[0]) y[p.u[1]+i]=x[p.u[2]+i];
}
// n, row, dtype
kernel void embedding(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    if(i<p.u[0]) y[i]=weight(w,p.u[1]*p.u[0]+i,p.u[2]);
}
kernel void embedding_batch(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uint* ids [[buffer(2)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    if(i<p.u[0]*p.u[1])y[i]=weight(w,ids[i/p.u[0]]*p.u[0]+i%p.u[0],p.u[2]);
}
// rows, cols, dtype; one SIMD group per row
kernel void matvec(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=t/32; if(row>=p.u[0]) return;
    float v=0; for(uint c=lane;c<p.u[1];c+=32) v+=weight(w,row*p.u[1]+c,p.u[2])*x[p.u[4]+c];
    v=simd_sum(v); if(lane==0) y[row]=v;
}
// Stage four successive lane inputs before consuming them in the scalar
// kernel's original order. The remainder keeps the same lane-strided sum.
kernel void matvec_prefetch(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=t/32,n=p.u[1];if(row>=p.u[0])return;float v=0;uint c=lane;
    for(;c+96<n;c+=128){
        float4 a=float4(weight(w,row*n+c,p.u[2]),weight(w,row*n+c+32,p.u[2]),weight(w,row*n+c+64,p.u[2]),weight(w,row*n+c+96,p.u[2]));
        float4 b=float4(x[p.u[4]+c],x[p.u[4]+c+32],x[p.u[4]+c+64],x[p.u[4]+c+96]);
        v+=a.x*b.x;v+=a.y*b.y;v+=a.z*b.z;v+=a.w*b.w;
    }
    for(;c<n;c+=32)v+=weight(w,row*n+c,p.u[2])*x[p.u[4]+c];
    v=simd_sum(v);if(lane==0)y[row]=v;
}
// Four output rows per SIMD group, four contiguous weights per lane. cols % 4 == 0.
kernel void matvec4(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=(t/32)*4,cols=p.u[1];if(row>=p.u[0])return;float4 sum=0;
    for(uint c=lane*4;c<cols;c+=128){float4 v=*((device const float4*)(x+p.u[4]+c));
        for(uint r=0;r<4 && row+r<p.u[0];r++)sum[r]+=dot(weight4(w,(row+r)*cols+c,p.u[2]),v);}
    for(uint r=0;r<4;r++){float v=simd_sum(sum[r]);if(lane==0 && row+r<p.u[0])y[row+r]=v;}
}
// Same per-row products, dot operations, and reduction order as matvec4.
// Give each output row its own SIMD group to expose more independent work.
kernel void matvec_packed(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=t/32,cols=p.u[1];if(row>=p.u[0])return;float sum=0;
    for(uint c=lane*4;c<cols;c+=128){float4 v=*((device const float4*)(x+p.u[4]+c));sum+=dot(weight4(w,row*cols+c,p.u[2]),v);}
    sum=simd_sum(sum);if(lane==0)y[row]=sum;
}
// X[batch,cols] * W[rows,cols]^T. Each SIMD group computes an 8x8 tile,
// staging 32 columns at a time and accumulating in float32 matrix registers.
kernel void matmul(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float a[8*32],b[32*8],result[64];
    uint row_tiles=(p.u[0]+7)/8,row=(group%row_tiles)*8,token=(group/row_tiles)*8;
    simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint base=0;base<p.u[1];base+=32){
        for(uint i=lane;i<256;i+=32){uint r=i/32,c=i%32;
            a[i]=token+r<p.u[3] && base+c<p.u[1]?x[p.u[4]+(token+r)*p.u[1]+base+c]:0.f;
            b[c*8+r]=row+r<p.u[0] && base+c<p.u[1]?weight(w,(row+r)*p.u[1]+base+c,p.u[2]):0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<32;k+=8){simdgroup_float8x8 av,bv;simdgroup_load(av,a+k,32);simdgroup_load(bv,b+k*8,8);simdgroup_multiply_accumulate(sum,av,bv,sum);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum,result,8);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<64;i+=32){uint t=token+i/8,r=row+i%8;if(t<p.u[3] && r<p.u[0])y[t*p.u[0]+r]=result[i];}
}
// Eight independent 8x8 accumulators share a 16-token by 32-row tile.
// Each accumulator sees the same float32 values and ordered k=0,8,16,24
// matrix operations as matmul. Only staging and output ownership change.
kernel void matmul_tiled(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float a[16*32],b[32*32],result[8*64];
    uint row_tiles=(p.u[0]+31)/32,row=(group%row_tiles)*32,token=(group/row_tiles)*16;
    uint sg=tid/32,ar=(sg/4)*8,bc=(sg%4)*8;
    simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint base=0;base<p.u[1];base+=32){
        for(uint i=tid;i<16*32;i+=256){uint r=i/32,c=i%32;a[i]=token+r<p.u[3] && base+c<p.u[1]?x[p.u[4]+(token+r)*p.u[1]+base+c]:0.f;}
        for(uint i=tid;i<32*32;i+=256){uint r=i/32,c=i%32;b[c*32+r]=row+r<p.u[0] && base+c<p.u[1]?weight(w,(row+r)*p.u[1]+base+c,p.u[2]):0.f;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<32;k+=8){simdgroup_float8x8 av,bv;simdgroup_load(av,a+ar*32+k,32);simdgroup_load(bv,b+k*32+bc,32);simdgroup_multiply_accumulate(sum,av,bv,sum);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum,result+sg*64,8);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<64;i+=32){uint t=token+ar+i/8,r=row+bc+i%8;if(t<p.u[3] && r<p.u[0])y[t*p.u[0]+r]=result[sg*64+i];}
}
// Four-wide staging with the original ordered matrix accumulation.
kernel void matmul_packed(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#ifdef RINK_CUDA
    cuda_dense_tile(y,w,x,p);
#else
    threadgroup float a[16*32],b[32*32],result[8*64];
    uint row_tiles=(p.u[0]+31)/32,row=(group%row_tiles)*32,token=(group/row_tiles)*16;
    uint sg=tid/32,ar=(sg/4)*8,bc=(sg%4)*8;
    simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint base=0;base<p.u[1];base+=32){
        if(tid<128){uint r=tid/8,c=(tid%8)*4;float4 av=0;
            if(token+r<p.u[3]){uint src=p.u[4]+(token+r)*p.u[1]+base+c;
                if(base+c+4<=p.u[1])av=float4(*((device const packed_float4*)(x+src)));
                else for(uint j=0;j<4;j++)if(base+c+j<p.u[1])av[j]=x[src+j];}
            for(uint j=0;j<4;j++)a[r*32+c+j]=av[j];}
        uint r=tid/8,c=(tid%8)*4;float4 bv=0;
        if(row+r<p.u[0]){uint src=(row+r)*p.u[1]+base+c;
            if(base+c+4<=p.u[1])bv=weight4(w,src,p.u[2]);
            else for(uint j=0;j<4;j++)if(base+c+j<p.u[1])bv[j]=weight(w,src+j,p.u[2]);}
        for(uint j=0;j<4;j++)b[(c+j)*32+r]=bv[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<32;k+=8){simdgroup_float8x8 av,bv;simdgroup_load(av,a+ar*32+k,32);simdgroup_load(bv,b+k*32+bc,32);simdgroup_multiply_accumulate(sum,av,bv,sum);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum,result+sg*64,8);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<64;i+=32){uint t=token+ar+i/8,r=row+bc+i%8;if(t<p.u[3] && r<p.u[0])y[t*p.u[0]+r]=result[sg*64+i];}
#endif
}
// width, rows, weighted; epsilon
kernel void rms(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=t/32, n=p.u[0]; if(row>=p.u[1]) return;
    float s=0; for(uint i=lane;i<n;i+=32) s+=x[row*n+i]*x[row*n+i];
    float r=rsqrt(simd_sum(s)/float(n)+p.f[0]);
    for(uint i=lane;i<n;i+=32) y[row*n+i]=x[row*n+i]*r*(p.u[2]?w[i]:1.f);
}
// Same ABI as rms; one 256-thread group per wide row.
kernel void rms_parallel(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], constant Params& p [[buffer(15)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];uint n=p.u[0];if(row>=p.u[1])return;
    float s=0;for(uint i=tid;i<n;i+=256){float v=x[row*n+i];s+=v*v;}
    s=simd_sum(s);if(lane==0)partial[tid/32]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r=rsqrt(simd_sum(lane<8?partial[lane]:0.f)/float(n)+p.f[0]);
    for(uint i=tid;i<n;i+=256)y[row*n+i]=x[row*n+i]*r*(p.u[2]?w[i]:1.f);
}
// head_dim, heads, learned_scale; threshold, log-scale multiplier
kernel void clip(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* scale [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=t/32,n=p.u[0]; if(row>=p.u[1]*p.u[3]) return;uint h=row%p.u[1],token=row/p.u[1];
    float s=0; for(uint i=lane;i<n;i+=32){ uint j=row*n+i; float a=x[j]*(p.u[2]?scale[h*n+i]:1.f); s+=a*a; }
    float tau=1.f+p.f[1]*log(max(float(p.u[4]+token+1)/float(p.u[5]),1.f));
    float r=min(1.f,p.f[0]/(sqrt(simd_sum(s))+1.e-6f))*tau;
    for(uint i=lane;i<n;i+=32){ uint j=row*n+i; y[j]=x[j]*(p.u[2]?scale[h*n+i]:1.f)*r; }
}
kernel void add(device float* y [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) { if(i<p.u[0]) y[i]=a[i]+b[i]; }
// width, blocks (<=32), query offset. One SIMD group, normalized values and keys.
kernel void block_read(device float* y [[buffer(0)]], device const float* blocks [[buffer(1)]], device const float* live [[buffer(2)]], device const float* query [[buffer(3)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float r[32],score[32],mx=-INFINITY,den=0; uint n=p.u[0], b=p.u[1];
    uint token=t/32;if(token>=p.u[4])return;y+=token*n;live+=token*n;blocks+=token*n;
    for(uint j=0;j<b;j++) {
        float ss=0,dot=0;
        device const float* block = j+1==b ? live : blocks+(j+p.u[3])*n*p.u[4];
        for(uint i=lane;i<n;i+=32) { float v=block[i]; ss+=v*v; dot+=v*query[p.u[2]+i]; }
        r[j]=rsqrt(simd_sum(ss)/float(n)+1.e-6f);
        score[j]=simd_sum(dot)*r[j]*rsqrt(float(n)); mx=max(mx,score[j]);
    }
    for(uint j=0;j<b;j++){score[j]=exp(score[j]-mx); den+=score[j];}
    for(uint i=lane;i<n;i+=32){float v=0;for(uint j=0;j<b;j++){device const float* block=j+1==b?live:blocks+(j+p.u[3])*n*p.u[4];v+=block[i]*r[j]*score[j]/den;}y[i]=v;}
}
// Same ABI and arithmetic as block_read. Eight SIMD groups divide the block
// reductions; all 256 threads share the weighted output across hidden channels.
kernel void block_read_parallel(device float* y [[buffer(0)]], device const float* blocks [[buffer(1)]], device const float* live [[buffer(2)]], device const float* query [[buffer(3)]], constant Params& p [[buffer(15)]], uint token [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float r[32],score[32],den;
    uint n=p.u[0],b=p.u[1],sg=tid/32;
    if(token>=p.u[4])return;y+=token*n;live+=token*n;blocks+=token*n;
    for(uint j=sg;j<b;j+=8){
        device const float* block=j+1==b?live:blocks+(j+p.u[3])*n*p.u[4];
        float ss=0,dot=0;for(uint i=lane;i<n;i+=32){float v=block[i];ss+=v*v;dot+=v*query[p.u[2]+i];}
        float norm=rsqrt(simd_sum(ss)/float(n)+1.e-6f),s=simd_sum(dot)*norm*rsqrt(float(n));
        if(lane==0){r[j]=norm;score[j]=s;}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float mx=-INFINITY,total=0;for(uint j=0;j<b;j++)mx=max(mx,score[j]);for(uint j=0;j<b;j++){score[j]=exp(score[j]-mx);total+=score[j];}den=total;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<n;i+=256){float v=0;for(uint j=0;j<b;j++){device const float* block=j+1==b?live:blocks+(j+p.u[3])*n*p.u[4];v+=block[i]*r[j]*score[j]/den;}y[i]=v;}
}
// Same ABI as block_read_parallel, with u[5] output shards (0 means 1).
// Each shard repeats identical scores, then owns disjoint output channels.
// Prefetch successive lane inputs without changing either reduction.
kernel void block_read_prefetch(device float* y [[buffer(0)]], device const float* blocks [[buffer(1)]], device const float* live [[buffer(2)]], device const float* query [[buffer(3)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float r[32],score[32],den;
    uint n=p.u[0],b=p.u[1],sg=tid/32,shards=max(p.u[5],1u),token=group/shards,shard=group%shards;
    if(token>=p.u[4])return;y+=token*n;live+=token*n;blocks+=token*n;
    for(uint j=sg;j<b;j+=8){
        device const float* block=j+1==b?live:blocks+(j+p.u[3])*n*p.u[4];
        float ss=0,dot=0;uint i=lane;
        for(;i+96<n;i+=128){
            float4 v=float4(block[i],block[i+32],block[i+64],block[i+96]);
            float4 q=float4(query[p.u[2]+i],query[p.u[2]+i+32],query[p.u[2]+i+64],query[p.u[2]+i+96]);
            ss+=v.x*v.x;dot+=v.x*q.x;ss+=v.y*v.y;dot+=v.y*q.y;
            ss+=v.z*v.z;dot+=v.z*q.z;ss+=v.w*v.w;dot+=v.w*q.w;
        }
        for(;i<n;i+=32){float v=block[i];ss+=v*v;dot+=v*query[p.u[2]+i];}
        float norm=rsqrt(simd_sum(ss)/float(n)+1.e-6f),s=simd_sum(dot)*norm*rsqrt(float(n));
        if(lane==0){r[j]=norm;score[j]=s;}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float mx=-INFINITY,total=0;for(uint j=0;j<b;j++)mx=max(mx,score[j]);for(uint j=0;j<b;j++){score[j]=exp(score[j]-mx);total+=score[j];}den=total;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=shard*256+tid;i<n;i+=shards*256){float v=0;for(uint j=0;j<b;j++){device const float* block=j+1==b?live:blocks+(j+p.u[3])*n*p.u[4];v+=block[i]*r[j]*score[j]/den;}y[i]=v;}
}
// Concatenated unweighted RMS-normalized controller inputs. width; epsilon.
kernel void concat_norm(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* msg [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint n=p.u[0];float a=0,b=0;
    uint token=t/32;if(token>=p.u[1])return;x+=token*n;msg+=token*n;y+=token*n*2;
    for(uint i=lane;i<n;i+=32){a+=x[i]*x[i];b+=msg[i]*msg[i];}
    a=rsqrt(simd_sum(a)/float(n)+p.f[0]);b=rsqrt(simd_sum(b)/float(n)+p.f[0]);
    for(uint i=lane;i<n;i+=32){y[i]=x[i]*a;y[n+i]=msg[i]*b;}
}
kernel void controller(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* msg [[buffer(2)]], device const float* forget [[buffer(3)]], device const float* gain [[buffer(4)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    if(i<p.u[0]) y[i]=(1.f-tanh(forget[i]))*x[i]+tanh(gain[i])*msg[i];
}
// width, rank, forget dtype, gain dtype, batch, vectorized. Decode projects both
// controller branches and applies their gates without materializing either one.
kernel void controller_matvec(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* msg [[buffer(2)]], device const float* low [[buffer(3)]], device const uchar* forget [[buffer(4)]], device const uchar* gain [[buffer(5)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint count=p.u[5]?4:1,row=(t/32)*count,n=p.u[0],rank=p.u[1];if(row>=n)return;float4 f=0,g=0;
    if(p.u[5]){
        for(uint c=lane*4;c<rank;c+=128){float4 v=*((device const float4*)(low+c));for(uint r=0;r<4 && row+r<n;r++){f[r]+=dot(weight4(forget,(row+r)*rank+c,p.u[2]),v);g[r]+=dot(weight4(gain,(row+r)*rank+c,p.u[3]),v);}}
    }else{
        for(uint c=lane;c<rank;c+=32){f[0]+=weight(forget,row*rank+c,p.u[2])*low[c];g[0]+=weight(gain,row*rank+c,p.u[3])*low[c];}
    }
    for(uint r=0;r<count;r++){float fv=simd_sum(f[r]),gv=simd_sum(g[r]);if(lane==0 && row+r<n)y[row+r]=(1.f-tanh(fv))*x[row+r]+tanh(gv)*msg[row+r];}
}
// Same buffers and dimensions as controller_matvec; 8x8 batched projection tiles.
kernel void controller_matmul(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* msg [[buffer(2)]], device const float* low [[buffer(3)]], device const uchar* forget [[buffer(4)]], device const uchar* gain [[buffer(5)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
#ifdef RINK_CUDA
    cuda_controller(y,x,msg,low,forget,gain,p);
#else
    threadgroup float a[256],f[256],g[256],rf[64],rg[64];uint tiles=(p.u[0]+7)/8,row=(group%tiles)*8,token=(group/tiles)*8;
    simdgroup_float8x8 sf=make_filled_simdgroup_matrix<float,8,8>(0.f),sg=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint base=0;base<p.u[1];base+=32){
        for(uint i=lane;i<256;i+=32){uint r=i/32,c=i%32;a[i]=token+r<p.u[4] && base+c<p.u[1]?low[(token+r)*p.u[1]+base+c]:0.f;
            bool valid=row+r<p.u[0] && base+c<p.u[1];f[c*8+r]=valid?weight(forget,(row+r)*p.u[1]+base+c,p.u[2]):0.f;g[c*8+r]=valid?weight(gain,(row+r)*p.u[1]+base+c,p.u[3]):0.f;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<32;k+=8){simdgroup_float8x8 av,fv,gv;simdgroup_load(av,a+k,32);simdgroup_load(fv,f+k*8,8);simdgroup_load(gv,g+k*8,8);simdgroup_multiply_accumulate(sf,av,fv,sf);simdgroup_multiply_accumulate(sg,av,gv,sg);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sf,rf,8);simdgroup_store(sg,rg,8);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<64;i+=32){uint t=token+i/8,r=row+i%8;if(t<p.u[4] && r<p.u[0]){uint j=t*p.u[0]+r;y[j]=(1.f-tanh(rf[i]))*x[j]+tanh(rg[i])*msg[j];}}
#endif
}
// Same ABI as concat_norm, with 256 threads per token for wide controller inputs.
kernel void concat_norm_parallel(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* msg [[buffer(2)]], constant Params& p [[buffer(15)]], uint token [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float pa[8],pb[8];uint n=p.u[0];if(token>=p.u[1])return;x+=token*n;msg+=token*n;y+=token*n*2;
    float a=0,b=0;for(uint i=tid;i<n;i+=256){a+=x[i]*x[i];b+=msg[i]*msg[i];}
    a=simd_sum(a);b=simd_sum(b);if(lane==0){pa[tid/32]=a;pb[tid/32]=b;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    a=rsqrt(simd_sum(lane<8?pa[lane]:0.f)/float(n)+p.f[0]);b=rsqrt(simd_sum(lane<8?pb[lane]:0.f)/float(n)+p.f[0]);
    for(uint i=tid;i<n;i+=256){y[i]=x[i]*a;y[n+i]=msg[i]*b;}
}
// channels, taps, absolute position, dynamic, head_dim. State is [tap,channel].
kernel void convolution(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], device float* state [[buffer(3)]], device const float* dyn [[buffer(4)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    uint c=p.u[0],k=p.u[1];if(i>=c)return;
    for(uint token=0;token<p.u[5];token++){uint pos=p.u[2]+token;
        state[(pos%k)*c+i]=x[token*c+i]; float v=x[token*c+i];
        for(uint lag=0;lag<k && lag<=pos;lag++) {
            float tap=p.u[3] ? w[lag*c+i]+dyn[(token*(c/p.u[4])+i/p.u[4])*k+lag] : w[i*k+(k-1-lag)];
            v+=tap*state[((pos+k-lag)%k)*c+i];
        }
        y[token*c+i]=v*rsqrt(float(1+k*(p.u[3]?2:1)));
    }
}
// Same ABI as convolution, but one thread per (token, channel). Read prior
// chunks from the unchanged ring and this chunk directly from x. Commit the
// final ring only in the following dispatch; updating it here would race readers.
kernel void convolution_prefill(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], device const float* state [[buffer(3)]], device const float* dyn [[buffer(4)]], constant Params& p [[buffer(15)]], uint index [[thread_position_in_grid]]) {
    uint c=p.u[0],k=p.u[1];if(index>=c*p.u[5])return;
    uint token=index/c,i=index%c,pos=p.u[2]+token;float v=x[index];
    for(uint lag=0;lag<k && lag<=pos;lag++){
        float tap=p.u[3]?w[lag*c+i]+dyn[(token*(c/p.u[4])+i/p.u[4])*k+lag]:w[i*k+(k-1-lag)];
        float input=lag<=token?x[(token-lag)*c+i]:state[((pos+k-lag)%k)*c+i];
        v+=tap*input;
    }
    y[index]=v*rsqrt(float(1+k*(p.u[3]?2:1)));
}
// channels, taps, absolute position, batch. Preserve untouched slots for short
// chunks and resets. Each thread writes a distinct final ring entry.
kernel void convolution_commit(device float* state [[buffer(0)]], device const float* x [[buffer(1)]], constant Params& p [[buffer(15)]], uint index [[thread_position_in_grid]]) {
    uint c=p.u[0],k=p.u[1],count=min(k,p.u[3]);if(index>=c*count)return;
    uint token=p.u[3]-count+index/c,i=index%c;
    state[((p.u[2]+token)%k)*c+i]=x[token*c+i];
}
// channels, taps, absolute position, batch, top_k (0 = plain input), add_residual.
// Each channel owns its history across the entire chunk. Store the convolution's
// input in the ring, before the convolution and residual addition, as in the
// separate kernels. Mixture weights are summed in their original routing order.
kernel void residual_convolution(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], device float* state [[buffer(3)]], device const float* residual [[buffer(4)]], device const float* routing [[buffer(5)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    uint c=p.u[0],k=p.u[1],top=p.u[4];if(i>=c)return;
    for(uint token=0;token<p.u[3];token++){uint pos=p.u[2]+token;float input=0;
        if(top){for(uint j=0;j<top;j++)input+=x[(token*top+j)*c+i]*routing[2*(token*top+j)+1];}
        else input=x[token*c+i];
        state[(pos%k)*c+i]=input;float v=input;
        for(uint lag=0;lag<k && lag<=pos;lag++)v+=w[i*k+(k-1-lag)]*state[((pos+k-lag)%k)*c+i];
        float value=v*rsqrt(float(1+k));
        y[token*c+i]=p.u[5]?residual[token*c+i]+value:value;
    }
}
// Commit only the last cache-capacity entries after attention reads the old ring.
// Geometry: channels, capacity, base position, batch, FP16 storage flag.

// CPU PagePool uses 128-token pages, with identical physical IDs across full-attention layers.
#ifdef RINK_PAGED_KV
#define KV_TABLE(I) , device const uint* pages [[buffer(I)]]
#define KV_ROW(X) ((pages[(X) >> 7] << 7) + ((X) & 127u))
#define KV_PARAMETER , device const uint* pages
#define KV_ARGUMENT , pages
#define KV_PARTITION_BASE(START) uint cache_start=KV_ROW(START)
#define KV_CACHED_ROW(ROW,J) (cache_start+(J))
// A paged full-attention partition is exactly one aligned physical page.
#define KV_FIRST(START,CAP) KV_ROW(START)
#define KV_SLOT(FIRST,J,CAP) ((FIRST)+(J))
#else
#define KV_TABLE(I)
#define KV_ROW(X) (X)
#define KV_PARAMETER
#define KV_ARGUMENT
#define KV_PARTITION_BASE(START)
#define KV_CACHED_ROW(ROW,J) (ROW)
#define KV_FIRST(START,CAP) ((START)%(CAP))
#define KV_SLOT(FIRST,J,CAP) partition_cache_slot(FIRST,J,CAP)
#endif
kernel void cache_write(device uchar* keys [[buffer(0)]], device uchar* values [[buffer(1)]], device const float* k [[buffer(2)]], device const float* v [[buffer(3)]] KV_TABLE(4), constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    uint token=i/p.u[0],c=i%p.u[0];if(token>=p.u[3] || token+p.u[1]<p.u[3])return;
    uint dest=KV_ROW((p.u[2]+token)%p.u[1])*p.u[0]+c;
    if(p.u[4]){((device half*)keys)[dest]=half(k[i]);((device half*)values)[dest]=half(v[i]);}
    else {((device float*)keys)[dest]=k[i];((device float*)values)[dest]=v[i];}
}
// q_heads, kv_heads, head_dim, position, cache_capacity, visible_len, d_rel, rel_extent.
// One SIMD group per (head,key); KV cache is token-major with ring addressing.
kernel void attn_scores(device float* y [[buffer(0)]], device const float* q [[buffer(1)]], device const float* keys [[buffer(2)]], device const float* rel [[buffer(3)]], device const float* profiles [[buffer(4)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=t/32,n=p.u[5],h=row/n,j=row%n;if(h>=p.u[0])return;
    uint kp=p.u[3]+1-n+j, kh=h/(p.u[0]/p.u[1]),d=p.u[2],dist=p.u[3]-kp;
    float v=0;for(uint i=lane;i<d;i+=32)v+=q[h*d+i]*keys[((kp%p.u[4])*p.u[1]+kh)*d+i];
    v=simd_sum(v)*rsqrt(float(d));
    float bias=0;if(dist<p.u[7])for(uint i=lane;i<p.u[6];i+=32)bias+=rel[h*p.u[6]+i]*profiles[i*p.u[7]+dist];
    v+=simd_sum(bias);if(lane==0)y[row]=v;
}
// Same geometry as attn_scores. Sink adds probability mass with zero value.
kernel void attn_values(device float* y [[buffer(0)]], device const float* scores [[buffer(1)]], device const float* values [[buffer(2)]], device const float* sinks [[buffer(3)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h=t/32,n=p.u[5],d=p.u[2];if(h>=p.u[0])return;
    float mx=sinks[h];for(uint j=lane;j<n;j+=32)mx=max(mx,scores[h*n+j]);mx=simd_max(mx);
    float den=0;for(uint j=lane;j<n;j+=32)den+=exp(scores[h*n+j]-mx);den=simd_sum(den)+exp(sinks[h]-mx);
    uint kh=h/(p.u[0]/p.u[1]);
    for(uint i=lane;i<d;i+=32){float v=0;for(uint j=0;j<n;j++){uint kp=p.u[3]+1-n+j;v+=exp(scores[h*n+j]-mx)/den*values[((kp%p.u[4])*p.u[1]+kh)*d+i];}y[h*d+i]=v;}
}
kernel void gate(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* g [[buffer(2)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) { if(i<p.u[0])y[i]=x[i]/(1.f+exp(-g[i])); }
// experts<=256, top_k<=32; route_scale. One thread. Output [expert, weight] pairs.
kernel void route(device float* y [[buffer(0)]], device const float* logits [[buffer(1)]], device const float* bias [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]]) {
    if(t>=p.u[2])return;logits+=t*p.u[0];y+=t*p.u[1]*2;float s[256],rank[256],den=0;
    for(uint i=0;i<p.u[0];i++){s[i]=1.f/(1.f+exp(-logits[i]));rank[i]=s[i]+bias[i];}
    for(uint j=0;j<p.u[1];j++){uint best=0;for(uint i=1;i<p.u[0];i++)if(rank[i]>rank[best])best=i; y[2*j]=float(best);y[2*j+1]=s[best];den+=s[best];rank[best]=-INFINITY;}
    for(uint j=0;j<p.u[1];j++)y[2*j+1]*=p.f[0]/(den+1.e-20f);
}
// Same routing ABI, one SIMD group per token. Stable lowest-index tie breaking;
// selection includes bias, while mixture weights use the unbiased sigmoid score.
kernel void route_parallel(device float* y [[buffer(0)]], device const float* logits [[buffer(1)]], device const float* bias [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint token=t/32;if(token>=p.u[2])return;logits+=token*p.u[0];y+=token*p.u[1]*2;
    float scores[8],ranks[8],den=0,chosen=0;
    for(uint j=0;j<8;j++){uint i=lane+32*j;scores[j]=i<p.u[0]?1.f/(1.f+exp(-logits[i])):0.f;float rank=i<p.u[0]?scores[j]+bias[i]:-INFINITY;
        // Keep valid candidates above the removed-slot sentinel even when inputs
        // are nonfinite. Raw NaN scores still propagate to the sampling error flag.
        ranks[j]=i<p.u[0] && (isnan(rank) || rank==-INFINITY)?-as_type<float>(0x7f7fffffu):rank;}
    for(uint j=0;j<p.u[1];j++){
        float best=-INFINITY;uint index=0xffffffff;
        for(uint k=0;k<8;k++){uint i=lane+32*k;if(i<p.u[0] && (ranks[k]>best || (ranks[k]==best && i<index))){best=ranks[k];index=i;}}
        float maximum=simd_max(best);index=simd_min(best==maximum?index:0xffffffff);
        float score=simd_sum(lane==index%32?scores[index/32]:0.f);den+=score;
        if(lane==0)y[2*j]=float(index);if(lane==j)chosen=score;
        if(lane==index%32)ranks[index/32]=-INFINITY;
    }
    if(lane<p.u[1])y[2*lane+1]=chosen*(p.f[0]/(den+1.e-20f));
}
// rows, cols, top_k, format (0 NVFP4, 1 MXFP8, 2 F32), per-expert-input.
kernel void expert_matvec(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]], device const float* x [[buffer(4)]], device const float* routing [[buffer(5)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint out=t/32,slot=out/p.u[0],row=out%p.u[0],token=slot/p.u[2];if(token>=p.u[5])return;
    uint expert=uint(routing[2*slot]),cols=p.u[1];float sum=0;x+=(p.u[4]?slot:token)*cols;
    const float lut[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    if(p.u[3]<2){
        float factor=p.u[3]==0?factors[expert]:1.f;
        for(uint c=lane*4;c<cols;c+=128){uint idx=(expert*p.u[0]+row)*cols+c;float4 v;
            if(p.u[3]==0){uint codes=*((device const ushort*)(w+idx/2));float scale=fp8(scales[idx/16]);
                for(uint j=0;j<4;j++){uint code=(codes>>(j*4))&15;v[j]=lut[code&7]*(code&8?-1.f:1.f)*scale*factor;}}
            else{uchar4 codes=*((device const uchar4*)(w+idx));float scale=scale8(scales[idx/32]);for(uint j=0;j<4;j++)v[j]=fp8(codes[j])*scale;}
            float4 input=*((device const float4*)(x+c));sum+=dot(v,input);
        }
    }else{for(uint c=lane;c<cols;c+=32){uint idx=(expert*p.u[0]+row)*cols+c;sum+=((device const float*)w)[idx]*x[c];}}
    sum=simd_sum(sum);if(lane==0)y[out]=sum;
}
// experts, top_k, batch. Each expert owns [count, original routing slots...].
// One SIMD group per expert, compacting matching tokens in their original order.
kernel void expert_groups(device uint* groups [[buffer(0)]], device const float* routing [[buffer(1)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint expert=t/32;if(expert>=p.u[0])return;uint count=0,base=expert*(p.u[2]+1);
    for(uint token_base=0;token_base<p.u[2];token_base+=32){uint token=token_base+lane,slot=0xffffffff;
        if(token<p.u[2])for(uint j=0;j<p.u[1];j++)if(uint(routing[2*(token*p.u[1]+j)])==expert)slot=token*p.u[1]+j;
        uint valid=uint(slot!=0xffffffff),offset=simd_prefix_exclusive_sum(valid);
        if(valid)groups[base+1+count+offset]=slot;count+=simd_sum(valid);
    }
    if(lane==0)groups[base]=count;
}
// experts, batch, tile size (zero selects eight). Compact nonempty expert tiles into
// [tile_count, expert, first_grouped_slot, ...]. One SIMD group builds the list.
kernel void expert_tiles(device uint* tiles [[buffer(0)]], device const uint* groups [[buffer(1)]], constant Params& p [[buffer(15)]], uint lane [[thread_index_in_simdgroup]]) {
    uint width=p.u[2]?p.u[2]:8,total=0;
    for(uint base=0;base<p.u[0];base+=32){uint expert=base+lane,n=expert<p.u[0]?(groups[expert*(p.u[1]+1)]+width-1)/width:0;
        uint offset=simd_prefix_exclusive_sum(n);
        for(uint j=0;j<n;j++){uint i=1+2*(total+offset+j);tiles[i]=expert;tiles[i+1]=j*width;}
        total+=simd_sum(n);
    }
    if(lane==0)tiles[0]=total;
}
// Four consecutive native expert weights; quantized row widths are block-aligned.
float4 expert_weight4(device const uchar* w, device const uchar* scales, uint idx, uint format, float factor) {
    float4 v;const float lut[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    if(format==0){uint codes=*((device const ushort*)(w+idx/2));float scale=fp8(scales[idx/16]);
        for(uint j=0;j<4;j++){uint code=(codes>>(4*j))&15;v[j]=lut[code&7]*(code&8?-1.f:1.f)*scale*factor;}}
    else if(format==1){uchar4 codes=*((device const uchar4*)(w+idx));float scale=scale8(scales[idx/32]);for(uint j=0;j<4;j++)v[j]=fp8(codes[j])*scale;}
    else v=float4(*((device const packed_float4*)(((device const float*)w)+idx)));
    return v;
}
float expert_activation(float gate, float up, float gate_cap, float up_cap) {
    return gate_cap*tanh(gate/gate_cap)/(1.f+exp(-gate))*up_cap*tanh(up/up_cap);
}
// Same buffers as expert_matvec, with even rows of interleaved gate/up weights.
// Each SIMD group owns both rows of a pair and writes one activated output.
// Input is shared per token; output is [token, top_k, rows/2]. Floats: softcaps.
kernel void expert_swiglu_matvec(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]], device const float* x [[buffer(4)]], device const float* routing [[buffer(5)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint width=p.u[0]/2,out=t/32,slot=out/width,row=(out%width)*2,token=slot/p.u[2];if(token>=p.u[5])return;
    uint expert=uint(routing[2*slot]),cols=p.u[1],base=(expert*p.u[0]+row)*cols;float2 sum=0;x+=token*cols;
    if(p.u[3]<2){float factor=p.u[3]==0?factors[expert]:1.f;
        for(uint c=lane*4;c<cols;c+=128){float4 input=*((device const float4*)(x+c));
            sum.x+=dot(expert_weight4(w,scales,base+c,p.u[3],factor),input);
            sum.y+=dot(expert_weight4(w,scales,base+cols+c,p.u[3],factor),input);}
    }else{for(uint c=lane;c<cols;c+=32){sum.x+=((device const float*)w)[base+c]*x[c];sum.y+=((device const float*)w)[base+cols+c]*x[c];}}
    float gate=simd_sum(sum.x),up=simd_sum(sum.y);if(lane==0)y[out]=expert_activation(gate,up,p.f[0],p.f[1]);
}
// Same geometry as expert_matvec. Gather grouped inputs, multiply each eight-slot
// tile by its expert's weights, and scatter back to [token, selected slot, row].
kernel void expert_matmul(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]], device const float* x [[buffer(4)]], device const uint* groups [[buffer(5)]], device const uint* tiles [[buffer(6)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row_tiles=(p.u[0]+7)/8,tile=group/row_tiles;if(tile>=tiles[0])return;
    uint row=(group%row_tiles)*8,expert=tiles[1+2*tile],first=tiles[2+2*tile],stride=p.u[5]+1,count=groups[expert*stride],cols=p.u[1];
    float factor=p.u[3]==0?factors[expert]:1.f;
    threadgroup float a[256],b[256],result[64];
    simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint base=0;base<cols;base+=32){
        for(uint i=lane;i<64;i+=32){uint r=i/8,c=(i%8)*4;float4 av=0,bv=0;
            if(first+r<count){uint slot=groups[expert*stride+1+first+r],src=(p.u[4]?slot:slot/p.u[2])*cols;
                if(base+c+4<=cols)av=float4(*((device const packed_float4*)(x+src+base+c)));
                else for(uint j=0;j<4;j++)if(base+c+j<cols)av[j]=x[src+base+c+j];}
            if(row+r<p.u[0]){uint idx=(expert*p.u[0]+row+r)*cols+base+c;
                if(base+c+4<=cols)bv=expert_weight4(w,scales,idx,p.u[3],factor);
                else if(p.u[3]==2)for(uint j=0;j<4;j++)if(base+c+j<cols)bv[j]=((device const float*)w)[idx+j];}
            for(uint j=0;j<4;j++){a[r*32+c+j]=av[j];b[(c+j)*8+r]=bv[j];}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<32;k+=8){simdgroup_float8x8 av,bv;simdgroup_load(av,a+k,32);simdgroup_load(bv,b+k*8,8);simdgroup_multiply_accumulate(sum,av,bv,sum);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum,result,8);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<64;i+=32){uint t=first+i/8,r=row+i%8;if(t<count && r<p.u[0]){uint slot=groups[expert*stride+1+t];y[slot*p.u[0]+r]=result[i];}}
}
// Four SIMD groups share the gathered input for 32 output rows. Keep the
// original expert_weight4 conversion and each 8x8 accumulator's operation order.
kernel void expert_matmul_tiled(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]], device const float* x [[buffer(4)]], device const uint* groups [[buffer(5)]], device const uint* tiles [[buffer(6)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row_tiles=(p.u[0]+31)/32,tile=group/row_tiles;if(tile>=tiles[0])return;
    uint row=(group%row_tiles)*32,expert=tiles[1+2*tile],first=tiles[2+2*tile],stride=p.u[5]+1,count=groups[expert*stride],cols=p.u[1],sg=tid/32;
    float factor=p.u[3]==0?factors[expert]:1.f;
    threadgroup float a[256],b[32*32],result[4*64];
    simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint base=0;base<cols;base+=32){
        if(tid<64){uint r=tid/8,c=(tid%8)*4;float4 av=0;
            if(first+r<count){uint slot=groups[expert*stride+1+first+r],src=(p.u[4]?slot:slot/p.u[2])*cols;
                if(base+c+4<=cols)av=float4(*((device const packed_float4*)(x+src+base+c)));
                else for(uint j=0;j<4;j++)if(base+c+j<cols)av[j]=x[src+base+c+j];}
            for(uint j=0;j<4;j++)a[r*32+c+j]=av[j];}
        for(uint i=tid;i<32*8;i+=128){uint r=i/8,c=(i%8)*4;float4 bv=0;
            if(row+r<p.u[0]){uint idx=(expert*p.u[0]+row+r)*cols+base+c;
                if(base+c+4<=cols)bv=expert_weight4(w,scales,idx,p.u[3],factor);
                else if(p.u[3]==2)for(uint j=0;j<4;j++)if(base+c+j<cols)bv[j]=((device const float*)w)[idx+j];}
            for(uint j=0;j<4;j++)b[(c+j)*32+r]=bv[j];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<32;k+=8){simdgroup_float8x8 av,bv;simdgroup_load(av,a+k,32);simdgroup_load(bv,b+k*32+sg*8,32);simdgroup_multiply_accumulate(sum,av,bv,sum);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum,result+sg*64,8);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<64;i+=32){uint t=first+i/8,r=row+sg*8+i%8;if(t<count && r<p.u[0]){uint slot=groups[expert*stride+1+t];y[slot*p.u[0]+r]=result[sg*64+i];}}
}
// intermediate width, top_k; gate softcap, up softcap. Native w13 rows interleave gate/up.
kernel void swiglu(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    if(i<p.u[0]*p.u[1]*p.u[2])y[i]=expert_activation(x[2*i],x[2*i+1],p.f[0],p.f[1]);
}
kernel void expert_sum(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const float* routing [[buffer(2)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    if(i<p.u[0]*p.u[2]){uint token=i/p.u[0],c=i%p.u[0];float v=0;for(uint j=0;j<p.u[1];j++)v+=x[(token*p.u[1]+j)*p.u[0]+c]*routing[2*(token*p.u[1]+j)+1];y[i]=v;}
}
kernel void softcap(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) { if(i<p.u[0]) y[i]=p.f[0]*tanh(x[i]/p.f[0]); }

struct Choice { float value; uint index; uint invalid; };
// 128 keys per partition, four SIMD groups per threadgroup. Compute softmax
// weights once per key and retain only a partial weighted value plus max/sum.
// Read fresh and cached values at the same precision so changing prompt chunk
// boundaries cannot change where FP16 rounding occurs. Dot products, softmax,
// partition sums and final reductions all remain float32.
inline float kv_read(device const uchar* cache, device const float* fresh, uint index, bool is_new, bool fp16) {
    if(is_new){float x=fresh[index];return fp16?float(half(x)):x;}
    return fp16?float(((device const half*)cache)[index]):((device const float*)cache)[index];
}
// Geometry: q_heads,kv_heads,dim,base_position,capacity,visible,d_rel,extent,
// parts,query_count,FP16,query_offset (prefetch/finish only; zero for other paths).
kernel void attention_partition(device float* out [[buffer(0)]], device const float* q [[buffer(1)]], device const uchar* keys [[buffer(2)]], device const uchar* values [[buffer(3)]], device const float* new_keys [[buffer(4)]], device const float* new_values [[buffer(5)]], device const float* rel [[buffer(6)]], device const float* profiles [[buffer(7)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[128], maxima[4], totals[4];
    uint parts=p.u[8], query=group/parts, part=group%parts, h=query%p.u[0], token=query/p.u[0], d=p.u[2];
    uint pos=p.u[3]+token,n=min(pos+1,p.u[4]),start=part*128,kh=h/(p.u[0]/p.u[1]),sg=tid/32;
    uint dest=(query*parts+part)*(d+2);
    if(start>=n){if(tid==0){out[dest]=-INFINITY;out[dest+1]=0;}for(uint i=tid;i<d;i+=128)out[dest+2+i]=0;return;}
    for(uint j=sg;j<128;j+=4){uint at=start+j;float score=-INFINITY;
        if(at<n){uint kp=pos+1-n+at,dist=pos-kp;
            bool fresh=kp>=p.u[3];uint offset=((fresh?kp-p.u[3]:kp%p.u[4])*p.u[1]+kh)*d;
            float dot=0;for(uint i=lane;i<d;i+=32)dot+=q[query*d+i]*kv_read(keys,new_keys,offset+i,fresh,p.u[10]);score=simd_sum(dot)*rsqrt(float(d));
            float bias=0;if(dist<p.u[7])for(uint i=lane;i<p.u[6];i+=32)bias+=rel[query*p.u[6]+i]*profiles[i*p.u[7]+dist];score+=simd_sum(bias);
        }
        if(lane==0)scores[j]=score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx=simd_max(scores[tid]);if(lane==0)maxima[sg]=mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx=max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]));
    float weight=exp(scores[tid]-mx);scores[tid]=weight;float den=simd_sum(weight);if(lane==0)totals[sg]=den;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){out[dest]=mx;out[dest+1]=totals[0]+totals[1]+totals[2]+totals[3];}
    for(uint i=tid;i<d;i+=128){float sum=0;for(uint j=0;j<min(128u,n-start);j++){uint kp=pos+1-n+start+j;
        bool fresh=kp>=p.u[3];uint offset=((fresh?kp-p.u[3]:kp%p.u[4])*p.u[1]+kh)*d;
        sum+=scores[j]*kv_read(values,new_values,offset+i,fresh,p.u[10]);}out[dest+2+i]=sum;}
}
// A partition has at most capacity valid keys, so its cache indices wrap once.
uint partition_cache_slot(uint first, uint index, uint capacity) {
    uint slot=first+index;return slot>=capacity?slot-capacity:slot;
}
// Sixteen SIMD groups compute independent key scores. The first four retain
// the original softmax and value reductions; all float operations stay ordered.
kernel void attention_partition_wide(device float* out [[buffer(0)]], device const float* q [[buffer(1)]], device const uchar* keys [[buffer(2)]], device const uchar* values [[buffer(3)]], device const float* new_keys [[buffer(4)]], device const float* new_values [[buffer(5)]], device const float* rel [[buffer(6)]], device const float* profiles [[buffer(7)]] KV_TABLE(8), constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[128], maxima[4], totals[4];
    uint parts=p.u[8], query=group/parts, part=group%parts, h=query%p.u[0], token=query/p.u[0], d=p.u[2];
    uint pos=p.u[3]+token,n=min(pos+1,p.u[4]),start=part*128,kh=h/(p.u[0]/p.u[1]),sg=tid/32;
    uint dest=(query*parts+part)*(d+2);
    if(start>=n){if(tid==0){out[dest]=-INFINITY;out[dest+1]=0;}for(uint i=tid;i<d;i+=512)out[dest+2+i]=0;return;}
    uint first_slot=KV_FIRST(pos+1-n+start,p.u[4]);
    for(uint j=sg;j<128;j+=16){uint at=start+j;float score=-INFINITY;
        if(at<n){uint kp=pos+1-n+at,dist=pos-kp;
            bool fresh=kp>=p.u[3];uint offset=((fresh?kp-p.u[3]:KV_SLOT(first_slot,j,p.u[4]))*p.u[1]+kh)*d;
            float dot=0;for(uint i=lane;i<d;i+=32)dot+=q[query*d+i]*kv_read(keys,new_keys,offset+i,fresh,p.u[10]);score=simd_sum(dot)*rsqrt(float(d));
            float bias=0;if(dist<p.u[7])for(uint i=lane;i<p.u[6];i+=32)bias+=rel[query*p.u[6]+i]*profiles[i*p.u[7]+dist];score+=simd_sum(bias);
        }
        if(lane==0)scores[j]=score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<128){float mx=simd_max(scores[tid]);if(lane==0)maxima[sg]=mx;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx=max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]));
    if(tid<128){float weight=exp(scores[tid]-mx);scores[tid]=weight;float den=simd_sum(weight);if(lane==0)totals[sg]=den;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){out[dest]=mx;out[dest+1]=totals[0]+totals[1]+totals[2]+totals[3];}
    if(tid<128)for(uint i=tid;i<d;i+=128){float sum=0;for(uint j=0;j<min(128u,n-start);j++){uint kp=pos+1-n+start+j;
        bool fresh=kp>=p.u[3];uint offset=((fresh?kp-p.u[3]:KV_SLOT(first_slot,j,p.u[4]))*p.u[1]+kh)*d;
        sum+=scores[j]*kv_read(values,new_values,offset+i,fresh,p.u[10]);}out[dest+2+i]=sum;}
}
// Eight score groups suit larger grids. Prefetch four values, then consume
// them in the original order, reusing the partition's initial cache slot.
// p.u[11] is the query-token offset within the full batch. The partials start
// at zero for every group; Q/relative inputs and fresh KV retain their full batch.
kernel void attention_partition_prefetch(device float* out [[buffer(0)]], device const float* q [[buffer(1)]], device const uchar* keys [[buffer(2)]], device const uchar* values [[buffer(3)]], device const float* new_keys [[buffer(4)]], device const float* new_values [[buffer(5)]], device const float* rel [[buffer(6)]], device const float* profiles [[buffer(7)]] KV_TABLE(8), constant Params& p [[buffer(15)]], uint grid_item [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#ifdef RINK_CUDA
    uint group=cuda_cache_group(grid_item,p.u[8]);
#else
    uint group=grid_item;
#endif
    threadgroup float scores[128], maxima[4], totals[4];
    uint parts=p.u[8], query=group/parts+p.u[11]*p.u[0], part=group%parts, h=query%p.u[0], token=query/p.u[0], d=p.u[2];
    uint pos=p.u[3]+token,n=min(pos+1,p.u[4]),start=part*128,kh=h/(p.u[0]/p.u[1]),sg=tid/32;
    uint dest=group*(d+2);
    if(start>=n){if(tid==0){out[dest]=-INFINITY;out[dest+1]=0;}for(uint i=tid;i<d;i+=256)out[dest+2+i]=0;return;}
    uint first_slot=KV_FIRST(pos+1-n+start,p.u[4]);
    for(uint j=sg;j<128;j+=8){uint at=start+j;float score=-INFINITY;
        if(at<n){uint kp=pos+1-n+at,dist=pos-kp;
            bool fresh=kp>=p.u[3];uint offset=((fresh?kp-p.u[3]:KV_SLOT(first_slot,j,p.u[4]))*p.u[1]+kh)*d;
            float dot=0;for(uint i=lane;i<d;i+=32)dot+=q[query*d+i]*kv_read(keys,new_keys,offset+i,fresh,p.u[10]);score=simd_sum(dot)*rsqrt(float(d));
            float bias=0;if(dist<p.u[7])for(uint i=lane;i<p.u[6];i+=32)bias+=rel[query*p.u[6]+i]*profiles[i*p.u[7]+dist];score+=simd_sum(bias);
        }
        if(lane==0)scores[j]=score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<128){float mx=simd_max(scores[tid]);if(lane==0)maxima[sg]=mx;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx=max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]));
    if(tid<128){float weight=exp(scores[tid]-mx);scores[tid]=weight;float den=simd_sum(weight);if(lane==0)totals[sg]=den;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){out[dest]=mx;out[dest+1]=totals[0]+totals[1]+totals[2]+totals[3];}
    if(tid<128)for(uint i=tid;i<d;i+=128){float sum=0;uint count=min(128u,n-start),j=0;for(;j+3<count;j+=4){
        uint kp0=pos+1-n+start+j+0;bool fresh0=kp0>=p.u[3];uint off0=((fresh0?kp0-p.u[3]:KV_SLOT(first_slot,j+0,p.u[4]))*p.u[1]+kh)*d;float v0=kv_read(values,new_values,off0+i,fresh0,p.u[10]);
        uint kp1=pos+1-n+start+j+1;bool fresh1=kp1>=p.u[3];uint off1=((fresh1?kp1-p.u[3]:KV_SLOT(first_slot,j+1,p.u[4]))*p.u[1]+kh)*d;float v1=kv_read(values,new_values,off1+i,fresh1,p.u[10]);
        uint kp2=pos+1-n+start+j+2;bool fresh2=kp2>=p.u[3];uint off2=((fresh2?kp2-p.u[3]:KV_SLOT(first_slot,j+2,p.u[4]))*p.u[1]+kh)*d;float v2=kv_read(values,new_values,off2+i,fresh2,p.u[10]);
        uint kp3=pos+1-n+start+j+3;bool fresh3=kp3>=p.u[3];uint off3=((fresh3?kp3-p.u[3]:KV_SLOT(first_slot,j+3,p.u[4]))*p.u[1]+kh)*d;float v3=kv_read(values,new_values,off3+i,fresh3,p.u[10]);
        sum+=scores[j+0]*v0;
        sum+=scores[j+1]*v1;
        sum+=scores[j+2]*v2;
        sum+=scores[j+3]*v3;
    }for(;j<count;j++){uint kp=pos+1-n+start+j;
        bool fresh=kp>=p.u[3];uint offset=((fresh?kp-p.u[3]:KV_SLOT(first_slot,j,p.u[4]))*p.u[1]+kh)*d;
        sum+=scores[j]*kv_read(values,new_values,offset+i,fresh,p.u[10]);}out[dest+2+i]=sum;}
}
// Each thread accumulates four queries in vector registers and shares KV loads.
// Each vector component keeps one query's original ordered sums; 128-key
// partitions, lane dot products and softmax reduction order are unchanged.
// Full attention, 128-wide heads, 256 threads per group.
kernel void attention_partition_queries4(device float* out [[buffer(0)]], device const float* q [[buffer(1)]], device const uchar* keys [[buffer(2)]], device const uchar* values [[buffer(3)]], device const float* new_keys [[buffer(4)]], device const float* new_values [[buffer(5)]], device const float* rel [[buffer(6)]], device const float* profiles [[buffer(7)]] KV_TABLE(8), constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 scores[128],maxima[4],totals[4];
    uint parts=p.u[8],part=group%parts,h=(group/parts)%p.u[0],first=(group/(parts*p.u[0]))*4,start=part*128;
    uint kh=h/(p.u[0]/p.u[1]),sg=tid/32,pos=p.u[3]+p.u[11]+first;
    uint4 query,count;
    for(uint u=0;u<4;u++){
        query[u]=(p.u[11]+min(first+u,p.u[9]-1))*p.u[0]+h;
        count[u]=first+u<p.u[9] && start<=pos+u?min(128u,pos+u+1-start):0;
    }
    uint length=max(max(count.x,count.y),max(count.z,count.w));
    if(length==0){
        for(uint u=0;u<4;u++)if(first+u<p.u[9]){uint dest=((first+u)*p.u[0]+h)*parts*130+part*130;
            if(tid==0){out[dest]=-INFINITY;out[dest+1]=0;}if(tid<128)out[dest+2+tid]=0;}
        return;
    }
    KV_PARTITION_BASE(start);
    for(uint j=sg;j<128;j+=8){float4 score=-INFINITY;
        if(j<length){uint kp=start+j;bool fresh=kp>=p.u[3];uint offset=((fresh?kp-p.u[3]:KV_CACHED_ROW(kp,j))*p.u[1]+kh)*128;
            float4 dot=0;
            for(uint i=lane;i<128;i+=32){float key=kv_read(keys,new_keys,offset+i,fresh,p.u[10]);
                dot+=float4(q[query.x*128+i],q[query.y*128+i],q[query.z*128+i],q[query.w*128+i])*key;}
            score=simd_sum(dot)*rsqrt(float(p.u[2]));
            float4 bias=0;
            for(uint u=0;u<4;u++){uint dist=pos+u-kp;
                if(j<count[u] && dist<p.u[7])for(uint i=lane;i<p.u[6];i+=32)bias[u]+=rel[query[u]*p.u[6]+i]*profiles[i*p.u[7]+dist];
            }
            score+=simd_sum(bias);
            score=select(float4(-INFINITY),score,uint4(j)<count);
        }
        if(lane==0)scores[j]=score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<128){float4 mx=simd_max(scores[tid]);if(lane==0)maxima[sg]=mx;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 mx=max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]));
    if(tid<128){float4 weight=select(float4(0),exp(scores[tid]-mx),count>uint4(0));scores[tid]=weight;float4 den=simd_sum(weight);if(lane==0)totals[sg]=den;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float4 den=totals[0]+totals[1]+totals[2]+totals[3];
        for(uint u=0;u<4;u++)if(first+u<p.u[9]){uint dest=((first+u)*p.u[0]+h)*parts*130+part*130;out[dest]=mx[u];out[dest+1]=den[u];}}
    if(tid<128){float4 sum=0;uint j=0;
        for(;j+3<length;j+=4){
            uint kp0=start+j+0;bool f0=kp0>=p.u[3];uint o0=((f0?kp0-p.u[3]:KV_CACHED_ROW(kp0,j+0))*p.u[1]+kh)*128+tid;float v0=kv_read(values,new_values,o0,f0,p.u[10]);
            uint kp1=start+j+1;bool f1=kp1>=p.u[3];uint o1=((f1?kp1-p.u[3]:KV_CACHED_ROW(kp1,j+1))*p.u[1]+kh)*128+tid;float v1=kv_read(values,new_values,o1,f1,p.u[10]);
            uint kp2=start+j+2;bool f2=kp2>=p.u[3];uint o2=((f2?kp2-p.u[3]:KV_CACHED_ROW(kp2,j+2))*p.u[1]+kh)*128+tid;float v2=kv_read(values,new_values,o2,f2,p.u[10]);
            uint kp3=start+j+3;bool f3=kp3>=p.u[3];uint o3=((f3?kp3-p.u[3]:KV_CACHED_ROW(kp3,j+3))*p.u[1]+kh)*128+tid;float v3=kv_read(values,new_values,o3,f3,p.u[10]);
            if(all(count==128)){sum+=scores[j+0]*v0;sum+=scores[j+1]*v1;sum+=scores[j+2]*v2;sum+=scores[j+3]*v3;}
            else{
                sum=select(sum,sum+scores[j+0]*v0,uint4(j+0)<count);
                sum=select(sum,sum+scores[j+1]*v1,uint4(j+1)<count);
                sum=select(sum,sum+scores[j+2]*v2,uint4(j+2)<count);
                sum=select(sum,sum+scores[j+3]*v3,uint4(j+3)<count);
            }
        }
        for(;j<length;j++){uint kp=start+j;bool fresh=kp>=p.u[3];uint offset=((fresh?kp-p.u[3]:KV_CACHED_ROW(kp,j))*p.u[1]+kh)*128+tid;float value=kv_read(values,new_values,offset,fresh,p.u[10]);sum=select(sum,sum+scores[j]*value,uint4(j)<count);}
        for(uint u=0;u<4;u++)if(first+u<p.u[9]){uint dest=((first+u)*p.u[0]+h)*parts*130+part*130;out[dest+2+tid]=sum[u];}
    }
}
// Three query heads share one KV head in the native model. Reuse each key,
// value and relative-position profile load across those heads. This also works
// with the sliding ring cache: all three heads have the same query position.
// 128-wide heads, q_heads == 3 * kv_heads, 256 threads per group.
kernel void attention_partition_heads3(device float* out [[buffer(0)]], device const float* q [[buffer(1)]], device const uchar* keys [[buffer(2)]], device const uchar* values [[buffer(3)]], device const float* new_keys [[buffer(4)]], device const float* new_values [[buffer(5)]], device const float* rel [[buffer(6)]], device const float* profiles [[buffer(7)]] KV_TABLE(8), constant Params& p [[buffer(15)]], uint grid_item [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#ifdef RINK_CUDA
    uint group=cuda_cache_group(grid_item,p.u[8]);
#else
    uint group=grid_item;
#endif
    threadgroup float3 scores[128],maxima[4],totals[4];
    uint parts=p.u[8],part=group%parts,kh=(group/parts)%p.u[1],token=group/(parts*p.u[1]),sg=tid/32;
    uint query=(token+p.u[11])*p.u[0]+kh*3,pos=p.u[3]+token+p.u[11],n=min(pos+1,p.u[4]),start=part*128;
    uint dest=(token*p.u[0]+kh*3)*parts*130+part*130;
    if(start>=n){
        for(uint u=0;u<3;u++){if(tid==0){out[dest+u*parts*130]=-INFINITY;out[dest+u*parts*130+1]=0;}if(tid<128)out[dest+u*parts*130+2+tid]=0;}
        return;
    }
    uint first=pos+1-n+start,first_slot=KV_FIRST(first,p.u[4]),length=min(128u,n-start);
    for(uint j=sg;j<128;j+=8){float3 score=-INFINITY;
        if(j<length){uint kp=first+j,dist=pos-kp;bool fresh=kp>=p.u[3];
            uint offset=((fresh?kp-p.u[3]:KV_SLOT(first_slot,j,p.u[4]))*p.u[1]+kh)*128;
            float3 dot=0;
            for(uint i=lane;i<128;i+=32){float key=kv_read(keys,new_keys,offset+i,fresh,p.u[10]);
                dot+=float3(q[query*128+i],q[(query+1)*128+i],q[(query+2)*128+i])*key;}
            score=simd_sum(dot)*rsqrt(float(p.u[2]));
            float3 bias=0;
            if(dist<p.u[7])for(uint i=lane;i<p.u[6];i+=32){float profile=profiles[i*p.u[7]+dist];
                bias+=float3(rel[query*p.u[6]+i],rel[(query+1)*p.u[6]+i],rel[(query+2)*p.u[6]+i])*profile;}
            score+=simd_sum(bias);
        }
        if(lane==0)scores[j]=score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<128){float3 mx=simd_max(scores[tid]);if(lane==0)maxima[sg]=mx;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 mx=max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]));
    if(tid<128){float3 weight=exp(scores[tid]-mx);scores[tid]=weight;float3 den=simd_sum(weight);if(lane==0)totals[sg]=den;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float3 den=totals[0]+totals[1]+totals[2]+totals[3];
        for(uint u=0;u<3;u++){out[dest+u*parts*130]=mx[u];out[dest+u*parts*130+1]=den[u];}}
    if(tid<128){float3 sum=0;uint j=0;
        for(;j+3<length;j+=4){
            uint kp0=first+j+0;bool f0=kp0>=p.u[3];uint o0=((f0?kp0-p.u[3]:KV_SLOT(first_slot,j+0,p.u[4]))*p.u[1]+kh)*128+tid;float v0=kv_read(values,new_values,o0,f0,p.u[10]);
            uint kp1=first+j+1;bool f1=kp1>=p.u[3];uint o1=((f1?kp1-p.u[3]:KV_SLOT(first_slot,j+1,p.u[4]))*p.u[1]+kh)*128+tid;float v1=kv_read(values,new_values,o1,f1,p.u[10]);
            uint kp2=first+j+2;bool f2=kp2>=p.u[3];uint o2=((f2?kp2-p.u[3]:KV_SLOT(first_slot,j+2,p.u[4]))*p.u[1]+kh)*128+tid;float v2=kv_read(values,new_values,o2,f2,p.u[10]);
            uint kp3=first+j+3;bool f3=kp3>=p.u[3];uint o3=((f3?kp3-p.u[3]:KV_SLOT(first_slot,j+3,p.u[4]))*p.u[1]+kh)*128+tid;float v3=kv_read(values,new_values,o3,f3,p.u[10]);
            sum+=scores[j+0]*v0;sum+=scores[j+1]*v1;sum+=scores[j+2]*v2;sum+=scores[j+3]*v3;
        }
        for(;j<length;j++){uint kp=first+j;bool fresh=kp>=p.u[3];uint offset=((fresh?kp-p.u[3]:KV_SLOT(first_slot,j,p.u[4]))*p.u[1]+kh)*128+tid;
            sum+=scores[j]*kv_read(values,new_values,offset,fresh,p.u[10]);}
        for(uint u=0;u<3;u++)out[dest+u*parts*130+2+tid]=sum[u];
    }
}

kernel void attention_finish(device float* y [[buffer(0)]], device const float* parts [[buffer(1)]], device const float* sinks [[buffer(2)]], device const float* gate [[buffer(3)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint local_query=t/32,d=p.u[2],n=p.u[8];if(local_query>=p.u[0]*p.u[9])return;
    uint query=local_query+p.u[11]*p.u[0],base=local_query*n*(d+2);float mx=sinks[query];for(uint j=lane;j<n;j+=32)mx=max(mx,parts[base+j*(d+2)]);mx=simd_max(mx);
    // Thousands of tiny partition contributions can otherwise round away, or
    // round upward systematically, beside a dominant partition. Compensate long
    // reductions while retaining the short-context accumulation order.
    float den=0;
    if(n<=128){for(uint j=lane;j<n;j+=32)den+=parts[base+j*(d+2)+1]*exp(parts[base+j*(d+2)]-mx);}
    else {float error=0;for(uint j=lane;j<n;j+=32){float term=parts[base+j*(d+2)+1]*exp(parts[base+j*(d+2)]-mx)-error;
        float next=den+term;error=(next-den)-term;den=next;}}
    den=simd_sum(den)+exp(sinks[query]-mx);
    for(uint i=lane;i<d;i+=32){float sum=0;
        if(n<=128){for(uint j=0;j<n;j++)sum+=parts[base+j*(d+2)+2+i]*exp(parts[base+j*(d+2)]-mx);}
        else {float error=0;for(uint j=0;j<n;j++){float term=parts[base+j*(d+2)+2+i]*exp(parts[base+j*(d+2)]-mx)-error;
            float next=sum+term;error=(next-sum)-term;sum=next;}}
        y[query*d+i]=(sum/den)/(1.f+exp(-gate[query*d+i]));}
}
// One group per query, at most 2048 partitions. Reuse each exponential across
// all value channels; keep the original SIMD max/denominator and ordered,
// compensated value sums. This uses 8200 bytes of threadgroup memory.
kernel void attention_finish_cached(device float* y [[buffer(0)]], device const float* parts [[buffer(1)]], device const float* sinks [[buffer(2)]], device const float* gate [[buffer(3)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float factors[2048],state[2];
    uint d=p.u[2],n=p.u[8],query=group+p.u[11]*p.u[0],base=group*n*(d+2);
    if(tid<32){float mx=sinks[query];for(uint j=lane;j<n;j+=32)mx=max(mx,parts[base+j*(d+2)]);mx=simd_max(mx);if(lane==0)state[0]=mx;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=tid;j<n;j+=128)factors[j]=exp(parts[base+j*(d+2)]-state[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<32){float den=0;
        if(n<=128){for(uint j=lane;j<n;j+=32)den+=parts[base+j*(d+2)+1]*factors[j];}
        else{float error=0;for(uint j=lane;j<n;j+=32){float term=parts[base+j*(d+2)+1]*factors[j]-error;float next=den+term;error=(next-den)-term;den=next;}}
        den=simd_sum(den)+exp(sinks[query]-state[0]);if(lane==0)state[1]=den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<d;i+=128){float sum=0;
        if(n<=128){for(uint j=0;j<n;j++)sum+=parts[base+j*(d+2)+2+i]*factors[j];}
        else{float error=0;for(uint j=0;j<n;j++){float term=parts[base+j*(d+2)+2+i]*factors[j]-error;float next=sum+term;error=(next-sum)-term;sum=next;}}
        y[query*d+i]=(sum/state[1])/(1.f+exp(-gate[query*d+i]));
    }
}
kernel void argmax_partial(device Choice* y [[buffer(0)]], device const float* x [[buffer(1)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint group=t/32, best=0xffffffff; float value=-INFINITY; bool bad=false;
    for(uint i=group*1024+lane;i<min((group+1)*1024,p.u[0]);i+=32){float v=x[i];bad|=!isfinite(v);if(v>value || (v==value && i<best)){value=v;best=i;}}
    float maximum=simd_max(value);uint index=simd_min(value==maximum?best:0xffffffff);bool invalid=simd_any(bad);
    if(lane==0)y[group]={maximum,index,uint(invalid)};
}
kernel void argmax_finish(device uint* y [[buffer(0)]], device const Choice* x [[buffer(1)]], constant Params& p [[buffer(15)]], uint lane [[thread_index_in_simdgroup]]) {
    uint best=0xffffffff;float value=-INFINITY;bool bad=false;
    for(uint i=lane;i<p.u[0];i+=32){Choice v=x[i];bad|=v.invalid!=0;if(v.value>value || (v.value==value && v.index<best)){value=v.value;best=v.index;}}
    float maximum=simd_max(value);uint index=simd_min(value==maximum?best:0xffffffff);bool invalid=simd_any(bad);
    if(lane==0){y[0]=index;y[1]=uint(invalid);}
}

// Exact NVFP4 decode values, indexed by expert, FP8 scale byte, and FP4 code.
// The load-time table uses the same ordered multiplications as expert_weight4.
float4 expert_lookup4(device const uchar* w, device const uchar* scales, device const float* table, uint idx, uint expert) {
 uint codes=*((device const ushort*)(w+idx/2)),base=expert*4096+uint(scales[idx/16])*16;
 return float4(table[base+(codes&15)],table[base+((codes>>4)&15)],table[base+((codes>>8)&15)],table[base+(codes>>12)]);
}

// Larger grouped expert tiles reuse each decoded weight across more tokens.
// Every 8x8 accumulator retains the reference kernel's FP32 operation order.
// M grouped slots, 32 output rows, K input columns; 256 threads. Projection
// buffers/Params match expert_matmul_tiled, with the NVFP4 table at buffer 7.
// Other formats leave the table unused. The 32-slot wrapper uses 12 KiB of shared memory.
template<uint M, uint K>
void expert_matmul_large_impl(device float* y, device const uchar* w, device const uchar* scales, device const float* factors, device const float* x, device const uint* groups, device const uint* tiles, device const float* table, constant Params& p, uint group, uint tid, uint lane, threadgroup float* a, threadgroup float* b, threadgroup float* result) {
    uint row_tiles=(p.u[0]+31)/32,tile=group/row_tiles;if(tile>=tiles[0])return;
    uint row=(group%row_tiles)*32,expert=tiles[1+2*tile],first=tiles[2+2*tile],stride=p.u[5]+1,count=groups[expert*stride],cols=p.u[1],sg=tid/32;
    float factor=p.u[3]==0?factors[expert]:1.f;
    simdgroup_float8x8 sum[M/16];
    for(uint j=0;j<M/16;j++)sum[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    // Match the reference's 32-column zero padding as well as its valid products.
    for(uint base=0;base<((cols+31)/32)*32;base+=K){
        for(uint i=tid;i<M*K/4;i+=256){uint r=i/(K/4),c=(i%(K/4))*4;float4 av=0;
            if(first+r<count){uint slot=groups[expert*stride+1+first+r],src=(p.u[4]?slot:slot/p.u[2])*cols;
                if(base+c+4<=cols)av=float4(*((device const packed_float4*)(x+src+base+c)));
                else for(uint j=0;j<4;j++)if(base+c+j<cols)av[j]=x[src+base+c+j];}
            for(uint j=0;j<4;j++)a[r*K+c+j]=av[j];}
        for(uint i=tid;i<32*K/4;i+=256){uint r=i/(K/4),c=(i%(K/4))*4;float4 bv=0;
            if(row+r<p.u[0]){uint idx=(expert*p.u[0]+row+r)*cols+base+c;
                if(base+c+4<=cols)bv=p.u[3]==0?expert_lookup4(w,scales,table,idx,expert):expert_weight4(w,scales,idx,p.u[3],factor);
                else if(p.u[3]==2)for(uint j=0;j<4;j++)if(base+c+j<cols)bv[j]=((device const float*)w)[idx+j];}
            for(uint j=0;j<4;j++)b[(c+j)*32+r]=bv[j];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<K;k+=8){simdgroup_float8x8 bv;simdgroup_load(bv,b+k*32+(sg%4)*8,32);
            for(uint j=0;j<M/16;j++){simdgroup_float8x8 av;simdgroup_load(av,a+((sg/4)*8+j*16)*K+k,K);simdgroup_multiply_accumulate(sum[j],av,bv,sum[j]);}}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint j=0;j<M/16;j++)simdgroup_store(sum[j],result+(j*8+sg)*64,8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<M/16;j++)for(uint i=lane;i<64;i+=32){uint t=first+(sg/4)*8+j*16+i/8,r=row+(sg%4)*8+i%8;
        if(t<count && r<p.u[0]){uint slot=groups[expert*stride+1+t];y[slot*p.u[0]+r]=result[(j*8+sg)*64+i];}}
}

kernel void expert_matmul_m32k32(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]], device const float* x [[buffer(4)]], device const uint* groups [[buffer(5)]], device const uint* tiles [[buffer(6)]], device const float* table [[buffer(7)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float a[32*32],b[32*32],result[32*32];
    expert_matmul_large_impl<32,32>(y,w,scales,factors,x,groups,tiles,table,p,group,tid,lane,a,b,result);
}

// Same 8-slot / 32-row tile and ordered matrix operations as expert_matmul_tiled.
// Reuse the exact decode table already held for this NVFP4 matrix (buffer 7).
// NVFP4 input widths are multiples of 16, so every valid vector is complete.
kernel void expert_matmul_nvfp4(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]], device const float* x [[buffer(4)]], device const uint* groups [[buffer(5)]], device const uint* tiles [[buffer(6)]], device const float* table [[buffer(7)]], constant Params& p [[buffer(15)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#ifdef RINK_CUDA
    cuda_expert_tile(y,w,scales,x,groups,tiles,table,p);
#else
    uint row_tiles=(p.u[0]+31)/32,tile=group/row_tiles;if(tile>=tiles[0])return;
    uint row=(group%row_tiles)*32,expert=tiles[1+2*tile],first=tiles[2+2*tile],stride=p.u[5]+1,count=groups[expert*stride],cols=p.u[1],sg=tid/32;
    threadgroup float a[256],b[32*32],result[4*64];
    simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint base=0;base<cols;base+=32){
        if(tid<64){uint r=tid/8,c=(tid%8)*4;float4 av=0;
            if(first+r<count){uint slot=groups[expert*stride+1+first+r],src=(p.u[4]?slot:slot/p.u[2])*cols;
                if(base+c+4<=cols)av=float4(*((device const packed_float4*)(x+src+base+c)));
                else for(uint j=0;j<4;j++)if(base+c+j<cols)av[j]=x[src+base+c+j];}
            for(uint j=0;j<4;j++)a[r*32+c+j]=av[j];}
        for(uint i=tid;i<32*8;i+=128){uint r=i/8,c=(i%8)*4;float4 bv=0;
            if(row+r<p.u[0]){uint idx=(expert*p.u[0]+row+r)*cols+base+c;
                if(base+c+4<=cols)bv=expert_lookup4(w,scales,table,idx,expert);}
            for(uint j=0;j<4;j++)b[(c+j)*32+r]=bv[j];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<32;k+=8){simdgroup_float8x8 av,bv;simdgroup_load(av,a+k,32);simdgroup_load(bv,b+k*32+sg*8,32);simdgroup_multiply_accumulate(sum,av,bv,sum);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum,result+sg*64,8);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<64;i+=32){uint t=first+i/8,r=row+sg*8+i%8;if(t<count && r<p.u[0]){uint slot=groups[expert*stride+1+t];y[slot*p.u[0]+r]=result[sg*64+i];}}
#endif
}

// experts; table[experts,256,16]. This is only dispatched when loading weights.
kernel void nvfp4_decode_table(device float* table [[buffer(0)]], device const float* factors [[buffer(1)]], constant Params& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
 if(i>=p.u[0]*4096)return; uint code=i%16,scale=(i/16)%256,expert=i/4096;
 const float lut[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
 table[i]=lut[code&7]*(code&8?-1.f:1.f)*fp8(uchar(scale))*factors[expert];
}

#ifdef RINK_CUDA
kernel void nvfp4_packed_pairs(device uint* pairs [[buffer(0)]],constant Params& p [[buffer(15)]],uint i [[thread_position_in_grid]]) {
    const float levels[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    uint a=i&15,b=(i>>4)&15;float s=fp8(uchar(i>>8));
    pairs[i]=bf_pair(levels[a&7]*(a&8?-s:s),levels[b&7]*(b&8?-s:s));
}
#endif
// Same projection ABI as expert_matvec, plus the exact NVFP4 table at buffer 6.
kernel void expert_matvec_nvfp4(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]], device const float* x [[buffer(4)]], device const float* routing [[buffer(5)]], device const float* table [[buffer(6)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint out=t/32,slot=out/p.u[0],row=out%p.u[0],token=slot/p.u[2];if(token>=p.u[5])return;
    uint expert=uint(routing[2*slot]),cols=p.u[1];float sum=0;x+=(p.u[4]?slot:token)*cols;
    for(uint c=lane*4;c<cols;c+=128){uint idx=(expert*p.u[0]+row)*cols+c;
        float4 v=expert_lookup4(w,scales,table,idx,expert);
        float4 input=*((device const float4*)(x+c));sum+=dot(v,input);
    }
    sum=simd_sum(sum);if(lane==0)y[out]=sum;
}

// Same paired projection ABI as expert_swiglu_matvec, plus the table at 6.
kernel void expert_swiglu_nvfp4(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]], device const float* x [[buffer(4)]], device const float* routing [[buffer(5)]], device const float* table [[buffer(6)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint width=p.u[0]/2,out=t/32,slot=out/width,row=(out%width)*2,token=slot/p.u[2];if(token>=p.u[5])return;
    uint expert=uint(routing[2*slot]),cols=p.u[1],base=(expert*p.u[0]+row)*cols;float2 sum=0;x+=token*cols;
    for(uint c=lane*4;c<cols;c+=128){float4 input=*((device const float4*)(x+c));
        sum.x+=dot(expert_lookup4(w,scales,table,base+c,expert),input);
        sum.y+=dot(expert_lookup4(w,scales,table,base+cols+c,expert),input);
    }
    float gate=simd_sum(sum.x),up=simd_sum(sum.y);if(lane==0)y[out]=expert_activation(gate,up,p.f[0],p.f[1]);
}

// Native MXFP8 down projection: 2304 output rows, 1152 input columns.
// Products, dot operations, and reductions retain the generic kernel's order.
kernel void expert_matvec_mxfp8_native(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]], device const float* x [[buffer(4)]], device const float* routing [[buffer(5)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint out=t/32,slot=out/2304,row=out%2304,token=slot/p.u[2];if(token>=p.u[5])return;
    uint expert=uint(routing[2*slot]);float sum=0;x+=(p.u[4]?slot:token)*1152;
    for(uint c=lane*4;c<1152;c+=128){uint idx=(expert*2304+row)*1152+c;float4 v;
        uchar4 codes=*((device const uchar4*)(w+idx));float scale=scale8(scales[idx/32]);
        for(uint j=0;j<4;j++)v[j]=fp8(codes[j])*scale;
        float4 input=*((device const float4*)(x+c));sum+=dot(v,input);
    }
    sum=simd_sum(sum);if(lane==0)y[out]=sum;
}

// Native MXFP8 gate/up projection: 2304 interleaved rows and input columns.
kernel void expert_swiglu_mxfp8_native(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]], device const float* x [[buffer(4)]], device const float* routing [[buffer(5)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint out=t/32,slot=out/1152,row=(out%1152)*2,token=slot/p.u[2];if(token>=p.u[5])return;
    uint expert=uint(routing[2*slot]),base=(expert*2304+row)*2304;float2 sum=0;x+=token*2304;
    for(uint c=lane*4;c<2304;c+=128){float4 input=*((device const float4*)(x+c));
        sum.x+=dot(expert_weight4(w,scales,base+c,1,1.f),input);
        sum.y+=dot(expert_weight4(w,scales,base+2304+c,1,1.f),input);
    }
    float gate=simd_sum(sum.x),up=simd_sum(sum.y);if(lane==0)y[out]=expert_activation(gate,up,p.f[0],p.f[1]);
}

// Native BF16 column counts let the compiler schedule loads with fixed bounds.
// Small projections retain scalar sums; larger ones retain four-wide dots.
// All four variants keep the dense ABI, including row tails and input offsets.
kernel void matvec_scalar_bf16_2304(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=t/32,n=2304u;if(row>=p.u[0])return;float v=0;uint c=lane;
    for(;c+96<n;c+=128){
        float4 a=float4(weight(w,row*n+c,1u),weight(w,row*n+c+32,1u),weight(w,row*n+c+64,1u),weight(w,row*n+c+96,1u));
        float4 b=float4(x[p.u[4]+c],x[p.u[4]+c+32],x[p.u[4]+c+64],x[p.u[4]+c+96]);
        v+=a.x*b.x;v+=a.y*b.y;v+=a.z*b.z;v+=a.w*b.w;
    }
    for(;c<n;c+=32)v+=weight(w,row*n+c,1u)*x[p.u[4]+c];
    v=simd_sum(v);if(lane==0)y[row]=v;
}

kernel void matvec_scalar_bf16_4608(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=t/32,n=4608u;if(row>=p.u[0])return;float v=0;uint c=lane;
    for(;c+96<n;c+=128){
        float4 a=float4(weight(w,row*n+c,1u),weight(w,row*n+c+32,1u),weight(w,row*n+c+64,1u),weight(w,row*n+c+96,1u));
        float4 b=float4(x[p.u[4]+c],x[p.u[4]+c+32],x[p.u[4]+c+64],x[p.u[4]+c+96]);
        v+=a.x*b.x;v+=a.y*b.y;v+=a.z*b.z;v+=a.w*b.w;
    }
    for(;c<n;c+=32)v+=weight(w,row*n+c,1u)*x[p.u[4]+c];
    v=simd_sum(v);if(lane==0)y[row]=v;
}

kernel void matvec_bf16_2304(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
#ifdef RINK_CUDA
    cuda_bf16_mv<2304>(y,(device const ushort*)w,x+p.u[4],p.u[0]);
#else
    uint row=t/32,cols=2304u;if(row>=p.u[0])return;float sum=0;
    for(uint c=lane*4;c<cols;c+=128){float4 v=*((device const float4*)(x+p.u[4]+c));sum+=dot(weight4(w,row*cols+c,1u),v);}
    sum=simd_sum(sum);if(lane==0)y[row]=sum;
#endif
}

kernel void matvec_bf16_3072(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
#ifdef RINK_CUDA
    cuda_bf16_mv<3072>(y,(device const ushort*)w,x+p.u[4],p.u[0]);
#else
    uint row=t/32,cols=3072u;if(row>=p.u[0])return;float sum=0;
    for(uint c=lane*4;c<cols;c+=128){float4 v=*((device const float4*)(x+p.u[4]+c));sum+=dot(weight4(w,row*cols+c,1u),v);}
    sum=simd_sum(sum);if(lane==0)y[row]=sum;
#endif
}

#ifdef RINK_CUDA
kernel void dense_split_bf16(device uint* y [[buffer(0)]],device const float* x [[buffer(1)]],constant Params& p [[buffer(15)]],uint t [[thread_position_in_grid]]) {
    uint pairs=p.u[0]/2;
    if(t<pairs){
        float2 v=*((device const float2*)(x+p.u[1])+t);
        split_pair(v.x,v.y,y[t],y[pairs+t],y[2*pairs+t]);
    }
}
kernel void dense_merge_f32(device float* y [[buffer(0)]],device const float* x [[buffer(1)]],constant Params& p [[buffer(15)]],uint t [[thread_position_in_grid]]) {
    uint n=p.u[0];
    if(t<n)y[t]=x[t]+(x[n+t]+x[2*n+t]);
}
kernel void matvec_bf16_cooperative(device float* y [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], constant Params& p [[buffer(15)]]) {
    cuda_bf16_row(y,w,x+p.u[4],p.u[1],p.u[0]);
}

kernel void matmul_cuda_bf16(device float* y [[buffer(0)]],device const ushort* w [[buffer(1)]],device const float* x [[buffer(2)]],constant Params& p [[buffer(15)]]) {
    cuda_bf16_mm(y,w,x+p.u[4],p.u[0],p.u[1],p.u[3]);
}

kernel void expert_cuda_nvfp4(device float* y [[buffer(0)]],device const uchar* w [[buffer(1)]],device const uchar* scales [[buffer(2)]],device const float* factors [[buffer(3)]],device const float* x [[buffer(4)]],device const uint* groups [[buffer(5)]],device const uint* tiles [[buffer(6)]],device const float* table [[buffer(7)]],constant Params& p [[buffer(15)]]) {
    cuda_expert_mm128(y,w,scales,x,groups,tiles,table,p);
}
#endif
