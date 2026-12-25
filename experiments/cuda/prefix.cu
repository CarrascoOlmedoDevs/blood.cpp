// Standalone Llama 3B prefix experiment. Q [B,24,128], K/V [8,P,128].
// One CTA per (agent group, KV head, 512-token chunk). Each warp owns one query.
// GROUP=1 still shares across three query heads, but not across agents.
extern "C" __global__ void prefix(const float *q, const unsigned short *k,
    const unsigned short *v, float *out, float2 *mz, int p, int batch) {
    constexpr int D=128, TILE=8;
    __shared__ float keys[TILE*D], vals[TILE*D];
    int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    int agent=blockIdx.x*GROUP+warp/3;
    int row=agent*24+blockIdx.y*3+warp%3;
    int idx=blockIdx.z*batch*24+row;
    float x[4], acc[4]={}, m=-3.402823466e38f, z=0;
    for(int j=0;j<4;j++) x[j]=q[row*D+lane+j*32];
    int start=blockIdx.z*512, end=min(start+512,p);
    for(int t=start;t<end;t+=TILE){
        int n=min(TILE,end-t);
        for(int i=tid;i<n*D;i+=blockDim.x){
            int a=(blockIdx.y*p+t)*D+i;
            float key,val;
            asm("cvt.f32.f16 %0, %1;" : "=f"(key) : "h"(k[a]));
            asm("cvt.f32.f16 %0, %1;" : "=f"(val) : "h"(v[a]));
            keys[i]=key; vals[i]=val;
        }
        __syncthreads();
        for(int i=0;i<n;i++){
            float s=0;
            for(int j=0;j<4;j++) s+=x[j]*keys[i*D+lane+j*32];
            for(int d=16;d;d/=2) s+=__shfl_xor_sync(0xffffffff,s,d);
            s*=0.08838834764831845f;
            float top=fmaxf(m,s), a=expf(m-top), w=expf(s-top);
            for(int j=0;j<4;j++) acc[j]=acc[j]*a+w*vals[i*D+lane+j*32];
            z=z*a+w; m=top;
        }
        __syncthreads();
    }
    for(int j=0;j<4;j++) out[idx*D+lane+j*32]=acc[j];
    if(!lane) mz[idx]=make_float2(m,z);
}
