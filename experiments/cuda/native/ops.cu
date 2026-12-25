// TinyLlama Q4_0 and Q6_K output. One warp per matrix row and batch element.
#define KERNEL extern "C" __global__ void
typedef unsigned short H;
__device__ float unpack(H h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}
__device__ H pack(float x) {
    H h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}
__device__ float sum(float v) {
    for(int d=16;d;d/=2) v+=__shfl_xor_sync(0xffffffff,v,d);
    return v;
}
__device__ float q4(const unsigned char *p,int i) {
    p+=18*(i/32);
    int q=p[2+i%16]>>(i%32>=16?4:0);
    return unpack(*(const H*)p)*((q&15)-8);
}
KERNEL embed(const unsigned char *w,const int *tokens,float *x){
    int i=blockIdx.x*256+threadIdx.x;
    x[blockIdx.y*2048+i]=q4(w,tokens[blockIdx.y]*2048+i);
}
KERNEL rms(const float *w,const float *x,float *y){
    int i=threadIdx.x;
    __shared__ float r[8];
    float v=0;
    x+=blockIdx.x*2048; y+=blockIdx.x*2048;
    for(int j=i;j<2048;j+=256) v+=x[j]*x[j];
    v=sum(v);
    if(i%32==0) r[i/32]=v;
    __syncthreads();
    float scale=rsqrtf(sum(i%32<8?r[i%32]:0.f)/2048+1e-5f);
    for(int j=i;j<2048;j+=256) y[j]=x[j]*scale*w[j];
}
KERNEL mm(const unsigned char *w,const float *x,float *y,int n,int rows,int add){
    int row=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x%32;
    x+=blockIdx.y*n;
    float s=0;
    if(rows==32000){
        // Q6_K: 128 low bytes, 64 high bytes, 16 signed scales, FP16 d.
        for(int i=l;i<n;i+=32){
            auto p=w+210*((row*n+i)/256);
            int j=i%256, half=j/128, q=j%128/32;
            int lo=(p[64*half+l+32*(q%2)]>>(4*(q/2)))&15;
            int hi=(p[128+32*half+l]>>(2*q))&3;
            s+=x[i]*unpack(*(const H*)(p+208))*((const signed char*)p)[192+j/16]*(lo+16*hi-32);
        }
    } else {
        for(int i=l;i<n;i+=32) s+=x[i]*q4(w,row*n+i);
    }
    s=sum(s);
    if(!l){
        int i=blockIdx.y*rows+row;
        y[i]=add?y[i]+s:s;
    }
}
KERNEL gate(float *g,const float *u){
    int i=blockIdx.x*256+threadIdx.x;
    g[i]=u[i]*g[i]/(1+expf(-g[i]));
}
KERNEL rope(float *q,const float *k,const float *v,H *cache,int pos,int slot,int tail,const int *ids){
    int i=threadIdx.x*2,h=blockIdx.x,b=blockIdx.y;
    if(!tail)pos+=b;
    else {
        int delta=ids[gridDim.y]-tail;
        pos+=delta;
        slot+=delta*gridDim.y;
    }
    float c,s;
    sincosf(pos*powf(10000.f,-i/64.f),&s,&c);
    q+=b*2048+h*64+i;
    float a=q[0],z=q[1];
    q[0]=a*c-z*s; q[1]=a*s+z*c;
    if(h>=4)return;
    int j=b*256+h*64+i;
    H *dst=cache+((slot+b)*4+h)*128+i;
    dst[0]=pack(k[j]*c-k[j+1]*s); dst[1]=pack(k[j]*s+k[j+1]*c);
    dst[64]=pack(v[j]); dst[65]=pack(v[j+1]);
}
