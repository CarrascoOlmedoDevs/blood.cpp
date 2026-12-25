// Lab only: planar Q4 and Q8 blocks, 32 elements per scale.
// K blocks are interleaved by word so a warp can read 32 blocks consecutively.
KERNEL planar(const unsigned char *src,unsigned *dst,int blocks){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned char *p=src+i*18;
    dst[i+4*blocks]=__float_as_uint(unpack(*(const H*)p));
    for(int j=0;j<4;j++){
        unsigned a=((const H*)(p+2))[2*j],b=((const H*)(p+2))[2*j+1];
        dst[i+j*blocks]=a|(b<<16);
    }
}
KERNEL quant(const float *x,unsigned *out,int blocks){
    int i=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x%32;
    float a=x[i*32+l],d=fabsf(a);
    for(int k=16;k;k/=2)d=fmaxf(d,__shfl_xor_sync(0xffffffff,d,k));
    d/=127.f;
    unsigned q=(unsigned)(d>0?__float2int_rn(a/d):0)&255u;
    q|=__shfl_down_sync(0xffffffff,q,1)<<8;
    q|=__shfl_down_sync(0xffffffff,q,2)<<16;
    if(l%4==0)out[i+(l/4)*blocks]=q;
    if(!l)out[i+8*blocks]=__float_as_uint(d);
}
template<int A>
__device__ __forceinline__ void dp(const unsigned *w,const unsigned *x,float *y,int k,int rows,int batch){
    int l=threadIdx.x%32,row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    int first=blockIdx.y*A, nw=k*rows,nx=k*batch;
    float acc[A]={};
    for(int i=l;i<k;i+=32){
        int pos=row*k+i;
        unsigned v[8];
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned t=w[pos+nw*j];
            v[j]=__vsub4(t&0x0f0f0f0f,0x08080808);
            v[j+4]=__vsub4((t>>4)&0x0f0f0f0f,0x08080808);
        }
        float d=__uint_as_float(w[pos+nw*4]);
        #pragma unroll
        for(int a=0;a<A;a++){
            int at=(first+a)*k+i,s=0;
            #pragma unroll
            for(int j=0;j<8;j++){
                unsigned u=x[at+j*nx];
                asm("dp4a.s32.s32 %0,%1,%2,%0;" : "+r"(s) : "r"(v[j]),"r"(u));
            }
            acc[a]+=s*d*__uint_as_float(x[at+8*nx]);
        }
    }
    #pragma unroll
    for(int a=0;a<A;a++){
        float val=sum(acc[a]);
        if(!l)y[(first+a)*rows+row]=val;
    }
}
#define DOT(A) KERNEL dp##A(const unsigned *w,const unsigned *x,float *y,int k,int rows,int b){dp<A>(w,x,y,k,rows,b);}
DOT(1)
DOT(4)
DOT(8)
DOT(16)
