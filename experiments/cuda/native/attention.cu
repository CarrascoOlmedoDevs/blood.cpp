// Cache [prefix + tail*B, 4, 2, 64]. Each warp owns one query.
// Each CTA reads a prefix tile once for up to 4 agents x 8 query heads.
// Private tail tokens are read from the agent's own interleaved slots only.
struct Partial {
    float m=-3.402823466e38f,z=0,a=0,b=0;
    __device__ void step(float x,float y,const H *kv,int l){
        float s=sum(x*unpack(kv[l])+y*unpack(kv[l+32]))*.125f;
        float top=fmaxf(m,s),r=expf(m-top),w=expf(s-top);
        a=a*r+w*unpack(kv[l+64]);
        b=b*r+w*unpack(kv[l+96]);
        z=z*r+w; m=top;
    }
};
KERNEL attend(const float *q,const H *cache,float *o,int p,int tail,int batch,int causal,const int *ids){
    __shared__ H tile[16*128];
    int tid=threadIdx.x,l=tid%32,h=blockIdx.y;
    int agent=blockIdx.x*(blockDim.x/256)+tid/256;
    // A prefill CTA covers one position. Mask all future positions.
    if(causal)p=p-batch+agent+1;
    if(!causal)tail=ids[batch];
    int j=agent*2048+h*512+((tid/32)%8)*64+l;
    float x=q[j],y=q[j+32];
    Partial pre,own;
    for(int t=0;t<p;t+=16){
        int n=min(16,p-t);
        for(int i=tid;i<n*128;i+=blockDim.x)
            tile[i]=cache[((t+i/128)*4+h)*128+i%128];
        __syncthreads();
        for(int i=0;i<n;i++) pre.step(x,y,tile+i*128,l);
        __syncthreads();
    }
    for(int i=0;i<tail;i++)
        own.step(x,y,cache+((p+i*batch+agent)*4+h)*128,l);
    float m=fmaxf(pre.m,own.m),r=expf(pre.m-m),s=expf(own.m-m);
    float d=pre.z*r+own.z*s;
    o[j]=(pre.a*r+own.a*s)/d;
    o[j+32]=(pre.b*r+own.b*s)/d;
}
