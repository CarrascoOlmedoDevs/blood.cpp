// Preserve the original Q6_K per-lane product and reduction order.
KERNEL vocab8(const unsigned char *w,const float *x,float *y){
    int row=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x%32;
    int start=blockIdx.y*8;
    float acc[8]={};
    for(int i=l;i<2048;i+=32){
        auto p=w+210*(row*8+i/256);
        int j=i%256, half=j/128, q=j%128/32;
        int lo=(p[64*half+l+32*(q%2)]>>(4*(q/2)))&15;
        int hi=(p[128+32*half+l]>>(2*q))&3;
        float d=unpack(*(const H*)(p+208));
        int scale=((const signed char*)p)[192+j/16];
        #pragma unroll
        for(int a=0;a<8;a++)
            acc[a]+=x[(start+a)*2048+i]*d*scale*(lo+16*hi-32);
    }
    #pragma unroll
    for(int a=0;a<8;a++){
        float s=sum(acc[a]);
        if(!l)y[(start+a)*32000+row]=s;
    }
}
// The first maximum wins ties. Reject the entire vector on any nonfinite logit.
KERNEL greedy(const float *y,int *ids){
    __shared__ int index[256],bad;
    int i=threadIdx.x;
    y+=32000*blockIdx.x;
    int best=i,invalid=0;
    if(!i)bad=0;
    __syncthreads();
    for(int j=i;j<32000;j+=256){
        invalid|=!isfinite(y[j]);
        if(y[j]>y[best])best=j;
    }
    if(invalid)atomicExch(&bad,1);
    index[i]=best;
    for(int d=128;d;d/=2){
        __syncthreads();
        if(i<d){
            int other=index[i+d];
            if(y[other]>y[best]||(y[other]==y[best]&&other<best))best=other;
            index[i]=best;
        }
    }
    if(!i)ids[blockIdx.x]=bad?-1:best;
}
