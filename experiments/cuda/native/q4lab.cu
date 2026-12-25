// One 144-byte tile replaces eight 18-byte Q4_0 blocks. The first
// 128 bytes are 32 packed words (one per lane), followed by 8 scales.
KERNEL interleave(const unsigned char *src, unsigned char *dst, int n) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int lane=t%32, tile=t/32, blocks=n/32;
    int block=(tile/blocks)*8*blocks+tile%blocks;
    unsigned word=0;
    #pragma unroll
    for(int r=0;r<8;r++){
        const unsigned char *p=src+(block+r*blocks)*18;
        word|=((unsigned(p[2+lane%16])>>(lane<16?0:4))&15)<<(r*4);
    }
    unsigned char *base=dst+tile*144;
    ((unsigned*)base)[lane]=word;
    if(lane<8)((H*)(base+128))[lane]=*(const H*)(src+(block+lane*blocks)*18);
}
// Keep the FP32 K traversal and warp reductions identical to grouped.cu.
template<int R,int A,bool PACKED>
__device__ __forceinline__ void tile_mm(const unsigned char *w,const float *x,float *y,int n,int rows,int add){
    int lane=threadIdx.x%32;
    int row=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*R;
    int start=blockIdx.y*A;
    float acc[R][A]={};
    for(int i=lane;i<n;i+=32){
        const unsigned char *base=w+((row/8)*(n/32)+i/32)*144;
        unsigned word=PACKED?((const unsigned*)base)[lane]:0;
        float vx[A];
        #pragma unroll
        for(int a=0;a<A;a++)vx[a]=x[(start+a)*n+i];
        #pragma unroll
        for(int r=0;r<R;r++){
            int rr=(row%8)+r;
            float v=PACKED?unpack(((const H*)(base+128))[rr])*(int((word>>(4*rr))&15)-8):q4(w,(row+r)*n+i);
            #pragma unroll
            for(int a=0;a<A;a++)acc[r][a]+=v*vx[a];
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int a=0;a<A;a++){
            float s=sum(acc[r][a]);
            if(!lane){
                int j=(start+a)*rows+row+r;
                y[j]=add?y[j]+s:s;
            }
        }
    }
}
#define TILE(F,R,A,P) KERNEL F(const unsigned char *w,const float *x,float *y,int n,int rows,int add){tile_mm<R,A,P>(w,x,y,n,rows,add);}
TILE(d2x8,2,8,false)
TILE(p4x8,4,8,true)
TILE(p8x16,8,16,true)
TILE(p8x1,8,1,true)
#ifdef Q4_LAB_SWEEP
TILE(d1x16,1,16,false)
TILE(d2x16,2,16,false)
TILE(d4x8,4,8,false)
TILE(d4x16,4,16,false)
TILE(d8x8,8,8,false)
TILE(p4x16,4,16,true)
TILE(p8x8,8,8,true)
TILE(d4x1,4,1,false)
#endif
