// Opt-in SM75 Tensor Core path. FP16 operands, FP32 accumulation.
// Four warps split K, then combine their partial sums in a fixed order.
__device__ unsigned pair16(float x,float y){
    return unsigned(pack(x))|(unsigned(pack(y))<<16);
}
KERNEL tensor(const unsigned char *w,const float *x,float *y,int n,int rows,int add){
    int tid=threadIdx.x, l=tid%32, warp=tid/32, sub=l%4, g=l/4;
    int row=blockIdx.x*16+g, agent=blockIdx.y*8;
    float c0=0,c1=0,c2=0,c3=0;
    for(int k=warp*32;k<n;k+=128){
        #pragma unroll
        for(int j=0;j<32;j+=8){
            int i=k+j+2*sub;
            unsigned a0=pair16(q4(w,row*n+i),q4(w,row*n+i+1));
            unsigned a1=pair16(q4(w,(row+8)*n+i),q4(w,(row+8)*n+i+1));
            int b=(agent+g)*n+i;
            unsigned v=pair16(x[b],x[b+1]);
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                         : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
                         : "r"(a0),"r"(a1),"r"(v));
        }
    }
    __shared__ float4 sums[128];
    sums[tid]=make_float4(c0,c1,c2,c3);
    __syncthreads();
    if(warp)return;
    for(int i=1;i<4;i++){
        float4 v=sums[l+i*32];c0+=v.x;c1+=v.y;c2+=v.z;c3+=v.w;
    }
    int at=(agent+2*sub)*rows+row;
    y[at]=add?y[at]+c0:c0;
    y[at+rows]=add?y[at+rows]+c1:c1;
    y[at+8]=add?y[at+8]+c2:c2;
    y[at+rows+8]=add?y[at+rows+8]+c3:c3;
}
