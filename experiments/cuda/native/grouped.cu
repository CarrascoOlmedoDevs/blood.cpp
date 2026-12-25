// Decode each weight once for eight agents. Keep the per-lane accumulation
// and shuffle order of mm so changes can be checked against the scalar path.
KERNEL grouped(const unsigned char *w,const float *x,float *y,int n,int rows,int add){
    int row=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x%32;
    int start=blockIdx.y*8;
    float acc[8]={};
    for(int i=l;i<n;i+=32){
        float v=q4(w,row*n+i);
        #pragma unroll
        for(int a=0;a<8;a++) acc[a]+=v*x[(start+a)*n+i];
    }
    #pragma unroll
    for(int a=0;a<8;a++){
        float s=sum(acc[a]);
        if(!l){
            int i=(start+a)*rows+row;
            y[i]=add?y[i]+s:s;
        }
    }
}
