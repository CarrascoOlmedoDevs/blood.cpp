// Single process, one CUDA context. Blood owns the graph and decode loop.
#include <windows.h>
#include <bcrypt.h>
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>
#include "weights.h"
#define CHECK(expr) do { CUresult rc=(expr); if(rc){const char *why=0;cuGetErrorString(rc,&why);fprintf(stderr,"CUDA line %d: %s\n",__LINE__,why?why:"unknown");exit(2);} } while(0)
typedef CUdeviceptr Ptr;
static Ptr weights,cache,buf[12];
static CUfunction greedy,vocab8,tensor,grouped,embed,rms,mm,gate,rope,attend;
static int B,capacity,reuse=1,packed;
static CUfunction interleave,p8x16,p4x8,p8x1,d2x8;
static int fast_output,tensor_decode,tensor_prompt,parallel,decoding,graph_mode,step;
static CUstream stream;
static CUgraph graph;
static CUgraphExec replay;
static LARGE_INTEGER pp_start,clock_start,frequency;
static int enabled(const char *key){
    const char *v=getenv(key);
    return v && !strcmp(v,"1");
}
int nd_chunk(void){
    fast_output=enabled("BF_OUTPUT");
    tensor_decode=enabled("BF_TENSOR");
    tensor_prompt=enabled("BF_TENSOR_PP");
    parallel=enabled("BF_PREFILL");
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&pp_start);
    return parallel?64:1;
}
void nd_decoding(void){
    LARGE_INTEGER now;
    CHECK(cuCtxSynchronize());
    QueryPerformanceCounter(&now);
    printf("prefill_ms %.6f\n",1000.0*(now.QuadPart-pp_start.QuadPart)/frequency.QuadPart);
    decoding=1;
    graph_mode=enabled("BF_GRAPH");
    if(graph_mode)CHECK(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
}


static CUmodule mod;
#define FN(f) CHECK(cuModuleGetFunction(&f,mod,#f))
#define RUN(f,gx,gy,threads,...) do { void *args[]={__VA_ARGS__}; CHECK(cuLaunchKernel(f,gx,gy,1,threads,1,1,0,stream,args,0)); } while(0)
int nd_open(const unsigned char *path,uint64_t len,int slots){
    if(!len||len>=4096||slots<1||slots>32768)return 1;
    wchar_t file[4097];
    int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,(LPCCH)path,(int)len,file,4096);
    if(!n)return 1;
    file[n]=0;
    FILE *f=_wfopen(file,L"rb");
    if(!f)return 2;
    const unsigned size=637699456;
    unsigned char *bytes=malloc(size),sha[32];
    if(!bytes||fread(bytes,1,size,f)!=size||fgetc(f)!=EOF)return 3;
    fclose(f);
    if(BCryptHash(BCRYPT_SHA256_ALG_HANDLE,NULL,0,bytes,size,sha,32)||memcmp(expected,sha,32))return 4;
    CHECK(cuInit(0));
    CUdevice dev; CUcontext ctx;
    CHECK(cuDeviceGet(&dev,0));
    CHECK(cuDevicePrimaryCtxRetain(&ctx,dev));
    CHECK(cuCtxSetCurrent(ctx));
    CHECK(cuModuleLoadData(&mod,ptx));
    FN(greedy); FN(vocab8); FN(tensor); FN(grouped); FN(embed); FN(rms); FN(mm); FN(gate); FN(rope); FN(attend);
    capacity=slots;
    CHECK(cuMemAlloc(&weights,size));
    CHECK(cuMemcpyHtoD(weights,bytes,size));
    free(bytes);
    packed=enabled("BF_Q4");
    if(packed){
        if(enabled("BF_TENSOR")||enabled("BF_TENSOR_PP"))return 7;
        FN(interleave);FN(p8x16);FN(p4x8);FN(p8x1);FN(d2x8);
        // Only mutate the device copy of the hash-pinned TinyLlama model.
        Ptr tmp;
        CHECK(cuMemAlloc(&tmp,5632*2048/32*18));
        for(int layer=0;layer<22;layer++){
            const int projections[]={1,4,6,7,8};
            for(int j=0;j<5;j++){
                int k=projections[j], n=k==8?5632:2048;
                int rows=(k==6||k==7)?5632:2048;
                Ptr w=weights+offset[3+9*layer+k];
                RUN(interleave,n*rows/8/256,1,256,&w,&tmp,&n);
                CHECK(cuMemcpyDtoD(w,tmp,n*rows/32*18));
            }
        }
        CHECK(cuMemFree(tmp));
    }
    CHECK(cuMemAlloc(&cache,22ull*slots*1024));
    for(int i=0;i<12;i++) CHECK(cuMemAlloc(&buf[i],(i==10?16*32000:64*5632)*4));

    return 0;
}
static int ids[65];
void nd_token(int i,int id){
    if((unsigned)i>=64||(unsigned)id>=32000)exit(3);
    ids[i]=id;
}
void nd_embed(int b){
    if(b<1||b>(decoding?16:64))exit(4);
    B=b;
    if(decoding)ids[b]=++step;
    CHECK(cuMemcpyHtoD(buf[11],ids,(b+decoding)*4));
    if(graph_mode){
        // Finish the synchronous HtoD before using a non-blocking stream.
        CHECK(cuCtxSynchronize());
        if(replay)return;
        CHECK(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    }
    Ptr w=weights+offset[0];
    RUN(embed,8,B,256,&w,&buf[11],&buf[0]);
}
void nd_norm(int weight){
    if(replay)return;
    Ptr w=weights+offset[weight];
    RUN(rms,B,1,256,&w,&buf[0],&buf[1]);
}
void nd_mm(int weight,int src,int dst,int n,int rows,int add){
    if(replay)return;
    Ptr w=weights+offset[weight];
    if(packed&&rows!=32000){
        if(rows==256){
            if(B%8==0){RUN(d2x8,rows/8,B/8,128,&w,&buf[src],&buf[dst],&n,&rows,&add);return;}
        }else{
            if(B%16==0){RUN(p8x16,rows/32,B/16,128,&w,&buf[src],&buf[dst],&n,&rows,&add);}
            else if(B%8==0){RUN(p4x8,rows/8,B/8,64,&w,&buf[src],&buf[dst],&n,&rows,&add);}
            else {RUN(p8x1,rows/16,B,64,&w,&buf[src],&buf[dst],&n,&rows,&add);}
            return;
        }
    }
    if(fast_output&&rows==32000&&B%8==0){
        RUN(vocab8,4000,B/8,256,&w,&buf[src],&buf[dst]);
        return;
    }
    if(B%8==0&&reuse&&rows!=32000&&(decoding?tensor_decode:tensor_prompt)){
        RUN(tensor,rows/16,B/8,128,&w,&buf[src],&buf[dst],&n,&rows,&add);
        return;
    }
    if(B%8==0&&reuse&&rows!=32000){RUN(grouped,rows/8,B/8,256,&w,&buf[src],&buf[dst],&n,&rows,&add);return;}
    RUN(mm,rows/8,B,256,&w,&buf[src],&buf[dst],&n,&rows,&add);
}
void nd_gate(void){
    if(replay)return;
    RUN(gate,22*B,1,256,&buf[6],&buf[7]);
}
void nd_attn(int layer,int p,int t,int group){
    int pos=t?p+t-1:p-B,slot=t?p+(t-1)*B:p-B;
    if(pos<0||pos>=2048||slot+B>capacity||group<1||group>4||B%group)exit(5);
    if(replay)return;
    Ptr kv=cache+1024ull*layer*capacity;
    RUN(rope,32,B,32,&buf[2],&buf[3],&buf[4],&kv,&pos,&slot,&t,&buf[11]);
    int causal=!decoding;
    RUN(attend,B/group,4,256*group,&buf[2],&kv,&buf[5],&p,&t,&B,&causal,&buf[11]);
}
static float logits[16*32000];
static int selected[16];
void nd_read(void){
    if(fast_output&&!replay)RUN(greedy,B,1,256,&buf[10],&buf[9]);
    if(graph_mode){
        if(!replay){
            CHECK(cuStreamEndCapture(stream,&graph));
            CHECK(cuGraphInstantiate(&replay,graph,0));
        }
        CHECK(cuGraphLaunch(replay,stream));
        CHECK(cuStreamSynchronize(stream));
    }
    if(fast_output){CHECK(cuMemcpyDtoH(selected,buf[9],B*4));return;}
    CHECK(cuMemcpyDtoH(logits,buf[10],B*32000*4));
}
int nd_best(int i){
    if(fast_output){if(selected[i]<0)exit(6);return selected[i];}
    float *a=logits+32000*i;
    int id=0;
    for(int j=0;j<32000;j++){
        if(!_finite(a[j]))exit(6);
        if(a[j]>a[id])id=j;
    }
    return id;
}
void nd_start(int opt){reuse=opt; CHECK(cuCtxSynchronize()); QueryPerformanceFrequency(&frequency); QueryPerformanceCounter(&clock_start);}
void nd_end(void){
    LARGE_INTEGER end;
    CHECK(cuCtxSynchronize());
    QueryPerformanceCounter(&end);
    printf("elapsed_ms %.6f\n",1000.0*(end.QuadPart-clock_start.QuadPart)/frequency.QuadPart);
}
