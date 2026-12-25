// Test-only adapter for llama.cpp b12986. Run in the trusted llama binary directory.
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <algorithm>
#include "llama.h"

#define API(sym) auto sym = reinterpret_cast<decltype(&::sym)>(GetProcAddress(lib,#sym)); if(!sym){fprintf(stderr,"Missing %s\n",#sym);return 1;}
int main(int argc,char **argv){
    if(argc<7)return 1;
    auto lib=LoadLibraryA(".\\llama.dll");
    if(!lib)return 2;
    API(llama_backend_init)
    API(llama_model_default_params)
    API(llama_model_load_from_file)
    API(llama_context_default_params)
    API(llama_init_from_model)
    API(llama_batch_init)
    API(llama_decode)
    API(llama_get_logits_ith)
    API(llama_synchronize)
    API(llama_free)
    API(llama_model_free)
    API(llama_batch_free)
    auto load=(void(*)())GetProcAddress(LoadLibraryA(".\\ggml.dll"),"ggml_backend_load_all");
    if(!load)return 3;
    load();
    llama_backend_init();
    int b=atoi(argv[2]),n=atoi(argv[3]),p=argc-7;
    if((b!=1&&b!=8&&b!=16)||n<1||n>2048||p>2048-n)return 4;
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model)return 5;
    auto cp=llama_context_default_params();
    cp.n_ctx=std::max(1024,p+n*b);
    cp.n_seq_max=b;cp.n_batch=2048;cp.n_ubatch=512;
    cp.kv_unified=true;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx)return 6;
    auto batch=llama_batch_init(std::max(p,b),0,b);
    auto step=[&](int i,int token,int pos,bool prefix){
        batch.token[i]=token;
        batch.pos[i]=pos;
        batch.n_seq_id[i]=prefix?b:1;
        for(int j=0;j<batch.n_seq_id[i];j++) batch.seq_id[i][j]=prefix?j:i;
        batch.logits[i]=!prefix;
    };
    batch.n_tokens=p;
    for(int i=0;i<p;i++)step(i,atoi(argv[6+i]),i,true);
    if(p&&llama_decode(ctx,batch))return 7;
    llama_synchronize(ctx);
    int ids[16];
    for(int i=0;i<b;i++)ids[i]=(atoi(argv[argc-1])+(!strcmp(argv[5],"split")?i:0))%32000;
    batch.n_tokens=b;
    auto start=std::chrono::steady_clock::now();
    for(int t=0;t<n;t++){
        if(t==4)start=std::chrono::steady_clock::now();
        for(int i=0;i<b;i++)step(i,ids[i],p+t,false);
        if(llama_decode(ctx,batch))return 8;
        for(int i=0;i<b;i++){
            float *x=llama_get_logits_ith(ctx,i);
            if(!x)return 9;
            ids[i]=int(std::max_element(x,x+32000)-x);
            printf("%d ",ids[i]);
        }
        printf("\n");
    }
    printf("elapsed_ms %.6f\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
}
