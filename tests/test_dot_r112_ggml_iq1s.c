#define _POSIX_C_SOURCE 200809L
#include "h3_gguf.h"
#include "h3_gguf_metal.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
static int cmp_double(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static uint16_t bf(float x) {
    uint32_t u;
    memcpy(&u,&x,4);
    return (uint16_t)((u+0x7fffu+((u>>16)&1u))>>16);
}
static int compare(h3_gguf_metal_ctx *own,ggml_backend_t ggml,
                   const h3_gguf_file *f,const char *path,int tokens) {
    enum {reps=5};
    char name[192],err[512]="";
    const h3_gguf_tensor *t=h3_gguf_find(f,path);
    if (!t) {
        snprintf(name,sizeof name,"model.diffusion_model.%s",path);
        t=h3_gguf_find(f,name);
    }
    if (!t) {
        snprintf(name,sizeof name,"diffusion_model.%s",path);
        t=h3_gguf_find(f,name);
    }
    if (!t || t->ndim!=2 || t->ggml_type!=19 || t->nbytes>40u*1024u*1024u ||
        t->dims[0]>32768 || t->dims[1]>32768) {
        fprintf(stderr,"unsupported tensor %s\n",path);
        return 0;
    }
    const int k=(int)t->dims[0],n=(int)t->dims[1];
    const size_t words=(size_t)n*tokens;
    const h3_gguf_metal_weight *q=h3_gguf_metal_weight_bind(own,f,t,err,sizeof err);
    unsigned char *payload=malloc(t->nbytes);
    float *act=malloc((size_t)k*tokens*sizeof(float)),*ours=malloc(words*4),*their=malloc(words*4);
    struct ggml_init_params ip={16u*1024u*1024u,NULL,true};
    struct ggml_context *ctx=ggml_init(ip);
    ggml_backend_buffer_t b=NULL;
    int ok=0;
    if (!q || !payload || !act || !ours || !their || !ctx) goto done;
    if (!h3_gguf_read_tensor_raw(f,t->name,payload,t->nbytes,err,sizeof err)) goto done;
    struct ggml_tensor *w=ggml_new_tensor_2d(ctx,GGML_TYPE_IQ1_S,k,n);
    struct ggml_tensor *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,tokens);
    struct ggml_tensor *y=ggml_mul_mat(ctx,w,x);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    if (ggml_nbytes(w)!=t->nbytes || !ggml_backend_supports_op(ggml,y)) {
        snprintf(err,sizeof err,"ggml block size or support mismatch");
        goto done;
    }
    b=ggml_backend_alloc_ctx_tensors(ctx,ggml);
    if (!b) goto done;
    ggml_backend_tensor_set(w,payload,0,t->nbytes);
    free(payload); payload=NULL;
    uint32_t seed=111;
    for (size_t i=0;i<(size_t)k*tokens;++i) {
        seed=seed*1664525u+1013904223u;
        act[i]=(seed>>16)/32768.0f-1.0f;
    }
    ggml_backend_tensor_set(x,act,0,(size_t)k*tokens*4);
    float *host=h3_gguf_metal_stage_input(own,(size_t)k*tokens);
    if (!host) goto done;
    memcpy(host,act,(size_t)k*tokens*4);
    double m[2][reps],gpu[reps];
    for (int j=-1;j<reps;++j) for(int pass=0;pass<2;++pass) {
        const int first=((j<0?0:j)+pass)&1;
        const double begin=now();
        if (!first) {
            if (!h3_dit_mm_gguf(own,q,host,tokens,NULL,err,sizeof err)) goto done;
        } else if (ggml_backend_graph_compute(ggml,graph)!=GGML_STATUS_SUCCESS) {
            snprintf(err,sizeof err,"ggml compute failed");
            goto done;
        }
        if (j>=0) {
            m[first][j]=now()-begin;
            if (!first) gpu[j]=h3_gguf_metal_last_dispatch_time(own).device_s;
        }
    }
    memcpy(ours,h3_gguf_metal_last_output(own),words*4);
    ggml_backend_tensor_get(y,their,0,words*4);
    double err2=0,ref2=0,max=0;
    size_t mismatch=0;
    for(size_t i=0;i<words;++i) {
        if(!isfinite(ours[i]) || !isfinite(their[i])) goto done;
        const double d=(double)ours[i]-their[i];
        err2+=d*d;
        ref2+=(double)ours[i]*ours[i];
        if(fabs(d)>max) max=fabs(d);
        mismatch+=bf(ours[i])!=bf(their[i]);
    }
    for (int i=0;i<2;++i) qsort(m[i],reps,sizeof(double),cmp_double);
    qsort(gpu,reps,sizeof(double),cmp_double);
    printf("%s tokens=%d k=%d n=%d packed=%llu legacy_ms=%.4f legacy_device_ms=%.4f ggml_ms=%.4f relative_l2=%.9g max_abs=%.9g bf16_mismatch=%zu/%zu\n",
           path,tokens,k,n,(unsigned long long)t->nbytes,m[0][2]*1000,gpu[2]*1000,
           m[1][2]*1000,sqrt(err2/fmax(ref2,1e-30)),max,mismatch,words);
    fflush(stdout);
    ok=1;
done:
    if (!ok) fprintf(stderr,"comparison %s: %s\n",path,err);
    h3_gguf_metal_release_stage_input(own);
    if (b) ggml_backend_buffer_free(b);
    if (ctx) ggml_free(ctx);
    free(ours);free(their);free(act);free(payload);
    return ok;
}

int main(int argc,char **argv) {
    if(argc!=2 || GGML_TYPE_IQ1_S!=19) return 2;
    char err[512]="";
    h3_gguf_file f;
    if(!h3_gguf_open(argv[1],&f,err,sizeof err)) {
        fprintf(stderr,"%s\n",err);return 1;
    }
    const char *ops[]={"blocks.0.attn.qkv_proj.weight","blocks.0.attn.out_proj.weight",
                       "blocks.0.mlp.fc1.weight","blocks.0.mlp.fc2.weight"};
    setenv("H3_PACKED_STAGE_TIMING","1",1);
    unsetenv("H3_PACKED_METAL_TOKEN_PAIR");
    ggml_backend_t ggml=ggml_backend_metal_init();
    int ok=ggml!=NULL;
    for(size_t i=0;ok && i<sizeof ops/sizeof *ops;++i) {
        h3_gguf_metal_ctx *own=h3_gguf_metal_ctx_create("h3_shaders_iq1s.metal",err,sizeof err);
        if (!own) {fprintf(stderr,"%s\n",err);ok=0;break;}
        ok=compare(own,ggml,&f,ops[i],192);
        h3_gguf_metal_ctx_destroy(own);
    }
    if(ggml) ggml_backend_free(ggml);
    h3_gguf_close(&f);
    return ok?0:1;
}
