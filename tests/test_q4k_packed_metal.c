/* Projection-level test only: each fixture holds <=9 actual packed rows.
 * CPU expands one row at a time solely as the independent reference. */
#include "h3_gguf_metal.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>

void h3_gguf_q4k_dequant_blocks_ref(const uint8_t *, size_t, float *);
static char err[512];
#define NEED(c) do { if (!(c)) { fprintf(stderr,"FAIL %s:%d: %s (%s)\n",__FILE__,__LINE__,#c,err); return 0; } } while (0)
static int check(h3_gguf_metal_ctx *ctx, const char *key, size_t k, size_t n,
                 const uint8_t *packed) {
    enum { TOKENS=3 };
    size_t nb=k/256, nb01=nb*144;
    h3_gguf_tensor t={.name=(char *)key,.ggml_type=12,.type_name="q4_k",
        .ndim=2,.dims={k,n},.elements=k*n,.nbytes=n*nb01};
    const double before=h3_gguf_metal_weight_bytes(ctx);
    const h3_gguf_metal_weight *w=h3_gguf_metal_weight_bind_copy(ctx,&t,packed,err,sizeof err);
    NEED(w && h3_gguf_metal_weight_bytes(ctx)-before==(double)t.nbytes);
    float *x=malloc(k*TOKENS*sizeof(float)), *ref=malloc(k*sizeof(float));
    float got[9*TOKENS];
    NEED(x && ref && n<=9);
    for(size_t i=0;i<k*TOKENS;i++)
        x[i]=(float)((int)((i*197u+19u)%1031u)-515)*0.00678125f;
    NEED(h3_dit_mm_gguf(ctx,w,x,TOKENS,got,err,sizeof err));
    double e2=0,ref2=0,emax=0,rmax=0;
    for(size_t j=0;j<n;j++){
        h3_gguf_q4k_dequant_blocks_ref(packed+j*nb01,nb,ref);
        for(size_t a=0;a<TOKENS;a++){
            double v=0;
            for(size_t i=0;i<k;i++) v+=(double)x[a*k+i]*ref[i];
            double e=fabs(got[a*n+j]-v);
            e2+=e*e;ref2+=v*v;emax=fmax(emax,e);rmax=fmax(rmax,fabs(v));
        }
    }
    free(x);free(ref);
    const double l2=sqrt(e2/fmax(ref2,1e-38));
    printf("%s type=12 tokens=%d n=%zu k=%zu packed_bytes=%zu max_abs=%.8g max_rel=%.8g rel_l2=%.8g\n",
        key,TOKENS,n,k,n*nb01,emax,emax/fmax(rmax,1e-20),l2);
    NEED(isfinite(l2) && l2<1e-5 && emax/fmax(rmax,1e-20)<1e-5);
    return 1;
}
static int unit(const char *path){
    h3_gguf_metal_ctx *ctx=h3_gguf_metal_ctx_create("h3_shaders_iq1s.metal",err,sizeof err);
    NEED(ctx && !strcmp(h3_gguf_kernel_lookup(12),H3_GGUF_KERNEL_Q4K));
    uint8_t synthetic[5*3*144];
    for(size_t i=0;i<sizeof synthetic;i++) synthetic[i]=(uint8_t)(i*113u+i/13u);
    for(size_t b=0;b<15;b++){
        const uint16_t d=(b%2)?0x0007u:0x2c00u, m=(b%3)?0x011bu:0x2600u;
        memcpy(synthetic+b*144,&d,2); memcpy(synthetic+b*144+2,&m,2);
    }
    NEED(check(ctx,"synthetic_tail_and_half_subnormals",768,5,synthetic));
    h3_gguf_file file;
    NEED(h3_gguf_open(path,&file,err,sizeof err));
    int fd=open(path,O_RDONLY);NEED(fd>=0);
    const char *prefixes[]={"blocks.0","blocks.25","blocks.49","token_refiner.blocks.0","token_refiner.blocks.1"};
    const char *suffixes[]={"attn.qkv_proj","attn.out_proj","mlp.fc1","mlp.fc2"};
    size_t packed_bytes=0;
    for(size_t b=0;b<sizeof prefixes/sizeof *prefixes;b++){
        for(size_t j=0;j<sizeof suffixes/sizeof *suffixes;j++){
            char name[150];
            snprintf(name,sizeof name,"%s.%s.weight",prefixes[b],suffixes[j]);
            const h3_gguf_tensor *w=h3_gguf_find(&file,name);
            NEED(w && w->ndim==2 && w->ggml_type==12 && w->dims[0]%256==0 && w->dims[0]<=16384 && w->dims[1]>8);
            size_t n=9, rb=w->dims[0]/256*144;
            uint8_t *buf=malloc(n*rb);NEED(buf);
            for(size_t x=0;x<n;x++){
                size_t row=x*(w->dims[1]-1)/(n-1);
                uint64_t off=file.data_start+w->offset+row*rb;
                NEED(off<=file.file_size && rb<=file.file_size-off);
                NEED(pread(fd,buf+x*rb,rb,(off_t)off)==(ssize_t)rb);
            }
            NEED(check(ctx,name,w->dims[0],n,buf));
            packed_bytes+=n*rb;
            free(buf);
        }
    }
    close(fd);
    printf("packed_file_bytes_read=%zu packed_bound=%.0f weight_views=%zu\n",
        packed_bytes,h3_gguf_metal_weight_bytes(ctx),h3_gguf_metal_weight_count(ctx));
    h3_gguf_metal_ctx_destroy(ctx);
    h3_gguf_close(&file);
    return 1;
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+1e-9*(double)t.tv_nsec;
}
static int full_tile(const char *path){
    h3_gguf_file g; NEED(h3_gguf_open(path,&g,err,sizeof err));
    const h3_gguf_tensor *t=h3_gguf_find(&g,"blocks.0.attn.qkv_proj.weight");
    NEED(t && t->ggml_type==12 && t->dims[0]==5376 && t->dims[1]==21504);
    const size_t k=t->dims[0], n=t->dims[1], rb=k/256*144;
    enum { TOKENS=192 };
    h3_gguf_metal_ctx *ctx=h3_gguf_metal_ctx_create("h3_shaders_iq1s.metal",err,sizeof err);
    NEED(ctx);
    const h3_gguf_metal_weight *w=h3_gguf_metal_weight_bind(ctx,&g,t,err,sizeof err);
    NEED(w && h3_gguf_metal_weight_bytes(ctx)==(double)t->nbytes);
    float *x=h3_gguf_metal_stage_input(ctx,k*TOKENS);
    NEED(x);
    for(size_t j=0;j<k*TOKENS;j++) x[j]=(float)((int)((j*197u+19u)%1031u)-515)*0.00678125f;
    double start=now();
    NEED(h3_dit_mm_gguf(ctx,w,x,TOKENS,NULL,err,sizeof err));
    const double elapsed=now()-start;
    const float *out=h3_gguf_metal_last_output(ctx);
    NEED(out);
    int fd=open(path,O_RDONLY);NEED(fd>=0);
    uint8_t *p=malloc(rb);float *y=malloc(k*sizeof(float));NEED(p&&y);
    const size_t selected_row[]={0,43,7168,14559,21503}, selected_tok[]={0,31,98,191};
    double e2=0,s2=0;
    for(size_t i=0;i<sizeof selected_row/sizeof *selected_row;i++){
        size_t r=selected_row[i];
        NEED(pread(fd,p,rb,(off_t)(g.data_start+t->offset+r*rb))==(ssize_t)rb);
        h3_gguf_q4k_dequant_blocks_ref(p,k/256,y);
        for(size_t j=0;j<sizeof selected_tok/sizeof *selected_tok;j++){
            size_t tok=selected_tok[j];double v=0;
            for(size_t q=0;q<k;q++)v+=(double)x[tok*k+q]*y[q];
            const double e=out[tok*n+r]-v;e2+=e*e;s2+=v*v;
        }
    }
    double rel=sqrt(e2/fmax(s2,1e-30));
    printf("full_qkv_tile tokens=192 n=%zu k=%zu packed_mmap=%llu selected_outputs=20 rel_l2=%.8g seconds=%.6f\n",
           n,k,(unsigned long long)t->nbytes,rel,elapsed);
    free(p);free(y);close(fd);h3_gguf_metal_ctx_destroy(ctx);h3_gguf_close(&g);
    return isfinite(rel)&&rel<1e-5;
}
int main(int argc,char **argv) {
    if(argc==2) return unit(argv[1])?0:1;
    if(argc==3 && !strcmp(argv[2],"--tile")) return full_tile(argv[1])?0:1;
    return 2;
}
