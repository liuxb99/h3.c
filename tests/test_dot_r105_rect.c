/* Full target K/V program: one native rectangular operator, no model. */
#include "h3_gpu.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
enum { D=128, H=56, KV=38837, Q=192, SP=3 };
static float ff(uint16_t b){
    uint32_t u=(uint32_t)b<<16;float f;memcpy(&f,&u,4);return f;
}
static uint16_t bf(float f){
    uint32_t u;memcpy(&u,&f,4);return (uint16_t)((u+0x7fffu+((u>>16)&1u))>>16);
}
static float rand0(uint32_t *s){
    *s=*s*1664525u+1013904223u;return (float)(*s>>8)/8388608.f-1.f;
}
static double now(void){
    struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}
static void ck(int ok,h3_gpu *g,const char *why){
    if(!ok){fprintf(stderr,"FAIL %s: %s\n",why,g?h3_gpu_error(g):"");exit(1);}
}
static size_t idx(unsigned r,unsigned h,unsigned d){
    return ((size_t)r*H+h)*D+d;
}
static double cpu(const uint16_t *q,const uint16_t *k,const uint16_t *v,
                 unsigned qr,unsigned h,unsigned lim,float scale,unsigned dim) {
    double m=-INFINITY,den=0,num=0;
    for(unsigned j=0;j<lim;j++){
        double s=0.;for(unsigned d=0;d<D;d++)s+=(double)ff(q[idx(qr,h,d)])*ff(k[idx(j,h,d)]);
        s*=scale;double u=fmax(m,s),e=exp(m-u),p=exp(s-u);
        den=den*e+p;num=num*e+p*ff(v[idx(j,h,dim)]);m=u;
    }
    return num/den;
}
int main(int argc,char **argv) {
    if(argc!=2 || (strcmp(argv[1],"16")&&strcmp(argv[1],"192")&&strcmp(argv[1],"full")))return 2;
    const int full=!strcmp(argv[1],"full");
    unsigned n=full?(unsigned)KV:(unsigned)atoi(argv[1]);size_t kv=(size_t)KV*H*D,t=(size_t)n*H*D;
    char err[512];h3_gpu *g=h3_gpu_create("h3_shaders.metal",err,sizeof(err));
    if(!g){fprintf(stderr,"%s\n",err);return 2;}
    h3_gpu_tensor *K=h3_gpu_tensor_new_bf16(g,kv),*V=h3_gpu_tensor_new_bf16(g,kv);
    h3_gpu_tensor *A=h3_gpu_tensor_new_bf16(g,t),*O=h3_gpu_tensor_new_bf16(g,t);
    ck(K&&V&&A&&O,g,"alloc");
    uint16_t *k=h3_gpu_tensor_bf16_host_view(K,kv),*v=h3_gpu_tensor_bf16_host_view(V,kv),
             *q=h3_gpu_tensor_bf16_host_view(A,t),*o=h3_gpu_tensor_bf16_host_view(O,t);
    ck(k&&v&&q&&o,g,"unified host buffers");
    uint32_t seed=0xB31A719Bu;
    for(size_t i=0;i<kv;i++){k[i]=bf(rand0(&seed));v[i]=bf(rand0(&seed));}
    for(size_t i=0;i<t;i++)q[i]=bf(rand0(&seed));
    const unsigned r[SP]={0,n/2,n-1},h[SP]={0,27,55},d[SP]={0,63,127};
    float scale=1.f/sqrtf(D);
    /* Ensure the last K/V row is a decisive contribution to the sampled heads.
       The independent oracle deliberately also computes truncation error. */
    for(unsigned i=0;i<SP;i++){
        for(unsigned j=0;j<D;j++){
            float x=ff(q[idx(r[i],h[i],j)]);
            k[idx(KV-1,h[i],j)]=bf(x>=0.f?3.f:-3.f);
            v[idx(KV-1,h[i],j)]=bf(0.5f+(float)i*.125f);
        }
    }
    fprintf(stderr,"fixture q=%u kv=%u heads=%u dim=%u explicit_bf16_bytes=%zu\n",
            n,KV,H,D,4*(kv+t));
    double cold=0,warm=0;
    int runs=full?2:4;
    for(int j=0;j<runs;j++){
        if(full) for(size_t i=0;i<t;i++) o[i]=0x7fc1u; /* no untouched finite zero */
        double t0=now();
        ck(h3_gpu_begin(g),g,"begin");
        int ok=full?h3_gpu_sdpa_bf16_bounded(g,O,A,K,V,KV,H,D,scale,192)
                   :h3_gpu_sdpa_bf16_rect(g,O,A,K,V,n,KV,H,D,scale);
        ck(ok&&h3_gpu_submit(g),g,full?"all target query tiles":"rectangular SDPA");
        double dt=now()-t0;
        fprintf(stderr,"measurement %d %.6fs\n",j,dt);
        if(j)warm+=dt;else cold=dt;
        if(full) for(size_t i=0;i<t;i++)ck(isfinite(ff(o[i])),g,"full output written");
    }
    for(size_t i=0;i<t;i++)ck(isfinite(ff(o[i])),g,"finite result");
    h3_gpu_stats stats={0};
    ck(h3_gpu_get_stats(g,&stats),g,"SDPA counters");
    if(full) {
        const unsigned tiles=(KV+191u)/192u;
        ck(stats.mps_sdpa_dispatches==(uint64_t)runs*tiles,g,"complete dispatch coverage");
        printf("each run wrote all %zu elements (NaN canary), %u Q tiles/run, %llu SDPA dispatches total\n",
                t,tiles,(unsigned long long)stats.mps_sdpa_dispatches);
    }
    double maxe=0.,maxtrunc=0.;
    for(unsigned j=0;j<SP;j++){
        double real=ff(o[idx(r[j],h[j],d[j])]);
        double exact=cpu(q,k,v,r[j],h[j],KV,scale,d[j]);
        double truncated=cpu(q,k,v,r[j],h[j],KV-1,scale,d[j]);
        double e=fabs(real-exact),miss=fabs(truncated-exact);
        maxe=fmax(maxe,e);maxtrunc=fmax(maxtrunc,miss);
        printf("row=%u head=%u channel=%u GPU=%.8f FP64=%.8f omit-final=%.8f abs=%.8f late-key-effect=%.8f\n",
                r[j],h[j],d[j],real,exact,truncated,e,miss);
        ck(e<.007 && miss>.015,g,"protected long K/V numerical witness");
    }
    printf("PASS q=%u kv=%u cold=%.6f warm_avg=%.6f max_abs=%.8f max_late_effect=%.8f\n",
            n,KV,cold,warm/(runs-1),maxe,maxtrunc);
    h3_gpu_tensor_free(K);h3_gpu_tensor_free(V);h3_gpu_tensor_free(A);h3_gpu_tensor_free(O);h3_gpu_free(g);
    return 0;
}
