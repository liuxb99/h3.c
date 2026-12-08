#include "h3_gpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static void require(int yes, h3_gpu *gpu, const char *what) {
    if(!yes){fprintf(stderr,"FAIL %s: %s\n",what,gpu?h3_gpu_error(gpu):"");exit(1);}
}
static uint16_t bf(float a) {
    uint32_t u; memcpy(&u,&a,4); return (uint16_t)((u+0x7fffu+((u>>16)&1u))>>16);
}
static float f(uint16_t a) {
    uint32_t u=(uint32_t)a<<16;float x;memcpy(&x,&u,4);return x;
}
static float rnd(uint32_t *r) {
    *r=*r*1664525u+1013904223u;
    return (float)(*r>>8)/8388608.f-1.f;
}
static double sec(void) {
    struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}
static void case0(unsigned n,unsigned h,unsigned tile,int oracle){
    char error[512];h3_gpu *g=h3_gpu_create("h3_shaders.metal",error,sizeof(error));
    if(!g){fprintf(stderr,"%s\n",error);exit(2);}
    enum{D=128};size_t s=(size_t)n*h*D;
    uint16_t *q=malloc(s*2),*k=malloc(s*2),*v=malloc(s*2);
    require(q&&k&&v,g,"allocate fixtures");
    uint32_t seed=290913u;
    for(size_t i=0;i<s;i++){q[i]=bf(2.f*rnd(&seed));k[i]=bf(2.f*rnd(&seed));v[i]=bf(rnd(&seed));}
    h3_gpu_tensor *Q=h3_gpu_tensor_from_bf16(g,q,s),*K=h3_gpu_tensor_from_bf16(g,k,s),
        *V=h3_gpu_tensor_from_bf16(g,v,s),*B=h3_gpu_tensor_new_bf16(g,s),*T=h3_gpu_tensor_new_bf16(g,s);
    require(Q&&K&&V&&B&&T,g,"allocate gpu");
    float scale=1.f/sqrtf(D);double t=sec();
    require(h3_gpu_begin(g)&&h3_gpu_sdpa_bf16(g,B,Q,K,V,n,h,D,scale)&&h3_gpu_submit(g),g,"whole graph");
    double a=sec()-t;t=sec();
    require(h3_gpu_begin(g)&&h3_gpu_sdpa_bf16_bounded(g,T,Q,K,V,n,h,D,scale,tile)&&h3_gpu_submit(g),g,"bounded graph");
    double b=sec()-t;
    const uint16_t *out=h3_gpu_tensor_bf16_host_view(T,s),*base=h3_gpu_tensor_bf16_host_view(B,s);
    require(out&&base,g,"read outputs");
    double ss=0,nn=0,ma=0,cs=0,cn=0;size_t diff=0;
    for(size_t i=0;i<s;i++){
        double x=f(out[i]),y=f(base[i]),e=x-y;
        require(isfinite(x)&&isfinite(y),g,"finite output");
        ss+=e*e;nn+=y*y;ma=fmax(ma,fabs(e));diff+=out[i]!=base[i];
    }
    if(oracle){
        double *weights=malloc(n*sizeof(*weights));require(weights!=NULL,g,"allocate cpu scores");
        for(unsigned i=0;i<n;i++)for(unsigned head=0;head<h;head++){
            size_t src=((size_t)i*h+head)*D;double m=-INFINITY,den=0;
            for(unsigned j=0;j<n;j++){
                size_t kv=((size_t)j*h+head)*D;double dot=0;
                for(unsigned d=0;d<D;d++)dot+=(double)f(q[src+d])*f(k[kv+d]);
                weights[j]=dot*scale;m=fmax(m,weights[j]);
            }
            for(unsigned j=0;j<n;j++){weights[j]=exp(weights[j]-m);den+=weights[j];}
            for(unsigned d=0;d<D;d++){
                double y=0.;
                for(unsigned j=0;j<n;j++) y+=weights[j]*f(v[((size_t)j*h+head)*D+d]);
                y/=den;double e=f(out[src+d])-y;cs+=e*e;cn+=y*y;
            }
        }
        free(weights);
    }
    printf("rows=%u heads=%u qtile=%u elements=%zu differing=%zu max_abs=%.9g MPS_relL2=%.9g CPU_relL2=%.9g whole_s=%.6f tiled_s=%.6f\n",
           n,h,tile,s,diff,ma,sqrt(ss/nn),oracle?sqrt(cs/cn):0.,a,b);
    require(sqrt(ss/nn)<.015 && (!oracle||sqrt(cs/cn)<.020),g,"numerical gate");
    h3_gpu_tensor_free(Q);h3_gpu_tensor_free(K);h3_gpu_tensor_free(V);
    h3_gpu_tensor_free(B);h3_gpu_tensor_free(T);
    h3_gpu_free(g);free(q);free(k);free(v);
}
int main(void){
    case0(13,3,5,1);case0(73,2,16,1);case0(705,56,192,0);case0(2965,56,192,0);
    return 0;
}
