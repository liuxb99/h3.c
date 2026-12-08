#define _POSIX_C_SOURCE 200809L
#include "h3_lora.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
}

static int sort_d(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}

static float seeded(uint32_t *s) {
    *s=*s*1664525u+1013904223u;
    return (int32_t)(*s>>16)/32768.0f-1.0f;
}

static int test(h3_lora *l,const char *name,size_t rows,size_t cols) {
    enum {t=192, reps=12};
    char err[512]="";
    int status=1;
    float *x=malloc(t*cols*sizeof(*x)),*base=malloc(t*rows*sizeof(*base));
    uint16_t *y[2]={malloc(t*rows*2),malloc(t*rows*2)};
    double times[2][reps], init[2];
    h3_lora_projection *ps[2]={NULL,NULL};
    if (!x || !base || !y[0] || !y[1]) goto done;
    uint32_t seed=108;
    for (size_t i=0;i<t*cols;++i) x[i]=seeded(&seed);
    for (size_t i=0;i<t*rows;++i) base[i]=seeded(&seed);
    for (unsigned k=0;k<2;++k) {
        if (k) setenv("H3_PACKED_LORA_B_CACHE","1",1);
        else unsetenv("H3_PACKED_LORA_B_CACHE");
        double start=now();
        ps[k]=h3_lora_projection_open(l,name,rows,cols,err,sizeof err);
        if (!ps[k]) goto done;
        init[k]=now()-start;
        if (!h3_lora_projection_apply(ps[k],name,x,base,y[k],t,err,sizeof err)) goto done;
    }
    for (unsigned i=0;i<reps;++i) {
        const size_t n=(i%3==2)?129:t;
        for (unsigned j=0;j<2;++j) {
            unsigned k=(i+j)&1;
            double start=now();
            if (!h3_lora_projection_apply(ps[k],name,x,base,y[k],n,err,sizeof err)) goto done;
            times[k][i]=now()-start;
        }
        if (memcmp(y[0],y[1],n*rows*2)) {
            snprintf(err,sizeof err,"non-bitwise result at iteration %u",i);
            goto done;
        }
    }
    qsort(times[0],reps,sizeof(double),sort_d);
    qsort(times[1],reps,sizeof(double),sort_d);
    printf("%s rows=%zu cols=%zu reps=%u exact=yes init0=%.6f init1=%.6f median0=%.6f median1=%.6f\n",
        name,rows,cols,reps,init[0],init[1],(times[0][5]+times[0][6])/2,(times[1][5]+times[1][6])/2);
    status=0;
done:
    if (status) fprintf(stderr,"%s: %s\n",name,err);
    for (unsigned k=0;k<2;++k) {h3_lora_projection_free(ps[k]); free(y[k]);}
    free(x); free(base);
    return status;
}

int main(int argc,char **argv) {
    if (argc!=2) return 2;
    char err[512]="";
    h3_lora *l=h3_lora_open(argv[1],err,sizeof err);
    if (!l) {fprintf(stderr,"%s\n",err); return 1;}
    int rc=test(l,"blocks.0.attn.qkv_proj.weight",21504,5376) ||
        test(l,"blocks.0.mlp.fc1.weight",28672,5376) ||
        test(l,"blocks.0.mlp.fc2.weight",5376,14336);
    h3_lora_free(l);
    return rc;
}
