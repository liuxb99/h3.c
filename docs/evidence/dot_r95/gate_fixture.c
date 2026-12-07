#include "h3_gpu.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { W=64, R=8, S=6, N=W*R, M=3*S*W };
static uint16_t pack(float v) {
    uint32_t u;
    memcpy(&u,&v,4);
    return (uint16_t)((u+0x7fff+((u>>16)&1))>>16);
}
static float unpack(uint16_t v) {
    uint32_t u=(uint32_t)v<<16;
    float f; memcpy(&f,&u,4); return f;
}
static uint32_t seed=0xA8129F7u;
static uint16_t next(void) {
    seed=1664525u*seed+1013904223u;
    return pack((float)((int)(seed>>20)-2048)/1177.f);
}
int main(void) {
    char err[512];
    h3_gpu *gpu=h3_gpu_create("h3_shaders.metal",err,sizeof err);
    if (!gpu) { fprintf(stderr,"%s\n",err); return 1; }
    uint16_t h[N],b[N],p[M],w[W],u[N],v[N],z[N];
    uint32_t rows[R];
    for(int i=0;i<N;i++){ h[i]=next(); b[i]=next(); }
    for(int i=0;i<M;i++) p[i]=next();
    for(int i=0;i<W;i++) w[i]=pack(.75f);
    for(int i=0;i<R;i++) rows[i]=(uint32_t)i%3u;
    h3_gpu_tensor *a=h3_gpu_tensor_from_bf16(gpu,h,N);
    h3_gpu_tensor *d=h3_gpu_tensor_from_bf16(gpu,b,N);
    h3_gpu_tensor *m=h3_gpu_tensor_from_bf16(gpu,p,M);
    h3_gpu_tensor *weight=h3_gpu_tensor_from_bf16(gpu,w,W);
    h3_gpu_tensor *row=h3_gpu_tensor_from_u32(gpu,rows,R);
    h3_gpu_tensor *alone=h3_gpu_tensor_new_bf16(gpu,N);
    h3_gpu_tensor *fused=h3_gpu_tensor_new_bf16(gpu,N);
    h3_gpu_tensor *out=h3_gpu_tensor_new_bf16(gpu,N);
    if(!a||!d||!m||!weight||!row||!alone||!fused||!out) return 2;
    for(int enabled=0;enabled<2;enabled++){
        setenv("H3_PIKA_GATE_BF16_PRODUCT",enabled?"1":"0",1);
        unsetenv("H3_DISABLE_EXACT_SIMD_GATE_ADALN");
        if (!h3_gpu_begin(gpu) ||
            !h3_gpu_gate_bf16(gpu,alone,a,d,m,row,R,W,S,2) ||
            !h3_gpu_gate_adaln_bf16(gpu,fused,out,a,d,weight,m,m,row,R,W,S,2,3,4,1e-5f) ||
            !h3_gpu_submit(gpu) || !h3_gpu_tensor_read_bf16(alone,u,N) ||
            !h3_gpu_tensor_read_bf16(fused,v,N)) { fprintf(stderr,"%s\n",h3_gpu_error(gpu)); return 3; }
        setenv("H3_DISABLE_EXACT_SIMD_GATE_ADALN","1",1);
        if (!h3_gpu_begin(gpu) ||
            !h3_gpu_gate_adaln_bf16(gpu,fused,out,a,d,weight,m,m,row,R,W,S,2,3,4,1e-5f) ||
            !h3_gpu_submit(gpu) || !h3_gpu_tensor_read_bf16(fused,z,N))
            { fprintf(stderr,"%s\n",h3_gpu_error(gpu)); return 4; }
        int delta=0;
        for(int i=0;i<N;i++){
            float residual=unpack(h[i]);
            float product=unpack(b[i])*unpack(p[(rows[i/W]*S+2)*W+i%W]);
            uint16_t single=pack(residual+product);
            uint16_t split=pack(residual+unpack(pack(product)));
            uint16_t ref=enabled?split:single;
            delta+=(single!=split);
            if(u[i]!=ref||v[i]!=ref||z[i]!=ref){
                fprintf(stderr,"mode=%d lane=%d got=%04x/%04x/%04x expected=%04x\n",
                        enabled,i,u[i],v[i],z[i],ref);
                return 5;
            }
        }
        if(delta<40) return 6;
        printf("mode=%d CPU reference = standalone = fused SIMD = fused scalar for %d lanes; alternative differs in %d\n",enabled,N,delta);
    }
    h3_gpu_tensor *all[]={a,d,m,weight,row,alone,fused,out};
    for(unsigned i=0;i<sizeof all/sizeof all[0];i++)h3_gpu_tensor_free(all[i]);
    h3_gpu_free(gpu); return 0;
}
