/* R121: decode real intermediate clean predictions, bypassing DiT. */
#include "h3_ffmpeg.h"
#include "h3_video_encoder.h"
#include "h3_video_vae.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { W=256, H=256, T=7, F=22, C=24, G=16*16, N=C*T*G };
typedef struct { const char *dir; const char *name; int frames; } state;
static int save(void *ptr,const float *rgb,int n,int h,int w) {
    state *s=ptr;
    if(h!=H || w!=W || n<=0 || s->frames+n>F) return 1;
    uint8_t row[W*3];
    for(int j=0;j<n;j++) {
        int frame=s->frames+j;
        if(frame!=0 && frame!=11 && frame!=21) continue;
        char path[1024];
        if(snprintf(path,sizeof path,"%s/%s-%02d.ppm",s->dir,s->name,frame)>=(int)sizeof(path))return 1;
        FILE *f=fopen(path,"wbx");
        if(!f) return 1;
        int ok=fprintf(f,"P6\n%d %d\n255\n",w,h)>0;
        for(int y=0;y<h && ok;y++) {
            for(int x=0;x<w*3;x++) {
                float v=rgb[((size_t)j*(size_t)h+(size_t)y)*(size_t)(w*3)+(size_t)x];
                if(!isfinite(v)){ok=0;break;}
                row[x]=(uint8_t)lrintf(fminf(255.f,fmaxf(0.f,v*255.f)));
            }
            if(ok && fwrite(row,1,sizeof row,f)!=sizeof row)ok=0;
        }
        if(fclose(f)!=0 || !ok)return 1;
    }
    s->frames+=n; return 0;
}
int main(int argc,char **argv) {
    static const char *names[]={"noise","clean0","clean2","terminal"};
    if(argc!=8 && argc!=4){fprintf(stderr,"usage: %s vae_dir reference out_f32 (export only) or output_dir noise clean0 clean2 terminal\n",argv[0]);return 2;}
    char err[1024]={0};
    h3_video_vae_decoder *d=NULL;
    h3_video_latent anchor={0};
    float *ref=NULL,*vol=malloc((size_t)N*sizeof(float));
    int rc=1;
    h3_vae_lowmem_peak_info info={0};
    if(!vol || !h3_vae_lowmem_peak(16,16,T,&info) ||
        info.total_bytes > (size_t)20*1024*1024*1024)goto end;
    if(!h3_ffmpeg_read_image_f32(argv[2],W,H,H3_IMAGE_FIT_CENTER_CROP_FIRST,&ref,err,sizeof err))goto end;
    if(!h3_video_vae_encode(argv[1],"h3_shaders.metal",ref,1,H,W,NULL,NULL,&anchor,err,sizeof err))goto end;
    if(anchor.time!=1 || anchor.width!=16 || anchor.height!=16)goto end;
    if(argc==4) {
        for(int c=0;c<C;c++)for(int t=0;t<T;t++)
            memcpy(vol+((size_t)c*T+(size_t)t)*G,anchor.values+(size_t)c*G,G*sizeof(float));
        FILE *out=fopen(argv[3],"wbx");
        if(!out){strcpy(err,"unable to create observed latent");goto end;}
        int ok=fwrite(vol,sizeof(float),N,out)==N;
        if(fclose(out)!=0 || !ok){strcpy(err,"short observed latent write");goto end;}
        rc=0; goto end;
    }
    d=h3_video_vae_decoder_load(argv[1],"h3_shaders.metal",16,16,NULL,NULL,err,sizeof err);
    if(!d)goto end;
    for(int run=0;run<5;run++) {
        const char *name=run?names[run-1]:"anchor";
        if(!run) {
            for(int c=0;c<C;c++)for(int t=0;t<T;t++)
                memcpy(vol+((size_t)c*T+(size_t)t)*G,anchor.values+(size_t)c*G,G*sizeof(float));
        }else{
            FILE *f=fopen(argv[run+3],"rb");
            int ok=f && fread(vol,sizeof(float),N,f)==N && fgetc(f)==EOF && !ferror(f);
            if(f)fclose(f);
            if(!ok){snprintf(err,sizeof err,"%s length/input invalid",name);goto end;}
            for(size_t i=0;i<N;i++)if(!isfinite(vol[i])){snprintf(err,sizeof err,"%s nonfinite",name);goto end;}
        }
        state s={argv[3],name,0};
        if(!h3_video_vae_decoder_decode_stream(d,vol,T,save,&s,err,sizeof err) || s.frames!=F)goto end;
        printf("%s: %d frames decoded; saved 0, 11, 21\n",name,s.frames);fflush(stdout);
    }
    rc=0;
end:
    if(rc)fprintf(stderr,"R121 decode failed: %s\n",err);
    h3_video_vae_decoder_free(d);h3_video_latent_free(&anchor);free(ref);free(vol);return rc;
}
