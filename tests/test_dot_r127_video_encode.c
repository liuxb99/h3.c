/* Encode a real held-out motion excerpt; only pad to the native decode shape. */
#include "h3_ffmpeg.h"
#include "h3_video_encoder.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { W=256,H=256,F=22,FP=25,AREA=W*H,ROWS=16*16,TN=7,C=24 };
int main(int argc,char **argv) {
    if(argc!=4){fprintf(stderr,"usage: %s vae_dir exact_22f_video out_dir\n",argv[0]);return 2;}
    char err[512]={0};
    float *input=NULL,*padded=NULL;
    int frames=0,rc=1;
    if(!h3_ffmpeg_read_video_f32(argv[2],W,H,F,&input,&frames,err,sizeof err))goto end;
    if(frames!=F){snprintf(err,sizeof err,"expected %d frames, got %d",F,frames);goto end;}
    padded=malloc(3u*FP*AREA*sizeof(float));
    if(!padded){strcpy(err,"alloc input padding");goto end;}
    for(int head=0;head<2;head++) {
        for(int ch=0;ch<3;ch++)for(int i=0;i<FP;i++) {
            int f=head?i-(FP-F):i;
            if(f<0) f=0;
            if(f>=F) f=F-1;
            memcpy(padded+((size_t)ch*FP+(size_t)i)*AREA,
                   input+((size_t)ch*F+(size_t)f)*AREA,AREA*sizeof(float));
        }
        h3_video_latent latent={0};
        if(!h3_video_vae_encode(argv[1],"h3_shaders.metal",padded,FP,H,W,NULL,NULL,&latent,err,sizeof err))goto end;
        if(latent.time!=TN || latent.width!=16 || latent.height!=16){
            strcpy(err,"wrong encoded motion volume shape");h3_video_latent_free(&latent);goto end;
        }
        char path[1024];
        int ok=snprintf(path,sizeof path,"%s/%s-padded.f32",argv[3],head?"head":"tail")<(int)sizeof path;
        for(size_t i=0;ok && i<(size_t)C*TN*ROWS;i++)if(!isfinite(latent.values[i]))ok=0;
        FILE *out=ok?fopen(path,"wbx"):NULL;
        ok=out && fwrite(latent.values,sizeof(float),C*TN*ROWS,out)==C*TN*ROWS;
        if(out && fclose(out)!=0)ok=0;
        h3_video_latent_free(&latent);
        if(!ok){strcpy(err,"cannot create padded latent");goto end;}
        printf("%s: %d observed, %d padded input frames, %d latent rows in time\n",
                head?"head":"tail",F,FP,TN);
    }
    rc=0;
end:
    if(rc)fprintf(stderr,"motion VAE encode: %s\n",err);
    free(padded);free(input);return rc;
}
