/* R73: native FL2VA image preprocessing, normalized VAE, and row order audit.
   This deliberately bypasses DiT; it cannot certify motion/generation. */
#include "h3_ffmpeg.h"
#include "h3_video_encoder.h"
#include "h3_video_vae.h"
#include "h3_dit.h"
#include "h3_host.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DIM=256, T=5, C=24, HW=256*256, LW=16*16 };
static void check(int yes,const char *msg) {
    if (!yes) { fprintf(stderr,"FAIL R73: %s\n",msg);exit(2); }
}
static void decode(const char *weights,const float *latent,const float *orig,
                   const char *out,const char *mode) {
    h3_video_frames fr;
    char error[512];
    check(h3_video_vae_decode(weights,"h3_shaders.metal",latent,2,16,16,
                             NULL,NULL,&fr,error,sizeof(error)),error);
    check(fr.frames==T && fr.width==DIM && fr.height==DIM,"decoder shape");
    uint8_t *rgb=malloc(3*HW*T);check(rgb!=NULL,"rgb memory");
    for (int t=0;t<T;t++) {
        double mse=0.;
        for (size_t i=0;i<HW;i++) for (int c=0;c<3;c++) {
            const size_t k=((size_t)t*HW+i)*3+(size_t)c;
            const float a=fr.rgb[k];
            check(isfinite(a),"nonfinite RGB");
            const float clipped=fmaxf(0.f,fminf(1.f,a));
            const double d=(double)clipped-orig[(size_t)c*HW+i];
            mse+=d*d;
            rgb[k]=(uint8_t)lroundf(255.f*clipped);
        }
        const double psnr=-10.*log10(mse/(3.*(double)HW));
        printf("%s frame=%d PSNR=%.5f dB\n",mode,t,psnr);
        if(t==0)check(psnr>=24.,"first-frame PSNR below 24dB");
    }
    check(h3_ffmpeg_write_rgb24(out,rgb,fr.frames,DIM,DIM,24,error,sizeof(error)),error);
    h3_video_frames_free(&fr);free(rgb);
}
int main(int argc,char **argv) {
    if (argc==4 && !strcmp(argv[3],"posterior")) {
        char err[512]; float *rgb=NULL;
        check(h3_ffmpeg_read_image_f32(argv[2],320,256,H3_IMAGE_FIT_STRETCH,
                                      &rgb,err,sizeof(err)),err);
        h3_video_latent mean={0}, a={0}, b={0}, c={0};
        check(h3_video_vae_encode(argv[1],"h3_shaders.metal",rgb,1,256,320,
                                  NULL,NULL,&mean,err,sizeof(err)),err);
        h3_video_latent *sample[3]={&a,&b,&c};
        for (int i=0;i<3;i++) {
            check(h3_video_vae_encode_keyframe_sample(argv[1],"h3_shaders.metal",
                rgb,256,320,i<2?42:43,NULL,NULL,sample[i],err,sizeof(err)),err);
            check(sample[i]->time==1 && sample[i]->height==16 &&
                  sample[i]->width==20,"tiled keyframe shape");
        }
        const size_t n=24*16*20;
        check(memcmp(a.values,b.values,n*sizeof(float))==0,"seed repeat not exact");
        double ab=0, am=0;
        for (size_t i=0;i<n;i++) {
            check(isfinite(a.values[i])&&isfinite(c.values[i]),"finite posterior");
            const double d=a.values[i]-c.values[i], m=a.values[i]-mean.values[i];
            ab+=d*d; am+=m*m;
        }
        check(ab>1e-8&&am>1e-8,"seed and mean modes not distinguished");
        printf("posterior PASS 320x256 (2 spatial tiles), %zu values, "
               "same seed exact, different seed RMS %.9g, legacy mean RMS %.9g\n",
               n,sqrt(ab/n),sqrt(am/n));
        h3_video_latent_free(&mean);
        for (int i=0;i<3;i++) h3_video_latent_free(sample[i]);
        free(rgb); return 0;
    }
    check(argc==5,"usage: vae_path input output repeated_anchor_output");
    char error[512]; float *image=NULL;
    check(h3_ffmpeg_read_image_f32(argv[2],DIM,DIM,H3_IMAGE_FIT_STRETCH,&image,
                                  error,sizeof(error)),error);
    h3_video_latent one,seq;
    float *pixels=malloc(3*T*HW*sizeof(*pixels));check(pixels!=NULL,"input memory");
    for(int c=0;c<3;c++)for(int t=0;t<T;t++)
        memcpy(pixels+((size_t)c*T+(size_t)t)*HW,image+(size_t)c*HW,HW*sizeof(float));
    check(h3_video_vae_encode(argv[1],"h3_shaders.metal",image,1,DIM,DIM,
                              NULL,NULL,&one,error,sizeof(error)),error);
    check(one.time==1 && one.height==16 && one.width==16,"single anchor shape");
    check(h3_video_vae_encode(argv[1],"h3_shaders.metal",pixels,T,DIM,DIM,
                              NULL,NULL,&seq,error,sizeof(error)),error);
    free(pixels);
    check(seq.time==2 && seq.height==16 && seq.width==16,"valid 5-frame shape");
    float rows[C*LW],unpacked[C*LW],repeat[2*C*LW];
    check(h3_dit_patchify_video(one.values,C,1,16,16,rows,C*LW),"patchify");
    check(h3_dit_unpatchify_video(rows,C,1,16,16,unpacked,C*LW),"unpatchify");
    check(memcmp(one.values,unpacked,sizeof(unpacked))==0,"anchor rows not bit exact");
    const char *dump=getenv("H3_DOT_ANCHOR_DUMP");
    if(dump && *dump) {
        h3_rng rng; h3_rng_seed(&rng, UINT64_C(20261207));
        for(size_t i=0;i<C*LW;i++)
            rows[i]=.999f*rows[i]+.001f*h3_rng_normal(&rng);
        FILE *fd=fopen(dump,"wb");check(fd!=NULL,"open augmented anchor dump");
        check(fwrite(rows,sizeof(float),C*LW,fd)==C*LW && fclose(fd)==0,
              "write augmented anchor dump");
    }

    double ma=0.,sq=0.,se=0.;
    for(int c=0;c<C;c++)for(int i=0;i<LW;i++){
        const float a=unpacked[c*LW+i],b=seq.values[2*c*LW+i];
        check(isfinite(a) && isfinite(b),"nonfinite latent");
        const double delta=(double)a-b;
        ma=fmax(ma,fabs(delta));sq+=delta*delta;se+=(double)b*b;
        repeat[2*c*LW+i]=repeat[(2*c+1)*LW+i]=a;
    }
    printf("anchor patchify/unpatchify exact; Q4 text/DiT bypassed; first latent max_abs=%.7g rel_L2=%.7g\n",ma,sqrt(sq/fmax(se,1e-20)));
    fflush(stdout);
    decode(argv[1],seq.values,image,argv[3],"real_5_frame_encoded");
    decode(argv[1],repeat,image,argv[4],"single_anchor_latent_repeated");
    h3_video_latent_free(&one);h3_video_latent_free(&seq);free(image);return 0;
}
