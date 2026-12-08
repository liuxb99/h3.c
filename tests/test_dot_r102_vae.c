/* The production canvas/tail test bypasses DiT and TE by design. */
#include "h3_ffmpeg.h"
#include "h3_video_encoder.h"
#include "h3_video_vae.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { W=1344,H=768,F=124,T=37,C=24,LW=W/16,LH=H/16,WIN=17,HZ=32000 };
typedef struct {
    h3_ffmpeg_av_pipe *out;
    const float *ref;
    uint8_t *pixels;
    int n, calls;
    char err[512];
} sink;
static void report(int n, int total,void *o) {
    fprintf(stderr,"%s %d/%d\n",(const char*)o,n,total);
}
static int push(void *opaque,const float *rgb,int frames,int h,int w) {
    sink *s=opaque;
    if(w!=W || h!=H || frames!=(s->n==F-5?5:WIN)||s->n+frames>F) {
        snprintf(s->err,sizeof(s->err),"bad streamed window %dx%d n=%d at %d",w,h,frames,s->n);
        return 1;
    }
    const size_t p=(size_t)w*h,d=p*3;
    for(int k=0;k<frames;k++) {
        const int n=s->n+k;
        const float *a=rgb+(size_t)k*d;
        double e=0;
        for(size_t i=0;i<d;i++) {
            if(!isfinite(a[i])) {strcpy(s->err,"nonfinite RGB");return 1;}
            const float t=fminf(1.f,fmaxf(0.f,a[i]));
            const double delta=t-s->ref[i%3*p+i/3];
            e+=delta*delta;
            s->pixels[(size_t)k*d+i]=(uint8_t)lrintf(t*255.f);
        }
        if(n==0||n==16||n==17||n==61||n==62||n==118||n==119||n==123)
            fprintf(stderr,"frame %d reference PSNR %.5f dB\n",n,10.*log10(d/fmax(e,1e-20)));
    }
    if(!h3_ffmpeg_av_pipe_write_video(s->out,s->pixels,frames,s->err,sizeof(s->err)))return 1;
    s->n+=frames;s->calls++;
    fprintf(stderr,"encoded chronological %d/%d frames, window %d\n",s->n,F,s->calls);
    fflush(stderr);
    return 0;
}
int main(int argc,char **argv) {
    if(argc!=4){fprintf(stderr,"usage: h3_dot_r102_vae vae_weights reference_png out_mp4\n");return 2;}
    unsigned long long cap=20ull*1024*1024*1024;
    const char *vae=getenv("H3_VAE_LOW_MEM");
    if(!vae||strcmp(vae,"1")){fputs("requires H3_VAE_LOW_MEM=1\n",stderr);return 2;}
    h3_vae_lowmem_peak_info peak={0};
    if(!h3_vae_lowmem_peak(LH,LW,T,&peak)||peak.total_bytes+WIN*(size_t)W*H*3>cap) {
        fprintf(stderr,"admission rejected: estimated VAE buffers %zu bytes\n",peak.total_bytes);return 2;
    }
    fprintf(stderr,"admission: decoder buffers %zu bytes + RGB24 window %zu bytes, %dx%d tiles of %d px\n",
        peak.total_bytes,WIN*(size_t)W*H*3,peak.tile_count_x,peak.tile_count_y,peak.tile_pixels);
    char err[512]={0};
    float *ref=NULL,*volume=NULL,*silence=NULL;
    h3_video_latent anchor={0};
    h3_video_vae_decoder *decoder=NULL;
    sink s={0};int rc=1;
    if(!h3_ffmpeg_read_image_f32(argv[2],W,H,H3_IMAGE_FIT_CENTER_CROP_FIRST,&ref,err,sizeof(err)))goto end;
    if(!h3_video_vae_encode(argv[1],"h3_shaders.metal",ref,1,H,W,report,
                            "encode observed still",&anchor,err,sizeof(err)))goto end;
    if(anchor.time!=1||anchor.width!=LW||anchor.height!=LH) {
        strcpy(err,"unexpected encoder shape");goto end;
    }
    size_t grid=(size_t)LW*LH;
    volume=malloc(C*T*grid*sizeof(float));
    silence=calloc((F*HZ+23)/24,sizeof(float));
    s.pixels=malloc(WIN*(size_t)W*H*3);
    if(!volume||!silence||!s.pixels){strcpy(err,"out of memory allocating bounded input/sink");goto end;}
    for(int c=0;c<C;c++)for(int t=0;t<T;t++)
        memcpy(volume+((size_t)c*T+t)*grid,anchor.values+(size_t)c*grid,grid*sizeof(float));
    h3_video_latent_free(&anchor);
    decoder=h3_video_vae_decoder_load(argv[1],"h3_shaders.metal",LH,LW,report,
                                     "decode existing VAE",err,sizeof(err));
    if(!decoder)goto end;
    s.ref=ref;
    s.out=h3_ffmpeg_av_pipe_open(argv[3],W,H,24,F,silence,(F*HZ+23)/24,1,HZ,err,sizeof(err));
    if(!s.out)goto end;
    if(!h3_video_vae_decoder_decode_stream(decoder,volume,T,push,&s,err,sizeof(err)))goto end;
    if(s.n!=F||s.calls!=8){strcpy(err,"incorrect total frames or window count");goto end;}
    int ok=h3_ffmpeg_av_pipe_close(s.out,err,sizeof(err));s.out=NULL;
    if(!ok)goto end;
    puts("decoder/mux PASS: 1344x768x124 with repeated observed-image latent and silent AAC; no synthesis or motion");
    rc=0;
end:
    if(rc)fprintf(stderr,"decoder/mux FAIL: %s; %s\n",err,s.err);
    if(s.out)h3_ffmpeg_av_pipe_abort(s.out);
    free(s.pixels);free(ref);free(volume);free(silence);
    h3_video_vae_decoder_free(decoder);h3_video_latent_free(&anchor);
    return rc;
}
