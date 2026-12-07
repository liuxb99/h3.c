#include "h3_ffmpeg.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int run(const char *file, int source_w, int source_h, int left, int top) {
    FILE *f = fopen(file,"wb");
    if (!f) return 0;
    fprintf(f,"P6\n%d %d\n255\n",source_w,source_h);
    for (int y=0;y<source_h;y++) for(int x=0;x<source_w;x++) {
        fputc(9*x,f);
        fputc(11*y,f);
        fputc(7*x+5*y,f);
    }
    if (fclose(f)) return 0;

    float *p=NULL;
    char err[512]={0};
    if (!h3_ffmpeg_read_image_f32(file,6,6,H3_IMAGE_FIT_CENTER_CROP_FIRST,&p,err,sizeof err)) {
        fprintf(stderr,"%s\n",err);return 0;
    }
    float max_error=0;
    for (int y=0;y<6;y++) for(int x=0;x<6;x++) {
        const float target[3]={9*(x+left)/255.f,11*(y+top)/255.f,
                               (7*(x+left)+5*(y+top))/255.f};
        for(int c=0;c<3;c++) max_error=fmaxf(max_error,fabsf(p[36*c+6*y+x]-target[c]));
    }
    free(p);
    printf("%dx%d cropped 6x6 starting (%d,%d): max error %.9g across 108 channels\n",
           source_w,source_h,left,top,max_error);
    return max_error<1e-6f;
}

int main(int argc,char **argv) {
    if(argc!=2)return 2;
    return !(run(argv[1],11,6,2,0) && run(argv[1],6,13,0,4) &&
             run(argv[1],6,6,0,0));
}
