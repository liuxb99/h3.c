/* Sample IQ1_S row weights without mapping or expanding any full matrix. */
#define _DARWIN_C_SOURCE
#include "h3_gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
void h3_gguf_iq1s_dequant_blocks_ref(const uint8_t *, size_t, float *);
int main(int argc, char **argv) {
    if (argc != 2 && (argc != 3 || strcmp(argv[2], "--refiner"))) return 2;
    const int refiner = argc == 3;
    h3_gguf_file g; char err[512], name[128];
    if (!h3_gguf_open(argv[1], &g, err, sizeof(err))) {fprintf(stderr,"%s\n",err);return 1;}
    int fd=open(argv[1],O_RDONLY), rc=1;
    const uint32_t blocks[]={0,25,49};
    const char *targets[]={"attn.qkv_proj","attn.out_proj","mlp.fc1","mlp.fc2"};
    uint8_t packed[4096];float expanded[16384];
    if (fd<0 || fwrite("H3P1",1,4,stdout)!=4) goto done;
    for (size_t b=0;b<(refiner?2u:3u);++b) for (uint32_t t=0;t<4;++t) {
        uint32_t layer=refiner?(uint32_t)b:blocks[b];
        snprintf(name,sizeof name,"model.diffusion_model.%sblocks.%u.%s.weight",
                 refiner?"token_refiner.":"",layer,targets[t]);
        const h3_gguf_tensor *p=h3_gguf_find(&g,name);
        if (!p || p->ndim!=2 || strcmp(p->type_name,"iq1_s") || p->dims[0]%256 ||
            p->dims[0]>16384 || p->dims[1]>65536 || p->dims[1]<16) goto done;
        uint32_t cols=(uint32_t)p->dims[0], rows=(uint32_t)p->dims[1], groups=t==0?3u:(refiner && t==2?2u:1u);
        size_t n=(size_t)cols/256*50;
        if (n>sizeof packed || p->nbytes!=n*rows || rows%groups || rows/groups<16) goto done;
        for(uint32_t u=0;u<groups;++u) for(uint32_t j=0;j<16;++j) {
            uint32_t row=u*(rows/groups)+j*(rows/groups-1)/15;
            uint64_t off=g.data_start+p->offset+(uint64_t)row*n;
            if (off>g.file_size || n>g.file_size-off ||
                pread(fd,packed,n,(off_t)off)!=(ssize_t)n) goto done;
            h3_gguf_iq1s_dequant_blocks_ref(packed,cols/256,expanded);
            uint32_t prefix[]={layer,t,row,cols};
            if(fwrite(prefix,4,4,stdout)!=4 || fwrite(expanded,4,cols,stdout)!=cols) goto done;
        }
    }
    rc=0;
done:
    if(fd>=0)close(fd);
    h3_gguf_close(&g);
    return rc;
}
