#include "../src/frontend.hpp"
#include "../src/gate_features.h"
extern "C" int extract(const int16_t *x,int halves,uint8_t *r,uint8_t *m,int8_t *q,float scale,int zero){
    Frontend front;front.init();uint8_t f[50*24],a[49*32];int out=0;
    for(int i=0;i<halves;i++){
        if(i)memmove(f,f+25*24,25*24);
        for(int j=0;j<25;j++){
            g_pcm(x,f+(25+j)*24);
            for(int l=0;l<320;l++)front.push(*x++);
        }
        if(!i)continue;
        front.input(q,scale,zero,Mode::level);
        g_mel(q,a);g_pool(f,50,24,r);g_pool(a,49,32,m);
        q+=3136;r+=24*7;m+=32*7;out++;
    }
    return out;
}
extern "C" void g_scores(const uint8_t *x,int n,int w,const uint8_t *prog,int size,int d,int *out){
    for(int i=0;i<n;i++)out[i]=g_vote(x+i*w,prog,size,d);
}
extern "C" void g_frames(const int8_t *q, int n, uint8_t *b) {
    for(int i=0;i<n;i++)g_mel(q+i*3136,b+i*49*32);
}
