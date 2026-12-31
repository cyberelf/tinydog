#include "dog.h"
#define SPECTRAL 0
/* Fixed-point 16 kHz PCM -> features. All frames stay inside their 500 ms block. */
#define BARK_FEATURES
#include <stdint.h>
typedef uint8_t U;
typedef int16_t I;
typedef uint32_t W;
enum { FR=25, NF=SPECTRAL?80:16, BASIC=NF*3, NW=BASIC+16, NE=SPECTRAL?NF*3:NF };
static inline int mag(int x){return x<0?-x:x;}
static inline int clip(int v){return v<0?0:v>255?255:v;}
static inline int log8(W x){
    int k=31-__builtin_clz(x|1u);
    return 8*k+(int)(((x|1u)<<(31-k))>>28)-8;
}
/* A cheap time-domain alternative: relative absolute differences at 7 lags. */
static void frame(const I *p,U *f){
    int z=0,mx=0,e=0,prev=p[0];
    for(int i=0;i<320;i++){
        int v=mag(p[i]);e+=v;
        if(v>mx)mx=v;
        z+=((uint16_t)(p[i]^prev))>>15;
        prev=p[i];
    }
    int base=log8((W)e+1);
    f[7]=(U)(z>>1);f[8]=(U)base;f[9]=(U)(base-log8((W)mx+1));
    for(int k=0;k<7;k++){
        int lag=1<<k,d=0;
        for(int i=lag;i<320;i++)d+=mag((int)p[i]-p[i-lag]);
        f[k]=(U)clip(160+log8((W)d+1)-base);
        if(k)f[k+9]=(U)clip(128+(int)f[k]-f[k-1]);
    }
}
#ifndef BARK_PROGRAM
#define BARK_PROGRAM
/* One rule tests d feature bytes, then adds a signed byte at the resulting index.
   Layout: d pairs (feature, strict upper cut), then 2^d signed votes. */
static int execute(const U *x,const U *rules,int n,int depth){
    int score=0;
    for(int i=0;i<n;i++){
        int k=0;
        for(int j=0;j<depth;j++){
            k=2*k+(x[rules[0]]>rules[1]);
            rules+=2;
        }
        score+=(int8_t)rules[k];
        rules+=(1<<depth);
    }
    return score;
}
#endif

enum { WDEPTH=3, WCOUNT=35 };
static const U wrules[]={
    42,135,35,166,56,53,221,5,235,20,238,14,14,35,
    40,158,56,32,29,120,252,223,9,245,16,242,29,13,
    43,134,40,161,56,30,225,245,239,18,244,1,4,18,
    42,135,3,163,56,50,235,5,242,5,248,11,19,33,
    41,54,35,165,57,12,240,235,237,227,244,231,15,0,
    56,39,9,50,49,15,231,231,2,242,1,241,25,4,
    63,7,50,8,40,155,232,254,239,255,2,22,248,1,
    35,166,41,54,18,155,239,244,244,8,240,242,6,14,
    42,134,40,168,9,49,233,238,250,226,237,0,8,15,
    11,133,56,65,34,166,246,4,16,19,16,10,18,17,
    40,150,56,57,25,43,239,250,4,16,245,5,12,22,
    34,166,56,16,9,49,242,240,238,255,243,236,246,13,
    11,132,45,133,56,21,239,1,235,250,1,21,2,253,
    56,50,29,117,27,130,13,2,248,9,12,12,8,11,
    22,140,2,164,43,131,247,225,0,2,235,255,240,19,
    56,15,57,14,44,135,240,13,250,255,5,253,252,230,
    14,124,22,145,61,15,1,250,17,8,234,250,254,12,
    43,133,12,126,25,46,13,246,239,247,20,12,254,7,
    32,167,42,133,6,158,247,244,239,1,19,245,7,34,
    25,40,40,130,24,95,250,243,2,240,249,243,13,2,
    56,24,25,45,44,132,240,253,250,247,8,250,13,6,
    27,132,40,144,48,17,244,253,5,253,247,7,21,12,
    57,15,12,125,56,20,238,22,251,1,0,4,9,245,
    35,165,15,127,11,127,13,248,15,247,249,255,231,12,
    12,125,58,2,56,39,239,251,9,23,250,241,252,4,
    23,0,58,16,9,49,226,230,19,0,246,2,240,7,
    45,132,53,6,4,161,241,255,5,13,22,253,250,248,
    29,115,40,167,54,16,12,16,7,255,254,242,10,243,
    27,132,12,126,26,133,12,232,255,246,251,249,26,16,
    8,118,38,164,59,4,245,2,13,17,248,1,11,255,
    11,132,16,142,19,155,252,241,10,254,5,4,12,3,
    9,49,11,128,55,87,8,0,232,3,249,241,3,250,
    9,50,48,5,44,135,251,0,251,238,234,241,5,249,
    42,134,56,65,57,11,249,250,254,219,3,251,8,11,
    19,162,16,150,9,53,253,254,5,243,21,242,0,236
};
/* Only sums and extrema survive a 20 ms call. No raw audio is retained. */
void dog_reset(Dog *d){
    d->pos=0;
    d->block=0;
    d->ready=0;
}

int dog_feed(Dog *d,const int16_t pcm[320],int *raw){
    U f[16],win[64];
    frame(pcm,f);
    for(int j=0;j<16;j++){
        int slot=d->block+j;
        if(!d->pos){
            d->sum[slot]=d->lo[slot]=d->hi[slot]=f[j];
        }else{
            d->sum[slot]+=f[j];
            if(d->lo[slot]>f[j])d->lo[slot]=f[j];
            if(d->hi[slot]<f[j])d->hi[slot]=f[j];
        }
    }
    if(++d->pos<25)return -1;
    d->block^=16;
    d->pos=0;
    if(!d->ready){
        d->ready=d->block; /* 16 after the first 25 frames */
        return -1;
    }
    for(int j=0;j<16;j++){
        int lo=d->lo[j]<d->lo[16+j]?d->lo[j]:d->lo[16+j];
        int hi=d->hi[j]>d->hi[16+j]?d->hi[j]:d->hi[16+j];
        win[j]=(U)((d->sum[j]+d->sum[16+j])/50);
        win[16+j]=(U)lo;
        win[32+j]=(U)hi;
        win[48+j]=(U)(hi-lo);
    }
    int score=execute(win,wrules,WCOUNT,WDEPTH);
    if(win[56]<2)score=-32768;
    if(raw)*raw=score;
    return score>=DOG_THRESHOLD;
}
