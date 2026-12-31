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
    int z=0,mx=0,e=0;
    for(int i=0;i<320;i++){
        int v=mag(p[i]);e+=v;
        if(v>mx)mx=v;
        if(i && (p[i]^p[i-1])<0)z++;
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
static void half_frames(const I *x,U *out){
    for(int i=0;i<FR;i++){
        frame(x+320*i,out+i*NF);
    }
}
static void aggregate(const U *f,U *w){
    for(int j=0;j<NF;j++){
        int low=255,high=0,s=0;
        for(int i=0;i<2*FR;i++){
            int v=f[i*NF+j];
            s+=v;
            if(v<low)low=v;
            if(v>high)high=v;
        }
        w[j]=(U)(s/50);w[NF+j]=(U)low;w[2*NF+j]=(U)high;
        w[3*NF+j]=(U)(high-low);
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

enum { WDEPTH=2, WCOUNT=42 };
static const U wrules[]={
    40,155,35,166,239,254,246,18,
    48,23,41,54,251,4,13,250,
    56,39,11,132,241,5,9,20,
    35,166,9,49,238,248,236,14,
    42,135,40,161,242,4,2,18,
    56,30,9,48,235,247,242,9,
    40,162,61,14,248,25,11,17,
    40,136,3,163,241,244,255,13,
    35,165,9,50,242,243,248,9,
    35,166,9,50,246,251,250,12,
    56,44,3,164,249,12,8,17,
    40,167,57,14,1,244,16,4,
    56,25,57,12,248,241,9,254,
    42,135,2,164,247,16,3,13,
    42,134,23,7,244,242,251,7,
    40,155,49,16,253,249,10,251,
    34,167,63,8,248,1,5,16,
    41,51,49,12,247,244,11,254,
    56,54,25,47,249,3,10,13,
    56,21,9,49,249,247,246,5,
    56,69,11,133,253,11,17,15,
    42,133,44,135,245,247,3,244,
    40,135,56,47,247,1,255,8,
    63,7,17,146,252,247,252,6,
    61,14,22,144,238,255,249,13,
    48,19,53,6,253,7,4,249,
    56,55,49,4,0,247,29,4,
    14,124,8,105,239,11,6,253,
    27,132,12,125,25,254,0,29,
    57,15,56,21,248,4,251,250,
    40,168,22,146,241,255,253,255,
    57,13,43,134,252,5,252,250,
    38,164,35,164,243,253,244,5,
    57,11,41,54,250,6,247,253,
    12,126,56,23,242,15,251,255,
    22,138,29,118,247,234,7,255,
    4,157,12,125,255,244,15,1,
    48,23,41,54,251,4,13,250,
    56,55,49,16,0,249,13,3,
    22,142,34,166,245,249,255,6,
    11,133,6,163,252,249,6,7,
    19,162,56,13,251,255,243,13
};
void dog_reset(Dog *d){d->ready=0;}
int dog_push(Dog *d,const I pcm[8000],int *raw){
    U win[NW];
    U *cur=d->f+FR*NF;
    half_frames(pcm,cur);
    int answer=-1;
    if(d->ready){
        aggregate(d->f,win);
        int value=execute(win,wrules,WCOUNT,WDEPTH);
        if(win[56] < 2)value=-32768;
        if(raw)*raw=value;
        answer=value>=DOG_THRESHOLD;
    }
    for(int i=0;i<FR*NF;i++)d->f[i]=cur[i];
    d->ready=1;
    return answer;
}
