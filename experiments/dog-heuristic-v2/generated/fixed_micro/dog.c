#include "dog.h"
/* One frame contains 320 PCM samples at 16 kHz. No floating point. */
#include <stdint.h>
typedef uint8_t U;
typedef int16_t I;
static inline int mag(int v){return v<0?-v:v;}
static inline int log8(unsigned v){
    unsigned a=v|1u;
    int k=31-__builtin_clz(a);
    return 8*k+(int)((a<<(31-k))>>28)-8;
}
static inline int lagval(const I *x,int lag,unsigned energy){
    unsigned delta=0;
    for(int i=lag;i<320;i++)delta+=mag((int)x[i]-x[i-lag]);
    return (int)(delta*120u/energy);
}
static const U lags[]={
    1,5,7,8,11,58,124
};
static const U select_feature[]={
    0,7,1,2,3,4,8,5,6
};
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
static const U wrules[]={
    19,152,28,44,227,3,3,29,21,203,19,156,230,253,249,25,
    19,160,21,211,237,7,11,25,23,205,6,50,230,246,244,18,
    28,35,23,221,238,12,7,23,20,225,23,211,243,7,30,24,
    19,139,28,53,238,7,0,22,21,195,16,99,243,242,14,250,
    28,31,33,14,246,235,13,248,20,214,15,43,239,0,6,17,
    21,217,6,49,233,254,245,15,4,177,2,189,252,27,15,28,
    24,54,4,163,240,238,253,13,17,81,21,190,247,7,240,242
};

enum { N=9,WC=14,WD=2 };
void dog_reset(Dog *d){d->pos=0;d->block=0;d->ready=0;}
int dog_feed(Dog *d,const int16_t pcm[320],int *raw){
    U y[N];
    U f[9];
    unsigned energy=1;
    int peak=0;
    for(int i=0;i<320;i++){
        int a=mag(pcm[i]);energy+=a;
        if(a>peak)peak=a;
    }
    for(int i=0;i<7;i++)f[i]=(U)lagval(pcm,lags[i],energy);
    f[7]=(U)log8(energy);
    f[8]=(U)(log8(energy)-log8((unsigned)peak+1));
    for(int j=0;j<9;j++)y[j]=f[select_feature[j]];
/* Per-half sufficient statistics instead of fifty frame vectors. */
    for(int j=0;j<N;j++){
        int i=d->block+j;
        if(!d->pos)d->sum[i]=d->lo[i]=d->hi[i]=y[j];
        else{
            d->sum[i]+=y[j];
            if(d->lo[i]>y[j])d->lo[i]=y[j];
            if(d->hi[i]<y[j])d->hi[i]=y[j];
        }
    }
    if(++d->pos<25)return -1;
    d->block^=N;
    d->pos=0;
    if(!d->ready){
        d->ready=d->block;
        return -1;
    }
    U w[N*4];
    for(int j=0;j<N;j++){
        int a=d->lo[j]<d->lo[N+j]?d->lo[j]:d->lo[N+j];
        int b=d->hi[j]>d->hi[N+j]?d->hi[j]:d->hi[N+j];
        w[j]=(U)((d->sum[j]+d->sum[N+j])/50);
        w[j+N]=(U)a;
        w[j+2*N]=(U)b;
        w[j+3*N]=(U)(b-a);
    }
    int result=execute(w,wrules,WC,WD);
    if(w[0]<=4 || w[3*N+1]<2)result=-32768;
    if(raw)*raw=result;
    return result>=DOG_THRESHOLD;
}
