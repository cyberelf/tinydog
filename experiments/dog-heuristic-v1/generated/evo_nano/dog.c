#include "dog.h"
#define SPECTRAL 0
/* Divide absolute differences by local energy. At full scale d*120 fits uint32_t. */
#include <stdint.h>
typedef uint8_t U;
typedef int16_t I;
enum { FR=25,NF=8,NW=32 };
static void half_frames(const I *x,U *v){
    for(int n=0;n<25;n++,x+=320){
        unsigned energy=1;
        for(int j=0;j<320;j++)energy+=__builtin_abs((int)x[j]);
        for(int k=1;k<=128;k*=2){
            unsigned d=0;
            for(int j=k;j<320;j++)d+=__builtin_abs((int)x[j]-x[j-k]);
            *v++=(U)(d*120u/energy);
        }
    }
}
static void aggregate(const U *v,U *w){
    for(int j=0;j<8;j++){
        int lo=255,hi=0,sum=0;
        for(int i=0;i<50;i++){
            int q=v[i*8+j];sum+=q;
            if(q<lo)lo=q;
            if(q>hi)hi=q;
        }
        w[j]=(U)(sum/50);w[j+8]=(U)lo;w[j+16]=(U)hi;w[j+24]=(U)(hi-lo);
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

enum { WDEPTH=1, WCOUNT=31 };
static const U wrules[]={
    19,207,235,10,
    29,71,245,1,
    19,220,247,20,
    30,56,230,2,
    3,180,250,20,
    15,74,3,237,
    19,195,243,4,
    18,207,249,10,
    30,69,243,5,
    15,77,4,244,
    3,180,253,14,
    2,187,253,23,
    15,78,5,244,
    17,122,10,254,
    19,192,250,4,
    18,216,254,12,
    20,179,245,2,
    18,220,254,13,
    4,178,255,13,
    20,221,254,7,
    20,221,253,12,
    2,185,254,18,
    2,185,7,28,
    19,219,253,19,
    0,51,7,252,
    20,190,249,3,
    3,171,254,10,
    20,179,245,2,
    19,182,244,1,
    31,53,0,3,
    19,218,254,9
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
        if(win[7] <= 4)value=-32768;
        if(raw)*raw=value;
        answer=value>=DOG_THRESHOLD;
    }
    for(int i=0;i<FR*NF;i++)d->f[i]=cur[i];
    d->ready=1;
    return answer;
}
