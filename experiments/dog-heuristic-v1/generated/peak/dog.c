#include "dog.h"
static const int8_t coef[8]={-15,-16,-4,28,10,12,7,-4};
static const uint8_t center[8]={26,167,70,29,146,160,88,68};
/* A 20 ms frame produces a single score. Store only the peak from the last half. */
void dog_reset(Dog *d){ d->hi=-100000; }

int dog_push(Dog *d,const int16_t pcm[8000],int *raw){
    int hi=-100000;
    for(int n=0;n<25;n++,pcm+=320){
        unsigned energy=1;
        for(int i=0;i<320;i++)energy+=__builtin_abs((int)pcm[i]);
        int s=0;
        for(int j=0;j<8;j++){
            int lag=1<<j;
            unsigned diff=0;
            for(int i=lag;i<320;i++)diff+=__builtin_abs((int)pcm[i]-pcm[i-lag]);
            int v=(int)(diff*120u/energy);
            s+=coef[j]*__builtin_abs(v-center[j]);
        }
        if(s>hi)hi=s;
    }
    int answer=-1;
    if(d->hi!=-100000){
        int h=hi>d->hi?hi:d->hi;
        int score=h;
        if(raw)*raw=score;
        answer=score>=DOG_THRESHOLD;
    }
    d->hi=hi;
    return answer;
}
