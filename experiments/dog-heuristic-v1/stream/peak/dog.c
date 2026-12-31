#include "dog.h"
static const int8_t coef[8]={-15,-16,-4,28,10,12,7,-4};
static const uint8_t center[8]={26,167,70,29,146,160,88,68};
/* The frame score magnitude is at most 240 * sum(abs(coef)).
   For the released constants that bound is 23040, safely above INT16_MIN. */
void dog_reset(Dog *d){
    d->last=INT16_MIN;
    d->count=25;
}

int dog_feed(Dog *d,const int16_t pcm[320],int *raw){
    unsigned energy=1;
    for(int i=0;i<320;i++)energy+=__builtin_abs((int)pcm[i]);
    int s=0;
    for(int j=0;j<8;j++){
        int lag=1<<j;
        unsigned diff=0;
        for(int i=319;i>=lag;i--)diff+=__builtin_abs((int)pcm[i]-pcm[i-lag]);
        int v=(int)(diff*120u/energy);
        s+=coef[j]*__builtin_abs(v-center[j]);
    }
    if(d->count==25 || s>d->peak)d->peak=(int16_t)s;
    if(--d->count)return -1;
    d->count=25;
    int prev=d->last;
    d->last=d->peak;
    if(prev==INT16_MIN)return -1;
    int score=prev>d->peak?prev:d->peak;
    if(raw)*raw=score;
    return score>=DOG_THRESHOLD;
}
