#include "dog.h"
static const int8_t coef[8]={8,0,-14,-20,5,6,-9,12};
static const uint8_t center[8]={22,31,141,9,63,33,121,79};
enum { TOP=2, BOTTOM=-5, SUM=-5 };

/* A 20 ms frame produces a single score. Store three numbers from the last half. */
void dog_reset(Dog *d){ d->hi=-100000; }

int dog_push(Dog *d,const int16_t pcm[8000],int *raw){
    int hi=-100000,lo=100000,total=0;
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
        if(s<lo)lo=s;
        total+=s;
    }
    int answer=-1;
    if(d->hi!=-100000){
        int h=hi>d->hi?hi:d->hi;
        int l=lo<d->lo?lo:d->lo;
        int score=(h*TOP+l*BOTTOM)*50+(total+d->total)*SUM;
        if(raw)*raw=score;
        answer=score>=DOG_THRESHOLD;
    }
    d->hi=hi;
    d->lo=lo;
    d->total=total;
    return answer;
}
