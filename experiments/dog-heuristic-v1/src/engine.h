/* One call consumes exactly 8000 new mono samples at 16 kHz.
   Return -1 during warmup, then 0 or 1. Caller owns all state. */
typedef struct {
    U f[2*FR*NF];
#if SPECTRAL
    U score[2*FR];
#endif
    U ready;
} Dog;
static inline void dog_reset(Dog *d){d->ready=0;}
int dog_push(Dog *d,const I pcm[8000],int *raw){
    U win[NW];
    U *cur=d->f+FR*NF;
    half_frames(pcm,cur);
#if SPECTRAL
    for(int i=0;i<FR;i++){
        temporal(cur,i,win);
        int z=execute(win,frules,FCOUNT,FDEPTH);
        d->score[FR+i]=(U)clip(128+(z>>3));
    }
#endif
    int answer=-1;
    if(d->ready){
        aggregate(d->f,win);
#if SPECTRAL
        summary(d->score,win+BASIC);
#endif
        int value=execute(win,wrules,WCOUNT,WDEPTH);
        if(raw)*raw=value;
        answer=value>=DOG_THRESHOLD;
    }
    for(int i=0;i<FR*NF;i++)d->f[i]=cur[i];
#if SPECTRAL
    for(int i=0;i<FR;i++)d->score[i]=d->score[FR+i];
#endif
    d->ready=1;
    return answer;
}
