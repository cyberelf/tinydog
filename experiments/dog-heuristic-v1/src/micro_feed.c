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
