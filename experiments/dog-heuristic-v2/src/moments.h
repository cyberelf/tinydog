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
