/* Keep the reduction invariant to swapping the two half-second buffers. */
static void pool_window(const U *f,int nf,U *w){
    for(int j=0;j<nf;j++){
        int lo=255,hi=0,sum=0;
        for(int i=0;i<50;i++){
            int a=f[nf*i+j];sum+=a;
            if(a>hi)hi=a;
            if(a<lo)lo=a;
        }
        w[j]=(U)(sum/50);w[j+nf]=(U)lo;w[j+2*nf]=(U)hi;w[j+3*nf]=(U)(hi-lo);
    }
}
