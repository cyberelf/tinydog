/* Symmetric across half-buffers. Local runs stay in each 500 ms interval. */
static void summary(const U *q,U *out){
    int best[5],low=255,high=0,total=0,flux=0;
    for(int j=0;j<5;j++)best[j]=0;
    for(int i=0;i<50;i++){
        int a=q[i],n=i%25;total+=a;
        if(a>high)high=a;
        if(a<low)low=a;
        if(n)flux+=mag(a-q[i-1]);
        int run=0,k=0;
        for(int j=0;j<=n && j<16;j++){
            run+=q[i-j];
            if(j+1==(1<<k)){
                if(run>best[k])best[k]=run;
                k++;
            }
        }
    }
    for(int j=0;j<5;j++)out[j]=(U)(best[j]>>j);
    out[5]=(U)low;out[6]=(U)(total/50);out[7]=(U)(high-low);out[8]=(U)(flux/48);
    out[9]=(U)(high-total/50);
    for(int j=0;j<6;j++){
        int count=0;
        for(int i=0;i<50;i++)count+=q[i]>(56+24*j);
        out[10+j]=(U)count;
    }
}
