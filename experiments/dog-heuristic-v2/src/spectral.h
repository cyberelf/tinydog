typedef uint32_t W;
static inline int clip(int v){return v<0?0:v>255?255:v;}
/* First quadrant of sin, Q12. */
static const I qs[65]={0,101,201,301,401,501,601,700,799,897,995,1092,1189,1285,1380,1474,1567,1660,1751,1842,1931,2019,2106,2191,2276,2359,2440,2520,2598,2675,2751,2824,2896,2967,3035,3102,3166,3229,3290,3349,3406,3461,3513,3564,3612,3659,3703,3745,3784,3822,3857,3889,3920,3948,3973,3996,4017,4036,4052,4065,4076,4085,4091,4095,4096};
static inline int sine(int i) {
    int k=i&63;
    int y=qs[(i&64)?64-k:k];
    return (i&128)?-y:y;
}
static const U edges[25]={2,4,6,8,10,12,14,16,18,20,23,26,29,32,36,40,45,50,56,63,71,80,92,106,128};
static void frame(const I *p,U *f){
    int x[256],y[256];
    for(int j=0,b=0;j<256;j++){
        int v=(int)p[2*j]+p[2*j+1];
        x[b]=(v*(4096-sine(j+64)))>>14;
        y[b]=0;
        int m=128;
        while(m && (b&m)){b^=m;m>>=1;}
        b|=m;
    }
    for(int h=1;h<256;h*=2){
        unsigned sh=(h>=8);
        for(int j=0;j<h;j++){
            int phase=j*(128/h),co=sine(phase+64),si=sine(phase);
            for(int a=j;a<256;a+=2*h){
                int b=a+h;
                int r=(x[b]*co+y[b]*si)>>12,t=(y[b]*co-x[b]*si)>>12;
                x[b]=(x[a]-r)>>sh; y[b]=(y[a]-t)>>sh;
                x[a]=(x[a]+r)>>sh; y[a]=(y[a]+t)>>sh;
            }
        }
    }
    W top=1;
    int peak=2;
    for(int j=2;j<128;j++){
        W v=(W)(mag(x[j])+mag(y[j]));
        x[j]=(int)v;
        if(v>top){top=v;peak=j;}
    }
    unsigned shift=0;
    while((top>>shift)>2047)shift++;
    W power[24],total=0,weighted=0,field=0;
    int count=0;
    for(int j=0;j<24;j++){
        W sum=0;
        for(int a=edges[j];a<edges[j+1];a++){
            W v=(W)x[a]>>shift;
            sum+=v*v;
            weighted+=a*v;field+=v;
            if(a>2 && a<127 && (W)x[a]>top/4 && x[a]>x[a-1] && x[a]>=x[a+1])count++;
        }
        total+=sum;
        power[j]=sum;
    }
    int lp=log8(total+1);
    int flat=0;
    for(int j=0;j<24;j++){
        int dif=lp-log8(1+power[j]);
        f[j]=(U)dif;
        flat+=dif;
    }
    for(int j=0;j<24;j++){
        f[24+j]=(U)clip(128+f[(j+3)%24]-f[j]);
    }
    for(int k=1;k<=12;k++){
        int v=0;
        for(int j=0;j<24;j++)v+=sine(64+((2*j+1)*k*8+1)/3)*f[j];
        f[47+k]=(U)clip(128+(v>>14));
    }
    f[60]=(U)peak; f[61]=(U)clip(2*(int)(weighted/(field+1)));
    f[62]=(U)count; f[63]=(U)(flat/24);
    f[64]=(U)clip(log8(top));f[65]=(U)clip(lp+16*shift);
    f[66]=(U)clip(lp-2*log8(top>>shift));
    W sum=0;
    for(int j=0;j<12;j++){
        sum+=power[j*2]+power[j*2+1];
        f[67+j]=(U)clip(128+log8(sum+1)-log8(total-sum+1));
    }
    int peak2=2;
    for(int i=2;i<128;i++)if(mag(i-peak)>2 && (mag(peak2-peak)<=2 || x[i]>x[peak2]))peak2=i;
    f[79]=(U)mag(peak2-peak);
}

/* Causal 32 ms transform. Carry 12 ms only within each 500 ms interval.
   Use the first sample for left padding at the interval boundary. */
static void band_frame(I *page,int phase,const I *x,U *f){
    for(int i=0;i<192;i++)page[i]=phase?page[320+i]:x[0];
    for(int i=0;i<320;i++)page[192+i]=x[i];
    frame(page,f);
}
