/* Fixed-point 16 kHz PCM -> features. All frames stay inside their 500 ms block. */
#ifndef BARK_FEATURES
#define BARK_FEATURES
#include <stdint.h>
typedef uint8_t U;
typedef int16_t I;
typedef uint32_t W;
enum { FR=25, NF=SPECTRAL?80:16, BASIC=NF*3, NW=BASIC+16, NE=SPECTRAL?NF*3:NF };
static inline int mag(int x){return x<0?-x:x;}
static inline int clip(int v){return v<0?0:v>255?255:v;}
static inline int log8(W x){
    int k=31-__builtin_clz(x|1u);
    return 8*k+(int)(((x|1u)<<(31-k))>>28)-8;
}
#if SPECTRAL
#include "sine.h"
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
#else
/* A cheap time-domain alternative: relative absolute differences at 7 lags. */
static void frame(const I *p,U *f){
    int z=0,mx=0,e=0;
    for(int i=0;i<320;i++){
        int v=mag(p[i]);e+=v;
        if(v>mx)mx=v;
        if(i && (p[i]^p[i-1])<0)z++;
    }
    int base=log8((W)e+1);
    f[7]=(U)(z>>1);f[8]=(U)base;f[9]=(U)(base-log8((W)mx+1));
    for(int k=0;k<7;k++){
        int lag=1<<k,d=0;
        for(int i=lag;i<320;i++)d+=mag((int)p[i]-p[i-lag]);
        f[k]=(U)clip(160+log8((W)d+1)-base);
        if(k)f[k+9]=(U)clip(128+(int)f[k]-f[k-1]);
    }
}
#endif
static void half_frames(const I *x,U *out){
    for(int i=0;i<FR;i++){
#if SPECTRAL
        int a=i*160-48;
        a=a<0?0:a>3744?3744:a;
        frame(x+2*a,out+i*NF);
#else
        frame(x+320*i,out+i*NF);
#endif
    }
}
#if SPECTRAL
static void temporal(const U *f,int i,U *v){
    int a=i>0?i-1:0,b=i<24?i+1:24,c=i>3?i-4:0,d=i<21?i+4:24;
    for(int j=0;j<NF;j++){
        int center=f[NF*i+j];
        v[j]=(U)center;
        int l=f[NF*a+j],r=f[NF*b+j],p=f[NF*c+j],q=f[NF*d+j];
        v[NF+j]=(U)((l+r+p+q+center*4)>>3);
        v[NF*2+j]=(U)mag((l+r+p+q)/4-center);
    }
}
#endif
static void aggregate(const U *f,U *w){
    for(int j=0;j<NF;j++){
        int low=255,high=0,s=0;
        for(int i=0;i<2*FR;i++){
            int v=f[i*NF+j];
            s+=v;
            if(v<low)low=v;
            if(v>high)high=v;
        }
        w[j]=(U)(s/50);w[NF+j]=(U)low;w[2*NF+j]=(U)high;
#if !SPECTRAL
        w[3*NF+j]=(U)(high-low);
#endif
    }
}
#if SPECTRAL
static void summary(const U *x,U *o){
    int sum=0,high=0,low=255,count=0,flux=0,top[5];
    for(int i=0;i<5;i++)top[i]=0;
    for(int i=0;i<50;i++){
        int v=x[i];sum+=v;
        if(v>high)high=v;
        if(v<low)low=v;
        if(v>128)count++;
        if(i)flux+=mag(v-x[i-1]);
        for(int k=0;k<5;k++){
            int h=1<<k;
            if(i+1<h)break;
            int z=0;
            for(int t=i+1-h;t<=i;t++)z+=x[t];
            if(z>top[k])top[k]=z;
        }
    }
    for(int i=0;i<5;i++)o[i]=(U)(top[i]>>i);
    o[5]=(U)low;o[6]=(U)(sum/50);o[7]=(U)count;o[8]=(U)(high-low);
    o[9]=(U)(flux/49);o[10]=(U)(high-sum/50);
    for(int j=0;j<5;j++){
        int q=0;
        for(int i=0;i<50;i++)q+=x[i]>64+j*24;
        o[11+j]=(U)q;
    }
}
#endif
#endif
