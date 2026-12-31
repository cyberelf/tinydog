#include "dog.h"
/* One frame contains 320 PCM samples at 16 kHz. No floating point. */
#include <stdint.h>
typedef uint8_t U;
typedef int16_t I;
static inline int mag(int v){return v<0?-v:v;}
static inline int log8(unsigned v){
    unsigned a=v|1u;
    int k=31-__builtin_clz(a);
    return 8*k+(int)((a<<(31-k))>>28)-8;
}
static inline int lagval(const I *x,int lag,unsigned energy){
    unsigned delta=0;
    for(int i=lag;i<320;i++)delta+=mag((int)x[i]-x[i-lag]);
    return (int)(delta*120u/energy);
}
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
static const U select_feature[]={
    64,65,0,1,2,3,4,5,6,7,8,9,10,11,12,13,
    14,15,16,17,18,19,20,21,22,23,58,59,60,61,62,63,
    66,67,70,76,79,24,78
};
static void temporal(const U *f,int i,int n,U *v){
    int a=i>0?i-1:0,b=i<24?i+1:24,c=i>3?i-4:0,d=i<21?i+4:24;
    for(int j=0;j<n;j++){
        int center=f[n*i+j];
        v[j]=(U)center;
        int l=f[n*a+j],r=f[n*b+j],p=f[n*c+j],q=f[n*d+j];
        v[n+j]=(U)((l+r+p+q+center*4)>>3);
        v[n*2+j]=(U)mag((l+r+p+q)/4-center);
    }
}
#ifndef BARK_PROGRAM
#define BARK_PROGRAM
/* One rule tests d feature bytes, then adds a signed byte at the resulting index.
   Layout: d pairs (feature, strict upper cut), then 2^d signed votes. */
static int execute(const U *x,const U *rules,int n,int depth){
    int score=0;
    for(int i=0;i<n;i++){
        int k=0;
        for(int j=0;j<depth;j++){
            k=2*k+(x[rules[0]]>rules[1]);
            rules+=2;
        }
        score+=(int8_t)rules[k];
        rules+=(1<<depth);
    }
    return score;
}
#endif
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
static const U wrules[]={
    159,134,158,127,160,136,223,0,248,0,0,0,19,44,159,131,
    31,49,118,96,225,3,237,255,246,16,24,32,156,143,78,97,
    157,124,227,241,242,252,0,3,0,29,156,142,169,19,109,69,
    235,248,16,254,249,7,4,28,156,137,160,138,160,115,235,251,
    0,0,254,6,0,26,170,0,160,125,117,51,241,1,3,14,
    2,7,17,25,82,110,169,6,103,91,242,1,240,0,239,250,
    13,21,158,124,158,148,38,240,245,242,0,0,23,0,28,20,
    160,124,32,24,160,143,251,0,241,0,8,24,243,2,157,144,
    160,114,164,4,244,243,5,244,3,0,18,3,83,129,61,47,
    37,149,251,248,25,244,13,15,6,16,109,58,156,118,160,132,
    238,0,241,228,240,0,0,13,78,100,37,115,60,32,246,250,
    246,9,247,254,12,13,117,56,71,13,76,31,253,0,254,238,
    238,14,8,23,160,139,155,18,164,4,252,242,8,253,15,252,
    19,17,144,61,79,209,26,118,27,252,7,9,4,255,233,247,
    78,85,95,98,110,33,250,244,11,252,12,1,2,248,156,155,
    42,4,120,58,26,4,247,255,0,8,2,15,35,186,164,5,
    1,115,12,254,6,234,255,14,0,248,117,34,49,19,37,142,
    252,255,250,243,251,6,10,254,62,44,90,99,47,11,4,255,
    240,6,20,23,254,253,164,3,156,116,82,128,244,253,10,1,
    243,255,249,6,155,46,45,6,157,124,0,235,250,2,10,255,
    255,23,118,21,3,20,157,146,242,0,234,252,21,255,254,9,
    65,102,144,56,83,73,7,10,1,248,5,249,252,0,58,6,
    29,29,38,248,251,0,14,12,0,34,7,252,119,33,16,66,
    2,67,237,0,237,0,255,251,15,246,157,115,52,20,118,106,
    16,1,241,0,254,8,1,14,137,78,117,69,32,22,4,252,
    18,19,250,228,0,0,164,5,79,243,73,44,14,254,12,6,
    241,235,16,5,88,76,117,22,1,105,243,248,12,16,17,248,
    20,255,156,124,71,12,133,67,251,248,245,29,10,2,253,238,
    48,37,125,63,152,34,240,8,249,252,5,17,249,10,82,65,
    72,93,0,37,37,5,243,20,14,0,253,237,107,178,63,9,
    11,43,252,17,5,254,4,231,0,246,97,87,45,11,36,23,
    245,19,3,12,241,251,255,0
};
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
static const U frules[]={
    44,58,35,140,28,14,225,228,230,242,228,234,243,12,43,77,
    74,142,67,15,226,234,237,249,239,239,246,17,43,63,63,52,
    73,146,235,231,249,236,246,234,12,240,25,65,45,58,73,138,
    240,234,251,243,4,245,12,243,44,61,69,19,28,72,245,254,
    232,234,7,241,229,230,70,45,55,52,63,80,242,252,242,0,
    3,17,243,0,25,48,67,3,44,44,231,236,244,248,234,237,
    251,6,70,44,55,55,62,41,239,245,244,253,248,7,244,249,
    43,56,71,27,56,68,250,247,244,245,8,250,237,246,63,84,
    55,73,47,78,252,12,241,247,14,14,254,244,28,13,63,81,
    55,82,246,237,6,255,0,243,13,245,46,56,67,90,79,4,
    248,253,236,232,254,8,234,240,74,133,44,80,54,70,244,248,
    251,237,255,249,12,255,62,52,73,139,52,84,250,4,238,237,
    6,252,252,241,44,52,57,89,69,14,251,248,5,0,6,247,
    245,252,45,41,85,13,57,22,242,250,13,250,11,254,23,5,
    71,9,63,69,54,60,232,237,245,242,255,250,10,255,64,95,
    53,67,41,27,246,2,248,251,14,16,12,253,74,131,76,102,
    40,157,243,240,247,244,255,250,252,5,69,19,6,45,71,12,
    245,253,252,5,0,244,0,243,67,4,44,97,40,188,243,4,
    249,12,255,0,17,6,66,145,109,6,107,1,250,0,15,4,
    249,247,250,238,57,29,28,41,71,11,234,7,1,13,249,2,
    243,250,45,52,76,85,55,61,255,255,254,250,247,249,7,0,
    70,40,71,10,76,95,0,242,7,240,239,246,250,2,62,81,
    50,102,64,82,254,6,22,232,6,7,244,251,40,91,51,36,
    66,149,234,0,233,0,7,239,255,244,80,7,63,66,50,64,
    250,253,5,245,255,1,6,1,64,114,114,1,47,64,249,252,
    255,4,6,250,20,14,67,94,101,5,41,77,0,249,3,2,
    247,232,4,232,56,73,62,53,51,64,254,5,6,255,252,242,
    1,247,114,2,59,39,71,10,238,249,239,255,250,253,2,3,
    73,61,62,101,40,170,17,14,243,3,252,0,39,6,81,20,
    84,7,11,34,252,252,6,0,10,2,0,7,21,23,63,30,
    43,104,235,253,250,241,248,1,0,9,73,43,25,81,113,5,
    20,19,232,4,253,0,9,255,68,157,66,139,60,35,253,3,
    249,252,232,237,252,239,51,57,46,51,0,37,247,0,51,4,
    249,252,11,254,67,2,16,19,68,21,243,253,9,242,254,10,
    46,255,16,126,69,24,46,38,253,3,239,244,243,235,0,0
};

void dog_reset(Dog *d){d->pos=0;d->block=0;d->ready=0;}
int dog_feed(Dog *d,const int16_t pcm[320],int *raw){
    int ix=d->pos+d->block;
    U *y=d->f+ix*39;
    U f[80];
    band_frame(d->page,d->pos,pcm,f);
    for(int j=0;j<39;j++)y[j]=f[select_feature[j]];
    if(++d->pos<25)return -1;
    for(int j=0;j<25;j++){
        U temporal_features[117];
        temporal(d->f+d->block*39,j,39,temporal_features);
        int level=128+(execute(temporal_features,frules,40,3)>>3);
        d->voice[d->block+j]=(U)(level<0?0:level>255?255:level);
    }
    d->pos=0;
    d->block^=25;
    if(!d->ready){d->ready=1;return -1;}
    U w[172];
    pool_window(d->f,39,w);
    summary(d->voice,w+156);
    int score=execute(w,wrules,36,3);
    if(w[0]<=4 || w[118]<2)score=-32768;
    if(raw)*raw=score;
    return score>=DOG_THRESHOLD;
}
