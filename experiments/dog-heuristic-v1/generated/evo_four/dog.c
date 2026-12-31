#include "dog.h"
#define SPECTRAL 1
/* Fixed-point 16 kHz PCM -> features. All frames stay inside their 500 ms block. */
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
static void half_frames(const I *x,U *out){
    for(int i=0;i<FR;i++){
        int a=i*160-48;
        a=a<0?0:a>3744?3744:a;
        frame(x+2*a,out+i*NF);
    }
}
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
    }
}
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

enum { WDEPTH=2, WCOUNT=55 };
static const U wrules[]={
    244,128,241,152,234,6,11,29,
    241,152,242,132,231,247,0,23,
    247,17,243,153,239,20,1,26,
    254,6,244,148,235,0,1,30,
    244,145,247,5,239,253,0,19,
    240,161,242,139,242,1,0,17,
    148,40,182,95,11,18,242,1,
    242,153,75,187,247,14,14,13,
    242,141,146,13,249,238,10,246,
    46,34,249,6,24,0,255,237,
    224,97,145,105,0,244,15,5,
    223,70,249,5,249,230,6,249,
    149,40,62,9,12,9,0,248,
    224,98,255,8,249,15,3,15,
    241,137,47,51,30,247,254,4,
    146,13,243,122,248,5,244,242,
    242,165,115,66,7,248,10,17,
    224,102,197,183,251,5,7,254,
    255,21,96,3,20,253,12,12,
    160,66,219,153,243,11,4,255,
    243,166,27,130,250,4,16,246,
    225,221,180,88,249,2,9,4,
    224,83,145,76,13,248,10,2,
    249,4,42,143,1,14,248,251,
    240,171,104,33,243,0,4,13,
    135,92,189,205,11,249,254,247,
    249,4,244,122,253,6,242,251,
    146,13,249,6,2,234,249,230,
    78,249,6,62,7,11,252,6,
    243,166,151,46,10,253,3,12,
    35,133,174,104,254,246,9,255,
    117,56,249,4,8,15,2,250,
    189,215,117,32,17,0,8,238,
    145,91,48,88,3,9,6,253,
    151,74,115,103,6,10,252,5,
    104,54,242,124,13,247,248,3,
    248,57,108,103,254,7,8,1,
    87,28,169,84,2,251,2,7,
    97,11,248,62,8,252,253,11,
    27,131,65,105,11,252,19,3,
    210,167,241,123,247,5,252,250,
    249,3,106,95,5,255,255,254,
    36,141,0,15,238,0,9,9,
    219,174,148,41,6,254,241,222,
    62,24,102,9,14,255,252,32,
    138,73,160,43,1,234,246,1,
    225,231,24,93,0,253,243,7,
    8,36,1,20,3,10,16,254,
    60,65,242,134,253,3,252,230,
    97,27,27,147,254,13,4,10,
    158,224,174,55,0,7,1,255,
    116,44,169,70,3,12,5,254,
    116,44,169,70,3,26,5,254,
    236,153,115,56,244,239,10,255,
    36,143,96,4,13,255,4,11
};
enum { FDEPTH=3, FCOUNT=24 };
static const U frules[]={
    49,152,83,67,144,65,228,248,4,16,1,22,34,42,
    83,67,156,157,148,110,244,231,14,249,9,248,36,241,
    84,61,102,70,150,142,243,233,21,250,14,236,31,246,
    143,51,140,13,76,131,229,241,242,251,236,250,240,23,
    49,175,36,93,122,138,17,23,247,6,23,21,18,27,
    82,69,129,139,146,28,249,235,8,249,5,232,20,225,
    129,160,151,89,50,124,26,242,253,248,24,9,13,15,
    49,192,84,48,114,92,24,247,20,1,6,14,17,24,
    142,13,129,114,143,44,242,249,246,10,242,246,239,244,
    115,106,120,138,124,147,8,18,19,24,248,8,5,14,
    144,68,104,110,142,1,1,254,232,249,235,254,252,10,
    109,107,144,59,115,101,251,252,12,12,4,245,14,255,
    129,204,115,88,77,128,238,18,232,0,0,23,0,21,
    122,144,109,117,129,211,4,20,251,26,11,22,6,21,
    149,117,102,81,66,10,1,4,253,13,232,249,249,10,
    158,220,129,203,0,75,229,0,0,0,3,247,17,18,
    115,143,114,103,156,116,219,10,234,253,232,253,4,8,
    60,2,143,43,128,33,0,238,28,241,0,245,18,2,
    116,93,91,110,160,10,11,16,9,20,253,4,218,226,
    104,75,129,108,225,3,223,236,242,245,249,252,255,7,
    146,29,129,195,140,3,242,1,0,12,247,241,0,7,
    50,164,136,116,103,77,10,3,255,4,246,3,234,3,
    110,121,117,142,4,112,4,16,1,0,251,245,8,224,
    48,8,150,137,104,99,215,9,234,30,252,2,248,250
};
void dog_reset(Dog *d){d->ready=0;}
int dog_push(Dog *d,const I pcm[8000],int *raw){
    U win[NW];
    U *cur=d->f+FR*NF;
    half_frames(pcm,cur);
    for(int i=0;i<FR;i++){
        temporal(cur,i,win);
        int z=execute(win,frules,FCOUNT,FDEPTH);
        d->score[FR+i]=(U)clip(128+(z>>3));
    }
    int answer=-1;
    if(d->ready){
        aggregate(d->f,win);
        summary(d->score,win+BASIC);
        int value=execute(win,wrules,WCOUNT,WDEPTH);
        if(raw)*raw=value;
        answer=value>=DOG_THRESHOLD;
    }
    for(int i=0;i<FR*NF;i++)d->f[i]=cur[i];
    for(int i=0;i<FR;i++)d->score[i]=d->score[FR+i];
    d->ready=1;
    return answer;
}
