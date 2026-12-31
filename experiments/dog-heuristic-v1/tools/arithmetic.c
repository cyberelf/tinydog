#include "../src/pico.h"
/* Offline search, identical frame score and reduction to the exported detector. */
void rate(const uint8_t *f,const int8_t *coef,const uint8_t *center,int n,int *out){
    for(int j=0;j<n;j++){
        int high=-100000,low=100000,sum=0;
        for(int i=0;i<50;i++){
            int s=match(f,coef,center);
            if(high<s)high=s;
            if(low>s)low=s;
            sum+=s;
            f+=8;
        }
        *out++=(high*coef[8]+low*coef[9])*50+sum*coef[10];
    }
}
