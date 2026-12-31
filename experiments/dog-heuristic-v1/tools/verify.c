#include "dog.h"
/* Host-only test harness. Not compiled into the deployment object. */
int state_bytes(void){return sizeof(Dog);}
int score_file(const int16_t* pcm,int n,int *out,uint8_t *decisions) {
    Dog state;
    dog_reset(&state);
    int used=0;
    for(int k=0;k<n;k++){
        int raw=0;
        int decision=dog_push(&state,pcm+8000*k,&raw);
        if(k==0 && decision!=-1)return -1;
        if(k>0){
            if((decision!=0 && decision!=1) || decision!=(raw>=DOG_THRESHOLD))return -2;
            out[used]=raw;
            decisions[used++]=decision;
        }
    }
    return used;
}
