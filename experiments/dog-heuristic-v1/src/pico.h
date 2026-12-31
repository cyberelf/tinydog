/* A single arithmetic expression per frame. The search only picks its constants. */
#include <stdint.h>
static inline int match(const uint8_t *f,const int8_t *coef,const uint8_t *center){
    int s=0;
    for(int k=0;k<8;k++)s+=coef[k]*__builtin_abs((int)f[k]-center[k]);
    return s;
}
