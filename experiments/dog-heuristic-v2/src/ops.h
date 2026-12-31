/* Saturating, bounded expression-tree primitives. Inputs and outputs in [0,255]. */
static inline int op(int kind,int a,int b){
    switch(kind){
        case 0:return (a+b)>>1;
        case 1:return mag(a-b);
        case 2:return a<b?a:b;
        case 3:return a>b?a:b;
        case 4:return a>b?a-b:0;
        case 5:return (a*b)>>8;
        case 6:return (256+a-b)>>1;
        case 7:return a+b>255?255:a+b;
        case 8:return (255*a)/(1+a+b);
        default:return a>b?b:a; /* min */
    }
}
