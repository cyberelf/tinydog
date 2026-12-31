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
