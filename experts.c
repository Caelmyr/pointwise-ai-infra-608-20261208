#include <stdint.h>
void expert(int d,const int32_t*x,const int32_t*g,const int32_t*b,int64_t*y){
 for(int j=0;j<d;j++) y[j]=(int64_t)x[j]*g[j]+b[j];
}
