#include <stdint.h>
#include <stdlib.h>

void expert(int d,const int32_t*x,const int32_t*g,const int32_t*b,int64_t*y){
 for(int j=0;j<d;j++) y[j]=(int64_t)x[j]*g[j]+b[j];
}

/*
 * Full in-memory replay of one batch.
 *
 * Admission visits tokens in source order and proposals in stored order; an
 * accepted proposal consumes exactly one slot of its expert. Rejected
 * proposals contribute nothing and never change row ownership. Each accepted
 * proposal runs the expert once. Rows with no accepted route bypass: the
 * input row is returned with denominator 1. Otherwise the row is the
 * weighted sum of accepted expert outputs with the sum of accepted weights
 * as denominator. All arithmetic stays in signed 64-bit integers.
 */
int replay(
 int n,int d,int e,
 const int32_t*x,        /* n*d, row-major */
 const int32_t*gain,     /* e*d, row-major */
 const int32_t*bias,     /* e*d, row-major */
 const int32_t*cap,      /* e */
 const int32_t*p_expert, /* proposal experts, up to 2 per row, source order */
 const int32_t*p_weight, /* matching proposal weights */
 const int32_t*p_off,    /* n+1 prefix proposal counts (<=2 per row) */
 int64_t*out,            /* n*d flattened numerators, source row order */
 int64_t*den,            /* n denominators */
 int64_t*used_out,       /* e admitted slot counts */
 int64_t*stats_out       /* [0]=bypass rows, [1]=expert evaluations */
){
 int32_t*used=(int32_t*)calloc((size_t)(e>0?e:1),sizeof(int32_t));
 uint8_t*accepted=(uint8_t*)malloc((size_t)(p_off[n]>0?p_off[n]:1));
 if(used==0||accepted==0){ free(used); free(accepted); return -1; }
 int64_t bypass=0;
 int64_t evaluations=0;
 for(int i=0;i<n;i++){
  int32_t lo=p_off[i];
  int32_t hi=p_off[i+1];
  int64_t wsum=0;
  int32_t acc_count=0;
  /* admission: tokens in source order, proposals in stored order */
  for(int32_t k=lo;k<hi;k++){
   int32_t ex=p_expert[k];
   if(used[ex]<cap[ex]){
    used[ex]++;
    accepted[k]=1;
    evaluations++;
    wsum+=(int64_t)p_weight[k];
    acc_count++;
   }else{
    accepted[k]=0;
   }
  }
  int64_t*orow=out+(int64_t)i*d;
  if(acc_count==0){
   const int32_t*xrow=x+(int64_t)i*d;
   for(int j=0;j<d;j++) orow[j]=(int64_t)xrow[j];
   den[i]=1;
   bypass++;
  }else{
   for(int j=0;j<d;j++) orow[j]=0;
   /* only genuinely admitted proposals contribute */
   for(int32_t k=lo;k<hi;k++){
    if(!accepted[k]) continue;
    int32_t ex=p_expert[k];
    int64_t w=(int64_t)p_weight[k];
    const int32_t*xrow=x+(int64_t)i*d;
    const int32_t*grow=gain+(int64_t)ex*d;
    const int32_t*brow=bias+(int64_t)ex*d;
    for(int j=0;j<d;j++){
     int64_t y=(int64_t)xrow[j]*grow[j]+brow[j];
     orow[j]+=w*y;
    }
   }
   den[i]=wsum;
  }
 }
 for(int a=0;a<e;a++) used_out[a]=(int64_t)used[a];
 stats_out[0]=bypass;
 stats_out[1]=evaluations;
 free(used);
 free(accepted);
 return 0;
}
