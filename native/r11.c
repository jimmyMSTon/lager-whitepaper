/* Portable C11 kernel. Compile with -ffp-contract=off. ARM dot product optional. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif
static int better(int64_t a,int64_t b,const double*s,const int64_t*t){
 return s[a]>s[b]||(s[a]==s[b]&&t[a]<t[b]);
}
static void down(int64_t*h,size_t k,size_t p,const double*s,const int64_t*t){
 while(2*p+1<k){size_t j=2*p+1;if(j+1<k&&better(h[j],h[j+1],s,t))j++;
 if(!better(h[p],h[j],s,t))break;int64_t a=h[p];h[p]=h[j];h[j]=a;p=j;}
}
/* Heap of worst selected item; output best-first. k is an execution batch. */
void prefix(const double*s,const int64_t*t,size_t n,size_t k,int64_t*out){
 if(k>n)k=n;if(!k)return;
 for(size_t i=0;i<k;i++)out[i]=(int64_t)i;
 for(size_t j=k/2;j>0;j--)down(out,k,j-1,s,t);
 for(size_t i=k;i<n;i++)if(better((int64_t)i,out[0],s,t)){out[0]=(int64_t)i;down(out,k,0,s,t);}
 for(size_t j=k;j>1;j--){int64_t z=out[0];out[0]=out[j-1];out[j-1]=z;down(out,j-1,0,s,t);}
}
/* One fused posting accumulation, same scalar double operations as R10. */
void postings(const int64_t*ids,const double*freq,const double*norm,size_t n,double w,double*s,double*m){
 for(size_t j=0;j<n;j++){int64_t i=ids[j];double f=freq[j];s[i]+=((w*2.2)*f)/(f+norm[i]);m[i]+=w;}
}
static int32_t dot8(const int8_t*a,const int8_t*q,size_t d){
 size_t j=0;int32_t s=0;
#if defined(__ARM_FEATURE_DOTPROD)
 int32x4_t s0=vdupq_n_s32(0),s1=s0,s2=s0,s3=s0;
 for(;j+64<=d;j+=64){
 s0=vdotq_s32(s0,vld1q_s8(a+j),vld1q_s8(q+j));s1=vdotq_s32(s1,vld1q_s8(a+j+16),vld1q_s8(q+j+16));
 s2=vdotq_s32(s2,vld1q_s8(a+j+32),vld1q_s8(q+j+32));s3=vdotq_s32(s3,vld1q_s8(a+j+48),vld1q_s8(q+j+48));}
 s=vaddvq_s32(vaddq_s32(vaddq_s32(s0,s1),vaddq_s32(s2,s3)));
#endif
 for(;j<d;j++)s+=(int32_t)a[j]*(int32_t)q[j];return s;
}
void upper8(const int8_t*x,const int8_t*q,const float*scale,const float*res,const float*yn,const int64_t*ids,size_t n,size_t d,double qs,double qnorm,double qr,double guard,double weight,double*out){
 for(size_t j=0;j<n;j++){
 int64_t i=ids?ids[j]:(int64_t)j;
 double hi=(double)dot8(x+i*d,q,d)*(double)scale[i]*qs+(double)res[i]*qnorm+(double)yn[i]*qr+guard;
 out[j]=weight*fmax(0.,hi);
 }
}
/* CSR reachability, using a per-query stamp array and BFS result buffer. */
size_t closure(const int64_t*off,const int64_t*edges,int64_t root,uint32_t*seen,uint32_t stamp,int64_t*out){
 size_t n=1;out[0]=root;seen[root]=stamp;
 for(size_t p=0;p<n;p++){int64_t i=out[p];for(int64_t j=off[i];j<off[i+1];j++){int64_t a=edges[j];if(seen[a]!=stamp){seen[a]=stamp;out[n++]=a;}}}
 return n;
}
static void lower_down(double*h,size_t n,size_t p){
 while(2*p+1<n){size_t j=2*p+1;if(j+1<n&&h[j+1]<h[j])j++;if(h[p]<=h[j])break;double z=h[p];h[p]=h[j];h[j]=z;p=j;}
}
/* Certified interval candidate generation for an explicit top-k request.
   No fixed candidate limit; output storage can hold the whole corpus. */
size_t filter8(const int8_t*x,const int8_t*q,const float*scale,const float*res,const float*yn,size_t n,size_t d,double qs,double qnorm,double qr,double guard,size_t k,int64_t*ids,double*highs){
 if(!k||k>n)return 0;double*h=malloc(k*sizeof(double));if(!h)return SIZE_MAX;
 size_t used=0,m=0;
 for(size_t i=0;i<n;i++){
  double approx=(double)dot8(x+i*d,q,d)*(double)scale[i]*qs,e=(double)res[i]*qnorm+(double)yn[i]*qr+guard,lo=approx-e,hi=approx+e;
  if(used<k){size_t j=used++;h[j]=lo;while(j&&h[(j-1)/2]>h[j]){size_t p=(j-1)/2;double z=h[p];h[p]=h[j];h[j]=z;j=p;}}
  else if(lo>h[0]){h[0]=lo;lower_down(h,k,0);}
  if(used<k||hi>=h[0]){ids[m]=(int64_t)i;highs[m++]=hi;}
 }
 size_t count=0;for(size_t j=0;j<m;j++)if(highs[j]>=h[0])ids[count++]=ids[j];free(h);return count;
}
