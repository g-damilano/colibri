/* Serial resident versus layer-major prefill, including existing-prefix KV and
 * subsequent decode. last_loop must retain token-major ordering explicitly. */
#include <assert.h>
#include <stdio.h>
#include "../dory.h"
static void close_vectors(const float *a,const float *b,int n) {
    double sq=0,aa=0,bb=0,ab=0,mx=0;
    int ta=0,tb=0;
    for(int j=0;j<n;j++) {
        double e=(double)a[j]-b[j];assert(isfinite(e));
        mx=fmax(mx,fabs(e));sq+=e*e;aa+=(double)a[j]*a[j];bb+=(double)b[j]*b[j];ab+=(double)a[j]*b[j];
        if(a[j]>a[ta])ta=j;if(b[j]>b[tb])tb=j;
    }
    assert(mx<=.001 && sqrt(sq/n)<=.0001 && ab/sqrt(aa*bb)>=.99999999 && ta==tb);
}
int main(int argc,char **argv) {
    if(argc!=2 && argc!=3)return 2;
    for(int cache=0;cache<2;cache++)for(int loops=1;loops<=4;loops++) {
        DoryModel *m=(DoryModel *)calloc(1,sizeof *m);DoryState a={0},b={0};
        assert(m && !dory_model_load(m,argv[1],loops,cache?"last_loop":"per_loop"));
        assert(!dory_cuda_enable(m,0) && m->cuda_resident);
        assert(!dory_state_init(&a,m,18,1) && !dory_state_init(&b,m,18,1));
        int tokens[14];for(int j=0;j<14;j++)tokens[j]=(j+1)%m->vocab;
        assert(!dory_forward(&a,2) && !dory_forward(&b,2)); /* nonzero prefix */
        uint64_t start=m->cuda_matvecs;
        for(int j=0;j<14;j++)assert(!dory_forward_logits(&a,tokens[j],j==13));
        uint64_t serial=m->cuda_matvecs-start;start=m->cuda_matvecs;
        assert(!dory_prefill(&b,tokens,14));
        uint64_t batch=m->cuda_matvecs-start;
        assert(a.position==b.position && b.position==15);
        close_vectors(a.logits,b.logits,m->vocab);
        if(argc==3) {
            char name[1024];snprintf(name,sizeof name,"%s/prefill-%d-%s.f32",argv[2],loops,cache?"last_loop":"per_loop");
            FILE *f=fopen(name,"wb");assert(f);
            assert(fwrite(b.logits,4,(size_t)m->vocab,f)==(size_t)m->vocab && !fclose(f));
        }
        assert(cache?batch==serial:batch<serial);
        assert(cc_read(a.device->h,0,a.h,(size_t)m->d*4) && cc_read(b.device->h,0,b.h,(size_t)m->d*4));
        close_vectors(a.h,b.h,m->d);
        assert(!dory_forward(&a,3) && !dory_forward(&b,3));close_vectors(a.logits,b.logits,m->vocab);
        int invalid[]={1,m->vocab};int before=b.position;
        assert(dory_prefill(&b,invalid,2)!=0 && b.position==before);
        assert(dory_prefill(&b,tokens,3)!=0 && b.position==before);
        dory_state_reset(&a);dory_state_reset(&b);
        for(int j=0;j<9;j++)assert(!dory_forward_logits(&a,tokens[j],j==8));
        assert(!dory_prefill(&b,tokens,9));close_vectors(a.logits,b.logits,m->vocab);
        printf("PASS prefill loops=%d cache=%s serial_matrix_calls=%llu prefill_matrix_calls=%llu existing-prefix/reset/decode/guards=PASS\n",
               loops,cache?"last_loop":"per_loop",(unsigned long long)serial,(unsigned long long)batch);
        fflush(stdout);dory_state_free(&a);dory_state_free(&b);dory_model_free(m);free(m);
    }
    return 0;
}
