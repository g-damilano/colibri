/* Prefix checkpoint replay versus fresh state. No counters or new CUDA DLL
 * required; both CPU and the existing resident backend are exercised. */
#include <assert.h>
#include <stdio.h>
#include "../dory.h"
static double worst;
static void close_logits(const float *a,const float *b,int n) {
    double sq=0,aa=0,bb=0,ab=0,mx=0;int ta=0,tb=0;
    for(int j=0;j<n;j++) {
        double e=(double)a[j]-b[j];assert(isfinite(e));
        mx=fmax(mx,fabs(e));sq+=e*e;aa+=(double)a[j]*a[j];bb+=(double)b[j]*b[j];ab+=(double)a[j]*b[j];
        if(a[j]>a[ta])ta=j;if(b[j]>b[tb])tb=j;
    }
    worst=fmax(worst,mx);
    assert(mx<=.001 && sqrt(sq/n)<=.0001 && ab/sqrt(aa*bb)>=.99999999 && ta==tb);
}
static void hidden(DoryState *s,float *out) {
#ifdef COLI_CUDA
    if(s->device){assert(cc_read(s->device->h,0,out,(size_t)s->model->d*4));return;}
#endif
    memcpy(out,s->h,(size_t)s->model->d*4);
}
int main(int argc,char **argv) {
    if(argc<2 || argc>4)return 2;
    int gpu=argc>=3 && !strcmp(argv[2],"--cuda"),long_window=argc==4 && !strcmp(argv[3],"--long-window");
    for(int cache=0;cache<2;cache++)for(int loops=long_window?4:1;loops<=4;loops++) {
        DoryModel *m=(DoryModel *)calloc(1,sizeof *m);DoryState a={0},b={0};
        assert(m && !dory_model_load(m,argv[1],loops,cache?"last_loop":"per_loop"));
        if(gpu)assert(!dory_cuda_enable(m,0) && m->cuda_resident);
        int n=long_window?m->window+1:5,cap=n+12;
        assert(!dory_state_init(&a,m,cap,1) && !dory_state_init(&b,m,cap,1));
        int *ids=(int *)malloc((size_t)(n+4)*sizeof(int));
        float *saved=(float *)malloc((size_t)m->vocab*4),*h=(float *)malloc((size_t)m->d*4),*actual=(float *)malloc((size_t)m->d*4);
        assert(ids && saved && h && actual);
        for(int j=0;j<n+4;j++)ids[j]=(j+1)%m->vocab;
        worst=0;
        assert(!dory_prefill(&a,ids,n) && !dory_prefix_save(&a,ids,n));
        memcpy(saved,a.logits,(size_t)m->vocab*4);hidden(&a,h);
        for(int j=0;j<4;j++)assert(!dory_forward(&a,(j+7)%m->vocab));
        uint64_t calls=m->cuda_matvecs;
        assert(dory_prefix_prepare(&a,ids,n)==n && a.position==n && a.logits_position==n);
        assert(m->cuda_matvecs==calls && !memcmp(saved,a.logits,(size_t)m->vocab*4));
        hidden(&a,actual);assert(!memcmp(h,actual,(size_t)m->d*4));
        assert(!dory_prefill(&b,ids,n));assert(!memcmp(a.logits,b.logits,(size_t)m->vocab*4));
        assert(!dory_forward(&a,3) && !dory_forward(&b,3));
        assert(!memcmp(a.logits,b.logits,(size_t)m->vocab*4));
        assert(dory_prefix_prepare(&a,ids,n+3)==n);
        assert(!dory_prefill(&a,ids+n,3) && !dory_prefix_save(&a,ids,n+3));
        dory_state_reset(&b);assert(!dory_prefill(&b,ids,n+3));
        close_logits(a.logits,b.logits,m->vocab);
        calls=m->cuda_matvecs;
        assert(dory_prefix_prepare(&a,ids,n+3)==n+3 && m->cuda_matvecs==calls);
        if(!long_window) {
            int bad[2]={1,m->vocab},position=a.position;
            assert(dory_prefix_prepare(&a,bad,2)!=0 && a.position==position && a.prefix->valid);
            /* A different state cannot access another state's checkpoint. */
            assert(dory_prefix_prepare(&b,ids,n+3)==0);
            /* Strict truncation is a miss, not an unsafe rewind. */
            assert(dory_prefix_prepare(&a,ids,n)==0 && !a.prefix->valid && a.position==0);
            assert(!dory_prefill(&a,ids,n) && !dory_prefix_save(&a,ids,n));
            int changed=ids[0];ids[0]=(changed+1)%m->vocab;
            assert(dory_prefix_prepare(&a,ids,n)==0);ids[0]=changed;
            assert(!dory_prefill(&a,ids,n) && !dory_prefix_save(&a,ids,n));
            float theta=m->theta[0];m->theta[0]=theta*1.01f;
            assert(dory_prefix_prepare(&a,ids,n)==0);m->theta[0]=theta;
            assert(!dory_prefill(&a,ids,n) && !dory_prefix_save(&a,ids,n));
            m->last_loop=!m->last_loop;
            assert(dory_prefix_prepare(&a,ids,n)==0);m->last_loop=!m->last_loop;
            assert(!dory_prefill(&a,ids,n) && !dory_prefix_save(&a,ids,n));
            a.capacity--;
            assert(dory_prefix_prepare(&a,ids,n)==0);a.capacity++;
            assert(!dory_prefill(&a,ids,n) && !dory_prefix_save(&a,ids,n));
            dory_state_reset(&a);assert(dory_prefix_prepare(&a,ids,n)==0);
            /* Headless prefixes cannot checkpoint stale logits. */
            assert(!dory_prefill_logits(&a,ids,n,0) && dory_prefix_save(&a,ids,n)!=0);
        }
        printf("PASS prefix loops=%d cache=%s cuda=%d prompt=%d window=%d snapshot_bytes=%zu worst=%.9g exact-replay/extension/decode/isolation/invalidation=PASS\n",
            loops,cache?"last_loop":"per_loop",gpu,n,m->window,a.prefix->snapshot_bytes,worst);
        fflush(stdout);
        free(ids);free(saved);free(h);free(actual);
        dory_state_free(&a);dory_state_free(&b);dory_model_free(m);free(m);
    }
    return 0;
}
