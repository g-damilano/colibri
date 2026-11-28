/* Independent host/matrix-offload schedule versus opt-in resident schedule.
 * Debug reads here are test-only, not part of production token execution. */
#include <assert.h>
#include <stdio.h>
#include "../dory.h"

static double worst, squares, aa, bb, ab;
static size_t count;
static void compare(const float *a,const float *b,int n) {
    for(int j=0;j<n;j++) {
        double e=(double)a[j]-b[j]; assert(isfinite(e));
        if(fabs(e)>worst)worst=fabs(e);
        squares+=e*e;aa+=(double)a[j]*a[j];bb+=(double)b[j]*b[j];ab+=(double)a[j]*b[j];count++;
    }
    assert(worst<=.001);
    assert(sqrt(squares/count)<=.0001);
    assert(ab/sqrt(aa*bb)>=.99999999);
}
int main(int argc,char **argv) {
    if(argc!=2)return 2;
    for(int cache=0;cache<2;cache++)for(int loops=1;loops<=4;loops++) {
        DoryModel *m=(DoryModel *)calloc(1,sizeof *m);
        DoryState host={0},gpu={0},other={0};
        assert(m);
        if(dory_model_load(m,argv[1],loops,cache?"last_loop":"per_loop") || dory_cuda_enable(m,0)) {
            fprintf(stderr,"%s\n",m->err);return 1;
        }
        m->cuda_resident=0;assert(!dory_state_init(&host,m,7,1));
        m->cuda_resident=1;assert(cc_dory_resident_ready());
        assert(!dory_state_init(&gpu,m,7,1));assert(!dory_state_init(&other,m,7,3));
        worst=squares=aa=bb=ab=0;count=0;
        size_t logits_bytes=(size_t)m->vocab*4;
        float *save=(float *)malloc(logits_bytes);
        assert(save);
        CcStats before={0},after={0};
        for(int t=0;t<6;t++) {
            assert(!dory_forward(&host,t+1));
            cc_stats(&before);
            if(dory_forward(&gpu,t+1)) {fprintf(stderr,"%s\n",m->err);return 1;}
            cc_stats(&after);
            assert(after.bytes_up==before.bytes_up); /* ZERO per-token H2D activation/KV copies */
            assert(after.bytes_down-before.bytes_down==logits_bytes);
            compare(host.logits,gpu.logits,m->vocab);
            int a=0,b=0;
            for(int j=1;j<m->vocab;j++){if(host.logits[j]>host.logits[a])a=j;if(gpu.logits[j]>gpu.logits[b])b=j;}
            assert(a==b);
            assert(cc_read(gpu.device->h,0,gpu.h,(size_t)m->d*4));compare(host.h,gpu.h,m->d);
            assert(!dory_forward_logits(&other,t+1,t==5));
            assert(cc_finish()); /* test mixes legacy default-stream and resident-stream work */
            if(t==5)assert(!memcmp(gpu.logits,other.logits,logits_bytes));
        }
        memcpy(save,gpu.logits,logits_bytes);
        dory_state_reset(&gpu);
        for(int t=0;t<6;t++)assert(!dory_forward_logits(&gpu,t+1,t==5));
        assert(!memcmp(save,gpu.logits,logits_bytes));
        assert(!dory_forward(&gpu,1));
        assert(dory_forward(&gpu,1)!=0 && gpu.position==7);
        dory_state_reset(&gpu);
        assert(dory_forward(&gpu,m->vocab)!=0 && gpu.position==0);
        assert(!dory_forward(&gpu,3));
        dory_state_reset(&other);
        assert(!dory_forward(&other,3));assert(!memcmp(gpu.logits,other.logits,logits_bytes));
        printf("PASS resident depth=%d cache=%s max=%.9g rmse=%.9g cosine=%.12g top1=exact H2D/token=0 D2H/token=%zu kv=%zu reset/isolation/deferral/capacity=PASS\n",
               loops,cache?"last_loop":"per_loop",worst,sqrt(squares/count),ab/sqrt(aa*bb),logits_bytes,dory_state_kv_bytes(&gpu));
        fflush(stdout);
        free(save);dory_state_free(&host);dory_state_free(&gpu);dory_state_free(&other);dory_model_free(m);free(m);
    }
    return 0;
}
