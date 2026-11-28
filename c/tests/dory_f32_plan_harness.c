/* CPU-only budget checks against parameterized metadata fixtures. */
#include <assert.h>
#include <stdio.h>
#include "../dory.h"
#include "../tools/dory_f32_reference.h"

int main(int argc,char **argv) {
    if(argc!=2)return 2;
    int cases=0;
    for(int cache=0;cache<2;cache++)for(int loops=1;loops<=4;loops++) {
        DoryModel *m=(DoryModel *)calloc(1,sizeof *m);
        assert(m && !dory_model_load(m,argv[1],loops,cache?"last_loop":"per_loop"));
        for(int context=1;context<=18;context+=context==1?2:15)
        for(int batch=1;batch<=128;batch=batch==1?8:128) {
            DoryF32Reference p;
            assert(!dory_f32_reference_plan(m,context,batch,&p));
            int rows=batch<context?batch:context;
            size_t kv=(size_t)(2*(context<2?context:2)+(cache?1:loops)*context)*64;
            assert(p.linear_tensors==25 && p.linear_bytes==11776 && p.embedding_bytes==1024);
            assert(p.max_host_bytes==1024 && p.batch_rows==rows);
            assert(p.kv_bytes==kv && p.state_bytes==(size_t)(104*rows+18*context+304)*4);
            assert(p.required_bytes==12800+kv+p.state_bytes+p.reserve_bytes);
            assert(!m->cuda_enabled);cases++;
            if(batch==128)break;
        }
        DoryF32Reference p;
        assert(dory_f32_reference_plan(m,0,8,&p)!=0);
        assert(dory_f32_reference_plan(m,2049,8,&p)!=0);
        assert(dory_f32_reference_plan(m,18,0,&p)!=0);
        assert(dory_f32_reference_plan(m,18,129,&p)!=0);
        dory_model_free(m);free(m);
    }
    printf("PASS F32 reference metadata budgets cases=%d depth/cache/rows/capacity/guards; no GPU allocations\n",cases);
    return 0;
}
