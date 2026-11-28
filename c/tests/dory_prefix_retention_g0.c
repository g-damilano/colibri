/* Actual prefix control flow with descriptor-only CPU "device" buffers.
 * No CUDA API,weights,inference,byte-copy parity or performance claim. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#define COLI_CUDA
#define DORY_MAX_LAYERS 512
#define CC_DEV 1
typedef struct {size_t bytes;int tracked;} CcBuf;
typedef struct {size_t dst,src,n;} CcRegion;
typedef struct {void *raw;} Weight;
typedef struct {
    int d,f,vocab,nh,nk,hd,ni,nr,no,loops,layers,virtual_layers;
    int window,max_context,last_loop,cuda_enabled,cuda_device,cuda_resident;
    float theta[2],init_std,alpha_init,gate_init;
    int profile[DORY_MAX_LAYERS];
    char pattern[DORY_MAX_LAYERS+1];
    Weight embedding,output;float *output_scale;
} DoryModel;
typedef struct {
    CcBuf *h,*keys[DORY_MAX_LAYERS],*values[DORY_MAX_LAYERS];
    int cap[DORY_MAX_LAYERS],batch_rows,failed;
} DoryDeviceState;
typedef struct {
    DoryModel *model;DoryDeviceState *device;struct DoryPrefix *prefix;
    int capacity,position,logits_position;void *trace;float *h,*logits;
} DoryState;
static size_t live_prefix,peak_prefix;static int tracking;
static void check(int ok) {if(!ok){fputs("retention G0 invariant\n",stderr);exit(2);}}
static CcBuf *cc_buf(size_t n,int kind) {
    (void)kind;CcBuf *b=malloc(sizeof *b);check(b!=NULL);
    *b=(CcBuf){n,tracking};if(tracking){live_prefix+=n;if(live_prefix>peak_prefix)peak_prefix=live_prefix;}return b;
}
static void cc_free(CcBuf *b) {if(b){if(b->tracked){check(live_prefix>=b->bytes);live_prefix-=b->bytes;}free(b);}}
static void cc_device(int d) {(void)d;}
static int cc_finish(void) {return 1;}
static int cc_begin(void) {return 1;}
static int cc_submit(int unused) {(void)unused;return 1;}
static int cc_copy(CcBuf *dst,size_t d,CcBuf *src,size_t s,size_t n) {
    return dst&&src&&(d+n)*4<=dst->bytes&&(s+n)*4<=src->bytes;
}
static int cc_copy_regions(CcBuf *dst,CcBuf *src,CcRegion *regions,int count) {
    for(int i=0;i<count;i++)if(!cc_copy(dst,regions[i].dst,src,regions[i].src,regions[i].n))return 0;
    return 1;
}
static int dory_fail(DoryModel *m,const char *s,...) {(void)m;fprintf(stderr,"%s\n",s);return -1;}
static void dory_prefix_invalidate(DoryState *s);
/* Generated verbatim from dory.h,hash-bound by the CPU driver. */
#include "mapping.private.h"
#include "../dory_prefix.h"

static void emit(DoryState *s,const char *stage) {
    size_t reserved=dory_prefix_device_bytes(s);int slots=0;
    if(s->prefix)for(int i=0;i<DORY_MAX_LAYERS;i++)if(s->prefix->allocated[i])slots++;
    check(reserved==live_prefix);
    printf("{\"cache\":\"%s\",\"capacity\":%d,\"stage\":\"%s\",\"valid\":%d,"
           "\"last_copy_ring_bytes\":%zu,\"reserved_device_payload_bytes\":%zu,"
           "\"ring_slots\":%d,\"mock_live_prefix_bytes\":%zu}\n",
           s->model->last_loop?"last_loop":"per_loop",s->capacity,stage,
           s->prefix?s->prefix->valid:0,s->prefix?s->prefix->snapshot_bytes:0,reserved,slots,live_prefix);
}
static int *read_ids(const char *path,int expected) {
    FILE *f=fopen(path,"rb");check(f!=NULL);int *ids=malloc((size_t)expected*4);check(ids!=NULL);
    check(fread(ids,4,(size_t)expected,f)==(size_t)expected&&fgetc(f)==EOF);fclose(f);return ids;
}
int main(int argc,char **argv) {
    if(argc!=7)return 2;
    DoryModel m={0};
    m.d=atoi(argv[1]);m.nk=atoi(argv[2]);m.hd=atoi(argv[3]);m.window=atoi(argv[4]);
    check(m.d==2560&&m.nk==4&&m.hd==256&&m.window==1024);
    m.vocab=131072;m.nh=16;m.ni=16;m.nr=40;m.no=16;m.loops=4;m.layers=72;m.virtual_layers=192;
    m.max_context=262144;
    for(int i=0;i<9;i++)memcpy(m.pattern+i*8,"S-S-S-*-",8);
    check(strlen(m.pattern)==72);
    int *short_ids=read_ids(argv[5],22),*long_ids=read_ids(argv[6],1047);
    int capacities[]={256,1024,2048,8192};
    for(int cache=0;cache<2;cache++)for(int ci=0;ci<4;ci++) {
        m.last_loop=cache;DoryDeviceState g={0};DoryState s={0};
        s.model=&m;s.device=&g;s.capacity=capacities[ci];g.batch_rows=8;
        s.h=calloc((size_t)m.d,4);s.logits=calloc((size_t)m.vocab,4);check(s.h&&s.logits);
        tracking=0;g.h=cc_buf((size_t)m.d*4,CC_DEV);
        for(int i=0;i<m.virtual_layers;i++) {
            int p=dory_physical(&m,i),slot=dory_cache_slot(&m,i);
            if(m.pattern[p]=='-'||g.keys[slot])continue;
            int cap=m.pattern[p]=='S'&&m.window<s.capacity?m.window:s.capacity;
            g.cap[slot]=cap;g.keys[slot]=cc_buf((size_t)cap*m.nk*m.hd*4,CC_DEV);
            g.values[slot]=cc_buf((size_t)cap*m.nk*m.hd*4,CC_DEV);
        }
        tracking=1;peak_prefix=0;
        s.position=s.logits_position=22;check(!dory_prefix_save(&s,short_ids,22));emit(&s,"short_save");
        int n=s.capacity-1<1047?s.capacity-1:1047;
        s.position=s.logits_position=n;check(!dory_prefix_save(&s,long_ids,n));emit(&s,"long_save");
        s.position=s.logits_position=22;check(!dory_prefix_save(&s,short_ids,22));emit(&s,"short_resave");
        dory_state_reset(&s);emit(&s,"reset_invalid");
        check(dory_prefix_prepare(&s,short_ids,22)==0);emit(&s,"prepare_miss");
        dory_prefix_free(&s);emit(&s,"prefix_free");check(!s.prefix&&!live_prefix);
        tracking=0;cc_free(g.h);
        for(int slot=0;slot<m.virtual_layers;slot++){cc_free(g.keys[slot]);cc_free(g.values[slot]);}
        free(s.h);free(s.logits);
    }
    free(short_ids);free(long_ids);return 0;
}
