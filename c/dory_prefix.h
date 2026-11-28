/* Single-owner, single-entry prefix checkpoint. Loaded model weights are
 * immutable for the lifetime of a state. Only full saved prefixes can match.
 * Global/history KV remains in-place; only overwritable GPU rings are copied.
 * No generated text, RNG state, weights or cross-state KV are reused.
 */
#ifndef COLI_DORY_PREFIX_H
#define COLI_DORY_PREFIX_H
typedef struct {
    const DoryModel *model;
    const void *device, *embedding, *output, *output_scale;
    int config[24], profile[DORY_MAX_LAYERS];
    float constants[5];
    char pattern[DORY_MAX_LAYERS+1];
} DoryPrefixKey;
typedef struct DoryPrefix {
    DoryPrefixKey key;
    int valid, dirty, n;
    int *tokens;
    float *h, *logits;
    size_t snapshot_bytes;
#ifdef COLI_CUDA
    CcBuf *hidden, *keys[DORY_MAX_LAYERS], *values[DORY_MAX_LAYERS];
    size_t allocated[DORY_MAX_LAYERS];
    int rows[DORY_MAX_LAYERS];
    CcRegion *regions;
#endif
} DoryPrefix;

static DoryPrefixKey dory_prefix_key(const DoryState *s) {
    const DoryModel *m=s->model;DoryPrefixKey k;
    memset(&k,0,sizeof k);
    k.model=m;k.embedding=m->embedding.raw;k.output=m->output.raw;k.output_scale=m->output_scale;
    int cfg[]={s->capacity,m->d,m->f,m->vocab,m->nh,m->nk,m->hd,m->ni,m->nr,m->no,m->loops,
        m->layers,m->virtual_layers,m->window,m->max_context,m->last_loop,m->cuda_enabled,m->cuda_device,m->cuda_resident};
    memcpy(k.config,cfg,sizeof cfg);
    k.constants[0]=m->theta[0];k.constants[1]=m->theta[1];k.constants[2]=m->init_std;
    k.constants[3]=m->alpha_init;k.constants[4]=m->gate_init;
    memcpy(k.profile,m->profile,sizeof k.profile);memcpy(k.pattern,m->pattern,sizeof k.pattern);
#ifdef COLI_CUDA
    k.device=s->device;if(s->device)k.config[19]=s->device->batch_rows;
#endif
    return k;
}
static int dory_prefix_key_equal(const DoryPrefixKey *a,const DoryPrefixKey *b) {
    return a->model==b->model && a->device==b->device && a->embedding==b->embedding &&
        a->output==b->output && a->output_scale==b->output_scale &&
        !memcmp(a->config,b->config,sizeof a->config) &&
        !memcmp(a->profile,b->profile,sizeof a->profile) &&
        !memcmp(a->constants,b->constants,sizeof a->constants) &&
        !memcmp(a->pattern,b->pattern,sizeof a->pattern);
}
static void dory_prefix_invalidate(DoryState *s) {
    if(s->prefix)s->prefix->valid=0;
}
static void dory_prefix_before_write(DoryState *s) {
    DoryPrefix *p=s->prefix;if(!p || !p->valid)return;
    DoryPrefixKey k=dory_prefix_key(s);
    if(s->position<p->n || !dory_prefix_key_equal(&k,&p->key))p->valid=0;
    else p->dirty=1;
}
static void dory_prefix_free(DoryState *s) {
    DoryPrefix *p=s->prefix;if(!p)return;
#ifdef COLI_CUDA
    if(p->hidden) {
        cc_device(s->model->cuda_device);cc_finish();cc_free(p->hidden);
        for(int i=0;i<DORY_MAX_LAYERS;i++) {
            if(p->keys[i])cc_free(p->keys[i]);if(p->values[i])cc_free(p->values[i]);
        }
    }
    free(p->regions);
#endif
    free(p->tokens);free(p->h);free(p->logits);free(p);s->prefix=NULL;
}
static int dory_prefix_allocate(DoryState *s) {
    if(s->prefix)return 0;
    DoryModel *m=s->model;
    s->prefix=(DoryPrefix *)calloc(1,sizeof *s->prefix);
    DoryPrefix *p=s->prefix;
    if(!p)return dory_fail(m,"prefix checkpoint allocation failed");
    p->tokens=(int *)malloc((size_t)s->capacity*sizeof(int));
    p->h=(float *)malloc((size_t)m->d*4);
    p->logits=(float *)malloc((size_t)m->vocab*4);
    if(!p->tokens || !p->h || !p->logits) {
        dory_prefix_free(s);return dory_fail(m,"prefix checkpoint host allocation failed");
    }
#ifdef COLI_CUDA
    if(s->device) {
        cc_device(m->cuda_device);
        p->hidden=cc_buf((size_t)m->d*4,CC_DEV);
        p->regions=(CcRegion *)malloc((size_t)m->nk*sizeof(CcRegion));
        if(!p->hidden || !p->regions) {
            dory_prefix_free(s);return dory_fail(m,"prefix checkpoint device allocation failed");
        }
    }
#endif
    return 0;
}
static size_t dory_prefix_device_bytes(const DoryState *s) {
#ifdef COLI_CUDA
    if(s->prefix && s->prefix->hidden) {
        size_t bytes=(size_t)s->model->d*4;
        for(int i=0;i<DORY_MAX_LAYERS;i++)bytes+=s->prefix->allocated[i]*2;
        return bytes;
    }
#endif
    return 0;
}
#ifdef COLI_CUDA
static int dory_prefix_ring_copy(DoryState *s,int slot,int restore) {
    DoryPrefix *p=s->prefix;DoryDeviceState *g=s->device;DoryModel *m=s->model;
    int rows=p->rows[slot],cap=g->cap[slot];
    for(int h=0;h<m->nk;h++) {
        size_t live=(size_t)h*cap*m->hd,snap=(size_t)h*rows*m->hd;
        p->regions[h].dst=restore?live:snap;p->regions[h].src=restore?snap:live;
        p->regions[h].n=(size_t)rows*m->hd;
    }
    return restore?
        cc_copy_regions(g->keys[slot],p->keys[slot],p->regions,m->nk) &&
        cc_copy_regions(g->values[slot],p->values[slot],p->regions,m->nk):
        cc_copy_regions(p->keys[slot],g->keys[slot],p->regions,m->nk) &&
        cc_copy_regions(p->values[slot],g->values[slot],p->regions,m->nk);
}
#endif
static int dory_prefix_save(DoryState *s,const int *tokens,int n) {
    DoryModel *m=s->model;
    if(!tokens || n<1 || n!=s->position || s->logits_position!=n)
        return dory_fail(m,"prefix save requires complete prompt logits at current position");
    for(int i=0;i<n;i++)if(tokens[i]<0 || tokens[i]>=m->vocab)return dory_fail(m,"invalid prefix token");
    if(s->trace) {dory_prefix_invalidate(s);return 0;}
    if(dory_prefix_allocate(s))return -1;
    DoryPrefix *p=s->prefix;p->valid=0;
#ifdef COLI_CUDA
    if(s->device) {
        DoryDeviceState *g=s->device;
        if(g->failed)return dory_fail(m,"cannot checkpoint failed device state");
        cc_device(m->cuda_device);p->snapshot_bytes=0;memset(p->rows,0,sizeof p->rows);
        for(int i=0;i<m->virtual_layers;i++) {
            int physical=dory_physical(m,i),slot=dory_cache_slot(m,i);
            if(m->pattern[physical]!='S' || g->cap[slot]>=s->capacity)continue;
            int rows=n<g->cap[slot]?n:g->cap[slot];
            size_t bytes=(size_t)rows*m->nk*m->hd*4;
            if(p->allocated[slot]<bytes) {
                size_t full=(size_t)g->cap[slot]*m->nk*m->hd*4;
                size_t reserve=p->allocated[slot]?p->allocated[slot]:bytes;
                while(reserve<bytes)reserve=reserve>full/2?full:reserve*2;
                if(!cc_finish())return dory_fail(m,"prefix checkpoint resize wait failed");
                cc_free(p->keys[slot]);cc_free(p->values[slot]);
                p->keys[slot]=cc_buf(reserve,CC_DEV);p->values[slot]=cc_buf(reserve,CC_DEV);
                if(!p->keys[slot] || !p->values[slot])return dory_fail(m,"prefix ring checkpoint allocation failed");
                p->allocated[slot]=reserve;
            }
            p->rows[slot]=rows;
        }
        if(!cc_begin() || !cc_copy(p->hidden,0,g->h,0,m->d))return dory_fail(m,"prefix hidden snapshot failed");
        /* Slots may be aliased across recurrent loops: copy each only once. */
        for(int slot=0;slot<m->virtual_layers;slot++)if(p->rows[slot]) {
            if(!dory_prefix_ring_copy(s,slot,0))return dory_fail(m,"prefix ring snapshot failed");
            p->snapshot_bytes+=(size_t)p->rows[slot]*m->nk*m->hd*8;
        }
        if(!cc_submit(0))return dory_fail(m,"prefix snapshot submit failed");
    }
#endif
    memcpy(p->tokens,tokens,(size_t)n*sizeof(int));memcpy(p->h,s->h,(size_t)m->d*4);
    memcpy(p->logits,s->logits,(size_t)m->vocab*4);
    p->key=dory_prefix_key(s);p->n=n;p->dirty=0;p->valid=1;return 0;
}
/* Return reused token count; -1 means invalid input/device error, not a miss.
 * On miss, invalidate and reset. Prefixes/strict truncations shorter than the
 * checkpoint are conservative misses, never unsafe ring rewinds. */
static int dory_prefix_prepare(DoryState *s,const int *tokens,int n) {
    DoryModel *m=s->model;DoryPrefix *p=s->prefix;
    if(!tokens || n<1 || n>s->capacity)return dory_fail(m,"invalid prefix request span");
    for(int i=0;i<n;i++)if(tokens[i]<0 || tokens[i]>=m->vocab)return dory_fail(m,"invalid prefix request token");
    DoryPrefixKey k=dory_prefix_key(s);
    if(!p || !p->valid || s->trace || n<p->n || s->position<p->n ||
       !dory_prefix_key_equal(&k,&p->key) || memcmp(tokens,p->tokens,(size_t)p->n*sizeof(int))) {
        dory_state_reset(s);return 0;
    }
#ifdef COLI_CUDA
    if(s->device) {
        DoryDeviceState *g=s->device;
        if(g->failed) {p->valid=0;return dory_fail(m,"cannot restore failed device state");}
        if(p->dirty) {
            cc_device(m->cuda_device);
            if(!cc_begin() || !cc_copy(g->h,0,p->hidden,0,m->d))goto failed;
            for(int slot=0;slot<m->virtual_layers;slot++)
                if(p->rows[slot] && !dory_prefix_ring_copy(s,slot,1))goto failed;
            if(!cc_submit(0))goto failed;
        }
    }
#endif
    memcpy(s->h,p->h,(size_t)m->d*4);memcpy(s->logits,p->logits,(size_t)m->vocab*4);
    s->position=p->n;s->logits_position=p->n;p->dirty=0;return p->n;
#ifdef COLI_CUDA
failed:
    p->valid=0;s->device->failed=1;
    return dory_fail(m,"prefix device restore failed; no fallback");
#endif
}
#endif
