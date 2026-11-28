/* Opt-in Dory serial device schedule. Metadata controls all tensor/cache sizes.
 * Physical packed weights are shared by all virtual layers and request states.
 * Host readback is logits only (or explicit debug traces). No implicit fallback.
 */
#ifndef COLI_DORY_CUDA_RESIDENT_H
#define COLI_DORY_CUDA_RESIDENT_H
#include "dory_cuda_weights.h"
typedef struct DoryDeviceState {
    CcBuf *h, *input, *branch, *q, *k, *v, *gate, *up, *attn, *scores, *logits;
    CcBuf *keys[DORY_MAX_LAYERS*4], *values[DORY_MAX_LAYERS*4];
    CcBuf *alpha[DORY_MAX_LAYERS], *gs[DORY_MAX_LAYERS], *us[DORY_MAX_LAYERS], *qs[DORY_MAX_LAYERS];
    CcBuf *cs[2], *os;
    int cap[DORY_MAX_LAYERS*4], failed;
    size_t kv_bytes;
    int timing, batch_rows;
    CcDoryTiming timed;
} DoryDeviceState;

static void dory_device_free(DoryState *s) {
    DoryDeviceState *g=s->device;
    if (!g) return;
    cc_device(s->model->cuda_device);
    cc_finish();
    CcBuf *buf[]={g->h,g->input,g->branch,g->q,g->k,g->v,g->gate,g->up,g->attn,g->scores,g->logits,g->cs[0],g->cs[1],g->os};
    for (size_t i=0;i<sizeof buf/sizeof buf[0];i++) cc_free(buf[i]);
    for (int i=0;i<s->model->virtual_layers;i++) { cc_free(g->keys[i]); cc_free(g->values[i]); }
    for (int i=0;i<s->model->layers;i++) { cc_free(g->alpha[i]); cc_free(g->gs[i]); cc_free(g->us[i]); cc_free(g->qs[i]); }
    free(g); s->device=NULL;
}
static CcBuf *dory_device_upload(const float *x, int n) {
    CcBuf *b=cc_buf((size_t)n*4,CC_DEV);
    if (b && !cc_write(b,0,x,(size_t)n*4)) { cc_free(b); return NULL; }
    return b;
}
static int dory_device_weight(DoryModel *m, DoryWeight *w) {
    if (!w->t || w->gpu) return 0;
    int fmt=w->t->type==GQ_F32 ? 0 : 100+w->t->type;
    return coli_cuda_tensor_upload(&w->gpu,w->raw,NULL,fmt,(int)w->t->ne[0],(int)w->t->ne[1],m->cuda_device) ? 0 : -1;
}
/* Precision is a startup contract, not a dependency on the backend's current
 * small-row/tensor-core threshold. Last-loop execution is always serial;
 * embedding reads and the final output projection are not batched GEMMs. */
static int dory_device_precision_guard(DoryModel *m,int rows) {
    if(rows<=1 || m->last_loop)return 0;
    const char *strict=getenv("COLI_CUDA_F32T");
    if(strict && !strcmp(strict,"0"))return 0;
    for(int p=0;p<m->layers;p++) {
        const DoryLayer *l=&m->layer[p];
        const DoryWeight *w[]={&l->q,&l->k,&l->v,&l->gate,&l->out,&l->up,&l->down};
        for(int j=0;j<7;j++)
            if(w[j]->t && w[j]->t->type==GQ_F32)
                return dory_fail(m,"batched native-F32 resident matrices require startup COLI_CUDA_F32T=0; no fallback");
    }
    return 0;
}
static int dory_device_init(DoryState *s) {
    DoryModel *m=s->model;
    if (m->virtual_layers > DORY_MAX_LAYERS*4 || (size_t)s->capacity*m->hd > INT_MAX ||
        (m->embedding.t->type != GQ_F32 && m->d%16))
        return dory_fail(m,"resident CUDA geometry exceeds supported bounds");
    s->device=(DoryDeviceState *)calloc(1,sizeof *s->device);
    DoryDeviceState *g=s->device;
    if (!g || !cc_init(m->cuda_device)) return dory_fail(m,"resident CUDA state initialization failed");
    const char *timing=getenv("DORY_CUDA_TIMING");
    if(timing && strcmp(timing,"0")) {
        if(strcmp(timing,"1"))
            return dory_fail(m,"resident CUDA timing configuration unavailable/invalid");
        g->timing=1;
    }
    g->batch_rows=1;
    const char *batch=getenv("DORY_PREFILL_BATCH");
    if(batch) {
        char *end=NULL;long n=strtol(batch,&end,10);
        if(!*batch || *end || n<1 || n>128)return dory_fail(m,"DORY_PREFILL_BATCH must be 1..128");
        g->batch_rows=(int)n;
        if(g->batch_rows>s->capacity)g->batch_rows=s->capacity;
    }
    int rows=g->batch_rows;
    if(dory_device_precision_guard(m,rows))return -1;
    if(dory_device_prepare_weight_arena(m))return -1;
    if(g->timing && !cc_dory_timing_config(m->virtual_layers*(rows+24)+32))
        return dory_fail(m,"resident CUDA timing event pool unavailable");
    int q=m->nh*m->hd,k=m->nk*m->hd,wide=m->f>q?m->f:q;
    s->h=(float *)calloc((size_t)m->d,4); /* debug trace scratch only */
    s->logits=(float *)calloc((size_t)m->vocab,4);
    if (!s->h || !s->logits) return dory_fail(m,"resident CUDA host output allocation failed");
    #define DY_DEV(field,n) do { if ((size_t)(n)>SIZE_MAX/4 || !(g->field=cc_buf((size_t)(n)*4,CC_DEV))) \
        return dory_fail(m,"resident CUDA allocation failed: " #field); } while(0)
    DY_DEV(h,(size_t)rows*m->d); DY_DEV(input,(size_t)rows*m->d); DY_DEV(branch,(size_t)rows*m->d);
    DY_DEV(q,(size_t)rows*q); DY_DEV(k,(size_t)rows*k); DY_DEV(v,(size_t)rows*k);
    DY_DEV(gate,(size_t)rows*wide); DY_DEV(up,(size_t)rows*wide);
    DY_DEV(attn,(size_t)rows*q); DY_DEV(scores,(size_t)s->capacity*m->nh); DY_DEV(logits,m->vocab);
    for(int i=0;i<m->virtual_layers;i++) {
        int p=dory_physical(m,i),slot=dory_cache_slot(m,i);
        if(m->pattern[p]=='-' || g->keys[slot]) continue;
        int cap=m->pattern[p]=='S' && m->window<s->capacity ? m->window:s->capacity;
        g->cap[slot]=cap;
        DY_DEV(keys[slot],(size_t)cap*k); DY_DEV(values[slot],(size_t)cap*k);
        g->kv_bytes+=(size_t)cap*k*8;
    }
    #undef DY_DEV
    if(dory_device_weight(m,&m->embedding) || dory_device_weight(m,&m->output))
        return dory_fail(m,"resident CUDA embedding/output upload failed");
    for(int p=0;p<m->layers;p++) {
        DoryLayer *l=&m->layer[p];
        DoryWeight *w[]={&l->q,&l->k,&l->v,&l->gate,&l->out,&l->up,&l->down};
        for(int j=0;j<7;j++) if(dory_device_weight(m,w[j]))
            return dory_fail(m,"resident CUDA layer weight upload failed");
    }
    /* Small, immutable scales: preserve the reference's FP32 grouping exactly. */
    int n=wide>m->vocab?wide:m->vocab; if(n<m->d)n=m->d;
    float *tmp=(float *)malloc((size_t)n*4);
    if(!tmp) return dory_fail(m,"resident CUDA scale scratch allocation failed");
    int ok=cc_begin();
    for(int p=0;p<m->layers && ok;p++) {
        DoryLayer *l=&m->layer[p]; int f=m->pattern[p]=='-'?m->f:q;
        for(int j=0;j<m->d;j++)tmp[j]=fabsf(l->alpha[j]*(m->alpha_init/m->init_std));
        ok=(g->alpha[p]=dory_device_upload(tmp,m->d))!=NULL && cc_finish();
        for(int j=0;j<f;j++) {
            if(m->pattern[p]=='-') tmp[j]=sqrtf((float)m->d)*l->gate_scale[j];
            else { float a=l->gate_scale[j]*(sqrtf(m->gate_init)/m->init_std);tmp[j]=a*a; }
        }
        ok=ok && (g->gs[p]=dory_device_upload(tmp,f))!=NULL;
        /* write uses asynchronous H2D; drain before reusing this host scratch. */
        ok=ok && cc_finish();
        if(m->pattern[p]=='-') {
            for(int j=0;j<f;j++)tmp[j]=sqrtf((float)m->d)*l->up_scale[j];
            ok=ok && (g->us[p]=dory_device_upload(tmp,f))!=NULL && cc_finish();
        } else {
            for(int j=0;j<q;j++) {float a=l->qk_scale[j]*(sqrtf((float)m->hd)/m->init_std);tmp[j]=a*a;}
            ok=ok && (g->qs[p]=dory_device_upload(tmp,q))!=NULL && cc_finish();
        }
    }
    for(int j=0;j<m->vocab;j++)tmp[j]=m->output_scale[j]*(1.f/m->init_std);
    ok=ok && (g->os=dory_device_upload(tmp,m->vocab))!=NULL && cc_finish();
    free(tmp);
    size_t csn=(size_t)s->capacity*m->hd;
    float *cs=(float *)malloc(csn*4);
    if(!cs) return dory_fail(m,"resident CUDA RoPE scratch allocation failed");
    for(int profile=0;profile<2 && ok;profile++) {
        float step=powf(m->theta[profile],-2.f/m->hd);
        for(int pos=0;pos<s->capacity;pos++) {
            float angle=(float)pos;
            for(int j=0;j<m->hd/2;j++) {
                cs[(size_t)pos*m->hd+2*j]=cosf(angle); cs[(size_t)pos*m->hd+2*j+1]=sinf(angle);
                angle*=step;
            }
        }
        ok=(g->cs[profile]=dory_device_upload(cs,(int)csn))!=NULL && cc_finish();
    }
    free(cs);
    if(!ok || !cc_submit(1)) return dory_fail(m,"resident CUDA parameter upload failed");
    return 0;
}
static size_t dory_device_kv_bytes(const DoryState *s) { return s->device->kv_bytes; }
static int dory_device_norm(CcBuf *x,int rows,int width) {
    CcDoryNorm p={rows,width,width,width,0,0,1e-6f};
    return cc_dory_norm(x,x,&p);
}
static int dory_device_mm(DoryState *s,DoryWeight *w,CcBuf *out,CcBuf *in,int rows,size_t off) {
    if(!cc_matmul(w->gpu,in,off,out,0,rows))return 0;
    s->model->cuda_matvecs++;return 1;
}
static int dory_device_forward_rows(DoryState *s,const int *tokens,int rows,int need_logits) {
    DoryModel *m=s->model; DoryDeviceState *g=s->device;
    int d=m->d,q=m->nh*m->hd,k=m->nk*m->hd,pos=s->position,end=m->ni+m->nr*m->loops;
    if(rows<1 || rows>g->batch_rows || rows>s->capacity-pos ||
       (rows>1 && (m->last_loop || s->trace)))return dory_fail(m,"invalid resident row schedule");
    if(g->failed) return dory_fail(m,"resident CUDA state failed; recreate state");
    cc_device(m->cuda_device);
    #define DY_RUN(op) do {if(!(op))goto failed;}while(0)
    #define DY_STAGE(bucket,op) do {if(g->timing) DY_RUN(cc_dory_timing_mark(bucket)); DY_RUN(op);}while(0)
    DY_RUN(cc_begin());
    for(int r=0;r<rows;r++)DY_STAGE(CC_DT_EMBED,cc_dory_embedding(m->embedding.gpu,g->h,(size_t)r*d,tokens[r]));
    for(int i=0;i<m->virtual_layers;i++) {
        int p=dory_physical(m,i);DoryLayer *l=&m->layer[p];
        if(i==m->ni) DY_STAGE(CC_DT_COPY,cc_copy(g->input,0,g->h,0,(size_t)rows*d));
        if(i>=m->ni && i<end && (i-m->ni)%m->nr==0) {
            CcEw add={0};add.op=CC_EW_ADD;add.n=rows*d;
            DY_STAGE(CC_DT_POINT,cc_ew(g->h,g->h,g->input,NULL,NULL,&add));DY_STAGE(CC_DT_NORM,dory_device_norm(g->h,rows,d));
        }
        if(m->pattern[p]=='-') {
            DY_STAGE(CC_DT_MATRIX,dory_device_mm(s,&l->gate,g->gate,g->h,rows,0));DY_STAGE(CC_DT_MATRIX,dory_device_mm(s,&l->up,g->up,g->h,rows,0));
            CcDoryPoint pp={1,rows*m->f,m->f,0,0,0,0,0};
            DY_STAGE(CC_DT_POINT,cc_dory_point(g->gate,g->gate,g->up,g->gs[p],g->us[p],&pp));
            DY_STAGE(CC_DT_NORM,dory_device_norm(g->gate,rows,m->f));DY_STAGE(CC_DT_MATRIX,dory_device_mm(s,&l->down,g->branch,g->gate,rows,0));
        } else {
            DY_STAGE(CC_DT_MATRIX,dory_device_mm(s,&l->q,g->q,g->h,rows,0));DY_STAGE(CC_DT_MATRIX,dory_device_mm(s,&l->k,g->k,g->h,rows,0));
            DY_STAGE(CC_DT_MATRIX,dory_device_mm(s,&l->v,g->v,g->h,rows,0));DY_STAGE(CC_DT_MATRIX,dory_device_mm(s,&l->gate,g->gate,g->h,rows,0));
            CcRope rp={0};rp.nseg=rows*m->nh;rp.per_row=m->nh;rp.x_row=q;rp.x_seg=m->hd;rp.half_=m->hd/2;rp.cs_off=pos*m->hd;rp.cs_row=m->hd;
            DY_STAGE(CC_DT_ROPE,cc_rope(g->q,g->cs[m->profile[p]-1],&rp));rp.nseg=rows*m->nk;rp.per_row=m->nk;rp.x_row=k;
            DY_STAGE(CC_DT_ROPE,cc_rope(g->k,g->cs[m->profile[p]-1],&rp));
            DY_STAGE(CC_DT_NORM,dory_device_norm(g->q,rows*m->nh,m->hd));DY_STAGE(CC_DT_NORM,dory_device_norm(g->k,rows*m->nk,m->hd));
            CcDoryPoint pp={0,rows*q,q,0,0,0,0,0};
            DY_STAGE(CC_DT_POINT,cc_dory_point(g->q,g->q,NULL,g->qs[p],NULL,&pp));
            int slot=dory_cache_slot(m,i);
            /* A context shorter than the window uses full-context addressing. */
            int win=m->pattern[p]=='S' && m->window<s->capacity ? m->window:0;
            for(int r=0;r<rows;r++) {
                CcDoryAttention ap={m->nh,m->nk,m->hd,pos+r,g->cap[slot],win,(size_t)r*q,(size_t)r*k,(size_t)r*k,0,0,0,(size_t)r*q,sqrtf((float)m->hd)};
                DY_STAGE(CC_DT_ATTN,cc_dory_attention(g->q,g->k,g->v,g->keys[slot],g->values[slot],g->scores,g->attn,&ap));
            }
            pp.mode=2;
            DY_STAGE(CC_DT_POINT,cc_dory_point(g->attn,g->attn,g->gate,g->gs[p],NULL,&pp));
            DY_STAGE(CC_DT_NORM,dory_device_norm(g->attn,rows,q));DY_STAGE(CC_DT_MATRIX,dory_device_mm(s,&l->out,g->branch,g->attn,rows,0));
        }
        CcDoryResidual res={rows,d,d,0,0,0,0,1e-6f};
        DY_STAGE(CC_DT_RESIDUAL,cc_dory_residual(g->h,g->branch,g->alpha[p],g->h,&res));
        if(i>=m->ni && i<end && (i+1-m->ni)%m->nr==0)DY_STAGE(CC_DT_NORM,dory_device_norm(g->h,rows,d));
        if(s->trace) {DY_RUN(cc_read(g->h,0,s->h,(size_t)d*4));s->trace(s->h,d,i,s->trace_arg);}
    }
    if(need_logits) {
        DY_STAGE(CC_DT_MATRIX,dory_device_mm(s,&m->output,g->logits,g->h,1,(size_t)(rows-1)*d));
        CcDoryPoint pp={0,m->vocab,m->vocab,0,0,0,0,0};
        DY_STAGE(CC_DT_POINT,cc_dory_point(g->logits,g->logits,NULL,g->os,NULL,&pp));
    }
    if(rows>1)DY_STAGE(CC_DT_COPY,cc_copy(g->h,0,g->h,(size_t)(rows-1)*d,d));
    if(g->timing)DY_RUN(cc_dory_timing_mark(-1));
    DY_RUN(cc_submit(0));
    if(need_logits) {
        DY_RUN(cc_read(g->logits,0,s->logits,(size_t)m->vocab*4));
        for(int j=0;j<m->vocab;j++)if(!isfinite(s->logits[j]))goto failed;
    }
    if(g->timing) {
        CcDoryTiming measured={0};
        if(!need_logits)DY_RUN(cc_finish()); /* diagnostic-only extra wait on headless tokens */
        DY_RUN(cc_dory_timing_collect(&measured));
        for(int i=0;i<CC_DORY_TIMING_BUCKETS;i++) {
            g->timed.ms[i]+=measured.ms[i];g->timed.intervals[i]+=measured.intervals[i];
        }
    }
    s->position+=rows;return 0;
failed:
    g->failed=1;cc_finish();
    return dory_fail(m,"resident CUDA forward failed at position %d; no fallback",pos);
    #undef DY_RUN
    #undef DY_STAGE
}
static int dory_device_forward(DoryState *s,int token,int need_logits) {
    return dory_device_forward_rows(s,&token,1,need_logits);
}
#endif
