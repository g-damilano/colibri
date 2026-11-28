/* Opt-in Dory serial device schedule. Metadata controls all tensor/cache sizes.
 * Physical packed weights are shared by all virtual layers and request states.
 * Host readback is logits only (or explicit debug traces). No implicit fallback.
 */
#ifndef COLI_DORY_CUDA_RESIDENT_H
#define COLI_DORY_CUDA_RESIDENT_H
typedef struct DoryDeviceState {
    CcBuf *h, *input, *branch, *q, *k, *v, *gate, *up, *attn, *scores, *logits;
    CcBuf *keys[DORY_MAX_LAYERS*4], *values[DORY_MAX_LAYERS*4];
    CcBuf *alpha[DORY_MAX_LAYERS], *gs[DORY_MAX_LAYERS], *us[DORY_MAX_LAYERS], *qs[DORY_MAX_LAYERS];
    CcBuf *cs[2], *os;
    int cap[DORY_MAX_LAYERS*4], failed;
    size_t kv_bytes;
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
static int dory_device_init(DoryState *s) {
    DoryModel *m=s->model;
    if (m->virtual_layers > DORY_MAX_LAYERS*4 || (size_t)s->capacity*m->hd > INT_MAX ||
        (m->embedding.t->type != GQ_F32 && m->d%16))
        return dory_fail(m,"resident CUDA geometry exceeds supported bounds");
    s->device=(DoryDeviceState *)calloc(1,sizeof *s->device);
    DoryDeviceState *g=s->device;
    if (!g || !cc_init(m->cuda_device)) return dory_fail(m,"resident CUDA state initialization failed");
    int q=m->nh*m->hd,k=m->nk*m->hd,wide=m->f>q?m->f:q;
    s->h=(float *)calloc((size_t)m->d,4); /* debug trace scratch only */
    s->logits=(float *)calloc((size_t)m->vocab,4);
    if (!s->h || !s->logits) return dory_fail(m,"resident CUDA host output allocation failed");
    #define DY_DEV(field,n) do { if ((size_t)(n)>SIZE_MAX/4 || !(g->field=cc_buf((size_t)(n)*4,CC_DEV))) \
        return dory_fail(m,"resident CUDA allocation failed: " #field); } while(0)
    DY_DEV(h,m->d); DY_DEV(input,m->d); DY_DEV(branch,m->d);
    DY_DEV(q,q); DY_DEV(k,k); DY_DEV(v,k); DY_DEV(gate,wide); DY_DEV(up,wide);
    DY_DEV(attn,q); DY_DEV(scores,(size_t)s->capacity*m->nh); DY_DEV(logits,m->vocab);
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
static int dory_device_mm(DoryState *s,DoryWeight *w,CcBuf *out,CcBuf *in) {
    if(!cc_matmul(w->gpu,in,0,out,0,1))return 0;
    s->model->cuda_matvecs++;return 1;
}
static int dory_device_forward(DoryState *s,int token,int need_logits) {
    DoryModel *m=s->model; DoryDeviceState *g=s->device;
    int d=m->d,q=m->nh*m->hd,pos=s->position,end=m->ni+m->nr*m->loops;
    if(g->failed) return dory_fail(m,"resident CUDA state failed; recreate state");
    cc_device(m->cuda_device);
    #define DY_RUN(op) do {if(!(op))goto failed;}while(0)
    DY_RUN(cc_begin()); DY_RUN(cc_dory_embedding(m->embedding.gpu,g->h,0,token));
    for(int i=0;i<m->virtual_layers;i++) {
        int p=dory_physical(m,i);DoryLayer *l=&m->layer[p];
        if(i==m->ni) DY_RUN(cc_copy(g->input,0,g->h,0,d));
        if(i>=m->ni && i<end && (i-m->ni)%m->nr==0) {
            CcEw add={0};add.op=CC_EW_ADD;add.n=d;
            DY_RUN(cc_ew(g->h,g->h,g->input,NULL,NULL,&add));DY_RUN(dory_device_norm(g->h,1,d));
        }
        if(m->pattern[p]=='-') {
            DY_RUN(dory_device_mm(s,&l->gate,g->gate,g->h));DY_RUN(dory_device_mm(s,&l->up,g->up,g->h));
            CcDoryPoint pp={1,m->f,m->f,0,0,0,0,0};
            DY_RUN(cc_dory_point(g->gate,g->gate,g->up,g->gs[p],g->us[p],&pp));
            DY_RUN(dory_device_norm(g->gate,1,m->f));DY_RUN(dory_device_mm(s,&l->down,g->branch,g->gate));
        } else {
            DY_RUN(dory_device_mm(s,&l->q,g->q,g->h));DY_RUN(dory_device_mm(s,&l->k,g->k,g->h));
            DY_RUN(dory_device_mm(s,&l->v,g->v,g->h));DY_RUN(dory_device_mm(s,&l->gate,g->gate,g->h));
            CcRope rp={0};rp.nseg=rp.per_row=m->nh;rp.x_seg=m->hd;rp.half_=m->hd/2;rp.cs_off=pos*m->hd;
            DY_RUN(cc_rope(g->q,g->cs[m->profile[p]-1],&rp));rp.nseg=rp.per_row=m->nk;
            DY_RUN(cc_rope(g->k,g->cs[m->profile[p]-1],&rp));
            DY_RUN(dory_device_norm(g->q,m->nh,m->hd));DY_RUN(dory_device_norm(g->k,m->nk,m->hd));
            CcDoryPoint pp={0,q,q,0,0,0,0,0};
            DY_RUN(cc_dory_point(g->q,g->q,NULL,g->qs[p],NULL,&pp));
            int slot=dory_cache_slot(m,i);
            /* A context shorter than the window uses full-context addressing. */
            int win=m->pattern[p]=='S' && m->window<s->capacity ? m->window:0;
            CcDoryAttention ap={m->nh,m->nk,m->hd,pos,g->cap[slot],win,0,0,0,0,0,0,0,sqrtf((float)m->hd)};
            DY_RUN(cc_dory_attention(g->q,g->k,g->v,g->keys[slot],g->values[slot],g->scores,g->attn,&ap));
            pp.mode=2;
            DY_RUN(cc_dory_point(g->attn,g->attn,g->gate,g->gs[p],NULL,&pp));
            DY_RUN(dory_device_norm(g->attn,1,q));DY_RUN(dory_device_mm(s,&l->out,g->branch,g->attn));
        }
        CcDoryResidual res={1,d,d,0,0,0,0,1e-6f};
        DY_RUN(cc_dory_residual(g->h,g->branch,g->alpha[p],g->h,&res));
        if(i>=m->ni && i<end && (i+1-m->ni)%m->nr==0)DY_RUN(dory_device_norm(g->h,1,d));
        if(s->trace) {DY_RUN(cc_read(g->h,0,s->h,(size_t)d*4));s->trace(s->h,d,i,s->trace_arg);}
    }
    if(need_logits) {
        DY_RUN(dory_device_mm(s,&m->output,g->logits,g->h));
        CcDoryPoint pp={0,m->vocab,m->vocab,0,0,0,0,0};
        DY_RUN(cc_dory_point(g->logits,g->logits,NULL,g->os,NULL,&pp));
    }
    DY_RUN(cc_submit(0));
    if(need_logits) {
        DY_RUN(cc_read(g->logits,0,s->logits,(size_t)m->vocab*4));
        for(int j=0;j<m->vocab;j++)if(!isfinite(s->logits[j]))goto failed;
    }
    s->position++;return 0;
failed:
    g->failed=1;cc_finish();
    return dory_fail(m,"resident CUDA forward failed at position %d; no fallback",pos);
    #undef DY_RUN
}
#endif
