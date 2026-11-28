/* Test-only precision-matched GPU linear reference; never included by engines.
 * Original embedding storage/decoding and resident FP32/FP64 state semantics
 * stay unchanged. Linear tensors expand once, not per virtual recurrence.
 */
#ifndef DORY_F32_REFERENCE_H
#define DORY_F32_REFERENCE_H
typedef struct {
    size_t linear_bytes, embedding_bytes, kv_bytes, state_bytes;
    size_t reserve_bytes, required_bytes, max_host_bytes;
    size_t free_before, total_device_bytes, free_after_upload, free_after_state;
    size_t free_after_warmup, free_after_roi;
    size_t uploaded_linear_bytes;
    int linear_tensors, batch_rows;
} DoryF32Reference;

static int dory_ref_add(DoryModel *m, size_t *total, size_t n) {
    if(n>SIZE_MAX-*total)return dory_fail(m,"F32 reference size overflow");
    *total+=n;return 0;
}
static int dory_ref_plan_weight(DoryModel *m,const DoryWeight *w,DoryF32Reference *p) {
    if(!w->t)return 0;
    uint64_t n=(uint64_t)w->t->ne[0]*(uint64_t)w->t->ne[1];
    if(n>SIZE_MAX/4)return dory_fail(m,"F32 reference tensor too large");
    size_t bytes=(size_t)n*4;
    if(dory_ref_add(m,&p->linear_bytes,bytes))return -1;
    if(bytes>p->max_host_bytes)p->max_host_bytes=bytes;
    p->linear_tensors++;return 0;
}
static int dory_f32_reference_plan(DoryModel *m,int context,int rows,DoryF32Reference *p) {
    memset(p,0,sizeof *p);
    if(context<1 || context>m->max_context || rows<1 || rows>128 ||
       m->virtual_layers<1 || m->virtual_layers>DORY_MAX_LAYERS*4 ||
       (uint64_t)context*m->hd>INT_MAX ||
       (m->embedding.t->type!=GQ_F32 && m->d%16))
        return dory_fail(m,"unsupported F32 reference state geometry");
    uint64_t q=(uint64_t)m->nh*m->hd,k=(uint64_t)m->nk*m->hd;
    if(q>INT_MAX || k>INT_MAX)return dory_fail(m,"F32 reference head geometry overflow");
    if(rows>context)rows=context;p->batch_rows=rows;
    int64_t rb=gq_row_bytes(m->embedding.t->type,m->d);
    if(rb<1 || (uint64_t)rb>SIZE_MAX-3)return dory_fail(m,"invalid F32 reference embedding stride");
    size_t padded=((size_t)rb+3)&~(size_t)3;
    if((size_t)m->vocab>SIZE_MAX/padded)return dory_fail(m,"F32 reference embedding too large");
    p->embedding_bytes=padded*(size_t)m->vocab;
    if(dory_ref_plan_weight(m,&m->output,p))return -1;
    for(int i=0;i<m->layers;i++) {
        DoryLayer *l=&m->layer[i];
        const DoryWeight *ws[]={&l->q,&l->k,&l->v,&l->gate,&l->out,&l->up,&l->down};
        for(int j=0;j<7;j++)if(dory_ref_plan_weight(m,ws[j],p))return -1;
    }
    int seen[DORY_MAX_LAYERS*4]={0};
    for(int i=0;i<m->virtual_layers;i++) {
        int physical=dory_physical(m,i),slot=dory_cache_slot(m,i);
        if(m->pattern[physical]=='-' || seen[slot])continue;
        seen[slot]=1;
        int cap=m->pattern[physical]=='S' && m->window<context?m->window:context;
        uint64_t n=(uint64_t)cap*k;
        if(n>SIZE_MAX/8)return dory_fail(m,"F32 reference KV too large");
        if(dory_ref_add(m,&p->kv_bytes,(size_t)n*8))return -1;
    }
    uint64_t wide=(uint64_t)m->f>q?(uint64_t)m->f:q;
    uint64_t floats=(uint64_t)rows*(3ULL*m->d+2*q+2*k+2*wide)+
        (uint64_t)context*m->nh+2ULL*m->vocab+2ULL*context*m->hd;
    for(int i=0;i<m->layers;i++)
        floats+=(uint64_t)m->d+2*(m->pattern[i]=='-'?(uint64_t)m->f:q);
    if(floats>SIZE_MAX/4)return dory_fail(m,"F32 reference state too large");
    p->state_bytes=(size_t)floats*4;
    p->reserve_bytes=(size_t)256*1024*1024; /* allocator/module/workspace headroom, not model geometry */
    if(dory_ref_add(m,&p->required_bytes,p->linear_bytes) ||
       dory_ref_add(m,&p->required_bytes,p->embedding_bytes) ||
       dory_ref_add(m,&p->required_bytes,p->kv_bytes) ||
       dory_ref_add(m,&p->required_bytes,p->state_bytes) ||
       dory_ref_add(m,&p->required_bytes,p->reserve_bytes))return -1;
    return 0;
}

#ifdef COLI_CUDA
static int dory_ref_check_remaining(DoryModel *m,DoryF32Reference *p) {
    size_t available=0,total=0;
    size_t outstanding=p->required_bytes-p->embedding_bytes-p->uploaded_linear_bytes;
    if(!coli_cuda_mem_info(m->cuda_device,&available,&total))
        return dory_fail(m,"F32 reference incremental memory query failed");
    if(available<outstanding)
        return dory_fail(m,"F32 reference insufficient VRAM after allocation overhead: need %zu free %zu; depth/context unchanged",
                         outstanding,available);
    return 0;
}
static int dory_ref_upload_weight(DoryModel *m,DoryWeight *w,float *scratch,DoryF32Reference *p) {
    if(!w->t)return 0;
    if(w->gpu)return dory_fail(m,"F32 reference requires fresh tensor slots");
    if(dory_ref_check_remaining(m,p))return -1;
    int in=(int)w->t->ne[0],out=(int)w->t->ne[1],bad=0;
    int64_t rb=gq_row_bytes(w->t->type,in);
    if(rb<1)return dory_fail(m,"F32 reference invalid matrix stride");
    #pragma omp parallel for reduction(|:bad) num_threads(8)
    for(int o=0;o<out;o++)
        bad|=gq_dequant_row(w->t->type,w->raw+(size_t)o*(size_t)rb,scratch+(size_t)o*in,in)!=0;
    if(bad || !coli_cuda_tensor_upload(&w->gpu,scratch,NULL,0,in,out,m->cuda_device))
        return dory_fail(m,"F32 reference matrix upload failed: %s; no fallback",w->t->name);
    p->uploaded_linear_bytes+=(size_t)in*(size_t)out*4;
    return 0;
}
static int dory_f32_reference_upload(DoryModel *m,DoryF32Reference *p) {
    if(m->cuda_weight_arena_requested)
        return dory_fail(m,"expanded F32 reference cannot use the packed weight arena");
    const char *tf32=getenv("COLI_CUDA_F32T");
    if(!m->cuda_resident || !tf32 || strcmp(tf32,"0"))
        return dory_fail(m,"F32 reference requires resident CUDA and COLI_CUDA_F32T=0");
    if(!coli_cuda_mem_info(m->cuda_device,&p->free_before,&p->total_device_bytes))
        return dory_fail(m,"F32 reference CUDA memory query failed");
    if(p->required_bytes>p->free_before)
        return dory_fail(m,"F32 reference insufficient VRAM: need %zu free %zu; depth/context unchanged",
                         p->required_bytes,p->free_before);
    if(m->embedding.gpu)return dory_fail(m,"F32 reference requires fresh embedding slot");
    float *scratch=(float *)malloc(p->max_host_bytes);
    if(!scratch)return dory_fail(m,"F32 reference host expansion allocation failed");
    int failed=dory_device_weight(m,&m->embedding) || dory_ref_upload_weight(m,&m->output,scratch,p);
    for(int i=0;i<m->layers && !failed;i++) {
        DoryLayer *l=&m->layer[i];
        DoryWeight *ws[]={&l->q,&l->k,&l->v,&l->gate,&l->out,&l->up,&l->down};
        for(int j=0;j<7 && !failed;j++)failed=dory_ref_upload_weight(m,ws[j],scratch,p)!=0;
    }
    free(scratch);
    if(!failed && !coli_cuda_mem_info(m->cuda_device,&p->free_after_upload,&p->total_device_bytes))
        return dory_fail(m,"F32 reference post-upload memory query failed");
    if(!failed && dory_ref_check_remaining(m,p))return -1;
    return failed?-1:0;
}
#endif
#endif
