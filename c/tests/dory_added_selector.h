#ifndef DORY_ADDED_SELECTOR_TEST_H
#define DORY_ADDED_SELECTOR_TEST_H
/* Isolated G1 only. Borrowed Tok and all metadata must outlive this index.
 * No production include/dispatch references this file. */
#include "../tok.h"
#ifdef TOK_NFC
#error This isolated candidate is scoped to the qualified non-NFC build.
#endif
#ifndef DORY_SELECTOR_ALLOC
#define DORY_SELECTOR_ALLOC malloc
#endif
#ifndef DORY_SELECTOR_FREE
#define DORY_SELECTOR_FREE free
#endif
#ifndef DORY_SELECTOR_HIT
#define DORY_SELECTOR_HIT(a,b,k) ((void)0)
#endif
typedef struct {
    const Tok *owner;
    const Special *sp;
    int nsp;
    int *storage;
} DoryAddedSelector;

static int dory_selector_init(DoryAddedSelector *s,const Tok *t) {
    if(!s||!t||s->storage||s->owner||s->sp||s->nsp ||
       t->nsp<0||t->nsp>(1<<21)||(t->nsp&&!t->sp))return -1;
    for(int k=0;k<t->nsp;k++)
        if(t->sp[k].len<0 || (t->sp[k].len&&!t->sp[k].str) ||
           t->sp[k].id<0||t->sp[k].id>=t->n_ids)return -1;
    size_t words=257+(size_t)t->nsp;
    if(words>SIZE_MAX/sizeof(int))return -1;
    int *p=DORY_SELECTOR_ALLOC(words*sizeof(int));
    if(!p)return -1;
    memset(p,0,257*sizeof(int));
    for(int k=0;k<t->nsp;k++)if(t->sp[k].len)
        p[1+(unsigned char)t->sp[k].str[0]]++;
    for(int b=1;b<=256;b++)p[b]+=p[b-1];
    int cursor[256];memcpy(cursor,p,sizeof cursor);
    for(int k=0;k<t->nsp;k++)if(t->sp[k].len)
        p[257+cursor[(unsigned char)t->sp[k].str[0]]++]=k;
    /* Unused tail entries (empty Special strings) are initialized too. */
    for(int k=p[256];k<t->nsp;k++)p[257+k]=-1;
    *s=(DoryAddedSelector){t,t->sp,t->nsp,p};return 0;
}
static void dory_selector_dispose(DoryAddedSelector *s) {
    if(s) {DORY_SELECTOR_FREE(s->storage);memset(s,0,sizeof *s);}
}
static int dory_selector_encode(const DoryAddedSelector *s,Tok *t,
                                const char *text,int len,int *out,int max) {
    if(!s||!t||!s->storage||s->owner!=t||s->sp!=t->sp||s->nsp!=t->nsp ||
       len<0||max<0||(len&&!text)||(max&&!out))return -1;
    const unsigned char *p=(const unsigned char *)text;int no=0,i=0;
    while(i<len) {
        int hitpos=-1,hitlen=0,hitid=-1,hitindex=-1;
        for(int j=i;j<len&&hitpos<0;j++) {
            int byte=p[j];
            for(int v=s->storage[byte];v<s->storage[byte+1];v++) {
                int k=s->storage[257+v],sl=t->sp[k].len;
                if(sl>0&&sl<=len-j&&!memcmp(p+j,t->sp[k].str,(size_t)sl)) {
                    hitpos=j;hitlen=sl;hitid=t->sp[k].id;hitindex=k;break;
                }
            }
        }
        int end=hitpos<0?len:hitpos;
        if(end>i) {
            if(t->gpt2)pretok_chunk_gpt2(t,p,i,end,out,&no,max);
            else if(t->deepseek)pretok_chunk_deepseek(t,p,i,end,out,&no,max);
            else if(t->kimi)pretok_chunk_kimi(t,p,i,end,out,&no,max);
            else if(t->o200k)pretok_chunk_o200k(t,p,i,end,out,&no,max);
            else pretok_chunk(t,p,i,end,out,&no,max);
        }
        if(hitpos<0)break;
        DORY_SELECTOR_HIT(hitpos,hitpos+hitlen,hitindex);
        if(no<max)out[no++]=hitid;
        i=hitpos+hitlen;
    }
    return no;
}
#endif
