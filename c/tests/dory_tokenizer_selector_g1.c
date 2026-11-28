/* Standalone correctness-only G1. Strict tok_encode is never modified. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <ctype.h>
typedef struct {int a,b,index;} Hit;
static Hit ref_hits[8192],sel_hits[8192];
static int nr,ns,observing,nsp;
static const char *base,*spointers[4096];
static void reject(const char *s) {fprintf(stderr,"selector G1: %s\n",s);exit(2);}
static int reference_cmp(const void *a,const void *b,size_t n,const char *fn) {
    int r=memcmp(a,b,n);
    if(observing&&!strcmp(fn,"tok_encode")&&!r) {
        int k=0;while(k<nsp&&spointers[k]!=b)k++;
        if(k==nsp||nr==8192)reject("reference hit identity");
        int start=(int)((const char *)a-base);ref_hits[nr++]=(Hit){start,start+(int)n,k};
    }
    return r;
}
#define memcmp(a,b,n) reference_cmp((a),(b),(n),__func__)
#include "../tok.h"
#undef memcmp
static int fail_alloc,live_index,alloc_calls,free_calls;
static void *index_pointer;
static void *index_alloc(size_t n) {
    alloc_calls++;
    if(fail_alloc)return NULL;
    if(live_index)reject("overlapping index ownership");
    void *p=malloc(n);
    if(p) {live_index=1;index_pointer=p;}
    return p;
}
static void index_free(void *p) {
    if(!p)return;
    if(!live_index||p!=index_pointer)reject("index ownership/free");
    live_index=0;index_pointer=NULL;free_calls++;free(p);
}
static void selector_hit(int a,int b,int k) {
    if(ns==8192)reject("selector hit bound");
    sel_hits[ns++]=(Hit){a,b,k};
}
#define DORY_SELECTOR_ALLOC index_alloc
#define DORY_SELECTOR_FREE index_free
#define DORY_SELECTOR_HIT(a,b,k) selector_hit((a),(b),(k))
#include "dory_added_selector.h"

static void self_test(void) {
    Tok t={0};Special entries[]={{"ab",2,1},{"a",1,2},{"",0,3}};
    t.sp=entries;t.nsp=3;t.n_ids=4;DoryAddedSelector s={0};
    fail_alloc=1;
    if(dory_selector_init(&s,&t)!=-1||s.storage||s.owner||live_index)reject("allocation failure cleanup");
    fail_alloc=0;
    if(dory_selector_init(&s,&t)||!live_index)reject("successful ownership");
    DoryAddedSelector before=s;
    if(dory_selector_init(&s,&t)!=-1||memcmp(&s,&before,sizeof s))reject("live reinitialization");
    int output=123;Tok other=t;
    if(dory_selector_encode(&s,&other,"a",1,&output,1)!=-1||output!=123)reject("owner rejection");
    if(dory_selector_encode(&s,&t,"a",-1,&output,1)!=-1||
       dory_selector_encode(&s,&t,"a",1,&output,-1)!=-1||
       dory_selector_encode(&s,&t,NULL,1,&output,1)!=-1||
       dory_selector_encode(&s,&t,"a",1,NULL,1)!=-1||output!=123)reject("input rejection");
    if(dory_selector_encode(&s,&t,NULL,0,NULL,0)!=0)reject("empty null-buffer contract");
    t.nsp=2;
    if(dory_selector_encode(&s,&t,"a",1,&output,1)!=-1||output!=123)reject("metadata guard");
    t.nsp=3;dory_selector_dispose(&s);dory_selector_dispose(&s);
    if(live_index||s.owner||s.storage)reject("idempotent cleanup");
    for(int i=0;i<5;i++) {
        Special bad=entries[0];t.sp=&bad;t.nsp=1;
        if(i==0)bad.len=-1;
        if(i==1)bad.str=NULL;
        if(i==2)bad.id=4;
        if(i==3)t.nsp=-1;
        if(i==4)t.nsp=(1<<21)+1;
        int calls=alloc_calls;
        if(dory_selector_init(&s,&t)!=-1||s.storage||s.owner||live_index||alloc_calls!=calls)
            reject("invalid metadata before allocation");
    }
    puts("{\"kind\":\"self_test\",\"passed\":true,\"live_indices\":0}");
}
static uint32_t read_u32(const unsigned char **p,const unsigned char *end) {
    if(end-*p<4)reject("suite truncated");
    uint32_t n;memcpy(&n,*p,4);*p+=4;return n;
}
static void print_hits(Hit *h,int n) {
    putchar('[');for(int i=0;i<n;i++)printf("%s[%d,%d,%d]",i?",":"",h[i].a,h[i].b,h[i].index);putchar(']');
}
static void run_case(Tok *t,const char *text,int len,int ordinal) {
    DoryAddedSelector s={0};Tok before=*t;
    int ac=alloc_calls,fc=free_calls;
    if(dory_selector_init(&s,t)||alloc_calls!=ac+1)reject("single index initialization");
    size_t size=(257+(size_t)t->nsp)*sizeof(int);
    void *snapshot=malloc(size);
    if(!snapshot)reject("snapshot allocation");
    memcpy(snapshot,s.storage,size);
    int cap=len+64,*r=malloc(((size_t)cap+2)*4),*c=malloc(((size_t)cap+2)*4);
    if(!r||!c)reject("caller output allocation");
    for(int i=0;i<cap+2;i++)r[i]=c[i]=0x5a5a5a5a;
    nsp=t->nsp;for(int i=0;i<nsp;i++)spointers[i]=t->sp[i].str;
    nr=ns=0;base=text;observing=1;
    int full=tok_encode(t,text,len,r+1,cap);observing=0;
    int n=dory_selector_encode(&s,t,text,len,c+1,cap);
    if(n!=full||full<0||full>cap||nr!=ns||memcmp(ref_hits,sel_hits,(size_t)nr*sizeof(Hit)))
        reject("full count/exact hit trace");
    printf("{\"kind\":\"trace\",\"ordinal\":%d,\"index_bytes\":%zu,\"reference_hits\":",ordinal,size);
    print_hits(ref_hits,nr);printf(",\"selector_hits\":");print_hits(sel_hits,ns);puts("}");
    int limits[]={cap,0,full?full-1:0,full},seen[4],nseen=0;
    for(int j=0;j<4;j++) {
        int limit=limits[j],duplicate=0;
        for(int i=0;i<nseen;i++)if(seen[i]==limit)duplicate=1;
        if(duplicate)continue;
        seen[nseen++]=limit;
        if(j) {
            for(int i=0;i<cap+2;i++)r[i]=c[i]=0x5a5a5a5a;
            int rn=tok_encode(t,text,len,r+1,limit);ns=0;
            n=dory_selector_encode(&s,t,text,len,c+1,limit);
            if(rn!=n||rn!=(full<limit?full:limit))reject("capacity count");
        }
        if(memcmp(r+1,c+1,(size_t)n*4)||r[0]!=0x5a5a5a5a||c[0]!=0x5a5a5a5a)
            reject("complete IDs/head guard");
        for(int i=n+1;i<cap+2;i++)if(r[i]!=0x5a5a5a5a||c[i]!=0x5a5a5a5a)reject("unused tail guard");
        if(memcmp(snapshot,s.storage,size)||memcmp(&before,t,sizeof before)||alloc_calls!=ac+1)
            reject("immutable index/Tok/encode allocation");
        printf("{\"kind\":\"ids\",\"ordinal\":%d,\"capacity\":%d,\"ids\":[",ordinal,limit);
        for(int i=0;i<n;i++)printf("%s%d",i?",":"",r[i+1]);
        puts("],\"exact\":true,\"guards_ok\":true,\"index_unchanged\":true}");
    }
    dory_selector_dispose(&s);dory_selector_dispose(&s);
    if(live_index||free_calls!=fc+1)reject("case cleanup");
    free(snapshot);free(r);free(c);
}
int main(int argc,char **argv) {
    if(argc==2&&!strcmp(argv[1],"--self-test")) {self_test();return 0;}
    if(argc!=4||strcmp(argv[1],"--suite"))return 2;
    Tok t={0};tok_load(&t,argv[2]);
    if(t.nsp!=1000||!t.o200k||t.tekken!=2||t.nfc)reject("actual tokenizer dispatch");
    Special *original=t.sp;int original_nsp=t.nsp;
    long length;unsigned char *raw=(unsigned char *)tk_read_file(argv[3],&length);
    if(length<8||length>2097152||memcmp(raw,"DGS1",4))reject("suite bound/magic");
    const unsigned char *p=raw+4,*end=raw+length;
    uint32_t cases=read_u32(&p,end);if(cases>100)reject("case bound");
    for(uint32_t i=0;i<cases;i++) {
        uint32_t custom=read_u32(&p,end),len=read_u32(&p,end),entries=read_u32(&p,end);
        if(custom>1||len>8192||entries>4096||(!custom&&entries)||end-p<len)reject("case bounds");
        const char *text=(const char *)p;p+=len;
        Special *table=NULL;
        if(custom) {
            table=calloc(entries?entries:1,sizeof *table);if(!table)reject("fixture table allocation");
            for(uint32_t k=0;k<entries;k++) {
                uint32_t n=read_u32(&p,end),id=read_u32(&p,end);
                if(n>8192||end-p<n||id>=(uint32_t)t.n_ids)reject("fixture bounds");
                char *s=malloc((size_t)n+1);if(!s)reject("fixture string allocation");
                memcpy(s,p,n);s[n]=0;p+=n;table[k]=(Special){s,(int)n,(int)id};
            }
            t.sp=table;t.nsp=(int)entries;
        }
        run_case(&t,text,(int)len,(int)i);
        t.sp=original;t.nsp=original_nsp;
        if(custom) {for(uint32_t k=0;k<entries;k++)free(table[k].str);free(table);}
    }
    if(p!=end||live_index)reject("suite trailing bytes/ownership");
    puts("{\"kind\":\"end\",\"passed\":true,\"live_indices\":0}");
    free(raw);tok_free(&t);return 0;
}
