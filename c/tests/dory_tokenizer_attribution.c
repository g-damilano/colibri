/* Untimed observation only: actual tok.h,allocator ownership and comparison
 * requests. No cache/workspace candidate or timer/backend/model code. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <ctype.h>

typedef struct {
    const char *function; int line;
    size_t allocations,frees,requested,live,peak,largest,comparisons,comparison_bytes;
} Site;
typedef struct {void *p;size_t size;int site;} Live;
static Site sites[64];
static Live live[64];
static int active,nsite;
static size_t current,peak,allocations,frees,null_frees;
static void reject(const char *s) {fprintf(stderr,"attribution: %s\n",s);exit(2);}
static int site(const char *fn,int line) {
    for(int i=0;i<nsite;i++)if(sites[i].line==line&&!strcmp(sites[i].function,fn))return i;
    if(nsite==64)reject("site bound");
    sites[nsite].function=fn;sites[nsite].line=line;return nsite++;
}
static void *observe_malloc(size_t n,const char *fn,int line) {
    void *p=malloc(n);
    if(!active)return p;
    if(!p || n>1048576 || allocations>=100000)reject("allocation/budget");
    int s=site(fn,line),i=0;
    while(i<64&&live[i].p)i++;
    if(i==64)reject("live pointer bound");
    live[i]=(Live){p,n,s};
    Site *v=&sites[s];v->allocations++;v->requested+=n;v->live+=n;
    if(v->live>v->peak)v->peak=v->live;
    if(n>v->largest)v->largest=n;
    allocations++;current+=n;if(current>peak)peak=current;
    return p;
}
static void observe_free(void *p) {
    if(active) {
        if(!p)null_frees++;
        else {
            int i=0;while(i<64&&live[i].p!=p)i++;
            if(i==64)reject("unowned/double free");
            Site *v=&sites[live[i].site];v->frees++;v->live-=live[i].size;
            current-=live[i].size;frees++;live[i].p=NULL;
        }
    }
    free(p);
}
static void *observe_calloc(size_t n,size_t s) {
    if(active)reject("unexpected encode calloc");
    return calloc(n,s);
}
static void *observe_realloc(void *p,size_t n) {
    if(active)reject("unexpected encode realloc");
    return realloc(p,n);
}
static int observe_memcmp(const void *a,const void *b,size_t n,const char *fn,int line) {
    if(active) {
        Site *s=&sites[site(fn,line)];
        if(s->comparisons>=100000000)reject("comparison bound");
        s->comparisons++;s->comparison_bytes+=n;
    }
    return memcmp(a,b,n);
}
#define malloc(n) observe_malloc((n),__func__,__LINE__)
#define free(p) observe_free(p)
#define calloc(n,s) observe_calloc((n),(s))
#define realloc(p,n) observe_realloc((p),(n))
#define memcmp(a,b,n) observe_memcmp((a),(b),(n),__func__,__LINE__)
#include "../tok.h"
#undef malloc
#undef free
#undef calloc
#undef realloc
#undef memcmp
#ifdef TOK_NFC
#error This observer is scoped to the qualified Dory non-NFC build.
#endif

static void reset(void) {
    if(current)reject("live allocation at encode boundary");
    memset(sites,0,sizeof sites);memset(live,0,sizeof live);nsite=0;
    peak=allocations=frees=null_frees=0;
}
int main(int argc,char **argv) {
    if(argc==2&&!strcmp(argv[1],"--reject-unowned-free")) {
        void *p=malloc(8);active=1;observe_free(p);return 3;
    }
    if(argc==2&&!strcmp(argv[1],"--reject-live-boundary")) {
        active=1;(void)observe_malloc(8,"self",1);reset();return 3;
    }
    if(argc==2&&!strcmp(argv[1],"--reject-calloc")) {
        active=1;(void)observe_calloc(1,8);return 3;
    }
    if(argc==2&&!strcmp(argv[1],"--reject-realloc")) {
        active=1;(void)observe_realloc(NULL,8);return 3;
    }
    if(argc==2&&!strcmp(argv[1],"--ownership-self-test")) {
        reset();active=1;
        void *a=observe_malloc(8,"self",1),*b=observe_malloc(16,"self",2);
        observe_free(a);observe_free(b);observe_free(NULL);active=0;
        if(current || peak!=24 || allocations!=2 || frees!=2 || null_frees!=1)return 2;
        puts("ownership self-test passed");return 0;
    }
    if(argc<4 || argc>9)return 2;
    Tok tok={0};tok_load(&tok,argv[1]);
    printf("{\"kind\":\"profile\",\"nsp\":%d,\"rankbpe\":%d,\"ndig1\":%d,\"gpt2\":%d,"
           "\"deepseek\":%d,\"kimi\":%d,\"o200k\":%d,\"tekken\":%d,\"nfc\":%d}\n",
           tok.nsp,tok.rankbpe,tok.ndig1,tok.gpt2,tok.deepseek,tok.kimi,tok.o200k,tok.tekken,tok.nfc);
    for(int a=2;a<argc;a++) {
        long len;char *text=tk_read_file(argv[a],&len);
        if(len>8192)reject("input byte bound");
        int cap=(int)len+64;
        int *storage=malloc(((size_t)cap+2)*sizeof(int));
        if(!storage)reject("caller output allocation");
        for(int i=0;i<cap+2;i++)storage[i]=0x5a5a5a5a;
        Tok before=tok;
        reset();active=1;
        int n=tok_encode(&tok,text,(int)len,storage+1,cap);
        active=0;
        if(n<0 || n>cap || current || allocations!=frees ||
           memcmp(&before,&tok,sizeof tok) || storage[0]!=0x5a5a5a5a ||
           storage[cap+1]!=0x5a5a5a5a)reject("ownership/profile/guard");
        printf("{\"kind\":\"encode\",\"ordinal\":%d,\"input_bytes\":%ld,\"allocations\":%zu,"
               "\"frees\":%zu,\"null_frees\":%zu,\"peak_live_requested_bytes\":%zu,"
               "\"final_live_requested_bytes\":%zu,\"tok_struct_unchanged\":true,\"guards_ok\":true,"
               "\"sites\":[",a-2,len,allocations,frees,null_frees,peak,current);
        for(int i=0;i<nsite;i++) {
            Site *s=&sites[i];
            printf("%s{\"function\":\"%s\",\"line\":%d,\"allocations\":%zu,\"frees\":%zu,"
                   "\"requested_bytes\":%zu,\"peak_live_requested_bytes\":%zu,\"largest_request\":%zu,"
                   "\"memcmp_calls\":%zu,\"memcmp_requested_bytes\":%zu}",
                   i?",":"",s->function,s->line,s->allocations,s->frees,s->requested,s->peak,
                   s->largest,s->comparisons,s->comparison_bytes);
        }
        printf("],\"ids\":[");
        for(int i=0;i<n;i++)printf("%s%d",i?",":"",storage[i+1]);
        puts("]}");free(storage);free(text);
    }
    tok_free(&tok);return 0;
}
