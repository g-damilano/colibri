/* Untimed G0 observer and externally scheduled span replay,not a native
 * first-byte matcher candidate. tok.h remains unchanged. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <ctype.h>
typedef struct {int a,b,index;} Hit;
static Hit hits[8192];
static int nhits,observing,table_count;
static const char *input_base,*table_strings[4096];
static size_t comparisons;
static void reject(const char *s) {fprintf(stderr,"match model: %s\n",s);exit(2);}
static int observe_cmp(const void *a,const void *b,size_t n,const char *function) {
    int value=memcmp(a,b,n);
    if(observing&&!strcmp(function,"tok_encode")) {
        if(++comparisons>100000000)reject("comparison bound");
        if(!value) {
            int k=0;while(k<table_count&&table_strings[k]!=b)k++;
            if(k==table_count || nhits==8192 || n>8192)reject("hit identity/bound");
            int start=(int)((const char *)a-input_base);
            hits[nhits++]=(Hit){start,start+(int)n,k};
        }
    }
    return value;
}
#define memcmp(a,b,n) observe_cmp((a),(b),(n),__func__)
#include "../tok.h"
#undef memcmp
#ifdef TOK_NFC
#error Model replay scope is qualified non-NFC Dory.
#endif
typedef struct {int kind,a,b,index;} Segment;
_Static_assert(sizeof(int)==4 && sizeof(Segment)==16,"frozen little-endian x86 plan");

static void profile(Tok *t) {
    if(t->nsp!=1000 || t->rankbpe || !t->ndig1 || t->gpt2 || t->deepseek ||
       t->kimi || !t->o200k || t->tekken!=2 || t->nfc)reject("actual dispatch");
}
static void verify_case(Tok *t,const char *text_path,const char *plan_path,int ordinal) {
    long len,bytes;char *text=tk_read_file(text_path,&len),*raw=tk_read_file(plan_path,&bytes);
    if(len>8192 || bytes<8 || bytes>131080 || memcmp(raw,"DFB1",4))reject("plan/input bound");
    uint32_t count;memcpy(&count,raw+4,4);
    if(count>8192 || bytes!=8+(long)count*16)reject("plan framing");
    Segment *segments=malloc((size_t)(count+1)*sizeof(Segment));
    if(!segments)reject("plan allocation");
    memcpy(segments,raw+8,(size_t)count*16);free(raw);
    int position=0,added=0;
    for(uint32_t i=0;i<count;i++) {
        Segment s=segments[i];
        if(s.a!=position || s.b<=s.a || s.b>len || (s.kind!=0&&s.kind!=1))reject("span partition");
        if(!s.kind) {
            if(s.index!=-1 || (i&&!segments[i-1].kind))reject("ordinary span form");
        } else {
            if(s.index<0 || s.index>=t->nsp || s.b-s.a!=t->sp[s.index].len ||
               memcmp(text+s.a,t->sp[s.index].str,(size_t)(s.b-s.a)))reject("added span identity");
            added++;
        }
        position=s.b;
    }
    if(position!=len)reject("complete span coverage");
    int cap=(int)len+64;
    int *reference=malloc(((size_t)cap+2)*4),*projected=malloc(((size_t)cap+2)*4);
    if(!reference||!projected)reject("caller buffers");
    /* First full encode determines capacities;it is part of this new trace
     * observation,not a performance sample. Reuse it for the full-cap row. */
    for(int i=0;i<cap+2;i++)reference[i]=0x5a5a5a5a;
    nhits=0;comparisons=0;input_base=text;observing=1;
    int full=tok_encode(t,text,(int)len,reference+1,cap);observing=0;
    if(full<0||full>cap||reference[0]!=0x5a5a5a5a||reference[cap+1]!=0x5a5a5a5a)reject("reference guard");
    if(nhits!=added)reject("reference hit count");
    for(uint32_t i=0,k=0;i<count;i++)if(segments[i].kind) {
        Hit h=hits[k++];Segment s=segments[i];
        if(h.a!=s.a||h.b!=s.b||h.index!=s.index)reject("actual reference hit/order/span");
    }
    printf("{\"kind\":\"trace\",\"ordinal\":%d,\"comparisons\":%zu,\"hits\":[",ordinal,comparisons);
    for(int i=0;i<nhits;i++)printf("%s[%d,%d,%d]",i?",":"",hits[i].a,hits[i].b,hits[i].index);
    puts("]}");
    int capacities[4]={cap,0,full?full-1:0,full};
    int seen[4],nseen=0;
    for(int c=0;c<4;c++) {
        int limit=capacities[c],duplicate=0;
        for(int j=0;j<nseen;j++)if(seen[j]==limit)duplicate=1;
        if(duplicate)continue;
        seen[nseen++]=limit;
        if(c) {
            for(int i=0;i<cap+2;i++)reference[i]=0x5a5a5a5a;
            int n=tok_encode(t,text,(int)len,reference+1,limit);
            if(n!=(full<limit?full:limit))reject("reference capacity");
        }
        for(int i=0;i<cap+2;i++)projected[i]=0x5a5a5a5a;
        int n=0;
        for(uint32_t i=0;i<count;i++) {
            Segment s=segments[i];
            if(s.kind) {if(n<limit)projected[1+n++]=t->sp[s.index].id;}
            else pretok_chunk_o200k(t,(const unsigned char *)text,s.a,s.b,projected+1,&n,limit);
        }
        int expected=full<limit?full:limit;
        if(n!=expected || memcmp(reference+1,projected+1,(size_t)n*4) ||
           reference[0]!=0x5a5a5a5a || projected[0]!=0x5a5a5a5a)reject("complete projected IDs/head guard");
        for(int i=limit+1;i<cap+2;i++)if(reference[i]!=0x5a5a5a5a||projected[i]!=0x5a5a5a5a)
            reject("capacity tail guard");
        printf("{\"kind\":\"ids\",\"ordinal\":%d,\"capacity\":%d,\"ids\":[",ordinal,limit);
        for(int i=0;i<n;i++)printf("%s%d",i?",":"",reference[1+i]);
        puts("],\"projection_equal\":true,\"guards_ok\":true}");
    }
    free(reference);free(projected);free(text);free(segments);
}
int main(int argc,char **argv) {
    if(argc<3 || argc>15 || (strcmp(argv[1],"--export")&&strcmp(argv[1],"--verify")))return 2;
    if((!strcmp(argv[1],"--export")&&argc!=3) || (!strcmp(argv[1],"--verify")&&(argc<5||(argc-3)%2)))return 2;
    Tok t={0};tok_load(&t,argv[2]);profile(&t);
    if(!strcmp(argv[1],"--export")) {
        for(int i=0;i<t.nsp;i++) {
            printf("{\"index\":%d,\"id\":%d,\"hex\":\"",i,t.sp[i].id);
            for(int j=0;j<t.sp[i].len;j++)printf("%02x",(unsigned char)t.sp[i].str[j]);
            puts("\"}");
        }
    } else {
        table_count=t.nsp;
        for(int i=0;i<t.nsp;i++)table_strings[i]=t.sp[i].str;
        for(int i=3;i<argc;i+=2)verify_case(&t,argv[i],argv[i+1],(i-3)/2);
    }
    tok_free(&t);return 0;
}
