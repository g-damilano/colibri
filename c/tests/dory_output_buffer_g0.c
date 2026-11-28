/* Untimed CPU-only observer: unchanged tok_decode, no serving or model. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <ctype.h>
#include <io.h>
#include <fcntl.h>
#include "../tok.h"
#ifdef TOK_NFC
#error Qualified Dory scope is non-NFC.
#endif
static void need(int ok) { if(!ok) {fprintf(stderr,"output buffer G0 failed\n");exit(2);} }
static void word(uint32_t v) { need(fwrite(&v,4,1,stdout)==1); }
static void guards(const unsigned char *p,size_t n) {
    for(size_t i=0;i<16;i++)need(p[n+i]==0xa5);
}
int main(int argc,char **argv) {
    need(argc==2);
    _Static_assert(sizeof(int)==4,"32-bit token IDs");
    Tok t={0};tok_load(&t,argv[1]);need(t.n_ids==131072);
    size_t bound=1;
    for(int i=0;i<t.n_ids;i++) {
        size_t n=t.id2str[i]?strlen(t.id2str[i])+1:1;
        need(n<=1024*1024 && n<=INT_MAX);if(n>bound)bound=n;
    }
    unsigned char *reuse=malloc(bound+16);need(reuse!=NULL);
    memset(reuse,0xa5,bound+16);
    _setmode(_fileno(stdout),_O_BINARY);
    need(fwrite("DOB1",4,1,stdout)==1);word(t.n_ids);word((uint32_t)bound);
    for(int i=0;i<t.n_ids;i++) {
        size_t cap=t.id2str[i]?strlen(t.id2str[i])+1:1;
        unsigned char *ref=malloc(cap+16);need(ref!=NULL);memset(ref,0xa5,cap+16);
        int a=tok_decode(&t,&i,1,(char*)ref,(int)cap);
        int b=tok_decode(&t,&i,1,(char*)reuse,(int)bound);
        need(a>=0 && (size_t)a<cap && a==b && !memcmp(ref,reuse,(size_t)a+1));
        guards(ref,cap);guards(reuse,bound);
        word((uint32_t)cap);word((uint32_t)a);
        need(!a || fwrite(ref,1,(size_t)a,stdout)==(size_t)a);
        free(ref);
    }
    /* Missing/out-of-range IDs decode empty without exposing prior contents. */
    for(int i=0;i<2;i++) {
        int id=i?-1:t.n_ids;
        need(tok_decode(&t,&id,1,(char*)reuse,(int)bound)==0 && reuse[0]==0);
        guards(reuse,bound);
    }
    need(fflush(stdout)==0);free(reuse);tok_free(&t);return 0;
}
