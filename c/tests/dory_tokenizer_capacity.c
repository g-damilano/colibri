/* Untimed tokenizer contract only:no model,backend,cache or timer. */
#include "../tok.h"
#include <errno.h>
int main(int argc,char **argv) {
    if(argc!=4)return 2;
    char *end=NULL;errno=0;long cap=strtol(argv[3],&end,10);
    if(errno || !*argv[3] || *end || cap<0 || cap>65536)return 2;
    long len=0;char *text=tk_read_file(argv[2],&len);
    if(len<0 || len>65536){free(text);return 2;}
    Tok tok={0};tok_load(&tok,argv[1]);
    int *storage=malloc(((size_t)cap+2)*sizeof *storage);
    if(!storage){free(text);tok_free(&tok);return 1;}
    for(long j=0;j<cap+2;j++)storage[j]=0x5a5a5a5a;
    int n=tok_encode(&tok,text,(int)len,storage+1,(int)cap);
    if(n<0 || n>cap || storage[0]!=0x5a5a5a5a || storage[cap+1]!=0x5a5a5a5a) {
        free(storage);free(text);tok_free(&tok);return 1;
    }
    printf("{\"capacity\":%ld,\"guard_ok\":true,\"ids\":[",cap);
    for(int j=0;j<n;j++)printf("%s%d",j?",":"",storage[j+1]);
    puts("]}");
    free(storage);free(text);tok_free(&tok);return 0;
}
