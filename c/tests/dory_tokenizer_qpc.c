/* Reference-only recorder.No candidate,CUDA,cache or model weights. */
#include "../tok.h"
#include "dory_tokenizer_qpc.h"

static int fail(const char *reason) {fprintf(stderr,"FAIL: %s\n",reason);return 1;}
static int worker_case(const char *id) {
    if(!strcmp(id,"CPU-RR-1") || !strcmp(id,"CPU-RR-4"))return 1;
    if(!strcmp(id,"CPU-RR-2") || !strcmp(id,"CPU-RR-3"))return 2;
    return 0;
}
static int schedule_ok(const char *s,long n) {
    if(n!=8)return 0;
    for(int i=0;i<8;i+=4) {
        int ones=0;
        for(int j=i;j<i+4;j++) {if(s[j]!='0' && s[j]!='1')return 0;ones+=s[j]=='1';}
        if(ones!=2)return 0;
    }
    return 1;
}
static int cmp_double(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y);
}
static double median(double *values,int n) {
    qsort(values,(size_t)n,sizeof *values,cmp_double);
    return (values[n/2-1]+values[n/2])/2.;
}
int main(int argc,char **argv) {
    if(argc!=7 || strcmp(argv[1],"--dory-tokenizer-reference-qpc-v1") || !worker_case(argv[2]))return 2;
    int which=worker_case(argv[2]),expected_n=which==1?22:1047;
    int expected_bytes=which==1?125:5108;
    DoryTokenClock clock={0};
    if(!dt_clock_init(&clock))return fail("QPC frequency/monotonic/granularity");
    long len=0,sn=0,in=0;
    char *text=tk_read_file(argv[4],&len),*schedule=tk_read_file(argv[6],&sn);
    char *expected_bytes_ptr=tk_read_file(argv[5],&in);
    if(len!=expected_bytes || in!=expected_n*4 || !schedule_ok(schedule,sn) ||
       memchr(text,0,(size_t)len)) {
        free(text);free(schedule);free(expected_bytes_ptr);return fail("input contract");
    }
    int *expected=malloc((size_t)expected_n*4);
    int cap=(int)len+64,*storage=malloc(((size_t)cap+2)*4);
    if(!expected || !storage) {
        free(expected);free(storage);free(text);free(schedule);free(expected_bytes_ptr);
        return fail("output allocation");
    }
    memcpy(expected,expected_bytes_ptr,(size_t)expected_n*4);free(expected_bytes_ptr);
    Tok tok={0};tok_load(&tok,argv[3]);
    int result=1,encodes=0,batches=0,quartets=0,noise=0;
    double gains[8]={0},durations[32]={0},measured=0;
    for(int j=0;j<cap+2;j++)storage[j]=0x5a5a5a5a;
    for(int i=0;i<8;i++) {
        if(!dt_deadline(&clock)) {result=fail("warmup deadline/clock");goto done;}
        int n=tok_encode(&tok,text,(int)len,storage+1,cap);encodes++;
        if(n!=expected_n || memcmp(storage+1,expected,(size_t)expected_n*4) ||
           storage[0]!=0x5a5a5a5a || storage[cap+1]!=0x5a5a5a5a) {
            result=fail("warmup full IDs/guard");goto done;
        }
    }
    printf("{\"kind\":\"identity\",\"worker\":\"%s\",\"case\":\"%s\",\"module\":\"reference\","
           "\"input_bytes\":%ld,\"token_count\":%d,\"capacity\":%d,\"warmup_encodes\":8,"
           "\"qpc_frequency\":%lld,\"qpc_calibration_reads\":1025,\"qpc_min_positive_ticks\":%lld,"
           "\"qpc_last_before_batches\":%lld,\"ids_match\":true,\"guards_ok\":true}\n",
           argv[2],which==1?"short":"long",len,expected_n,cap,
           (long long)clock.frequency,(long long)clock.min_tick,(long long)clock.last);
    fflush(stdout);
    for(int q=0;q<8;q++) {
        for(int b=0;b<4;b++) {
            if(!dt_deadline(&clock)) {result=fail("batch deadline/clock");goto done;}
            for(int j=0;j<cap+2;j++)storage[j]=0x5a5a5a5a; /* outside span */
            LONGLONG begin,end;
            if(!dt_read(&clock,&begin)) {result=fail("batch start clock");goto done;}
            volatile unsigned total=0;
            int n=-1;
            for(int i=0;i<64;i++) {
                n=tok_encode(&tok,text,(int)len,storage+1,cap);encodes++;
                total+=(unsigned)n;
            }
            if(!dt_read(&clock,&end)) {result=fail("batch end clock");goto done;}
            int ids=n==expected_n && total==(unsigned)expected_n*64 &&
                !memcmp(storage+1,expected,(size_t)expected_n*4);
            int guards=storage[0]==0x5a5a5a5a && storage[cap+1]==0x5a5a5a5a;
            printf("{\"kind\":\"batch\",\"quartet\":%d,\"batch\":%d,\"epoch\":\"%s\","
                   "\"orientation\":\"%s\",\"module\":\"reference\",\"encodes\":64,"
                   "\"begin_ticks\":%lld,\"end_ticks\":%lld,\"ids_match\":%s,\"guards_ok\":%s}\n",
                   q,b,q<4?"early":"late",schedule[q]=='0'?"ABBA":"BAAB",
                   (long long)begin,(long long)end,ids?"true":"false",guards?"true":"false");
            fflush(stdout);batches++;
            if(!ids || !guards) {result=fail("batch full IDs/guard");goto done;}
            double elapsed=(double)(end-begin)*1000./(double)clock.frequency;
            if(!isfinite(elapsed) || elapsed<.25 || elapsed>2000.) {
                result=fail("batch timer bound");goto done;
            }
            measured+=elapsed/1000.;durations[q*4+b]=elapsed;
            if(measured>40. || !dt_deadline(&clock)) {result=fail("measured/deadline/clock bound");goto done;}
        }
        double *t=durations+4*q;
        double outer=(log(t[0])+log(t[3]))/2.,inner=(log(t[1])+log(t[2]))/2.;
        double score=schedule[q]=='0'?outer-inner:inner-outer;
        gains[q]=fabs(-expm1(-score));quartets++;
        if(gains[q]>.02) {noise=1;break;}
    }
    if(!noise) {
        double copy[8],early[16],late[16];
        memcpy(copy,gains,sizeof copy);memcpy(early,durations,sizeof early);
        memcpy(late,durations+16,sizeof late);
        if(median(copy,8)>.01 || fabs(median(late,16)/median(early,16)-1.)>.05)noise=1;
    }
    if(noise)puts("{\"kind\":\"stop\",\"decision\":\"INVALID_REFERENCE_NOISE\"}");
    if(!dt_deadline(&clock)) {result=fail("final deadline/clock");goto done;}
    printf("{\"kind\":\"end\",\"module\":\"reference\",\"encodes\":%d,\"batches\":%d,"
           "\"quartets\":%d,\"candidate_encodes\":0,\"measured_seconds\":%.17g}\n",
           encodes,batches,quartets,measured);
    result=0;
done:
    free(storage);free(expected);free(text);free(schedule);tok_free(&tok);
    return result;
}
