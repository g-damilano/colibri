/* Reference-only dual-counter recorder. No candidate/backend/model/timer
 * release is wired into production. Real image is built but not run in G1. */
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#include <windows.h>
#include "../tok.h"
static int fail(const char *s) {fprintf(stderr,"dual counter: %s\n",s);return 1;}
static DWORD owner;
static LONGLONG origin,last_tick,frequency,min_tick;
static ULONG64 last_cycle,first_cycle;
static int valid=1;
static int tick(LONGLONG *v) {
    LARGE_INTEGER q;
    if(!valid||GetCurrentThreadId()!=owner||!QueryPerformanceCounter(&q)||q.QuadPart<last_tick) {
        valid=0;return 0;
    }
    *v=last_tick=q.QuadPart;return 1;
}
static int cycle(ULONG64 *v) {
    ULONG64 c;
    if(!valid||GetCurrentThreadId()!=owner||!QueryThreadCycleTime(GetCurrentThread(),&c)||
       c<last_cycle||c>LLONG_MAX) {valid=0;return 0;}
    *v=last_cycle=c;return 1;
}
static int initialize(void) {
    LARGE_INTEGER f;owner=GetCurrentThreadId();
    if(!owner||!QueryPerformanceFrequency(&f)||f.QuadPart<=0)return 0;
    frequency=f.QuadPart;min_tick=LLONG_MAX;
    if(!tick(&origin))return 0;
    LONGLONG previous=origin;
    for(int i=0;i<1024;i++) {
        LONGLONG value;if(!tick(&value))return 0;
        if(value>previous&&value-previous<min_tick)min_tick=value-previous;
        previous=value;
    }
    return min_tick!=LLONG_MAX&&(double)min_tick/frequency<=1e-6&&cycle(&first_cycle);
}
static int snapshot(LONGLONG *lo,ULONG64 *c,LONGLONG *hi) {
    return tick(lo)&&cycle(c)&&tick(hi);
}
static int deadline(void) {
    LONGLONG now;return tick(&now)&&(double)(now-origin)/frequency<14.;
}
static int cmp_double(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;return(x>y)-(x<y);
}
static double median(double *v,int n) {
    qsort(v,(size_t)n,sizeof *v,cmp_double);return(v[n/2-1]+v[n/2])/2.;
}
static int guards(int *s,int n,int cap) {
    if(s[0]!=0x5a5a5a5a)return 0;
    for(int i=n+1;i<cap+2;i++)if(s[i]!=0x5a5a5a5a)return 0;
    return 1;
}
int main(int argc,char **argv) {
    if(argc!=6||strcmp(argv[1],"--dory-reference-dual-v1"))return 2;
    int worker=0;
    for(int i=1;i<=4;i++) {char name[16];snprintf(name,sizeof name,"CYCLE-%d",i);if(!strcmp(name,argv[2]))worker=i;}
    if(!worker)return 2;
    if(!initialize())return fail("initial frequency/thread/clock/cycle qualification");
    int long_case=worker==1||worker==4;
    int expected_n=long_case?1047:22,expected_bytes=long_case?5108:125;
    long len,ids_len;char *text=tk_read_file(argv[4],&len),*raw_ids=tk_read_file(argv[5],&ids_len);
    if(len!=expected_bytes||ids_len!=expected_n*4||memchr(text,0,(size_t)len))return fail("frozen input shape");
    int cap=(int)len+64,*storage=malloc(((size_t)cap+2)*4);
    if(!storage)return fail("caller output allocation");
    Tok tok={0};tok_load(&tok,argv[3]);int code=1,encodes=0,batches=0;
    for(int i=0;i<8;i++) {
        if(!deadline()) {fail("warmup deadline/clock");goto done;}
        for(int j=0;j<cap+2;j++)storage[j]=0x5a5a5a5a;
        int n=tok_encode(&tok,text,(int)len,storage+1,cap);encodes++;
        if(n!=expected_n||memcmp(storage+1,raw_ids,(size_t)expected_n*4)||!guards(storage,n,cap)) {
            fail("warmup complete IDs/guards");goto done;
        }
    }
    printf("{\"kind\":\"header\",\"worker\":\"%s\",\"module\":\"reference\",\"thread_kind\":\"current_owned_thread\","
           "\"thread_id\":%lu,\"qpc_frequency\":%lld,\"qpc_min_positive_ticks\":%lld,"
           "\"qpc_first\":%lld,\"cycles_first\":%llu}\n",argv[2],(unsigned long)owner,
           (long long)frequency,(long long)min_tick,(long long)origin,(unsigned long long)first_cycle);
    fflush(stdout);
    double wall[8]={0},cycles[8]={0},reductions[4]={0};
    const char *decision="DIAGNOSTIC_BLOCK_COMPLETE";
    for(int i=0;i<8;i++) {
        if(!deadline()) {fail("prebatch deadline/clock");goto done;}
        for(int j=0;j<cap+2;j++)storage[j]=0x5a5a5a5a;
        LONGLONG lo=0,hi=0,end=0,endhi=0;ULONG64 begin_cycle=0,end_cycle=0;
        int ok=snapshot(&lo,&begin_cycle,&hi),performed=0,count_ok=1,n=0;
        if(ok&&(double)(hi-origin)/frequency>=14.) {fail("release deadline");goto done;}
        if(ok) {
            for(int j=0;j<64;j++) {
                n=tok_encode(&tok,text,(int)len,storage+1,cap);
                count_ok&=n==expected_n;performed++;encodes++;
            }
            ok=snapshot(&end,&end_cycle,&endhi);
        }
        int ids=count_ok&&performed==64&&n==expected_n&&
            !memcmp(storage+1,raw_ids,(size_t)expected_n*4);
        int guard=guards(storage,expected_n,cap);batches++;
        printf("{\"kind\":\"batch\",\"module\":\"reference\",\"ordinal\":%d,\"encodes\":%d,"
               "\"epoch\":\"%s\",\"counter_ok\":%s,\"ids_match\":%s,\"guards_ok\":%s,"
               "\"qpc_start_lo\":%lld,\"qpc_start_hi\":%lld,\"qpc_end_lo\":%lld,\"qpc_end_hi\":%lld,"
               "\"cycles_begin\":%llu,\"cycles_end\":%llu}\n",
               i,performed,i<4?"early":"late",ok?"true":"false",ids?"true":"false",guard?"true":"false",
               (long long)lo,(long long)hi,(long long)end,(long long)endhi,
               (unsigned long long)begin_cycle,(unsigned long long)end_cycle);fflush(stdout);
        if(!ok)decision="INVALID_COUNTER";
        else if(!ids||!guard)decision="INVALID_IDS_GUARD";
        else if(hi>=end||begin_cycle>=end_cycle)decision="INVALID_CLOCK_COUNTER";
        else {
            wall[i]=(double)(end-hi)/frequency;cycles[i]=(double)(end_cycle-begin_cycle);
            if(wall[i]<.00025||wall[i]>2.)decision="INVALID_TIMER";
            else if(((double)(hi-lo)+(double)(endhi-end))/(end-hi)>.001)decision="INVALID_COUNTER_BRACKET";
            else if((double)(endhi-origin)/frequency>=14.)decision="INVALID_DEADLINE";
            else if(i%2) {
                int ab=(worker%2)?(i==1||i==7):(i==3||i==5);
                int a=ab?i-1:i,b=ab?i:i-1;
                reductions[i/2]=fabs(1.-wall[b]/wall[a]);
                if(reductions[i/2]>.02)decision="INVALID_REFERENCE_NOISE";
            }
        }
        if(strcmp(decision,"DIAGNOSTIC_BLOCK_COMPLETE"))break;
    }
    if(!strcmp(decision,"DIAGNOSTIC_BLOCK_COMPLETE")) {
        double early[4],late[4];memcpy(early,wall,sizeof early);memcpy(late,wall+4,sizeof late);
        if(median(reductions,4)>.01||fabs(median(late,4)/median(early,4)-1.)>.05)
            decision="INVALID_REFERENCE_NOISE";
    }
    printf("{\"kind\":\"end\",\"decision\":\"%s\",\"encodes\":%d,\"observed_batches\":%d,"
           "\"candidate_encodes\":0}\n",decision,encodes,batches);code=0;
done:
    free(storage);free(text);free(raw_ids);tok_free(&tok);return code;
}
