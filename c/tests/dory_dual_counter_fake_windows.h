/* Synthetic test API only.No QPC/thread-cycle API is imported or called. */
#pragma once
#include <stdlib.h>
#include <string.h>
typedef long long LONGLONG;
typedef unsigned long long ULONG64;
typedef unsigned long DWORD;
typedef void *HANDLE;
typedef struct {LONGLONG QuadPart;} LARGE_INTEGER;
__attribute__((dllimport)) void Sleep(unsigned long);
static LONGLONG fake_tick;
static ULONG64 fake_cycle;
static int fake_qpc_calls,fake_cycle_calls,fake_encodes;
static int mode(const char *s) {
    const char *v=getenv("DORY_DUAL_TEST_MODE");return v&&!strcmp(v,s);
}
static DWORD GetCurrentThreadId(void) {return mode("foreign")&&fake_encodes>=8?124:123;}
static HANDLE GetCurrentThread(void) {return(HANDLE)2;}
static int QueryPerformanceFrequency(LARGE_INTEGER *f) {
    f->QuadPart=mode("frequency")?0:10000000;return 1;
}
static int QueryPerformanceCounter(LARGE_INTEGER *q) {
    fake_qpc_calls++;
    if(mode("qpc_fail")&&fake_qpc_calls==1035)return 0;
    fake_tick+=mode("coarse")?20:mode("stuck_qpc")||
        (mode("zero_wall")&&fake_qpc_calls>1025)?0:1;
    if(mode("backward_qpc")&&fake_qpc_calls==10)fake_tick-=100;
    if(mode("bracket")&&fake_cycle_calls>=2&&fake_cycle_calls%2==0)fake_tick+=2000;
    q->QuadPart=fake_tick;return 1;
}
static int QueryThreadCycleTime(HANDLE thread,ULONG64 *c) {
    if(thread!=(HANDLE)2)return 0;
    fake_cycle_calls++;
    if((mode("begin_fail")&&fake_cycle_calls==2)||(mode("end_fail")&&fake_cycle_calls==3))return 0;
    fake_cycle++;
    *c=mode("stuck_cycle")?100:fake_cycle;
    if(mode("backward_cycle")&&fake_cycle_calls==3)*c=1;
    if(mode("wrap_cycle")&&fake_cycle_calls==2)*c=1ULL<<63;
    return 1;
}
