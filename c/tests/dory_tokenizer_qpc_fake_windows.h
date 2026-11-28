/* Test-only synthetic QPC.No Windows QPC call or tokenizer timing. */
#pragma once
#include <stdlib.h>
typedef long long LONGLONG;
typedef struct { LONGLONG QuadPart; } LARGE_INTEGER;
static int fake_calls=0,fake_encodes=0;
static LONGLONG fake_tick=0;
static char fake_schedule[8];
__attribute__((dllimport)) void Sleep(unsigned long);
static int fake_mode(void) {
    const char *v=getenv("DORY_TEST_CLOCK_MODE");return v?atoi(v):0;
}
static int QueryPerformanceFrequency(LARGE_INTEGER *f) {
    f->QuadPart=fake_mode()==1?0:10000000;return 1;
}
static int QueryPerformanceCounter(LARGE_INTEGER *q) {
    fake_calls++;
    int mode=fake_mode();
    if(fake_calls<=1025) {
        fake_tick+=mode==3?20:mode==4?0:1;
        if(mode==2 && fake_calls==10)fake_tick-=3;
    } else {
        LONGLONG step=1;
        if(fake_calls>=1034 && (fake_calls-1034)%4==2) {
            int b=(fake_calls-1036)/4,quartet=b/4,slot=b%4;
            step=10000;
            if(mode==5)step=1000;
            if(mode==6)step=30000000;
            if(mode==7)step=-1;
            if((mode==9 || mode==10) && quartet<8) {
                int abba=fake_schedule[quartet]=='0';
                int label_b=abba?(slot==1 || slot==2):(slot==0 || slot==3);
                if(label_b)step=mode==9?10500:10150;
            }
            if(mode==11 && b>=16)step=10800;
        }
        fake_tick+=step;
        if(mode==8 && fake_calls==1034)fake_tick=400000000;
    }
    q->QuadPart=fake_tick;return 1;
}
