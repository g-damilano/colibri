#pragma once
#include <windows.h>
#include <limits.h>

typedef struct {
    LONGLONG frequency,first,last,min_tick;
    int reads,valid;
} DoryTokenClock;
static int dt_read(DoryTokenClock *c,LONGLONG *value) {
    LARGE_INTEGER q;
    if(!c->valid)return 0;
    if(!QueryPerformanceCounter(&q) || q.QuadPart<0 ||
       (c->reads && q.QuadPart<c->last)) {c->valid=0;return 0;}
    c->last=q.QuadPart;c->reads++;*value=q.QuadPart;return 1;
}
static int dt_clock_init(DoryTokenClock *c) {
    LARGE_INTEGER f;
    if(!QueryPerformanceFrequency(&f) || f.QuadPart<=0) {c->valid=0;return 0;}
    c->frequency=f.QuadPart;c->valid=1;c->min_tick=LLONG_MAX;
    LONGLONG previous;
    if(!dt_read(c,&previous))return 0;
    c->first=previous;
    for(int i=0;i<1024;i++) {
        LONGLONG value;
        if(!dt_read(c,&value))return 0;
        if(value>previous && value-previous<c->min_tick)c->min_tick=value-previous;
        previous=value;
    }
    c->valid=c->min_tick!=LLONG_MAX &&
        (double)c->min_tick/(double)c->frequency<=.000001;
    return c->valid;
}
static int dt_deadline(DoryTokenClock *c) {
    LONGLONG now;
    if(!dt_read(c,&now))return 0;
    if((double)(now-c->first)/(double)c->frequency>=39.) {c->valid=0;return 0;}
    return 1;
}
