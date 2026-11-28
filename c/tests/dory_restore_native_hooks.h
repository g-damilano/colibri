/* Isolated correctness instrumentation only. Never included by production. */
#ifndef DORY_RESTORE_NATIVE_HOOKS
#error Explicit isolated harness opt-in required.
#endif
#ifndef DORY_RESTORE_NATIVE_HOOKS_H
#define DORY_RESTORE_NATIVE_HOOKS_H
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
namespace dory_restore_native {
enum Seam { Preflight, Hidden, K1, V1, K2, V2, Submit, Completion, SeamCount };
typedef bool (*Sink)(const char *,size_t,void *);
struct Hooks {
    Sink sink;void *user;char nonce[65],role[10];uintptr_t stream;
    unsigned seq,launches,releases;int armed;bool failed,cleanup_failed;
    Hooks(Sink s,void *u,const char *n,const char *r):
        sink(s),user(u),stream(0),seq(0),launches(0),releases(0),armed(-1),failed(false),cleanup_failed(false) {
        bool ok=s&&n&&std::strlen(n)==64&&r&&(!std::strcmp(r,"reference")||!std::strcmp(r,"candidate"));
        if(ok)for(int i=0;i<64;i++)if(!((n[i]>='0'&&n[i]<='9')||(n[i]>='a'&&n[i]<='f')))ok=false;
        if(!ok){failed=true;nonce[0]=role[0]=0;return;}
        std::memcpy(nonce,n,65);std::strcpy(role,r);
    }
    bool emit(const char *kind,const char *site,int code) {
        if(!sink||seq>=4096){failed=true;return false;}
        char b[512];int n=std::snprintf(b,sizeof b,
            "{\"kind\":\"%s\",\"site\":\"%s\",\"nonce\":\"%s\",\"role\":\"%s\","
            "\"seq\":%u,\"stream\":\"0x%llx\",\"route\":\"ordinary\","
            "\"PDL_attribute\":false,\"status\":%d}\n",
            kind,site,nonce,role,++seq,(unsigned long long)stream,code);
        if(n<0||(size_t)n>=sizeof b||!sink(b,(size_t)n,user)){failed=true;return false;}
        return true;
    }
    static bool known(const char *s) {
        const char *names[]={"dory_scores_kernel","dory_attention_fused_kernel","dory_softmax_kernel",
            "dory_values_kernel","cc_copy_k","cc_regions_k","cc_copy_grid_k"};
        for(const char *n:names)if(!std::strcmp(n,s))return true;
        return false;
    }
    bool before_launch(const char *site,uintptr_t st,const char *effective_pdl) {
        if(failed||!site||!st||!effective_pdl||std::strcmp(effective_pdl,"0")||(stream&&stream!=st)){
            failed=true;return false;
        }
        stream=st;return true;
    }
    bool after_launch(const char *site,int code) {
        if(code){failed=true;emit("launch_failure",known(site)?site:"other",code);return false;}
        launches++;return !known(site)||emit("launch",site,0);
    }
    bool arm(Seam s) {
        if(failed||armed!=-1||s<0||s>=SeamCount){failed=true;return false;}
        armed=(int)s;return true;
    }
    template<class F> bool status(Seam s,F call) {
        if(failed)return false;
        if(armed==(int)s){armed=-1;failed=true;emit("injected_status","status_return_only",-1);return false;}
        int code=call();
        if(code){failed=true;emit("observed_status","API_failure",code);return false;}
        return true;
    }
    template<class Set,class Sync,class Free> bool checked_cleanup(Set set,Sync sync,Free release) {
        // Cleanup is permitted after a latched injected failure, never unverified release.
        int code=set();if(!code)code=sync();if(!code)code=release();
        if(code){failed=cleanup_failed=true;emit("cleanup_failure","quarantine",code);return false;}
        releases++;return emit("release_ack","checked_API_success",0);
    }
};
/* Supplied by the isolated worker/DLL setup, never by a production include. */
extern Hooks *active;
inline Hooks &required() {if(!active)std::abort();return *active;}
}
#endif
