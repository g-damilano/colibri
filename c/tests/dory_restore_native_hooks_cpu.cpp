/* CPU fake-API qualification of exact native instrumentation header. No CUDA. */
#define DORY_RESTORE_NATIVE_HOOKS 1
#include "dory_restore_native_hooks.h"
#include <string>
using namespace dory_restore_native;
namespace dory_restore_native {Hooks *active=nullptr;}
static std::string log_text;
static bool sink(const char *s,size_t n,void *) {log_text.append(s,n);return true;}
static bool bad_sink(const char *,size_t,void *) {return false;}
static int checks=0;
static void need(bool v){if(!v){std::fputs("hooks CPU invariant\n",stderr);std::exit(2);}checks++;}
static const char *nonce="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
int main() {
    const char *names[]={"dory_scores_kernel","dory_attention_fused_kernel","dory_softmax_kernel",
        "dory_values_kernel","cc_copy_k","cc_regions_k","cc_copy_grid_k"};
    for(const char *role:{"reference","candidate"}) {
        Hooks h(sink,nullptr,nonce,role);active=&h;
        for(const char *name:names){
            need(h.before_launch(name,1,"0"));need(h.after_launch(name,0));
        }
        need(h.launches==7&&!h.failed);
    }
    for(int i=0;i<SeamCount;i++) {
        Hooks h(sink,nullptr,nonce,"candidate");int calls=0;
        need(h.arm((Seam)i));need(!h.status((Seam)i,[&](){calls++;return 0;}));
        need(calls==0&&h.failed&&h.armed==-1);
        need(!h.status((Seam)i,[&](){calls++;return 0;}));need(calls==0);
        int syncs=0,frees=0;
        need(h.checked_cleanup([](){return 0;},[&](){syncs++;return 0;},[&](){frees++;return 0;}));
        need(syncs==1&&frees==1&&h.releases==1&&h.failed);
    }
    for(int stage=0;stage<3;stage++) {
        Hooks h(sink,nullptr,nonce,"reference");int calls[3]={};
        need(!h.checked_cleanup([&](){calls[0]++;return stage==0?7:0;},
            [&](){calls[1]++;return stage==1?7:0;},[&](){calls[2]++;return stage==2?7:0;}));
        need(h.cleanup_failed&&h.releases==0&&h.failed);
        need(calls[0]==1&&calls[1]==(stage>0)&&calls[2]==(stage>1));
    }
    {Hooks h(sink,nullptr,nonce,"candidate");need(!h.before_launch(names[0],1,"1"));need(h.failed);}
    {Hooks h(sink,nullptr,nonce,"candidate");need(!h.before_launch(names[0],0,"0"));}
    {Hooks h(sink,nullptr,nonce,"candidate");need(h.before_launch(names[0],1,"0"));
        need(!h.before_launch(names[0],2,"0"));}
    {Hooks h(sink,nullptr,nonce,"candidate");need(h.before_launch(names[0],1,"0"));
        need(!h.after_launch(names[0],9));need(h.launches==0);}
    {Hooks h(bad_sink,nullptr,nonce,"candidate");need(h.before_launch(names[0],1,"0"));
        need(!h.after_launch(names[0],0));need(h.failed);}
    {Hooks h(sink,nullptr,"bad","candidate");need(h.failed);}
    {Hooks h(sink,nullptr,nonce,"wrong");need(h.failed);}
    active=nullptr;
    std::printf("%s",log_text.c_str());
    std::printf("{\"kind\":\"CPU_summary\",\"checks\":%d,\"native_CUDA\":false}\n",checks);
}
