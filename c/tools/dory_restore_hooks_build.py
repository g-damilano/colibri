"""Seal private native-hook overlays and compile/run their CPU fake-API harness."""
import json
from pathlib import Path
from tools import dory_tokenizer_baseline as base

ROOT=base.ROOT
require=base.require
SOURCES=("c/tests/dory_restore_native_hooks.h","c/tests/dory_restore_native_hooks_cpu.cpp",
         "c/tools/dory_restore_hooks_build.py","c/tests/test_dory_restore_hooks_build.py",
         "c/backend_gpu_compat.h","c/cuda_chain.cu")


def overlays():
    compat=(ROOT/"c/backend_gpu_compat.h").read_text(encoding="utf-8")
    start=compat.index("template <typename... P, typename... A>\nstatic inline void coli_launch(")
    end=compat.index("\n#else",start)
    replacement='''#include "dory_restore_native_hooks.h"
template <typename... P, typename... A>
static inline void coli_launch(void (*k)(P...), dim3 g, dim3 b, size_t sm, cudaStream_t st, A... a) {
    auto &h=dory_restore_native::required();
    if(!h.before_launch("other",(uintptr_t)st,std::getenv("COLI_CUDA_PDL")))std::abort();
    k<<<g, b, sm, st>>>(a...); // hard ordinary launch, never PDL
    if(!h.after_launch("other",(int)cudaGetLastError()))std::abort();
}'''
    # Per-call site names are attached in the private chain TU, not guessed from env.
    chain=(ROOT/"c/cuda_chain.cu").read_text(encoding="utf-8")
    names=("dory_scores_kernel","dory_attention_fused_kernel","dory_softmax_kernel",
           "dory_values_kernel","cc_copy_k","cc_regions_k","cc_copy_grid_k")
    for name in names:
        old="coli_launch("+name+","
        require(chain.count(old)==1,"one selected launch call site: "+name)
        chain=chain.replace(old,"dory_restore_site_launch(\""+name+"\","+name+",")
    helper='''#include "dory_restore_native_hooks.h"
namespace dory_restore_native {Hooks *active=nullptr;}
extern "C" __declspec(dllexport) int dory_restore_hooks_start(
    dory_restore_native::Sink sink,void *user,const char *nonce,const char *role) {
    if(dory_restore_native::active)return 0;
    static dory_restore_native::Hooks hooks(sink,user,nonce,role);
    if(hooks.failed)return 0;
    dory_restore_native::active=&hooks;return 1;
}
template <typename... P, typename... A>
static inline void dory_restore_site_launch(const char *site,void (*k)(P...),dim3 g,dim3 b,size_t sm,cudaStream_t st,A... a) {
    auto &h=dory_restore_native::required();
    if(!h.before_launch(site,(uintptr_t)st,std::getenv("COLI_CUDA_PDL")))std::abort();
    k<<<g,b,sm,st>>>(a...);
    if(!h.after_launch(site,(int)cudaGetLastError()))std::abort();
}
'''
    # Insert after includes, before first launch use.
    marker="static int cc_copy(CcBuf *dst,"
    require(marker in chain,"copy helper insertion anchor")
    chain=chain.replace(marker,helper+"\n"+marker,1)
    a=chain.index("static void cc_free(CcBuf *b) {");b=chain.index("\nstatic int cc_reserve(",a)
    free='''static void cc_free(CcBuf *b) {
    if(!b)return;
    auto &h=dory_restore_native::required();CcCtx *c=ctx_of(b->dev);
    if(!c||!c->up||c->lost){h.failed=h.cleanup_failed=true;return;}
    bool ok=h.checked_cleanup(
        [&](){return (int)cudaSetDevice(c->device);},
        [&](){int e=(int)cudaStreamSynchronize(c->stream);
              if(!e&&c->cs_ok)e=(int)cudaStreamSynchronize(c->cs);return e;},
        [&](){return (int)(b->kind==CC_DEV?cudaFree(b->d):cudaFreeHost(b->h));});
    if(!ok){c->lost=1;return;} // retain uncertain metadata, no success acknowledgement
    if(b->kind==CC_DEV)g_st.dev_bytes-=b->bytes;
    std::free(b);
}'''
    chain=chain[:a]+free+chain[b:]
    require("cudaLaunchKernelEx"not in replacement and replacement.count("<<<")==1,
            "hard PDL0 overlay")
    return {"backend_gpu_compat.h":compat[:start]+replacement+compat[end:],
            "cuda_chain.cu":chain}


def run(home,directory):
    home,directory=Path(home).resolve(),Path(directory).resolve()
    require(not directory.exists(),"fresh isolated hooks build directory")
    compiler=home/"dory-tools/winlibs/mingw64/bin/g++.exe"
    require(compiler.is_file(),"retained CPU C++ compiler")
    files={str((ROOT/f).resolve()):base.digest(ROOT/f)for f in SOURCES}
    files[str(compiler)]=base.digest(compiler)
    staged=overlays();directory.mkdir(exist_ok=False)
    for name,text in staged.items():(directory/name).write_text(text,encoding="utf-8")
    header=directory/"dory_restore_native_hooks.h"
    header.write_bytes((ROOT/SOURCES[0]).read_bytes())
    receipt=dict(passed=False,files=files,scope="isolated native hook source seal and CPU fake-API execution",
                 native_CUDA_compiled=False,native_CUDA_executed=False,GPU_runs=0,timing_runs=0,
                 G1_selected=False,live_release_available=False)
    try:
        env,_=base.clean_environment(compiler);binary=directory/"hooks-cpu.exe"
        command=[str(compiler),"-O2","-std=gnu++17","-fno-fast-math",str(ROOT/SOURCES[1]),"-o",str(binary)]
        base.run_leaf(command,env,60,directory,"build")
        output=base.run_leaf([str(binary)],env,20,directory,"CPU")
        rows=[json.loads(line)for line in output.decode().splitlines()]
        summary=rows[-1];require(summary["kind"]=="CPU_summary"and summary["checks"]>=100 and
                                summary["native_CUDA"]is False,"complete CPU harness checks")
        launches=[r for r in rows if r["kind"]=="launch"]
        require(len(launches)==14 and {r["role"]for r in launches}=={"reference","candidate"}and
                all(r["route"]=="ordinary"and r["PDL_attribute"]is False for r in launches),
                "native-header fake-API event coverage")
        require(sum(r["kind"]=="injected_status"for r in rows)==8 and
                sum(r["kind"]=="cleanup_failure"for r in rows)==3,"fault/cleanup event coverage")
        receipt.update(passed=True,CPU_checks=summary["checks"],CPU_launch_events=14,
            injected_status_seams=8,cleanup_failure_stages=3,worker_sha256=base.digest(binary),
            sealed_overlay_sha256={n:base.digest(directory/n)for n in staged},
            hook_header_sha256=base.digest(header),CPU_output_sha256=base.digest(directory/"CPU.stdout.private"),
            decision="HOOK_SOURCE_AND_CPU_SEAMS_QUALIFIED_NOT_NATIVE_CUDA_OR_DEVICE_ADMISSION")
        require(all(base.digest(f)==h for f,h in files.items()),"unchanged source/compiler bindings")
    finally:
        (directory/"build.private.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    return receipt
