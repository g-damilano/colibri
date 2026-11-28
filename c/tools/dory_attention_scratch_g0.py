"""Bounded source/size/dispatch discriminator;no CUDA,native or timing run."""
import json
from pathlib import Path
from tools import dory_tokenizer_baseline as baseline

ROOT=baseline.ROOT
SOURCES=("c/tools/dory_attention_scratch_g0.py","c/dory_cuda_resident.h",
         "c/dory_cuda_attention.cuh","c/cuda_chain.cu","c/cuda_chain.h","c/dory.h")
require=baseline.require


def source_contract():
    resident=(ROOT/SOURCES[1]).read_text(encoding="utf-8")
    kernels=(ROOT/SOURCES[2]).read_text(encoding="utf-8")
    backend=(ROOT/SOURCES[3]).read_text(encoding="utf-8")
    api=(ROOT/SOURCES[4]).read_text(encoding="utf-8")
    require(resident.count("DY_DEV(scores,")==1 and
            "DY_DEV(scores,(size_t)s->capacity*m->nh)"in resident and
            "g->scores,g->attn,&ap"in resident,"one state score allocation/caller")
    require("int cap=m->pattern[p]=='S' && m->window<s->capacity ? m->window:s->capacity;"in resident and
            "int win=m->pattern[p]=='S' && m->window<s->capacity ? m->window:0;"in resident and
            "CcDoryAttention ap={m->nh,m->nk,m->hd,pos+r,g->cap[slot],win"in resident,
            "global full context/sliding ring caller geometry")
    require("p->cap > (sc->bytes/4-p->score_off)/(size_t)p->heads"in backend,
            "full pitched score range gate")
    require(backend.index("p->cap > (sc->bytes/4-p->score_off)")<
            backend.index("if(fused && visible<=64 && fused_shared<=32768)"),"range precedes selector")
    require("if (buf[i] == buf[j]) return 0;"in backend,"distinct attention operands")
    for token in("fpw(sc),*p,first,visible","dory_scores_kernel","dory_softmax_kernel","dory_values_kernel"):
        require(token in backend,"both selected score paths retained")
    for token in("scores[p.score_off + (size_t)h * p.cap + index]",
                 "scores + p.score_off + (size_t)blockIdx.x * p.cap",
                 "scores[p.score_off+(size_t)h*p.cap+t]=probability",
                 "kh * p.cap + t % p.cap"):
        require(token in kernels,"global score and KV pitch dependencies")
    require("int heads, kv_heads, hd, position, cap, window;"in api and
            "score_stride"not in api,"shared cap,not independently packed score pitch")
    return dict(one_state_allocation=True,fused_writes_global_scores=True,
                parallel_path_reads_scores=True,full_capacity_guard_before_dispatch=True,
                score_and_cache_pitch_coupled=True,deletion_applicable=False)


def shape(cap,position,window=0,heads=16,hd=256,score_off=0,fused=True):
    require(all(type(v)is int for v in(cap,position,window,heads,hd,score_off))and
            1<=cap<=262144 and 0<=position<2147483647 and 0<=window<=cap and
            1<=heads<=65535 and 1<=hd<=8192 and score_off>=0 and
            (window>0 or position<cap),"bounded attention geometry")
    first=max(0,position+1-window)if window else 0
    visible=position+1-first
    require(visible<=cap,"visible extent")
    return dict(cap=cap,position=position,window=window,heads=heads,hd=hd,score_off=score_off,
                visible=visible,first=first,
                dispatch="fused"if fused and visible<=64 and(hd+visible)*4<=32768 else"parallel",
                required_score_bytes=(score_off+heads*cap)*4,
                source_access_end_bytes=(score_off+(heads-1)*cap+visible)*4,
                tightly_packed_visible_bytes=(score_off+heads*visible)*4)


def size_gate(bytes_,s):
    require(type(bytes_)is int and bytes_>=0,"nonnegative byte request")
    words=bytes_//4;offset=s["score_off"]
    return offset<=words and s["cap"]<=(words-offset)//s["heads"]


def analyze(config_path):
    config_path=Path(config_path).resolve()
    require(baseline.digest(config_path)=="398cd79a09dc9500d3245dc0132e109f10bf90eda0a47e25791337b5b82f1801",
            "retained serving metadata identity")
    cfg=json.loads(config_path.read_text(encoding="utf-8"))
    require(cfg["model_type"]=="dory"and cfg["num_attention_heads"]==16 and cfg["head_dim"]==256,
            "actual model heads/dimension")
    ni,nr,loops=cfg["input_layer_count"],cfg["recurrent_layer_count"],cfg["num_loops"]
    pattern=cfg["layer_pattern"]
    expanded=pattern[:ni]+pattern[ni:ni+nr]*loops+pattern[ni+nr:]
    require(len(pattern)==72 and len(expanded)==192 and "*"in expanded,"full-context layers exist")
    proof=source_contract();rows=[]
    for context in(256,1024,2048,8192,262144):
        for kind in("global","sliding"):
            cap=min(context,cfg["sliding_window"])if kind=="sliding"else context
            window=cap if kind=="sliding"and context>cfg["sliding_window"]else 0
            positions=sorted({0,min(63,context-1),min(64,context-1),context-1})
            for position in positions:
                for fused in(False,True):
                    s=shape(cap,position,window,heads=16,hd=256,fused=fused)
                    require(size_gate(s["required_score_bytes"],s)and
                            not size_gate(s["required_score_bytes"]-1,s),"exact backend byte bound")
                    require(s["source_access_end_bytes"]<=s["required_score_bytes"],"source address bound")
                    if kind=="global"and position==context-1:
                        require(s["source_access_end_bytes"]==s["required_score_bytes"],
                                "full global span consumes whole pitched extent")
                    rows.append(dict(s,context=context,kind=kind,fused_requested=fused))
    files={str((ROOT/f).resolve()):baseline.digest(ROOT/f)for f in SOURCES}
    files[str(config_path)]=baseline.digest(config_path)
    return dict(passed=True,source_contract=proof,files=files,rows=rows,
        global_virtual_layers=expanded.count("*"),sliding_virtual_layers=expanded.count("S"),
        score_bytes_by_context={str(c):c*16*4 for c in(256,1024,2048,8192,262144)},
        decision="REJECT_STATIC_SCORE_ELISION_OR_VISIBLE_ONLY_SHRINK_CURRENT_CONTRACT_NO_CHANGE",
        candidate_implemented=False,native_runs=0,GPU_runs=0,timing_runs=0,performance_qualified=False)


def record(config_path,directory):
    directory=Path(directory).resolve();require(not directory.exists(),"new G0 directory")
    r=analyze(config_path);directory.mkdir(exist_ok=False)
    (directory/"g0.private.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    require(all(baseline.digest(f)==h for f,h in r["files"].items()),"unchanged source/metadata")
    return r
