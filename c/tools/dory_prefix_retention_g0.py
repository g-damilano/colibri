"""Bounded untimed actual-prefix lifecycle probe with CPU buffer descriptors."""
import json
from pathlib import Path
import sys
from tools import dory_tokenizer_baseline as baseline
from tools import dory_tokenizer_qpc as frozen

ROOT=baseline.ROOT
SOURCES=("c/tests/dory_prefix_retention_g0.c","c/tools/dory_prefix_retention_g0.py",
         "c/dory_prefix.h","c/dory.h","c/dory_cuda_resident.h","c/cuda_chain.h")
require=baseline.require


def extract(text,name,signature):
    start=text.index(signature+name+"(");end=text.index("\n}",start)+2
    return text[start:end]


def bindings():
    h=(ROOT/"c/dory.h").read_text(encoding="utf-8")
    prefix=(ROOT/"c/dory_prefix.h").read_text(encoding="utf-8")
    resident=(ROOT/"c/dory_cuda_resident.h").read_text(encoding="utf-8")
    require("typedef struct { size_t dst, src, n; } CcRegion;"in
            (ROOT/"c/cuda_chain.h").read_text(encoding="utf-8"),"region descriptor layout")
    require("#define DORY_MAX_LAYERS 512"in h and
            "s->position = 0;"in h and "dory_prefix_invalidate(s);"in h,"state reset source")
    require("if(p->allocated[slot]<bytes)"in prefix and
            "size_t reserve=p->allocated[slot]?p->allocated[slot]:bytes;"in prefix and
            "if(m->pattern[physical]!='S' || g->cap[slot]>=s->capacity)continue;"in prefix,
            "prefix reserve/ring scope")
    require("int cap=m->pattern[p]=='S' && m->window<s->capacity ? m->window:s->capacity;"in resident,
            "resident capacity source")
    return "\n".join(extract(h,name,sig)for name,sig in
                     (("dory_physical","static int "),("dory_cache_slot","static int "),
                      ("dory_state_reset","static void ")))+"\n"


def validate(rows):
    require(len(rows)==48,"eight profiles/six lifecycle stages")
    results=[]
    for cache in("per_loop","last_loop"):
        for cap in(256,1024,2048,8192):
            stages={r["stage"]:r for r in rows if r["cache"]==cache and r["capacity"]==cap}
            require(set(stages)=={"short_save","long_save","short_resave","reset_invalid","prepare_miss","prefix_free"},
                    "unique lifecycle coverage")
            slots=(72 if cache=="per_loop"else 27) if cap>1024 else 0
            retained=2560*4+slots*1024*4*256*8
            for name,r in stages.items():
                require(r["mock_live_prefix_bytes"]==r["reserved_device_payload_bytes"],"descriptor/source bytes")
                if name=="prefix_free":require(r["reserved_device_payload_bytes"]==0,"full prefix release")
                elif name=="short_save":
                    require(r["ring_slots"]==slots and r["reserved_device_payload_bytes"]==
                            2560*4+slots*22*4*256*8,"short payload")
                else:require(r["reserved_device_payload_bytes"]==retained,"retained high-water bytes")
            require(stages["short_resave"]["last_copy_ring_bytes"]==slots*22*4*256*8,"copy/reserve distinction")
            require(stages["reset_invalid"]["valid"]==stages["prepare_miss"]["valid"]==0,"miss invalidation")
            results.append(dict(cache=cache,capacity=cap,ring_slots=slots,
                                retained_after_miss_bytes=stages["prepare_miss"]["reserved_device_payload_bytes"],
                                last_short_copy_ring_bytes=stages["short_resave"]["last_copy_ring_bytes"]))
    return results


def run(compiler,preparation,directory,*,authorized=False):
    require(authorized is True,"explicit CPU descriptor G0 authorization")
    require(sys.platform=="win32","qualified Windows CPU compiler")
    preparation=Path(preparation).resolve();compiler=Path(compiler).resolve()
    require(baseline.digest(preparation)==frozen.PREP_SHA,"frozen untimed preparation")
    prep=json.loads(preparation.read_text(encoding="utf-8"));frozen.files_ok(prep["files"])
    require(str(compiler)in prep["files"],"qualified compiler identity")
    cfg_path=next(p for p in prep["files"]if Path(p).name=="config.json")
    cfg=json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    require([cfg[k]for k in("hidden_size","num_key_value_heads","head_dim","sliding_window",
                           "input_layer_count","recurrent_layer_count","output_layer_count","num_loops")]
            ==[2560,4,256,1024,16,40,16,4],"actual memory geometry")
    require(cfg["layer_pattern"]=="S-S-S-*-"*9,
            "exact layer pattern")
    directory=Path(directory).resolve();directory.mkdir(exist_ok=False)
    sources=dict(prep["files"]);sources.update({str((ROOT/p).resolve()):baseline.digest(ROOT/p)for p in SOURCES})
    r=dict(passed=False,scope="actual prefix control flow,CPU-only descriptor backend;not CUDA/numerical parity",
           GPU_runs=0,timing_runs=0,candidate_implemented=False,performance_qualified=False)
    try:
        mapping=directory/"mapping.private.h";mapping.write_text(bindings(),encoding="utf-8")
        binary=directory/"retention-g0.exe";env,_=baseline.clean_environment(compiler)
        command=[str(compiler),*baseline.FLAGS,"-I"+str(directory),str((ROOT/SOURCES[0]).resolve()),
                 "-o",str(binary),"-lm"]
        baseline.run_leaf(command,env,60,directory,"build")
        parent=preparation.parent
        data=baseline.run_leaf([str(binary),"2560","4","256","1024",str(parent/"short.ids.u32le"),
                                str(parent/"long.ids.u32le")],env,10,directory,"probe")
        rows=[json.loads(line)for line in data.decode().splitlines()]
        summary=validate(rows);frozen.files_ok(sources)
        r.update(passed=True,rows=rows,summary=summary,sources=sources,build_command=command,
                 executable_sha256=baseline.digest(binary),native_CPU_probe_starts=1)
        return r
    except BaseException as error:r["failure"]=f"{type(error).__name__}: {error}";raise
    finally:
        r["files"]={str(p):baseline.digest(p)for p in directory.iterdir()if p.is_file()}
        (directory/"g0.private.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
