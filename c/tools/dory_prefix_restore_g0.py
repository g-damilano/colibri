"""CPU byte/interval model of valid-checkpoint restore work,not reclamation."""
import json
from pathlib import Path
import struct
from tools import dory_tokenizer_baseline as baseline

ROOT=baseline.ROOT
require=baseline.require
SOURCES=("c/tools/dory_prefix_restore_g0.py","c/tests/test_dory_prefix_restore_g0.py",
         "c/dory_prefix.h","c/dory.h","c/dory_cuda_resident.h",
         "c/dory_cuda_attention.cuh","c/dory_serve.h")


def spans(cap,rows,start,end):
    """Intersection of circular writes [start,end) with saved physical rows."""
    require(all(type(x)is int for x in(cap,rows,start,end))and
            1<=cap<=262144 and 0<=rows<=cap and 1<=start<=end<=2147483647,
            "bounded committed write interval")
    if not rows or start==end:return []
    if end-start>=cap:return [(0,rows)]
    a=start%cap;b=a+(end-start)
    circular=[(a,min(b,cap))]
    if b>cap:circular.append((0,b-cap))
    result=sorted((a,min(b,rows))for a,b in circular if a<rows and a<b)
    if len(result)==2 and result[0][1]==result[1][0]:
        return [(result[0][0],result[1][1])]
    return result


def plan(cap,n,position,*,valid=True,identity=True,device_failed=False,committed=True):
    require(valid and identity and not device_failed and committed,
            "valid matched nonfailed committed state required")
    require(type(n)is int and type(position)is int and 1<=n<=position,
            "checkpoint precedes committed position")
    return spans(cap,min(n,cap),n,position)


def source_contract():
    prefix=(ROOT/"c/dory_prefix.h").read_text(encoding="utf-8")
    dory=(ROOT/"c/dory.h").read_text(encoding="utf-8")
    resident=(ROOT/"c/dory_cuda_resident.h").read_text(encoding="utf-8")
    attention=(ROOT/"c/dory_cuda_attention.cuh").read_text(encoding="utf-8")
    require("else p->dirty=1;"in prefix and "s->position<p->n"in prefix,
            "before-write validity and conservative dirty bit")
    require("int rows=n<g->cap[slot]?n:g->cap[slot];"in prefix and
            "if(m->pattern[physical]!='S' || g->cap[slot]>=s->capacity)continue;"in prefix,
            "saved ring scope")
    require("p->regions[h].n=(size_t)rows*m->hd;"in prefix and
            "if(p->dirty)"in prefix and
            "if(p->rows[slot] && !dory_prefix_ring_copy(s,slot,1))goto failed;"in prefix,
            "dirty restore currently copies every saved row")
    require("cc_copy(g->h,0,p->hidden,0,m->d)"in prefix and
            "memcpy(s->logits,p->logits,(size_t)m->vocab*4);"in prefix,
            "hidden and host logits remain necessary")
    require("s->position+=rows;return 0;"in resident and
            "g->failed=1;cc_finish();"in resident and
            "dory_prefix_invalidate(s);return -1;"in dory,
            "position advances only successful device forward,failures invalidate/latch")
    require("p.position % p.cap" in attention and "t % p.cap"in attention,
            "attention writes/reads physical ring rows")
    require("m->last_loop && p >= m->ni && p < m->ni + m->nr ? p : virtual_layer"in dory,
            "last-loop cache-slot alias rule")
    return dict(current_dirty_restore_copies_all_saved_rows=True,
                committed_position_exposes_write_interval=True,
                hidden_and_host_logits_restore_retained=True,
                reclamation_or_valid_eviction=False)


def witness(cap,n,advance,aliases=1):
    """Two heads,K/V,three words/row;whole-buffer bytes,not arithmetic inference."""
    require(1<=cap<=32 and 1<=n<=2*cap and 0<=advance<=2*cap+1 and
            aliases in(1,4),"bounded synthetic byte witness")
    heads,width=2,3;rows=min(n,cap);row_bytes=width*4
    buffers=[bytearray().join(struct.pack("<I",100000*k+i)
                             for i in range(heads*cap*width))for k in(1,2)]
    saved=[b"".join(bytes(b[h*cap*row_bytes:(h*cap+rows)*row_bytes])
                    for h in range(heads))for b in buffers]
    frozen=tuple(saved)
    for pos in range(n,n+advance):
        for writer in range(aliases):
            for kind,b in enumerate(buffers):
                for h in range(heads):
                    for col in range(width):
                        off=((h*cap+pos%cap)*width+col)*4
                        b[off:off+4]=struct.pack("<I",10000000+pos*1000+writer*100+kind*10+h*3+col)
    reference=[bytearray(b)for b in buffers];selective=[bytearray(b)for b in buffers]
    selected=plan(cap,n,n+advance)
    for dsts,intervals in((reference,[(0,rows)]),(selective,selected)):
        for kind,dst in enumerate(dsts):
            for h in range(heads):
                for a,b in intervals:
                    out=(h*cap+a)*row_bytes;src=(h*rows+a)*row_bytes
                    dst[out:out+(b-a)*row_bytes]=saved[kind][src:src+(b-a)*row_bytes]
    require(reference==selective and tuple(saved)==frozen,
            "whole K/V byte equality and valid checkpoint preservation")
    return dict(cap=cap,n=n,advance=advance,aliases=aliases,spans=selected,
                original_rows=rows,selected_rows=sum(b-a for a,b in selected),
                compared_bytes=2*heads*cap*row_bytes)


def slot_count(cfg,last_loop):
    ni,nr,loops=cfg["input_layer_count"],cfg["recurrent_layer_count"],cfg["num_loops"]
    pattern=cfg["layer_pattern"];end=ni+nr*loops
    slots=set()
    for v in range(len(pattern)+nr*(loops-1)):
        p=v if v<ni else ni+(v-ni)%nr if v<end else ni+nr+v-end
        if pattern[p]!="S":continue
        slots.add(p if last_loop and ni<=p<ni+nr else v)
    return len(slots)


def analyze(config):
    config=Path(config).resolve()
    require(baseline.digest(config)=="398cd79a09dc9500d3245dc0132e109f10bf90eda0a47e25791337b5b82f1801",
            "retained metadata identity")
    cfg=json.loads(config.read_text(encoding="utf-8"));contract=source_contract()
    witnesses=[witness(c,n,a,aliases)for c in(1,2,4,8,16)
               for n in sorted({1,c,c+1,2*c})
               for a in sorted({0,1,c-1,c,c+1,2*c+1})for aliases in(1,4)]
    examples=[]
    for last_loop in(False,True):
        slots=slot_count(cfg,last_loop);require(slots==(27 if last_loop else 72),"actual ring slot alias count")
        for n,advance in((19,3),(1023,3),(1024,3),(1053,3),(1053,1024)):
            chosen=plan(1024,n,n+advance);rows=sum(b-a for a,b in chosen)
            unit=slots*cfg["num_key_value_heads"]*cfg["head_dim"]*8
            examples.append(dict(cache="last_loop"if last_loop else"per_loop",n=n,advance=advance,
                original_ring_copy_bytes=min(n,1024)*unit,modeled_ring_copy_bytes=rows*unit,
                selected_spans=chosen,hidden_device_copy_bytes=cfg["hidden_size"]*4))
    files={str((ROOT/f).resolve()):baseline.digest(ROOT/f)for f in SOURCES}
    files[str(config)]=baseline.digest(config)
    return dict(passed=True,scope="CPU interval/byte feasibility for restoring valid saved rings,not native CUDA",
        source_contract=contract,files=files,witnesses=witnesses,examples=examples,
        witness_count=len(witnesses),compared_bytes=sum(w["compared_bytes"]for w in witnesses),
        decision="LOGICAL_SUBSET_FEASIBLE_ASYNC_AND_USEFUL_WORKLOAD_GATES_UNRESOLVED",
        production_candidate_implemented=False,G1_selected=False,performance_qualified=False,
        GPU_runs=0,native_runs=0,serving_requests=0,timing_runs=0)


def record(config,directory):
    directory=Path(directory).resolve();require(not directory.exists(),"fresh G0 receipt directory")
    r=analyze(config);directory.mkdir(exist_ok=False)
    (directory/"g0.private.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    require(all(baseline.digest(f)==h for f,h in r["files"].items()),"unchanged source and metadata")
    return r
