"""Source-bound FIFO/layout/failure contract; CPU model, not CUDA qualification."""
import json
from pathlib import Path
import re
import struct
from tools import dory_tokenizer_baseline as baseline
from tools import dory_prefix_restore_g0 as interval

ROOT=baseline.ROOT
require=baseline.require
SOURCES=("c/tools/dory_prefix_restore_contract.py","c/tests/test_dory_prefix_restore_contract.py",
         "c/tools/dory_prefix_restore_g0.py","c/dory_prefix.h","c/dory.h",
         "c/dory_cuda_resident.h","c/dory_cuda_attention.cuh","c/dory_serve.h",
         "c/cuda_chain.cu","c/backend_gpu_compat.h","c/cuda_chain.h")


def body(text,name):
    start=text.index(name+"(")
    return text[start:text.index("\n}",start)+2]


def source_map():
    texts={name:(ROOT/name).read_text(encoding="utf-8")for name in SOURCES[3:]}
    prefix=texts["c/dory_prefix.h"];resident=texts["c/dory_cuda_resident.h"]
    kernels=texts["c/dory_cuda_attention.cuh"];chain=texts["c/cuda_chain.cu"]
    serve=texts["c/dory_serve.h"];dory=texts["c/dory.h"]
    interval.source_contract()
    sites=[]
    for name,guard in(("dory_scores_kernel","!blockIdx.y && h % (p.heads / p.kv_heads) == 0"),
                       ("dory_attention_fused_kernel","h%(p.heads/p.kv_heads)==0")):
        code=body(kernels,name);require(guard in code,"unique KV-head writer guard")
        require(len(re.findall(r"\bkc\[[^\n]+\]\s*=",code))==1 and
                len(re.findall(r"\bvc\[[^\n]+\]\s*=",code))==1 and
                "p.position" in code and "p.cap"in code,"mapped cache writer sites")
        sites.append(dict(path="c/dory_cuda_attention.cuh",symbol=name,
                          line=kernels[:kernels.index(name+"(")].count("\n")+1,
                          role="current-token K/V commit;one physical row per KV head"))
    forward=body(resident,"dory_device_forward_rows")
    require("pos+r,g->cap[slot],win"in forward and
            forward.index("cc_submit(0)")<forward.index("s->position+=rows;return 0;"),
            "accepted enqueue position follows frame submit")
    require("(rows>1 && (m->last_loop || s->trace))"in forward,
            "aliased last-loop multirow schedule excluded")
    require(forward.index("cc_read(g->logits")<forward.index("s->position+=rows;return 0;")and
            "if(need_logits)"in forward,"headful success observes completion through read")
    require("g->failed=1;cc_finish();"in forward and
            "dory_prefix_invalidate(s);return -1;"in dory,"partial forward failure gates restore")
    for name,tokens in(
        ("cc_begin",("c->in_frame = 1;","return 1;")),
        ("cc_submit",("cudaEventRecord(c->ev, c->stream)","if (!wait) return 1;")),
        ("cc_read",("if (!cc_finish()) return 0;","cudaMemcpyDeviceToHost")),
        ("cc_finish",("cudaStreamSynchronize(c->stream)","cudaStreamSynchronize(c->cs)")),
        ("cc_copy_regions",("c->stream","CcRegK k;","cc_grid_of(","cudaMemcpyAsync")),
        ("cc_copy",("c->stream","cudaMemcpyAsync")),
    ):
        code=body(chain,name)
        require(all(t in code for t in tokens),"backend stream/descriptor boundary: "+name)
        sites.append(dict(path="c/cuda_chain.cu",symbol=name,
                          line=chain[:chain.index(name+"(")].count("\n")+1,
                          role="source ordering/transfer boundary,not native completion receipt"))
    prepare=body(prefix,"dory_prefix_prepare")
    require(prepare.index("cc_copy(g->h")<prepare.index("dory_prefix_ring_copy(s,slot,1)")<
            prepare.index("cc_submit(0)")<prepare.index("s->position=p->n;"),
            "restore enqueue before host rollback publication")
    require("p->valid=0;s->device->failed=1;"in prepare,"restore failure invalidates/latches")
    require("if (dory_control(&wire, cmd.id, &eof))"in serve and
            "if(dory_device_forward_rows"not in serve and
            "dory_prefill_logits(&state,ids+i,rows" in serve,"cancel at forward/chunk boundaries")
    require("cc_begin"not in body(dory,"dory_state_reset"),"reset invalidates metadata,not device memory")
    compat=texts["c/backend_gpu_compat.h"]
    require("cudaLaunchAttributeProgrammaticStreamSerialization"in compat and
            "griddepcontrol.wait;"in compat,"optional launch mode cannot be ignored")
    require("typedef struct { size_t dst, src, n; } CcRegion;"in texts["c/cuda_chain.h"],
            "native region layout uses size_t float indices/counts")
    return dict(sites=sites,
        mapped_device_writers=["attention current-row commit","prefix restore through cc_copy_regions"],
        snapshot_direction="live to shadow,not a live-ring writer",
        other_boundaries=["allocation without initialization","free ends ownership","reset changes metadata only"],
        position_semantics="accepted successful enqueue extent;headless success need not be retired",
        stream_scope="Dory same-owner context compute stream;no ring-copy use of copy stream in mapped calls",
        descriptor_lifetime="regions consumed into launch-by-value or memcpy arguments before return",
        optional_PDL_native_ordering_qualified=False,native_G1_selected=False)


def regions(cap,rows,heads,width,spans):
    """Offsets/counts in floats, snapshot packed by saved rows, live by cap."""
    require(all(type(v)is int for v in(cap,rows,heads,width))and
            1<=cap<=262144 and 1<=rows<=cap and 1<=heads<=64 and 1<=width<=8192,
            "bounded region geometry")
    require(len(spans)<=2,"at most two spans")
    previous=0;groups=[]
    for a,b in spans:
        require(type(a)is int and type(b)is int and previous<=a<b<=rows,"sorted disjoint saved spans")
        previous=b
        group=tuple(( (h*cap+a)*width,(h*rows+a)*width,(b-a)*width)for h in range(heads))
        require(all(d+n<=heads*cap*width and s+n<=heads*rows*width for d,s,n in group),
                "preflight every descriptor before mutation")
        groups.append(group)
    return tuple(groups)


class QueueModel:
    """Owned, immutable geometry and FIFO stream are assumptions tested adversarially."""
    def __init__(self,cap,n,selective,aliases=1):
        require(1<=n and 1<=cap<=32 and aliases in(1,4),"bounded queue witness")
        self.cap,self.n,self.rows=cap,n,min(cap,n)
        self.heads,self.width=2,2
        self.pos=n;self.h=n;self.logits=n;self.saved_h=None
        self.valid=True;self.failed=False;self.dirty=False
        self.selective=selective;self.aliases=aliases;self.epoch=0
        self.live=[[100000*k+i for i in range(self.heads*cap*self.width)]for k in(1,2)]
        self.shadow=[[0]*(self.heads*self.rows*self.width)for _ in range(2)]
        self.pending=[("save",None)]

    def latch(self):
        self.failed=True;self.valid=False

    def forward(self,rows,*,head=False,fail_after=None):
        require(self.valid and not self.failed and 1<=rows<=8,"owned usable forward")
        require(not(self.aliases==4 and rows>1),"last_loop batching prohibited")
        self.dirty=True;self.epoch+=1
        for r in range(rows):
            if fail_after==r:self.latch();return False
            self.pending.append(("write",(self.pos+r,self.epoch,self.aliases)))
        if fail_after==rows:self.latch();return False
        if head and not self.drain():return False
        self.pos+=rows
        if head:self.logits=self.pos
        return True

    def restore(self,*,fail_after=None,submit_ok=True,identity=True):
        require(self.valid and not self.failed and identity and self.pos>=self.n,
                "restore admission fail-closed")
        if not self.dirty:return True
        spans=interval.plan(self.cap,self.n,self.pos)if self.selective else[(0,self.rows)]
        groups=regions(self.cap,self.rows,self.heads,self.width,spans)
        tasks=[("hidden",None)]
        for group in groups:
            for kind in range(2):tasks.append(("copy",(kind,group)))
        for i,task in enumerate(tasks):
            if fail_after==i:self.latch();return False
            self.pending.append(task)
        if not submit_ok or fail_after==len(tasks):self.latch();return False
        # Host rollback may publish while copies remain queued.
        self.pos=self.n;self.logits=self.n;self.dirty=False
        return True

    def drain(self,fail_at=None):
        count=0
        while self.pending:
            if fail_at==count:self.latch();return False
            op,args=self.pending.pop(0);count+=1
            if op=="save":
                self.saved_h=self.h
                for kind in range(2):
                    for h in range(self.heads):
                        a=h*self.cap*self.width;b=h*self.rows*self.width
                        self.shadow[kind][b:b+self.rows*self.width]=self.live[kind][a:a+self.rows*self.width]
            elif op=="write":
                pos,epoch,aliases=args
                for writer in range(aliases):
                    for kind in range(2):
                        for h in range(self.heads):
                            a=(h*self.cap+pos%self.cap)*self.width
                            self.live[kind][a:a+self.width]=[1000000+pos*1000+epoch*100+writer*10+kind*4+h*2+j
                                                            for j in range(self.width)]
                self.h=10000+pos*10+epoch
            elif op=="hidden":self.h=self.saved_h
            elif op=="copy":
                kind,group=args
                for d,s,n in group:self.live[kind][d:d+n]=self.shadow[kind][s:s+n]
            else:raise ValueError("unknown queued operation")
        return True

    def bytes(self):
        values=self.live[0]+self.live[1]+[self.h,self.logits,self.pos]
        return struct.pack("<"+"I"*len(values),*values)


def scenarios():
    results=[]
    for cap,n in((4,2),(4,4),(4,7),(8,7),(8,8),(8,15)):
        for aliases in(1,4):
            for head in(False,True):
                a,b=(QueueModel(cap,n,selective,aliases)for selective in(False,True))
                row_count=1 if aliases==4 else 3
                for round_ in range(4):
                    for state in(a,b):
                        require(state.forward(row_count,head=head),"accepted forward")
                        require(state.restore(),"restore enqueue")
                        require(state.restore(),"repeated clean prepare")
                    # Next forward may occur before old restore retires.
                require(a.drain()and b.drain()and a.bytes()==b.bytes()and a.shadow==b.shadow,
                        "queued repeated restore whole-buffer parity")
                results.append(dict(cap=cap,n=n,aliases=aliases,head=head,rounds=4,
                                    complete_bytes=len(a.bytes())))
    return results


def record(directory):
    directory=Path(directory).resolve();require(not directory.exists(),"fresh contract directory")
    files={str((ROOT/f).resolve()):baseline.digest(ROOT/f)for f in SOURCES}
    mapping=source_map();cases=scenarios()
    receipt=dict(passed=True,scope="CPU source/FIFO/layout/failure contract,not native CUDA",
        files=files,source_map=mapping,scenarios=cases,
        decision="CONTRACT_SPECIFIED_NATIVE_PDL_ORDERING_AND_CUDA_CORRECTNESS_HOLD",
        G1_selected=False,production_candidate_implemented=False,
        performance_qualified=False,native_runs=0,GPU_runs=0,timing_runs=0,serving_requests=0)
    directory.mkdir(exist_ok=False)
    (directory/"contract.private.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    require(all(baseline.digest(f)==h for f,h in files.items()),"unchanged contract bindings")
    return receipt
