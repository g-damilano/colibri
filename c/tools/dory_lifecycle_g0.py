"""CPU-only G0:metadata scale-upload staging and lifecycle applicability.

No production patch,CUDA import,model weights,backend launch or timing.
"""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def require(condition,message):
    if not condition:
        raise ValueError(message)


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def scale_plan(document):
    """Same physical-layer sizes as resident initializer,not virtual-loop copies."""
    md = document["metadata"]
    d,f = md["dory.embedding_length"],md["dory.feed_forward_length"]
    nh,hd = md["dory.attention.head_count"],md["dory.attention.key_length"]
    layers,pattern = md["dory.block_count"],md["dory.layer_pattern"]
    require(all(type(x) is int and 0 < x <= 1<<20 for x in (d,f,nh,hd,layers)),
            "positive supported geometry")
    require(nh*hd <= 1<<20 and len(pattern)==layers and set(pattern)<=set("-S*"),
            "physical pattern/geometry")
    tensors = {t["name"]:t for t in document["tensors"]}
    out = tensors["output.weight"]
    require(out["rank"]==2 and len(out["dims"])==2 and out["dims"][0]==d,
            "output tensor shape")
    vocab = out["dims"][1]
    require(type(vocab) is int and 0 < vocab <= 1<<24,"vocabulary bound")
    q = nh*hd
    cursor,entries = 0,[]
    def add(name,elements):
        nonlocal cursor
        require(elements > 0 and cursor+4*elements <= 64*1024*1024,"bounded scale staging")
        entries.append(dict(name=name,elements=elements,offset_bytes=cursor,bytes=4*elements))
        cursor += 4*elements
    for p,kind in enumerate(pattern):
        add(f"alpha[{p}]",d)
        add(f"gs[{p}]",f if kind=="-" else q)
        add(f"us[{p}]" if kind=="-" else f"qs[{p}]",f if kind=="-" else q)
    add("os",vocab)
    old_scratch_bytes = 4*max(d,f,q,vocab)
    return dict(entries=entries,physical_layers=layers,scale_uploads=len(entries),
                scale_payload_bytes=cursor,original_reused_host_scratch_bytes=old_scratch_bytes,
                immutable_scale_staging_bytes=cursor,
                extra_scale_phase_host_payload_bytes=cursor-old_scratch_bytes,
                device_scale_allocations_unchanged=len(entries),
                baseline_explicit_init_waits=len(entries)+2+1,
                proposed_explicit_init_waits=1+2+1,
                proposed_explicit_wait_calls_removed=len(entries)-1,
                ready_before_requests=True,warm_request_wait_calls_removed=0,
                latency_gain_estimated=False,VRAM_gain_estimated=False,
                precision="Original FP32 scale expressions/grouping must remain unchanged")


def source_contract(resident,serve,chain):
    """Narrow fail-closed source anchors,not a general C parser or arithmetic proof."""
    upload = resident.split("static CcBuf *dory_device_upload",1)[1].split(
        "static int dory_device_weight",1)[0]
    require("cc_write(b,0,x,(size_t)n*4)" in upload,"resident async upload call")
    scales = resident.split("/* Small, immutable scales:",1)[1].split(
        "size_t csn=",1)[0]
    for anchor in ("for(int p=0;p<m->layers && ok;p++)",
                   "fabsf(l->alpha[j]*(m->alpha_init/m->init_std))",
                   "sqrtf((float)m->d)*l->gate_scale[j]",
                   "float a=l->gate_scale[j]*(sqrtf(m->gate_init)/m->init_std);tmp[j]=a*a;",
                   "sqrtf((float)m->d)*l->up_scale[j]",
                   "float a=l->qk_scale[j]*(sqrtf((float)m->hd)/m->init_std);tmp[j]=a*a;",
                   "m->output_scale[j]*(1.f/m->init_std)","free(tmp);"):
        require(anchor in scales,"scale expression/schedule changed")
    require(scales.count("cc_finish()")==5,"scale branch synchronization source changed")
    initializer = serve.index("dory_state_init(&state, m, context, threads)")
    ready = serve.index("coli_serve_write_ready_caps(")
    requests = serve.index("while (!eof)")
    require(initializer < ready < requests and serve.count("dory_state_init(")==1,
            "state initialization must be outside request loop")
    body = serve[requests:]
    require("dory_state_reset(&state)" in body and
            "dory_prefix_prepare(&state,ids,n)" in body,
            "request state reuse/prefix path changed")
    require(body.count("tok_encode(")==1 and
            body.index("tok_encode(") < body.index("dory_prefix_prepare(&state,ids,n)"),
            "request tokenization/prefix ordering changed")
    write = chain.split("static int cc_write(",1)[1].split("static int cc_read(",1)[0]
    require("cudaMemcpyAsync(" in write and "cudaMemcpyHostToDevice, c->stream)" in write,
            "borrowed host async write contract")
    return dict(passed=True,scope="Source anchors only;new edits require review",
                init_before_READY=True,one_state_reused_across_requests=True,
                request_tokenization_precedes_prefix_reuse=True,
                tokenizer_elapsed_fraction_unknown=True,
                async_host_source_lifetime_required=True)


class DeferredCopies:
    """Adversarial CPU transport:borrow source until finish,never snapshot on submit."""
    def __init__(self):
        self.pending,self.outputs = [],[]
        self.waits,self.failed,self.fenced = 0,False,True

    def submit(self,source):
        require(not self.failed,"permanent transport failure")
        self.pending.append(memoryview(source))
        self.fenced = False

    def finish(self,*,fail=False):
        require(not self.failed,"permanent transport failure")
        self.waits += 1
        if fail:
            self.failed = True
            return False
        self.outputs.extend(bytes(view) for view in self.pending)
        self.pending.clear()
        self.fenced = True
        return True

    def release_staging(self):
        require(self.fenced and not self.pending and not self.failed,
                "staging release without successful completion proof")


def lifetime_discriminator(plan):
    """Byte movement only;does NOT recompute FP scale arithmetic or infer CUDA timings."""
    entries = plan["entries"]
    expected = [bytes([(i+1)%251])*e["bytes"] for i,e in enumerate(entries)]
    scratch = bytearray(max(e["bytes"] for e in entries))
    baseline,unsafe,staged = DeferredCopies(),DeferredCopies(),DeferredCopies()
    for payload in expected:
        scratch[:len(payload)] = payload
        baseline.submit(memoryview(scratch)[:len(payload)])
        require(baseline.finish(),"baseline completion")
    baseline.release_staging()
    for payload in expected:
        scratch[:len(payload)] = payload
        unsafe.submit(memoryview(scratch)[:len(payload)])
    require(unsafe.finish(),"unsafe demonstration completion")
    backing = bytearray(plan["immutable_scale_staging_bytes"])
    for entry,payload in zip(entries,expected):
        begin,end = entry["offset_bytes"],entry["offset_bytes"]+entry["bytes"]
        backing[begin:end] = payload
        staged.submit(memoryview(backing)[begin:end])
    require(staged.finish(),"staged completion")
    staged.release_staging()
    require(baseline.outputs==expected and staged.outputs==expected,"complete staged payload parity")
    mismatches = sum(a!=b for a,b in zip(unsafe.outputs,expected))
    require(mismatches > 0,"naive fence elision must fail this adversarial model")
    return dict(passed=True,baseline_waits=baseline.waits,staged_waits=staged.waits,
                compared_scale_buffers=len(entries),
                compared_scale_bytes=sum(map(len,expected)),
                naive_reused_scratch_mismatched_buffers=mismatches,
                staged_complete_buffer_bitwise_equal=True,
                scope="CPU asynchronous byte-lifetime model,not CUDA/arithmetic qualification")


def audit():
    inventory = ROOT/"docs/experiments/dory-native/inventory.json"
    paths = [inventory,ROOT/"c/dory_cuda_resident.h",ROOT/"c/dory_serve.h",ROOT/"c/cuda_chain.cu",
             ROOT/"c/tok.h",ROOT/"c/tests/dory_tokenize_harness.c"]
    plan = scale_plan(json.loads(inventory.read_text()))
    contract = source_contract(*(p.read_text() for p in paths[1:4]))
    return dict(experiment_id="EXP-DORY-LIFECYCLE-G0-001",passed=True,
                source_lf_sha256={str(p.relative_to(ROOT)).replace("\\","/"):lf_sha(p) for p in paths},
                source_contract=contract,plan=plan,lifetime=lifetime_discriminator(plan),
                GPU_runs=0,model_weights_loaded=False,production_changed=False,
                candidate_timing_allowed=False,performance_qualified=False,promotion=False)
