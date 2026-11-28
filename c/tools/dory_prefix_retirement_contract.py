"""CPU-only bounded contract model.Not actual prefix/CUDA reclamation."""
from dataclasses import dataclass
import hashlib
import json

from tools import dory_tokenizer_baseline as baseline
from tools import dory_prefix_retention_g0 as retention

require=baseline.require
CONTRACT="docs/experiments/dory-native/prefix-retirement-contract.json"


def contract():
    p=json.loads((baseline.ROOT/CONTRACT).read_text(encoding="utf-8"))
    require(p["execution_enabled"]is False and p["reclamation_candidate_implemented"]is False,
            "specification only")
    return p


def source_gap():
    cu=(baseline.ROOT/"c/cuda_chain.cu").read_text(encoding="utf-8")
    prefix=(baseline.ROOT/"c/dory_prefix.h").read_text(encoding="utf-8")
    free=retention.extract(cu,"cc_free","static void ")
    finish=retention.extract(cu,"cc_finish","static int ")
    teardown=retention.extract(prefix,"dory_prefix_free","static void ")
    require("cudaStreamSynchronize(c->stream)"in free and
            "cudaStreamSynchronize(c->cs)"in free and "cudaFree(b->d);"in free and
            "(void)cudaGetLastError();"in free,"current void free/error gap")
    require("cc_ok(c, cudaStreamSynchronize(c->stream)"in finish and
            "cc_ok(c, cudaStreamSynchronize(c->cs)"in finish,"two stream completion scope")
    require("cc_finish();cc_free(p->hidden);"in teardown,"teardown does not check finish result")
    return dict(checked_completion_API_exists=True,checked_release_API_exists=False,
                actual_backend_retirement_qualified=False,G1_selected=False,execution_enabled=False)


@dataclass(frozen=True)
class Fence:
    owner: str
    generation: int


class RingContract:
    """Small byte fixtures and explicit leases;not a device/ABI emulator."""
    def __init__(self,owner="state-A",slots=("recurrent","recurrent","output")):
        self.limits=contract()["bounds"]
        self.owner=owner;self.slots=tuple(dict.fromkeys(slots))
        require(0<len(self.slots)<=self.limits["unique_slots"],"bounded unique owners")
        self.buffers={};self.next_id=0;self.leases={};self.next_lease=0
        self.generation=0;self.valid=False;self.failed=False;self.retiring=False
        self.proof=None;self.events=0;self.confirmed_released_bytes=0;self.unknown=set()
        self.metadata=(b"hidden",b"logits",())

    def event(self):
        require(not self.failed,"quarantined:no retry/reset")
        require(not self.retiring,"admissions closed during retirement")
        require(self.events<self.limits["scenario_events"],"scenario budget")
        self.events+=1

    def change(self):
        self.generation+=1;self.proof=None

    def snapshot(self):
        return (self.valid,self.metadata,tuple(sorted((k,v["id"],v["capacity"],v["payload"])
                                                     for k,v in self.buffers.items())))

    def save(self,rows):
        self.event()
        require(type(rows)is int and 0<rows<=self.limits["rows"],"row budget")
        if self.leases:return "HOLD_PENDING_USERS"
        for slot in self.slots:
            for plane in("K","V"):
                key=(slot,plane);old=self.buffers.get(key)
                capacity=max(rows,old["capacity"]if old else 0)
                if old is None or capacity!=old["capacity"]:
                    self.next_id+=1
                    value=dict(id=self.next_id,capacity=capacity,payload=bytes(capacity*4))
                else:value=dict(old)
                used=rows*4
                value["payload"]=bytes([rows])*used+value["payload"][used:]
                self.buffers[key]=value
        self.metadata=(b"hidden",b"logits",tuple(range(rows)))
        self.valid=True;self.change();return "SAVED"

    def invalidate(self):
        self.event();self.valid=False;self.change()

    def lease(self,stream):
        self.event();require(stream in("compute","copy"),"known stream")
        require(len(self.leases)<self.limits["pending_leases"],"lease budget")
        require(self.buffers,"owned rings")
        self.next_lease+=1
        self.leases[self.next_lease]=(stream,tuple(v["id"]for v in self.buffers.values()))
        self.change();return self.next_lease

    def complete(self,lease,ok=True):
        self.event();require(lease in self.leases,"live lease")
        if ok is not True:
            self.failed=True;self.proof=None;return "QUARANTINED_COMPLETION"
        ids=self.leases.pop(lease)[1]
        if not set(ids)<={v["id"]for v in self.buffers.values()}:
            self.failed=True;self.proof=None
            raise ValueError("pending user saw freed buffer")
        self.change();return "COMPLETED"

    def fence(self,compute_ok=True,copy_ok=True):
        self.event()
        if compute_ok is not True or copy_ok is not True:
            self.failed=True;self.proof=None;return None
        if self.leases:return None
        self.proof=Fence(self.owner,self.generation);return self.proof

    def eligibility(self,*,prefix_enabled=True,resident=True,capacity=2048,window=1024,
                    invalid_window_evidence=False,checked_release=False):
        if self.failed:return "HOLD_QUARANTINED"
        if self.valid:return "PRESERVE_VALID_CHECKPOINT"
        require(type(capacity)is int and type(window)is int and capacity>0 and window>0,
                "integer positive eligibility geometry")
        if prefix_enabled is not True or resident is not True or capacity<=window or not self.buffers:return "OUT_OF_SCOPE"
        if invalid_window_evidence is not True:return "HOLD_ELIGIBILITY_UNKNOWN"
        if self.leases:return "HOLD_PENDING_USERS"
        if checked_release is not True:return "HOLD_UNCHECKED_BACKEND"
        return "MODEL_ELIGIBLE_ONLY"

    def retire(self,proof,*,invalid_window_evidence=False,checked_release=False,
               fail_at=None,unknown_at=None):
        self.event()
        decision=self.eligibility(invalid_window_evidence=invalid_window_evidence,
                                  checked_release=checked_release)
        if decision!="MODEL_ELIGIBLE_ONLY":return dict(decision=decision,released_bytes=0)
        if proof is None or proof is not self.proof or proof.owner!=self.owner or \
                proof.generation!=self.generation:
            return dict(decision="HOLD_STALE_OR_FOREIGN_PROOF",released_bytes=0)
        self.retiring=True;released=0
        try:
            for i,key in enumerate(sorted(self.buffers)):
                value=self.buffers[key]
                if i==fail_at or i==unknown_at:
                    self.failed=True
                    if i==unknown_at:self.unknown.add(value["id"])
                    return dict(decision="QUARANTINED_RELEASE",released_bytes=released,
                                unconfirmed_buffer_id=value["id"])
                released+=len(value["payload"]);del self.buffers[key]
            return dict(decision="MODEL_RELEASE_CONFIRMED",released_bytes=released)
        finally:
            self.confirmed_released_bytes+=released
            self.retiring=False;self.change()


def scenarios():
    results={}
    m=RingContract();m.save(64);m.save(4);before=m.snapshot()
    r=m.retire(m.fence(),invalid_window_evidence=True,checked_release=True)
    require(r["decision"]=="PRESERVE_VALID_CHECKPOINT"and m.snapshot()==before,"valid preservation")
    results["valid_short_after_long_preserved"]=True
    m=RingContract();m.save(64);a=m.lease("compute");b=m.lease("copy");m.invalidate()
    require(m.fence()is None,"invalidation not retirement")
    r=m.retire(None,invalid_window_evidence=True,checked_release=True)
    require(r["decision"]=="HOLD_PENDING_USERS","both streams")
    m.complete(a);require(m.fence()is None,"copy still pending");m.complete(b)
    proof=m.fence();before=m.snapshot()
    require(m.retire(proof)["decision"]=="HOLD_ELIGIBILITY_UNKNOWN"and m.snapshot()==before,"unknown traffic")
    require(m.retire(proof,invalid_window_evidence=True)["decision"]=="HOLD_UNCHECKED_BACKEND",
            "current backend cannot authorize release")
    metadata=m.metadata
    r=m.retire(proof,invalid_window_evidence=True,checked_release=True)
    require(r["released_bytes"]==1024 and not m.buffers and m.metadata==metadata,"unique model owners only")
    results["two_streams_and_checked_mock_ack_required"]=True
    for stream in("compute","copy"):
        for ok in(False,None):
            m=RingContract();m.save(4);m.invalidate()
            args={stream+"_ok":ok};require(m.fence(**args)is None and m.failed,"failed finish latches")
    results["failed_or_unknown_completion_quarantined"]=4
    for unknown in(False,True):
        for at in range(4):
            m=RingContract();m.save(4);m.invalidate()
            args={"unknown_at"if unknown else"fail_at":at}
            r=m.retire(m.fence(),invalid_window_evidence=True,checked_release=True,**args)
            require(m.failed and len(m.buffers)==4-at and r["released_bytes"]==at*16,
                    "partial cleanup is not rollback")
            try:m.save(4)
            except ValueError:pass
            else:raise ValueError("failed cleanup reused")
    results["partial_release_failure_or_unknown_positions"]=8
    m=RingContract()
    for _ in range(16):
        m.save(64);m.save(4);before=m.snapshot()
        require(m.retire(m.fence(),invalid_window_evidence=True,checked_release=True)["released_bytes"]==0
                and m.snapshot()==before,"never shrink a valid checkpoint")
        m.invalidate();proof=m.fence()
        require(m.retire(proof,invalid_window_evidence=True,checked_release=True)["released_bytes"]==1024,
                "bounded repeated growth")
    results["grow_short_preserve_invalidate_mock_release_rounds"]=16
    require(m.events<=256,"event ceiling")
    return dict(passed=True,source_gap=source_gap(),scenarios=results,
                execution_enabled=False,actual_backend_retirement_qualified=False,
                candidate_implemented=False,GPU_runs=0,timing_runs=0,performance_qualified=False)
