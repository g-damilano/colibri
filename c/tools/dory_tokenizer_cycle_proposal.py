"""Disabled reference-only wall/cycle diagnostic proposal and offline CPU model.

No subprocess,OS counter,tokenizer call or performance release exists here.
"""
import hashlib
import json
import math
import statistics

from tools import dory_tokenizer_baseline as baseline

require=baseline.require


def proposal():
    return dict(
        experiment_id="EXP-CPU-TOKENIZE-CYCLES-DESIGN-001",schema=1,
        question="Does a reference wall excursion co-occur with changed owned-thread cycle counts?",
        hypothesis="A wall excursion may dissociate from thread-cycle change;this is not scheduling-cause proof.",
        scope="New reference-only diagnostic,not replacement G2 controls or candidate comparison",
        frozen_release_identity_sha256="4cd04c8ccdfdce3dd8e4e885daf7eba54fac14b63b7840c1aa085103579d8174",
        isolated_G1_receipt_sha256="a07654b446f432084486c5e1d127402fa4115c4626289fa079acc1cceb187f75",
        workers=[dict(id=f"CYCLE-{i}",case=case,
                      pair_orders=["AB","BA","BA","AB"] if i%2 else ["BA","AB","AB","BA"])
                 for i,case in enumerate(("long","short","short","long"),1)],
        modules=["reference"],warmup_encodes=8,encodes_per_batch=64,batches_per_worker=8,
        max_workers=4,max_total_encodes=2080,max_worker_seconds=15,max_native_seconds=14,
        max_campaign_seconds=75,max_total_measured_seconds=56,
        batch_ms_min=.25,batch_ms_max=2000.,rr_max_absolute_reduction=.02,
        rr_median_absolute_reduction=.01,early_late_median_drift=.05,
        max_counter_bracket_fraction=.001,
        clocks=dict(wall="QueryPerformanceCounter",secondary="QueryThreadCycleTime(GetCurrentThread())",
                    qpc_min_positive_tick_seconds_max=1e-6,
                    secondary_units="raw owned-thread cycles,user+kernel;never seconds or frequency"),
        metric="64reference tok_encode calls,caller output preallocated;load/render/IO/caller malloc excluded",
        stop="First identity/ID/guard/counter/clock/bracket/timer/noise/cleanup/deadline failure cancels laterworkers",
        no_retry=True,no_outlier_removal=True,no_warmup_search=True,
        scheduling_priority_affinity_power_clock_changes=False,
        native_recorder_qualified=False,execution_enabled=False,
        candidate_timing_allowed=False,reference_controls_qualified=False,GPU_runs=0,
        native_recorder_next="Implement/CPUqualify owned-thread snapshots,nonce Job containment and fail-stop;no timing release in this proposal")


def canonical(plan):
    return (json.dumps(plan,sort_keys=True,separators=(",",":"))+"\n").encode()


def seal(plan=None):
    return hashlib.sha256(canonical(proposal()if plan is None else plan)).hexdigest()


def validate_plan(plan):
    require(canonical(plan)==canonical(proposal()),"unchanged diagnostic design seal")
    require(plan["execution_enabled"] is False and plan["candidate_timing_allowed"] is False,
            "diagnostic release remains disabled")
    return seal(plan)


def release(*args,**kwargs):
    raise ValueError("execution disabled: dual-counter native recorder/Job path not qualified;no timing release")


def integer(value,reason):
    require(type(value)is int and 0<=value<(1<<63),reason)
    return value


def ratio(a,b):
    return 1.-b/a


def replay_worker(spec,header,rows):
    """Offline synthetic/retained record validator,not a live counter recorder."""
    p=proposal()
    require(header["worker"]==spec["id"] and header["module"]=="reference" and
            header["thread_kind"]=="current_owned_thread" and
            type(header["thread_id"])is int and header["thread_id"]>0,"owned reference identity")
    frequency=integer(header["qpc_frequency"],"QPC frequency")
    tick=integer(header["qpc_min_positive_ticks"],"QPC tick")
    require(frequency>0 and 0<tick/frequency<=1e-6,"QPC frequency/granularity")
    first=integer(header["qpc_first"],"QPC origin");previous=first
    previous_cycles=integer(header["cycles_first"],"cycle origin")
    require(0<len(rows)<=8,"bounded diagnostic rows")
    wall=[];cycles=[];pairs=[];decision=None;signature="NO_WALL_EXCURSION_OBSERVED"
    for i,row in enumerate(rows):
        require(decision is None,"no rows after first failure")
        require(row["module"]=="reference" and type(row["ordinal"])is int and row["ordinal"]==i and
                type(row["encodes"])is int and 0<=row["encodes"]<=64 and
                row["epoch"]==("early" if i<4 else "late"),"diagnostic order/count/module")
        reason=None
        if row["counter_ok"] is not True:reason="INVALID_COUNTER"
        elif row["ids_match"] is not True or row["guards_ok"] is not True:reason="INVALID_IDS_GUARD"
        elif row["encodes"]!=64:reason="INVALID_WORK_COUNT"
        if reason is None:
            lo,hi,end,endhi=[integer(row[k],"integer QPC readings")for k in
                              ("qpc_start_lo","qpc_start_hi","qpc_end_lo","qpc_end_hi")]
            begin_cycles,end_cycles=[integer(row[k],"integer raw cycles")for k in ("cycles_begin","cycles_end")]
            if not(previous<=lo<=hi<end<=endhi and previous_cycles<=begin_cycles<end_cycles):
                reason="INVALID_CLOCK_COUNTER"
            else:
                duration=(end-hi)/frequency;overlap=((hi-lo)+(endhi-end))/(end-hi)
                if not(.00025<=duration<=2.):reason="INVALID_TIMER"
                elif overlap>p["max_counter_bracket_fraction"]:reason="INVALID_COUNTER_BRACKET"
                elif (endhi-first)/frequency>=p["max_native_seconds"]:reason="INVALID_DEADLINE"
                if reason is None:
                    previous=endhi;previous_cycles=end_cycles
                    wall.append(duration);cycles.append(end_cycles-begin_cycles)
                    if i%2:
                        order=spec["pair_orders"][i//2]
                        a,b=(-2,-1) if order=="AB" else (-1,-2)
                        w=ratio(wall[a],wall[b]);c=ratio(cycles[a],cycles[b])
                        pairs.append(dict(wall_reduction=w,cycle_reduction=c))
                        if abs(w)>.02:
                            reason="INVALID_REFERENCE_NOISE"
                            signature=("WALL_CYCLE_DISSOCIATION" if abs(c)<=.02 else
                                       "CO_MOVING_EXCURSION" if w*c>0 else "OPPOSED_EXCURSION")
        if reason is not None:
            require(i==len(rows)-1,"no records after first failure")
            decision=reason
    if decision is None:
        require(len(rows)==8,"complete diagnostic block required")
        if statistics.median(abs(v["wall_reduction"])for v in pairs)>.01 or \
                abs(statistics.median(wall[4:])/statistics.median(wall[:4])-1)>.05:
            decision="INVALID_REFERENCE_NOISE";signature="MEDIAN_OR_DRIFT_FAILURE"
        else:decision="DIAGNOSTIC_BLOCK_COMPLETE"
    return dict(decision=decision,signature=signature,pairs=pairs,measured_seconds=sum(wall),
                observed_batches=len(rows),max_encodes_consumed=8+sum(r["encodes"]for r in rows),
                scheduling_cause_proven=False,reference_controls_qualified=False,
                candidate_timing_allowed=False)


def replay_campaign(streams):
    """Offline fail-stop controller model;unused workers must not be consumed."""
    p=proposal();results=[];started=0;elapsed=0.
    require(len(streams)<=4,"diagnostic worker budget")
    for spec,stream in zip(p["workers"],streams):
        before=stream["release_elapsed_seconds"];after=stream["cleanup_elapsed_seconds"]
        require(type(before)in(int,float) and type(after)in(int,float) and
                math.isfinite(before) and math.isfinite(after) and elapsed<=before<=after,
                "parent same-clock elapsed budget")
        if before>=75:break
        started+=1
        if after>=75 or after-before>=15 or stream["cleanup_ok"] is not True:
            results.append(dict(decision="INVALID_PARENT_DEADLINE_OR_CLEANUP"));break
        try:result=replay_worker(spec,stream["header"],stream["rows"])
        except (ValueError,KeyError,TypeError)as error:
            result=dict(decision="INVALID_RECORD",failure=f"{type(error).__name__}: {error}")
        results.append(result);elapsed=after
        require(sum(r.get("max_encodes_consumed",0)for r in results)<=2080 and
                sum(r.get("measured_seconds",0)for r in results)<=56,"campaign cumulative budget")
        if result["decision"]!="DIAGNOSTIC_BLOCK_COMPLETE":break
    return dict(started_workers=started,results=results,
                diagnostic_sequence_complete=len(results)==4 and all(
                    r["decision"]=="DIAGNOSTIC_BLOCK_COMPLETE"for r in results),
                cancelled_workers=[w["id"]for w in p["workers"][started:]],
                reference_controls_qualified=False,candidate_timing_allowed=False,execution_enabled=False)


def historical_limit(receipt):
    require(receipt["decision"]=="INVALID_REFERENCE_NOISE" and receipt["starts"]==2 and
            receipt["workers"][1]["max_absolute_reduction"]>.02,"retained negative reference result")
    return dict(prior_wall_noise=receipt["workers"][1]["max_absolute_reduction"],
                signature="UNKNOWN_NO_THREAD_CYCLE_RECORDS",scheduling_cause_proven=False,
                reference_controls_qualified=False,candidate_timing_allowed=False)
