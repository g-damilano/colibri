"""Untimed output-buffer ownership/bound discriminator;no live serving/timing."""
import hashlib
import json
from pathlib import Path
import struct
import sys
from tools import dory_tokenizer_baseline as baseline

ROOT=baseline.ROOT
require=baseline.require
SOURCES=("c/tools/dory_output_buffer_g0.py","c/tests/dory_output_buffer_g0.c",
         "c/tok.h","c/json.h","c/tok_unicode.h","c/tok_unicode_o200k.h",
         "c/tok_unicode_deepseek.h","c/dory_serve.h","c/serve_codec.h",
         "c/tests/test_dory_output_buffer_g0.py")


def source_contract():
    serve=(ROOT/"c/dory_serve.h").read_text(encoding="utf-8")
    codec=(ROOT/"c/serve_codec.h").read_text(encoding="utf-8")
    tokens=("if (token == eos || token == end)","const char *piece = tok.id2str[token];",
            "size_t max = piece ? strlen(piece) + 1 : 1;","char *bytes = malloc(max);",
            "int len = tok_decode(&tok, &token, 1, bytes, (int)max);",
            "int wrote = coli_serve_write_data(stdout, cmd.id, bytes, (size_t)len);",
            "free(bytes);","if (!wrote)")
    offsets=[serve.index(t)for t in tokens]
    require(offsets==sorted(offsets),"EOS/decode/write/free/error event order")
    start=codec.index("static inline int coli_serve_write_data(")
    end=codec.index("/* Come coli_serve_write_data",start)
    writer=codec[start:end]
    require('fprintf(output, "DATA %s %zu\\n", id, bytes)'in writer and
            "fwrite(data, 1, bytes, output)"in writer and
            "return fflush(output) == 0;"in writer,"explicit-length synchronous stdio boundary")
    return dict(per_emitted_non_EOS_token_malloc_free=True,
                writer_consumes_explicit_length_before_return=True,
                request_shared_tokenizer_workspace_required=False,
                stdio_flush_still_required=True)


def table(asset):
    """Final loaded strings; C strings truncate at NUL, added IDs override vocab."""
    vocab=asset["model"]["vocab"];added=asset.get("added_tokens",[])
    require(type(vocab)is dict and len(vocab)<=131072 and len(added)<=4096,"bounded vocab")
    rows={}
    for s,i in vocab.items():
        require(type(s)is str and type(i)is int and 0<=i<131072 and i not in rows,
                "unique bounded vocab IDs")
        rows[i]=(s.split("\0",1)[0],False)
    for item in added:
        i,s=item["id"],item["content"]
        require(type(i)is int and 0<=i<131072 and type(s)is str,"bounded added ID/content")
        rows[i]=(s.split("\0",1)[0],True)
    return rows


def payload(s,added):
    if added:return s.encode("utf-8")
    direct=list(range(33,127))+list(range(161,173))+list(range(174,256))
    mapping={b:b for b in direct}
    mapping.update({256+n:b for n,b in enumerate(b for b in range(256)if b not in mapping)})
    return bytes(mapping[ord(c)]for c in s if ord(c)in mapping)


def validate(data,rows,n_ids=131072):
    require(type(data)is bytes and len(data)<=8*1024*1024 and len(data)>=12,"bounded native output")
    magic,count,bound=struct.unpack_from("<4sII",data)
    require(magic==b"DOB1"and count==n_ids,"native complete vocabulary identity")
    expected_bound=max([1]+[len(s.encode())+1 for s,_ in rows.values()])
    require(bound==expected_bound and bound<=1024*1024,"exact whole-vocab allocation bound")
    off=12;total=empty=binary=0;digest=hashlib.sha256()
    for i in range(count):
        require(off+8<=len(data),"complete record header")
        cap,n=struct.unpack_from("<II",data,off);off+=8
        s,added=rows.get(i,("",False));expected=payload(s,added)
        require(cap==len(s.encode())+1 and n==len(expected) and n<cap and off+n<=len(data),
                "per-ID source bound and decoded length")
        actual=data[off:off+n];off+=n
        require(actual==expected,"complete decoded byte buffer equality")
        digest.update(struct.pack("<II",i,n));digest.update(actual)
        total+=n;empty+=not n;binary+=b"\0"in actual
    require(off==len(data),"no trailing/unaccounted native output")
    return dict(token_ids=count,reusable_capacity_bytes=bound,decoded_bytes=total,
                zero_length_ids=empty,embedded_NUL_output_ids=binary,
                complete_ID_length_payload_sha256=digest.hexdigest(),
                guards_and_reference_reuse_equal=True)


def run(compiler,tokenizer,directory,*,authorized=False):
    require(authorized is True and sys.platform=="win32","authorized untimed Windows CPU G0")
    compiler,tokenizer=Path(compiler).resolve(),Path(tokenizer).resolve()
    require(baseline.digest(compiler)=="7e7ed95e0333c76afa593cbb732a4f22c37a9420b091a66b0ebb27077bf3a9b4",
            "qualified compiler identity")
    require(baseline.digest(tokenizer)==baseline.TOKENIZER_SHA,"qualified serving tokenizer identity")
    directory=Path(directory).resolve();require(not directory.exists(),"fresh private G0 directory")
    bindings={str((ROOT/f).resolve()):baseline.digest(ROOT/f)for f in SOURCES}
    bindings.update({str(p):baseline.digest(p)for p in(compiler,tokenizer)})
    contract=source_contract()
    rows=table(json.loads(tokenizer.read_text(encoding="utf-8")))
    require(len(rows)==131072,"complete actual loaded ID table")
    directory.mkdir(exist_ok=False)
    receipt=dict(passed=False,scope="untimed unchanged decoder buffer-bound G0,not production candidate",
                 files=bindings,source_contract=contract,GPU_runs=0,timing_runs=0,
                 serving_requests=0,production_candidate_implemented=False,performance_qualified=False)
    try:
        env,_=baseline.clean_environment(compiler);binary=directory/"output-buffer.exe"
        baseline.run_leaf([str(compiler),*baseline.FLAGS,str(ROOT/SOURCES[1]),"-o",str(binary),"-lm"],
                          env,60,directory,"build")
        data=baseline.run_leaf([str(binary),str(tokenizer)],env,30,directory,"decode")
        receipt.update(validate(data,rows))
        receipt["binary_sha256"]=baseline.digest(binary)
        receipt["native_output_sha256"]=hashlib.sha256(data).hexdigest()
        require(all(baseline.digest(f)==h for f,h in bindings.items()),"unchanged source/compiler/tokenizer")
        receipt.update(passed=True,decision="BOUND_FEASIBLE_DEFER_IMPLEMENTATION_USEFUL_COST_UNMEASURED")
    finally:
        (directory/"g0.private.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    return receipt
