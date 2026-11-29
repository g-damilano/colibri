"""Bounded Job-only identity capture; never queries a foreign process image."""
import ctypes
from ctypes import wintypes
from pathlib import Path
from tools import dory_tokenizer_baseline as base

require=base.require


class Windows:
    def __init__(self):
        self.k=ctypes.WinDLL("kernel32",use_last_error=True)
        specs={
            "OpenProcess":([wintypes.DWORD,wintypes.BOOL,wintypes.DWORD],wintypes.HANDLE),
            "CloseHandle":([wintypes.HANDLE],wintypes.BOOL),
            "GetProcessId":([wintypes.HANDLE],wintypes.DWORD),
            "IsProcessInJob":([wintypes.HANDLE,wintypes.HANDLE,ctypes.POINTER(wintypes.BOOL)],wintypes.BOOL),
            "GetProcessTimes":([wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)],wintypes.BOOL),
            "QueryFullProcessImageNameW":([wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,ctypes.POINTER(wintypes.DWORD)],wintypes.BOOL),
            "WaitForSingleObject":([wintypes.HANDLE,wintypes.DWORD],wintypes.DWORD),
            "QueryInformationJobObject":([wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,
                                          ctypes.POINTER(wintypes.DWORD)],wintypes.BOOL),
        }
        for name,(args,result)in specs.items():
            fn=getattr(self.k,name);fn.argtypes=args;fn.restype=result

    def pids(self,job):
        class List(ctypes.Structure):
            _fields_=[("assigned",wintypes.DWORD),("listed",wintypes.DWORD),("pids",ctypes.c_size_t*128)]
        data=List();size=wintypes.DWORD()
        require(self.k.QueryInformationJobObject(job,3,ctypes.byref(data),ctypes.sizeof(data),ctypes.byref(size)),
                "bounded Job PID list query")
        require(data.assigned==data.listed and data.listed<=128,"complete bounded Job snapshot")
        result=list(data.pids[:data.listed])
        require(len(set(result))==len(result)and all(p>0 for p in result),"unique Job PIDs")
        return result

    def open(self,pid):
        handle=self.k.OpenProcess(0x1000|0x100000,False,pid)
        require(handle,"open query/synchronize handle");return handle

    def close(self,h):require(self.k.CloseHandle(h),"close query handle")
    def pid(self,h):return self.k.GetProcessId(h)

    def member(self,h,job):
        yes=wintypes.BOOL()
        require(self.k.IsProcessInJob(h,job,ctypes.byref(yes)),"held-handle Job membership")
        return bool(yes.value)

    def generation(self,h):
        times=[wintypes.FILETIME()for _ in range(4)]
        require(self.k.GetProcessTimes(h,*[ctypes.byref(t)for t in times]),"held-handle process times")
        return(times[0].dwHighDateTime<<32)|times[0].dwLowDateTime

    def alive(self,h):
        code=self.k.WaitForSingleObject(h,0)
        require(code in(0,258),"process liveness query");return code==258

    def image(self,h):
        buf=ctypes.create_unicode_buffer(32768);n=wintypes.DWORD(len(buf))
        require(self.k.QueryFullProcessImageNameW(h,0,buf,ctypes.byref(n)),"owned executable path")
        return buf.value

    def disk_hash(self,path):
        f=Path(path);require(f.is_file()and f.stat().st_size<=256*1024*1024,"bounded executable file")
        return base.digest(f)


def bootstrap_generation(pid,job,api=None):
    api=api or Windows();h=api.open(pid)
    try:
        require(api.pid(h)==pid and api.member(h,job)and api.alive(h),"owned live bootstrap handle")
        return api.generation(h)
    finally:api.close(h)


def identify(pid,job,owner_generation,api):
    result=dict(pid=pid,status="UNKNOWN",identity_attribution_allowed=False)
    h=None
    try:
        h=api.open(pid)
        if api.pid(h)!=pid:return dict(result,reason="HANDLE_PID_MISMATCH")
        if not api.member(h,job):return dict(result,reason="NOT_IN_OWNED_JOB")
        born=api.generation(h)
        if born<owner_generation:return dict(result,reason="GENERATION_PREDATES_OWNER")
        if not api.alive(h):return dict(result,reason="EXITED_BEFORE_IDENTITY")
        # Image access only after membership, generation and liveness admission.
        path=api.image(h);sha=api.disk_hash(path)
        require(api.pid(h)==pid and api.member(h,job)and api.generation(h)==born and api.alive(h),
                "held-handle identity remained live/owned")
        return dict(result,status="IDENTIFIED",identity_attribution_allowed=True,
                    creation_filetime=born,executable_path=path,on_disk_sha256=sha,
                    scope="held process object + current on-disk executable bytes,not loaded memory")
    except Exception as exc:return dict(result,reason="QUERY_FAILED_OR_EXIT_RACE",error=str(exc))
    finally:
        if h is not None:api.close(h)


def collect(job,owner_generation,api=None):
    api=api or Windows()
    try:
        pids=api.pids(job)
        require(type(owner_generation)is int and owner_generation>0,"owner generation anchor")
        rows=[identify(pid,job,owner_generation,api)for pid in pids]
        return dict(complete=all(r["status"]=="IDENTIFIED"for r in rows),
                    queried_scope="one_private_Job",members=rows,
                    snapshot_not_atomic=True,global_process_enumeration=False)
    except Exception as exc:
        return dict(complete=False,members=[],queried_scope="one_private_Job",
                    error=str(exc),global_process_enumeration=False)
