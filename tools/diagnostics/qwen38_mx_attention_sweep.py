"""Small isolated attention checks and candidate timings on synthetic BF16 activations."""
import os
import statistics
import sys
from guipilot.config_defaults import runtime_cache_environment
os.environ.update(runtime_cache_environment())
import torch
from tools.diagnostics.qwen38_mx_attention import KV, Config
from flash_attn import flash_attn_with_kvcache


def measure(fn, n):
    with torch.cuda.stream(torch.cuda.current_stream()):
        for _ in range(2):
            out = fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn()
        a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        times=[]
        for _ in range(5):
            a.record()
            for _ in range(n):
                graph.replay()
            b.record()
            b.synchronize()
            times.append(1000*a.elapsed_time(b)/n)
        return out, round(statistics.median(times),1)


def run(t):
    cap, start = 33792, 32759
    rand = lambda h: torch.randn((1,cap,h,256),device="cuda",dtype=torch.bfloat16)
    k,v,q = rand(4),rand(4),rand(24)[:,:t]
    kv = KV(cap, "cuda")
    length=torch.tensor([start], device="cuda",dtype=torch.int32)
    # Pre-populate K and V without projecting or attending the prefix.
    from tools.diagnostics.qwen38_mx_attention import _kv_put
    _kv_put[(cap//16,4)](k,v,kv.k,kv.v,kv.ks,kv.vs,torch.zeros_like(length),
                        1024,256,1024,256,cap,cap,256,16,num_warps=4)
    kv2=k.clone()
    v2=v.clone()
    key=k[:,start:start+t]
    val=v[:,start:start+t]
    repeats = 12 if t==1 else 1
    ref, timing=measure(lambda:flash_attn_with_kvcache(q,kv2,v2,k=key,v=val,cache_seqlens=length,causal=True),repeats)
    print("flash",t,timing)
    if t==1:
        settings=[Config(decode_n=bn,decode_warps=w,decode_stages=st,splits=s)
                  for bn,w,st,s in [(32,2,1,64),(64,4,1,64),(64,4,2,64),(32,4,2,64),(32,2,2,128),
                                     (64,2,1,64),(64,2,2,128),(128,4,1,64),(64,4,1,128),(64,4,2,32),
                                     (32,2,1,128),(64,2,1,128),(32,1,1,128)]]
    else:
        settings=[Config(*g) for g in [(32,64,4,1),(32,64,4,2),(64,64,4,1),(64,64,8,2),
                  (64,64,8,1),(64,128,8,1),(32,128,4,1),(32,32,2,1),(64,32,4,1),
                  (64,32,4,2),(32,64,2,1),(64,128,8,2),(32,128,8,2)]]
    for c in settings:
        kv.config=c
        kv.audit.clear()
        try:
            kv(q,key,val,length,.0625)
        except Exception as exc:
            print("invalid",c,repr(exc)[:160])
            continue
        y,time=measure(lambda:kv(q,key,val,length,.0625),repeats)
        err=(y.float()-ref.float()).norm()/ref.float().norm()
        a=kv.audit[t]
        print(t,c, "us",time,"reg",a["registers"], "spill",a["spills"],"err",round(err.item(),5))
        if not err.item()<.12:
            raise RuntimeError("excessive attention error")


if __name__ == "__main__":
    torch.manual_seed(2026)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for t in (1,734):
            run(t)
