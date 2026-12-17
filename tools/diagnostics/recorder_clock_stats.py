"""Paired Windows recorder clock audit. No recording or input injection.

--out is the unique experiment directory. The result goes to stdout; --save
can additionally create a new clock-comparison.json there (never overwrite).
All differences are milliseconds and have the sign named in their key.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median


def number(value, label):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"invalid numeric {label}")
    return float(value)


def dword(value):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError("message stamp is not an unsigned DWORD")
    return value


def summary(data):
    if not data:
        return {"n": 0}
    ordered = sorted(abs(v) for v in data)
    return {"n": len(data), "signed_median_ms": median(data), "signed_min_ms": min(data),
            "signed_max_ms": max(data), "abs_median_ms": median(ordered),
            "abs_p95_nearest_rank_ms": ordered[math.ceil(.95*len(ordered))-1]}


def anchor(rows):
    if not rows:
        raise ValueError("missing clock sample")
    clean = [(number(r["qpc_s"], "QPC"), number(r["interrupt_ms"], "interrupt"),
              number(r["bracket_us"], "bracket"), number(r["tick_ms"], "tick64")) for r in rows]
    best = sorted(clean, key=lambda r: r[2])[:max(1, len(clean)//2)]
    offset = [q*1000 - irq for q, irq, _, _ in best]
    # Independent of any pointer event: never derive offset from an event
    # and then use the same event to validate the message timestamp.
    return {"qpc_s": median(r[0] for r in best), "perf_minus_interrupt_ms": median(offset),
            "offset_spread_ms": max(offset)-min(offset),
            "interrupt_minus_tick64_min_ms": min(r[1]-r[3] for r in clean),
            "interrupt_minus_tick64_max_ms": max(r[1]-r[3] for r in clean),
            "best_sampling_bracket_us": min(r[2] for r in clean),
            "samples": len(clean)}


def align(raw, peer, gate):
    """Ordered full pairing, or conservative mutual-unique fallback.

    Gate uses observed callback QPC, NOT the clock or pointer QPC being
    evaluated. Near-simultaneous same-kind candidates are never greedily
    chosen by minimum residual in a partial/mismatched sequence.
    """
    def ok(a, b):
        return a["kind"] == b["kind"] and abs(a["observed_s"]-b["observed_s"]) <= gate
    if not raw or not peer:
        return [], "empty"
    if any(b["observed_s"] < a["observed_s"] for seq in (raw, peer) for a, b in zip(seq, seq[1:])):
        return [], "non_monotone_source"
    relevant = [b for b in peer if raw[0]["observed_s"]-gate <= b["observed_s"] <= raw[-1]["observed_s"]+gate]
    if len(raw) == len(relevant) and all(ok(a,b) for a,b in zip(raw,relevant)):
        return list(zip(raw,relevant)), "ordered_all"
    candidates = [[j for j,b in enumerate(relevant) if ok(a,b)] for a in raw]
    counts = Counter(j for js in candidates for j in js)
    matched = [(a,js[0]) for a,js in zip(raw,candidates) if len(js)==1 and counts[js[0]]==1]
    if any(j>=k for (_,j),(_,k) in zip(matched,matched[1:])):
        return [], "order_conflict"
    return [(a,relevant[j]) for a,j in matched], "mutual_unique_ordered_subset"


def read_lines(p):
    if not p.exists():
        return []
    return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def analyze(folder, gate=1.0):
    rawdoc = json.loads((folder/"raw-report.json").read_text(encoding="utf-8-sig"))
    a,b = (anchor(rawdoc[k]) for k in ("clock_before","clock_after"))
    drift = b["perf_minus_interrupt_ms"] - a["perf_minus_interrupt_ms"]
    trusted = (a["qpc_s"] < b["qpc_s"] and abs(drift) <= 2
               and all(v["offset_spread_ms"]<1 and v["interrupt_minus_tick64_min_ms"] >= -2
                       and v["interrupt_minus_tick64_max_ms"] <= 32 for v in (a,b)))

    def mapped_s(stamp, observed):
        if not trusted:
            return None
        fraction = max(0,min(1,(observed-a["qpc_s"])/(b["qpc_s"]-a["qpc_s"])))
        offset = a["perf_minus_interrupt_ms"] + fraction*drift
        near_ms = 1000*observed-offset
        # Select the closest boot-time era, not merely the era of the run's start.
        expanded = stamp + (2**32)*round((near_ms-stamp)/(2**32))
        return (expanded+offset)/1000

    maps = {"mouse_down":"mouse_left_down","mouse_up":"mouse_left_up","button1_down":"mouse_left_down",
            "button1_up":"mouse_left_up","key_a_down":"key_a_down","key_a_up":"key_a_up"}
    raw, pointers, targets = [], [], []
    for idx,r in enumerate(rawdoc["events"]):
        if r["kind"] not in maps.values():
            raise ValueError("non-test raw event")
        observed=number(r["qpc_s"],"raw QPC")
        raw.append(dict(kind=r["kind"],observed_s=observed,msg_s=mapped_s(dword(r["msg_ms"]),observed),row=idx))
    for idx,r in enumerate(read_lines(folder/"pointer-reference.jsonl")):
        pointers.append(dict(kind=maps[r["edge"]],observed_s=number(r["target_pointer_callback_qpc_s"],"pointer receipt"),
                             ref_s=None if r["pointer_qpc_s"] is None else number(r["pointer_qpc_s"],"pointer stamp"),row=idx))
    for idx,r in enumerate(read_lines(folder/"target.jsonl")):
        targets.append(dict(kind=maps[r["event"]],observed_s=number(r["perf_counter_ns"],"target receipt")/1e9,row=idx))
    report = dict(units="ms",reference="Windows pointer-stack receipt QPC; not hardware switch time or sender-call time",
                  calibration=dict(before=a,after=b,drift_ms=drift,mapping_usable=trusted,
                                   method="independent high-resolution interrupt-time to QPC anchors, checked against GetTickCount64; message stamp remains quantized"),
                  matching_gate_seconds=gate,raw_counts=dict(Counter(x["kind"] for x in raw)),
                  pointer_counts=dict(Counter(x["kind"] for x in pointers)),target_counts=dict(Counter(x["kind"] for x in targets)),
                  metrics={},pairing={},pairs=[])
    kinds=["mouse_left_down","mouse_left_up","key_a_down","key_a_up"]
    diffs={}
    def put(metric, kind, x, y):
        if x is not None and y is not None:
            diffs.setdefault(metric,[]).append((kind,(x-y)*1000))
    for r in raw:
        put("raw_callback_minus_msg",r["kind"],r["observed_s"],r["msg_s"])
    for device in ("mouse","key"):
        selected=[r for r in raw if r["kind"].startswith(device)]
        for name, peers in (("pointer",pointers),("target",targets)):
            if device=="key" and name=="pointer": continue
            peer_device=[v for v in peers if v["kind"].startswith(device)]
            matched,mode=align(selected,peer_device,gate)
            report["pairing"][device+"_"+name]=dict(method=mode,raw=len(selected),matched=len(matched),peer_total=len(peer_device))
            for r,p in matched:
                k=r["kind"]
                entry=dict(source=name,kind=k,raw_row=r["row"],peer_row=p["row"])
                if name=="pointer" and p["ref_s"] is not None:
                    # Reject impossible (future) or very stale pointer/QPC stamps.
                    lag=p["observed_s"]-p["ref_s"]
                    if -.001 <= lag <= gate:
                        put("raw_callback_minus_pointer",k,r["observed_s"],p["ref_s"])
                        put("msg_minus_pointer",k,r["msg_s"],p["ref_s"])
                        entry.update(pointer_reference_usable=True,
                                     raw_callback_minus_pointer_ms=(r["observed_s"]-p["ref_s"])*1000,
                                     msg_minus_pointer_ms=(None if r["msg_s"] is None else
                                                           (r["msg_s"]-p["ref_s"])*1000))
                    else:
                        entry["pointer_reference_usable"]=False
                elif name=="target":
                    put("target_callback_minus_raw_callback",k,p["observed_s"],r["observed_s"])
                    put("target_callback_minus_msg",k,p["observed_s"],r["msg_s"])
                    entry["target_callback_minus_raw_callback_ms"]=(p["observed_s"]-r["observed_s"])*1000
                report["pairs"].append(entry)
    for metric in ("raw_callback_minus_msg","raw_callback_minus_pointer","msg_minus_pointer",
                   "target_callback_minus_raw_callback","target_callback_minus_msg"):
        d=diffs.get(metric,[])
        report["metrics"][metric]={kind:summary([v for k,v in d if k==kind or
                                    (kind in ("mouse","key") and k.startswith(kind))]) for kind in [*kinds,"mouse","key"]}
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--save",action="store_true")
    p.add_argument("--pair-gate-ms",type=float,default=1000.,
                   help="Maximum receipt-QPC distance; used with type and sequence, never as the reference")
    opt=p.parse_args()
    if not 0 < opt.pair_gate_ms <= 2000:
        p.error("--pair-gate-ms must be in (0,2000]")
    report=analyze(opt.out.resolve(strict=True), opt.pair_gate_ms/1000.)
    text=json.dumps(report,indent=2,allow_nan=False)
    if opt.save:
        filename = ("clock-comparison.json" if opt.pair_gate_ms == 1000 else
                    f"clock-comparison-gate-{opt.pair_gate_ms:g}ms.json")
        with (opt.out/filename).open("x",encoding="utf-8") as f:
            f.write(text+"\n")
    print(text)


if __name__=="__main__":
    main()
