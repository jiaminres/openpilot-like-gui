from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


def main() -> int:
    parser = argparse.ArgumentParser(description="Comprehensive annotation audit")
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dnf_annotation_work"))
    args = parser.parse_args()

    root = args.session_dir
    session = _load_json(root / "session.json")
    steps = _load_steps(root / session.get("steps_path", "steps.jsonl"))
    frame_intents = session.get("frame_intent_overrides", {})
    task_segments = session.get("task_segments", [])
    training_segments = session.get("training_segments", [])
    intent_segments = session.get("intent_segments", [])

    # Build exclusion set
    excluded_steps = set()
    for seg in training_segments:
        if seg.get("mode") == "exclude":
            for i in range(int(seg["start_step"]), int(seg["end_step"])):
                excluded_steps.add(i)

    # Identify all press_edge frames
    press_edges = []
    for t in range(len(steps) - 1):
        if t in excluded_steps:
            continue
        current = steps[t]
        target = steps[t + 1]
        cs = _state(current)
        ts = _state(target)
        new_keys = _keys_set(ts) - _keys_set(cs)
        new_buttons = _buttons_set(ts) - _buttons_set(cs)
        if new_keys or new_buttons:
            ts_ms = int(current.get("timestamp_ms", 0))
            has_intent = str(t) in frame_intents
            intent_text = ""
            if has_intent:
                override = frame_intents[str(t)]
                intent_text = str(override.get("text", "")) if isinstance(override, Mapping) else str(override)
            task_seg = _segment_for_step(task_segments, t)
            intent_seg = _segment_for_step(intent_segments, t)
            press_edges.append({
                "step": t,
                "ts_ms": ts_ms,
                "ts_str": _format_ts(ts_ms),
                "new_keys": sorted(new_keys),
                "new_buttons": sorted(new_buttons),
                "has_intent": has_intent,
                "intent_text": intent_text,
                "task_id": task_seg.get("task_id", "") if task_seg else "",
                "task_start": task_seg.get("start_step", 0) if task_seg else 0,
                "task_end": task_seg.get("end_step", 0) if task_seg else 0,
                "has_intent_segment": intent_seg is not None,
            })

    total_steps = len(steps)
    total_press = len(press_edges)
    annotated_press = sum(1 for p in press_edges if p["has_intent"])
    unannotated_press = total_press - annotated_press

    # Group by time ranges
    time_buckets = defaultdict(list)
    for p in press_edges:
        bucket = (p["ts_ms"] // 300_000) * 5  # 5-minute buckets
        time_buckets[bucket].append(p)

    report = {
        "total_steps": total_steps,
        "total_press_edges": total_press,
        "annotated_press_edges": annotated_press,
        "unannotated_press_edges": unannotated_press,
        "annotation_coverage": round(annotated_press / total_press * 100, 1) if total_press else 0,
        "frame_intent_overrides_count": len(frame_intents),
        "excluded_steps_count": len(excluded_steps),
        "task_segments_count": len(task_segments),
        "intent_segments_count": len(intent_segments),
        "time_buckets": {},
    }

    for bucket_min in sorted(time_buckets.keys()):
        edges = time_buckets[bucket_min]
        annotated = sum(1 for p in edges if p["has_intent"])
        report["time_buckets"][f"{bucket_min:02d}-{bucket_min+5:02d}min"] = {
            "press_edges": len(edges),
            "annotated": annotated,
            "unannotated": len(edges) - annotated,
            "coverage": round(annotated / len(edges) * 100, 1) if edges else 0,
        }

    # Analyze unannotated press_edges by operation type
    unannotated_ops = Counter()
    for p in press_edges:
        if not p["has_intent"]:
            key_str = "+".join(p["new_keys"]) if p["new_keys"] else ""
            btn_str = "+".join(p["new_buttons"]) if p["new_buttons"] else ""
            op = f"{key_str},{btn_str}" if key_str or btn_str else "unknown"
            unannotated_ops[op] += 1

    report["top_unannotated_operations"] = unannotated_ops.most_common(30)

    # Analyze annotated press_edges for quality issues
    quality_issues = []
    for p in press_edges:
        if not p["has_intent"]:
            continue
        text = p["intent_text"]
        issues = []
        # Check click-like text without MOUSE_LEFT
        if ("点击" in text or "click" in text.lower()) and "MOUSE_LEFT" not in p["new_buttons"]:
            issues.append("click_text_no_MOUSE_LEFT")
        # Check ESC text without KEY_ESC
        if "ESC" in text and "KEY_ESC" not in p["new_keys"]:
            issues.append("esc_text_no_KEY_ESC")
        # Check redundant keys (ESC + Space together on intent frame)
        if "KEY_ESC" in p["new_keys"] and "KEY_SPACE" in p["new_keys"]:
            issues.append("esc_and_space_together")
        if issues:
            quality_issues.append({**p, "issues": issues})

    report["quality_issues"] = {
        "total": len(quality_issues),
        "samples": quality_issues[:50],
    }

    # Ensure output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Write full report
    report_path = args.output_dir / "comprehensive_audit_v3.0.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write all unannotated press edges to CSV for easy review
    unannotated = [p for p in press_edges if not p["has_intent"]]
    csv_path = args.output_dir / "unannotated_press_edges_v3.0.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=["step", "ts_str", "new_keys", "new_buttons", "task_id"])
        writer.writeheader()
        for p in unannotated:
            writer.writerow({
                "step": p["step"],
                "ts_str": p["ts_str"],
                "new_keys": " ".join(p["new_keys"]),
                "new_buttons": " ".join(p["new_buttons"]),
                "task_id": p["task_id"],
            })

    # Print summary
    print(json.dumps({
        "total_steps": total_steps,
        "total_press_edges": total_press,
        "annotated_press_edges": annotated_press,
        "unannotated_press_edges": unannotated_press,
        "annotation_coverage_pct": round(annotated_press / total_press * 100, 1) if total_press else 0,
        "quality_issues_found": len(quality_issues),
        "report": str(report_path),
        "csv": str(csv_path),
    }, ensure_ascii=False, indent=2))
    return 0


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_steps(path: Path) -> list[dict[str, Any]]:
    steps = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                steps.append(json.loads(line))
    return steps


def _state(step: Mapping[str, Any]) -> Mapping[str, Any]:
    s = step.get("input_state")
    return s if isinstance(s, Mapping) else {}


def _keys_set(state: Mapping[str, Any]) -> set[str]:
    return {str(k) for k in state.get("keys_down", ())}


def _buttons_set(state: Mapping[str, Any]) -> set[str]:
    return {str(b) for b in state.get("mouse_buttons_down", ())}


def _segment_for_step(segments: Sequence[Mapping[str, Any]], step: int) -> dict[str, Any] | None:
    for seg in segments:
        if int(seg.get("start_step", 0)) <= step < int(seg.get("end_step", 0)):
            return dict(seg)
    return None


def _format_ts(ms: int) -> str:
    s = ms // 1000
    return f"{s // 60:02d}:{s % 60:02d}"


if __name__ == "__main__":
    raise SystemExit(main())
