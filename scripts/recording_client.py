from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.capture import iter_recording_steps, load_recording_session  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Open a local recording review and annotation client")
  parser.add_argument("--session-dir", type=Path, required=True)
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8765)
  parser.add_argument("--open-browser", action="store_true")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  session_dir = args.session_dir.resolve()
  load_recording_session(session_dir)

  handler = _handler_for(session_dir)
  server = ThreadingHTTPServer((args.host, args.port), handler)
  url = f"http://{args.host}:{server.server_port}/"
  print(f"recording_client_url={url}")
  print(f"session_dir={session_dir}")
  if args.open_browser:
    webbrowser.open(url)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    print("recording_client=stopped")
  finally:
    server.server_close()
  return 0


def _handler_for(session_dir: Path):
  class RecordingClientHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
      return

    def do_GET(self) -> None:
      parsed = urlparse(self.path)
      if parsed.path == "/":
        self._send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        return
      if parsed.path == "/api/session":
        self._send_json(_session_payload(session_dir))
        return
      if parsed.path.startswith("/frames/") or parsed.path.startswith("/thumbnails/"):
        self._send_file(session_dir / unquote(parsed.path.lstrip("/")))
        return
      self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
      parsed = urlparse(self.path)
      payload = self._read_json()
      if parsed.path == "/api/task-segments":
        self._send_json({"ok": True, "segment": upsert_task_segment(session_dir, payload)})
        return
      if parsed.path == "/api/intent-segments":
        self._send_json({"ok": True, "segment": upsert_intent_segment(session_dir, payload)})
        return
      self.send_error(HTTPStatus.NOT_FOUND)

    def _read_json(self) -> dict[str, Any]:
      length = int(self.headers.get("Content-Length", "0"))
      try:
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
      except json.JSONDecodeError as exc:
        raise ValueError("request body must be JSON") from exc
      if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
      return payload

    def _send_json(self, payload: dict[str, Any]) -> None:
      self._send_bytes(json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"), "application/json; charset=utf-8")

    def _send_file(self, path: Path) -> None:
      resolved = path.resolve()
      if not _is_relative_to(resolved, session_dir) or not resolved.is_file():
        self.send_error(HTTPStatus.NOT_FOUND)
        return
      content_type = mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
      self._send_bytes(resolved.read_bytes(), content_type)

    def _send_bytes(self, content: bytes, content_type: str) -> None:
      self.send_response(HTTPStatus.OK)
      self.send_header("Content-Type", content_type)
      self.send_header("Content-Length", str(len(content)))
      self.end_headers()
      self.wfile.write(content)

  return RecordingClientHandler


def _session_payload(session_dir: Path) -> dict[str, Any]:
  session = load_recording_session(session_dir)
  steps = tuple(iter_recording_steps(session_dir))
  return {
    "session": session,
    "steps": steps,
    "stats": _stats(steps),
  }


def _stats(steps: tuple[dict[str, Any], ...]) -> dict[str, Any]:
  dts = [int(step["dt_ms"]) for step in steps]
  return {
    "step_count": len(steps),
    "dt_min_ms": min(dts) if dts else None,
    "dt_max_ms": max(dts) if dts else None,
    "dt_avg_ms": None if not dts else round(sum(dts) / len(dts), 3),
  }


def upsert_task_segment(session_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
  session = load_recording_session(session_dir)
  step_count = len(tuple(iter_recording_steps(session_dir)))
  segment = _normalize_range_segment(
    payload,
    step_count=step_count,
    id_prefix="task",
    id_field="task_id",
    existing=session["task_segments"],
  )
  segment["user_instruction"] = _required_text(payload, "user_instruction")
  segment["status"] = str(payload.get("status", "achieved"))
  if segment["status"] not in {"active", "achieved", "failed", "aborted", "invalid"}:
    raise ValueError("task status is unsupported")
  segment["color"] = str(payload.get("color", "#2F80ED"))
  segment["notes"] = str(payload.get("notes", ""))
  session["task_segments"] = _replace_or_append(session["task_segments"], "task_id", segment)
  _validate_task_non_overlap(session["task_segments"])
  _write_session(session_dir, session)
  return segment


def upsert_intent_segment(session_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
  session = load_recording_session(session_dir)
  step_count = len(tuple(iter_recording_steps(session_dir)))
  segment = _normalize_range_segment(
    payload,
    step_count=step_count,
    id_prefix="intent",
    id_field="intent_id",
    existing=session["intent_segments"],
  )
  segment["text"] = _required_text(payload, "text")
  segment["source"] = str(payload.get("source", "human"))
  if segment["source"] not in {"human", "auto", "model", "imported"}:
    raise ValueError("intent source is unsupported")
  segment["confidence"] = float(payload.get("confidence", 1.0))
  segment["notes"] = str(payload.get("notes", ""))
  session["intent_segments"] = _replace_or_append(session["intent_segments"], "intent_id", segment)
  _write_session(session_dir, session)
  return segment


def _normalize_range_segment(
  payload: dict[str, Any],
  *,
  step_count: int,
  id_prefix: str,
  id_field: str,
  existing: list[dict[str, Any]],
) -> dict[str, Any]:
  start_step = int(payload.get("start_step", 0))
  end_step = int(payload.get("end_step", step_count))
  if start_step < 0 or end_step <= start_step or end_step > step_count:
    raise ValueError("range must satisfy 0 <= start_step < end_step <= step_count")
  segment_id = str(payload.get(id_field, "")).strip() or _next_segment_id(id_prefix, existing, id_field)
  return {id_field: segment_id, "start_step": start_step, "end_step": end_step}


def _required_text(payload: dict[str, Any], field_name: str) -> str:
  value = str(payload.get(field_name, "")).strip()
  if not value:
    raise ValueError(f"{field_name} cannot be empty")
  return value


def _replace_or_append(segments: list[dict[str, Any]], id_field: str, segment: dict[str, Any]) -> list[dict[str, Any]]:
  output = []
  replaced = False
  for existing in segments:
    if existing.get(id_field) == segment[id_field]:
      output.append(segment)
      replaced = True
    else:
      output.append(existing)
  if not replaced:
    output.append(segment)
  return sorted(output, key=lambda item: (int(item["start_step"]), int(item["end_step"])))


def _validate_task_non_overlap(segments: list[dict[str, Any]]) -> None:
  closed = [segment for segment in segments if segment.get("end_step") is not None]
  ordered = sorted(closed, key=lambda item: (int(item["start_step"]), int(item["end_step"])))
  for previous, current in zip(ordered, ordered[1:]):
    if int(current["start_step"]) < int(previous["end_step"]):
      raise ValueError("task segments cannot overlap")


def _next_segment_id(prefix: str, segments: list[dict[str, Any]], id_field: str) -> str:
  used = {str(segment.get(id_field, "")) for segment in segments}
  index = len(segments) + 1
  while True:
    candidate = f"{prefix}_{index:06d}"
    if candidate not in used:
      return candidate
    index += 1


def _write_session(session_dir: Path, session: dict[str, Any]) -> None:
  session_path = session_dir / "session.json"
  temp_path = session_path.with_suffix(".json.tmp")
  temp_path.write_text(json.dumps(session, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  temp_path.replace(session_path)


def _is_relative_to(path: Path, root: Path) -> bool:
  try:
    path.relative_to(root)
  except ValueError:
    return False
  return True


INDEX_HTML = r"""
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GUI Recording Review</title>
  <style>
    :root {
      color-scheme: light;
      --blue: #2563eb;
      --ink: #111827;
      --muted: #6b7280;
      --line: #d7dce5;
      --panel: #f7f9fc;
      --soft: #eef4ff;
      --ok: #16a34a;
      --bad: #dc2626;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font: 13px/1.45 "Segoe UI", "Microsoft YaHei", Arial, sans-serif;
      color: var(--ink);
      background: #ffffff;
    }
    header {
      height: 52px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 18px;
      border-bottom: 1px solid var(--line);
      background: #ffffff;
    }
    header h1 { margin: 0; font-size: 16px; font-weight: 650; }
    header .meta { color: var(--muted); display: flex; gap: 14px; }
    main {
      display: grid;
      grid-template-columns: 360px 1fr 360px;
      height: calc(100vh - 52px);
      min-height: 640px;
    }
    aside, section {
      overflow: auto;
      min-width: 0;
    }
    aside.left {
      border-right: 1px solid var(--line);
      background: var(--panel);
    }
    aside.right {
      border-left: 1px solid var(--line);
      background: #fff;
      padding: 14px;
    }
    .toolbar {
      position: sticky;
      top: 0;
      z-index: 2;
      padding: 10px;
      border-bottom: 1px solid var(--line);
      background: rgba(247,249,252,.96);
    }
    button, input, select, textarea {
      font: inherit;
    }
    button {
      border: 1px solid #b8c4d8;
      background: #fff;
      color: var(--ink);
      border-radius: 6px;
      padding: 6px 10px;
      cursor: pointer;
    }
    button.primary { background: var(--blue); color: #fff; border-color: var(--blue); }
    button:disabled { opacity: .5; cursor: default; }
    .step {
      display: grid;
      grid-template-columns: 82px 1fr;
      gap: 9px;
      padding: 8px 10px;
      border-bottom: 1px solid #e7ebf2;
      cursor: pointer;
    }
    .step:hover { background: #eef4ff; }
    .step.active { background: #dbeafe; }
    .step img {
      width: 82px;
      height: 48px;
      object-fit: cover;
      border: 1px solid #c9d2e3;
      border-radius: 4px;
      background: #111827;
    }
    .step-title { display: flex; justify-content: space-between; font-weight: 650; }
    .chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 5px; }
    .chip {
      padding: 2px 6px;
      border-radius: 999px;
      background: #e5e7eb;
      color: #374151;
      font-size: 12px;
    }
    .chip.key { background: #dbeafe; color: #1d4ed8; }
    .chip.mouse { background: #fee2e2; color: #b91c1c; }
    .viewer {
      display: grid;
      grid-template-rows: 1fr auto;
      background: #0f172a;
    }
    .frame-wrap {
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 18px;
      min-height: 0;
    }
    .frame-wrap img {
      max-width: 100%;
      max-height: calc(100vh - 170px);
      object-fit: contain;
      border: 1px solid #334155;
      box-shadow: 0 16px 40px rgba(0,0,0,.35);
      background: #000;
    }
    .detail {
      background: #ffffff;
      border-top: 1px solid var(--line);
      padding: 12px 16px;
      min-height: 112px;
    }
    .detail h2, .panel h2 { margin: 0 0 8px; font-size: 14px; }
    .grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    .kv { color: var(--muted); }
    .kv b { color: var(--ink); font-weight: 650; }
    .panel {
      border-bottom: 1px solid var(--line);
      padding-bottom: 14px;
      margin-bottom: 14px;
    }
    label { display: block; color: var(--muted); margin: 8px 0 4px; }
    input, select, textarea {
      width: 100%;
      border: 1px solid #c8d1df;
      border-radius: 6px;
      padding: 7px 8px;
      background: #fff;
    }
    textarea { min-height: 58px; resize: vertical; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .events {
      max-height: 150px;
      overflow: auto;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px;
      background: var(--panel);
    }
    .event { margin: 2px 0; }
    .empty { color: var(--muted); }
  </style>
</head>
<body>
  <header>
    <h1>录制回放与后置标注</h1>
    <div class="meta">
      <span id="statSteps">steps: -</span>
      <span id="statDt">dt: -</span>
      <span id="viewportMeta">viewport: -</span>
      <span id="coordMeta">coord: -</span>
      <button id="refreshBtn">刷新</button>
    </div>
  </header>
  <main>
    <aside class="left">
      <div class="toolbar">
        <div class="row">
          <button id="markStart">设为起点</button>
          <button id="markEnd">设为终点</button>
        </div>
        <div class="chips">
          <span class="chip">start: <b id="selStart">0</b></span>
          <span class="chip">end: <b id="selEnd">1</b></span>
        </div>
      </div>
      <div id="timeline"></div>
    </aside>
    <section class="viewer">
      <div class="frame-wrap"><img id="mainFrame" alt="frame" /></div>
      <div class="detail">
        <h2 id="stepTitle">Step</h2>
        <div class="grid">
          <div class="kv">timestamp: <b id="timestamp">-</b></div>
          <div class="kv">dt: <b id="dt">-</b></div>
          <div class="kv">cursor: <b id="cursor">-</b></div>
          <div class="kv">input source: <b id="inputObs">-</b></div>
        </div>
        <div class="chips" id="stateChips"></div>
      </div>
    </section>
    <aside class="right">
      <div class="panel">
        <h2>派生操作</h2>
        <div class="events" id="events"></div>
      </div>
      <div class="panel">
        <h2>任务段</h2>
        <div class="row">
          <div><label>start_step</label><input id="taskStart" type="number" min="0" /></div>
          <div><label>end_step</label><input id="taskEnd" type="number" min="1" /></div>
        </div>
        <label>用户任务</label>
        <textarea id="taskText" placeholder="例如：进图刷怪直到通关"></textarea>
        <div class="row">
          <div><label>状态</label><select id="taskStatus"><option>achieved</option><option>failed</option><option>aborted</option><option>invalid</option></select></div>
          <div><label>颜色</label><input id="taskColor" value="#2F80ED" /></div>
        </div>
        <label>备注</label><textarea id="taskNotes"></textarea>
        <button class="primary" id="saveTask">保存任务段</button>
      </div>
      <div class="panel">
        <h2>意图段</h2>
        <div class="row">
          <div><label>start_step</label><input id="intentStart" type="number" min="0" /></div>
          <div><label>end_step</label><input id="intentEnd" type="number" min="1" /></div>
        </div>
        <label>意图文本</label>
        <input id="intentText" placeholder="例如：杀怪 / 回城 / 等待加载" />
        <label>备注</label><textarea id="intentNotes"></textarea>
        <button class="primary" id="saveIntent">保存意图段</button>
      </div>
    </aside>
  </main>
  <script>
    let data = null;
    let selected = 0;
    let rangeStart = 0;
    let rangeEnd = 1;

    async function load() {
      data = await fetch('/api/session').then(r => r.json());
      selected = Math.min(selected, data.steps.length - 1);
      rangeEnd = Math.max(rangeStart + 1, Math.min(rangeEnd, data.steps.length));
      render();
    }

    function render() {
      document.getElementById('statSteps').textContent = `steps: ${data.stats.step_count}`;
      document.getElementById('statDt').textContent = `dt max: ${data.stats.dt_max_ms ?? '-'}ms`;
      renderSessionMeta();
      document.getElementById('selStart').textContent = rangeStart;
      document.getElementById('selEnd').textContent = rangeEnd;
      ['taskStart','intentStart'].forEach(id => document.getElementById(id).value = rangeStart);
      ['taskEnd','intentEnd'].forEach(id => document.getElementById(id).value = rangeEnd);
      renderTimeline();
      renderSelected();
    }

    function renderTimeline() {
      const root = document.getElementById('timeline');
      root.innerHTML = '';
      data.steps.forEach((step, index) => {
        const item = document.createElement('div');
        item.className = 'step' + (index === selected ? ' active' : '');
        item.onclick = () => { selected = index; rangeEnd = Math.max(rangeStart + 1, selected + 1); render(); };
        const thumb = document.createElement('img');
        thumb.src = `/thumbnails/${step.frame.path.split('/').pop()}`;
        thumb.onerror = () => { thumb.src = `/${step.frame.path}`; };
        const body = document.createElement('div');
        body.innerHTML = `
          <div class="step-title"><span>#${step.step_index}</span><span>${step.dt_ms}ms</span></div>
          <div class="chips">${stateChipHtml(step.input_state)}</div>
        `;
        item.appendChild(thumb);
        item.appendChild(body);
        root.appendChild(item);
      });
    }

    function renderSelected() {
      const step = data.steps[selected];
      if (!step) return;
      document.getElementById('mainFrame').src = `/${step.frame.path}`;
      document.getElementById('stepTitle').textContent = `Step ${step.step_index}`;
      document.getElementById('timestamp').textContent = `${step.timestamp_ms}ms`;
      document.getElementById('dt').textContent = `${step.dt_ms}ms`;
      const cursor = step.input_state.cursor;
      document.getElementById('cursor').textContent = `${cursor.x}, ${cursor.y} / ${cursor.reference_width ?? '-'}x${cursor.reference_height ?? '-'}`;
      const obs = step.input_observation;
      document.getElementById('inputObs').textContent = obs ? `${obs.strategy}${obs.latency_ms != null ? ' / ' + obs.latency_ms + 'ms' : ''}` : '-';
      document.getElementById('stateChips').innerHTML = stateChipHtml(step.input_state);
      document.getElementById('events').innerHTML = derivedEvents(selected).map(e => `<div class="event">${escapeHtml(e)}</div>`).join('') || '<span class="empty">最后一步没有下一状态</span>';
    }

    function renderSessionMeta() {
      const capture = data.session.session.capture || {};
      const viewport = capture.recording_viewport || capture.region;
      const coord = capture.coordinate_space || {};
      document.getElementById('viewportMeta').textContent = viewport
        ? `viewport: ${viewport.left},${viewport.top} ${viewport.width}x${viewport.height}`
        : 'viewport: -';
      document.getElementById('coordMeta').textContent = coord.reference_width
        ? `coord: ${coord.reference_width}x${coord.reference_height}`
        : 'coord: -';
    }

    function stateChipHtml(state) {
      const keys = state.keys_down.map(k => `<span class="chip key">${escapeHtml(k)}</span>`);
      const buttons = state.mouse_buttons_down.map(b => `<span class="chip mouse">${escapeHtml(b)}</span>`);
      return [...keys, ...buttons].join('') || '<span class="chip">NO INPUT</span>';
    }

    function derivedEvents(index) {
      const current = data.steps[index];
      const next = data.steps[index + 1];
      if (!current || !next) return [];
      const events = [];
      diffSet(current.input_state.keys_down, next.input_state.keys_down, 'KEY', events);
      diffSet(current.input_state.mouse_buttons_down, next.input_state.mouse_buttons_down, 'MOUSE', events);
      const dx = next.input_state.cursor.x - current.input_state.cursor.x;
      const dy = next.input_state.cursor.y - current.input_state.cursor.y;
      if (dx || dy) events.push(`MOVE dx=${dx} dy=${dy}`);
      const wheel = current.input_state.wheel_delta || {dx:0, dy:0};
      if (wheel.dx || wheel.dy) events.push(`WHEEL dx=${wheel.dx} dy=${wheel.dy}`);
      return events;
    }

    function diffSet(a, b, prefix, out) {
      const A = new Set(a), B = new Set(b);
      b.forEach(x => { if (!A.has(x)) out.push(`${prefix}_DOWN ${x}`); });
      a.forEach(x => { if (!B.has(x)) out.push(`${prefix}_UP ${x}`); });
      b.forEach(x => { if (A.has(x)) out.push(`${prefix}_HOLD ${x}`); });
    }

    async function post(path, payload) {
      const resp = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
      if (!resp.ok) throw new Error(await resp.text());
      await load();
    }

    function escapeHtml(text) {
      return String(text).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }

    document.getElementById('refreshBtn').onclick = load;
    document.getElementById('markStart').onclick = () => { rangeStart = selected; rangeEnd = Math.max(rangeStart + 1, rangeEnd); render(); };
    document.getElementById('markEnd').onclick = () => { rangeEnd = Math.max(rangeStart + 1, selected + 1); render(); };
    document.getElementById('saveTask').onclick = () => post('/api/task-segments', {
      start_step: Number(document.getElementById('taskStart').value),
      end_step: Number(document.getElementById('taskEnd').value),
      user_instruction: document.getElementById('taskText').value,
      status: document.getElementById('taskStatus').value,
      color: document.getElementById('taskColor').value,
      notes: document.getElementById('taskNotes').value,
    }).catch(alert);
    document.getElementById('saveIntent').onclick = () => post('/api/intent-segments', {
      start_step: Number(document.getElementById('intentStart').value),
      end_step: Number(document.getElementById('intentEnd').value),
      text: document.getElementById('intentText').value,
      notes: document.getElementById('intentNotes').value,
    }).catch(alert);
    load();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
  raise SystemExit(main())
