# 2026-06-09 Recorder Session Design v0.1

Status:

```text
Confirmed discussion notes.
Do not treat this as final implementation spec for unconfirmed details.
```

## Overall Direction

The production recorder should not be a sample slicer.

It should be a client-style raw trajectory recording and annotation system:

```text
Recorder Client
  -> continuous recording session
  -> task segments
  -> timeline steps
  -> raw frames and input states
  -> human annotations
  -> later dataset export/build
```

The current implementation direction is the continuous production-session
recorder. Older short supervised sample writing has been removed from the
recorder surface.

## Core Principle

Recording should persist raw facts first.

Do not default to model-specific visual preprocessing during recording:

```text
Do not persist by default:
  openpilot-like YUV420 12-channel tensors
  Qwen pixel_values
  image_grid_thw
  mm_token_type_ids
  training batch tensors

Persist by default:
  raw screenshots
  input_state timeline
  timestamps
  task segments
  user instructions
  assistant intent annotations
  capture/app/display metadata
```

Model-specific preprocessing belongs to:

```text
Dataset Builder
Training Pipeline
Optional processed cache exporter
```

Reason:

```text
Raw frames are easier to inspect.
Preprocessing can be changed without re-recording.
Different model versions can reuse the same recording.
Annotation and quality review should operate on human-readable data.
```

## Top-Level Data Model

A recording should be stored as one continuous session.

Proposed shape:

```text
RecordingSession
  session_id
  created_at
  source_info
  display_info
  app_info
  recorder_config
  task_segments[]
  intent_segments[]
  pause_segments[]
  steps.jsonl
```

Task segments are ranges over the global timeline:

```text
TaskSegment
  task_id
  user_instruction
  start_step
  end_step
  status
  color
  annotations
```

Use a global continuous timeline, not per-task duplicated step arrays.

Reason:

```text
The timeline is naturally continuous.
Task boundaries can be edited after recording.
UI can render task ranges with colors.
Steps do not need to move between files when task segmentation changes.
```

## Timeline Step

Each step persists the observation and current input state.

Production steps are stored in `steps.jsonl`, one JSON object per line. They are
not embedded as a large array in `session.json`.

Persisted step:

```text
TimelineStep
  step_index
  timestamp_ms
  dt_ms
  frame
  input_state
  assistant_intent_annotation
```

Example:

```json
{
  "step_index": 10,
  "timestamp_ms": 500,
  "dt_ms": 50,
  "frame": {
    "path": "frames/frame_000010.png",
    "width": 1344,
    "height": 768,
    "format": "png"
  },
  "input_state": {
    "keys_down": [],
    "mouse_buttons_down": [],
    "cursor": {
      "mode": "absolute_pointer",
      "x": 100,
      "y": 200,
      "coordinate": "recording_viewport_normalized",
      "reference_width": 1500,
      "reference_height": 1500
    },
    "wheel_delta": {
      "dx": 0,
      "dy": 0,
      "unit": "detent",
      "interval": "previous_step_to_current_step"
    }
  },
  "assistant_intent": {
    "text": "杀怪",
    "source": "human",
    "confidence": 1.0,
    "notes": ""
  }
}
```

## Input State Is Authoritative

Persist only `input_state` as the authoritative action fact.

Do not persist by default:

```text
target_action_state
derived_events
action tokens
```

These should be computed from neighboring input states:

```text
input_state_t
input_state_t+1
  -> expected_next_state_t
  -> derived_events_t
  -> action tokens for training
```

Reason:

```text
Avoid duplicated or inconsistent derived data.
Action-token rules can change and be regenerated.
Client rendering and dataset building can share the same derivation logic.
```

## Client Rendering

The client should compute and render derived views dynamically.

For the selected step `t`, use `input_state_t` and `input_state_t+1` to show:

```text
expected next state:
  keys/buttons that should be down at t+1
  mouse delta
  wheel delta
  duration

derived events:
  KEY_DOWN W
  KEY_HOLD SHIFT
  KEY_UP A
  MOUSE_DOWN left
  MOUSE_UP left
  CLICK left
  MOVE dx=12 dy=-3
```

The client should also visualize current input state:

```text
keyboard keys currently down
mouse buttons currently down
cursor position
wheel movement
```

This is for human inspection and annotation, not persisted as primary data.

## Annotation Roles

Two annotation roles are needed.

User-role annotation:

```text
User instruction / task request.

Examples:
  enter dungeon and kill monsters
  accept quests and level until fatigue is exhausted
  revive and return to town
```

Assistant-role annotation:

```text
Current intent or phase that the model should learn to output before actions.

Examples:
  杀怪
  回城
  复活
  接任务
  交任务
  等待加载
```

Training objective should support:

```text
user instruction + visual/action context
  -> assistant intent
  -> action tokens
```

When the task is complete, the model should learn to emit a task-end token and
wait for the next user instruction.

## Long Trajectory Training Direction

Do not conceptualize recording as isolated 50ms samples.

Production training should consume a long trajectory progressively:

```text
system prompt
user instruction
screenshot
assistant intent
action
screenshot
assistant intent
action
...
task end
next user instruction
...
```

The trainer can then:

```text
prefill new text/image/action context
append to long context
compute loss on new target spans
truncate old history after max context is exceeded
```

This means recording should preserve continuous trajectories. Sample slicing,
windowing, and tensor conversion are dataset-builder concerns.

## Visual Data

Raw frames should be saved in a human-inspectable format.

Confirmed frame layout:

```text
frames/frame_000000.png
frames/frame_000001.png
frames/frame_000002.png
```

The production recorder should preserve:

```text
raw frame path
width
height
format
capture region
display/app metadata
timestamp
```

Openpilot-like two-frame pairing is still useful, but should be generated later:

```text
raw RGB frames
  -> pair(previous, current)
  -> YUV420 12-channel
  -> openpilot-like visual encoder
```

Qwen native preprocessing should also be generated later:

```text
raw RGB frame
  -> Qwen resize/patchify
  -> pixel_values
  -> image_grid_thw
  -> mm_token_type_ids from prompt image tokens
```

## Confirmed Implementation Direction

Confirmed so far:

```text
1. Use client-style recording as the production direction.
2. Store continuous sessions, not pre-sliced training samples.
3. Use task segments as editable ranges over the timeline.
4. Persist raw frames and input_state as primary facts.
5. Do not default to model-specific preprocessing during recording.
6. Persist only input_state for action facts.
7. Compute expected next state, derived events, and action tokens dynamically.
8. Client UI should render keyboard/mouse states and derived operations for review.
9. Support user instructions and assistant intent annotations.
10. Dataset builder/training pipeline will convert sessions into model inputs.
```

## Confirmed Directory Layout

Production recording directories should stay small and raw-data oriented.

Confirmed layout:

```text
recordings/
  session_20260609_001/
    session.json
    steps.jsonl
    frames/
      frame_000000.png
      frame_000001.png
      frame_000002.png
    thumbnails/
      frame_000000.webp
      frame_000001.webp
      frame_000002.webp
```

Required authoritative data:

```text
session.json
steps.jsonl
frames/
```

Optional client cache:

```text
thumbnails/
```

Do not create these as default parts of the production recording session:

```text
exports/
cache/
openpilot_yuv420/
qwen_native/
```

Reason:

```text
Training should read session.json + raw frames directly.
Model-specific preprocessing should happen inside dataset builder / training.
This supports recording while training and avoids binding raw data to one model
version.
```

If debug exports or preprocessing caches are needed later, they should be
external or disposable artifacts, not authoritative session data.

## Confirmed session.json Top-Level Shape

Confirmed top-level fields:

```json
{
  "schema": "guipilot.recording_session",
  "version": 1,
  "session": {},
  "task_segments": [],
  "intent_segments": [],
  "pause_segments": [],
  "steps_path": "steps.jsonl"
}
```

`session` stores global recording metadata only:

```json
{
  "session_id": "20260609_001",
  "created_at": "2026-06-09T00:00:00+08:00",
  "updated_at": "2026-06-09T00:10:00+08:00",
  "title": "dnf_daily_run_001",
  "description": "",
  "recorder": {
    "interval_ms": 50,
    "frame_storage": {
      "format": "png",
      "mode": "lossless",
      "extension": ".png",
      "compression_level": 3
    },
    "thumbnail_enabled": true
  },
  "capture": {
    "source": "screen",
    "width": 1344,
    "height": 768,
    "region": {
      "left": 0,
      "top": 0,
      "width": 1344,
      "height": 768
    }
  },
  "app": {
    "process_name": "",
    "window_title": "",
    "window_class": ""
  }
}
```

`task_segments` stores user-task ranges over the global timeline.

`steps_path` points to append-only timeline data.

## Confirmed Step Shape

Each `step` is one sampled timeline point. It is not a pre-sliced training
sample.

Confirmed `steps.jsonl` line shape:

```json
{
  "step_index": 123,
  "timestamp_ms": 6150,
  "dt_ms": 50,
  "frame": {
    "path": "frames/frame_000123.png",
    "width": 1344,
    "height": 768,
    "format": "png"
  },
  "input_state": {},
  "assistant_intent": {
    "text": "躲避技能",
    "source": "human",
    "confidence": 1.0,
    "notes": ""
  }
}
```

Confirmed step semantics:

```text
step_index is globally continuous.
timestamp_ms is relative to session start.
dt_ms is elapsed time since the previous step; step 0 may use 0.
frame references the raw screenshot.
input_state is the authoritative input fact at timestamp_ms.
assistant_intent is optional and may be null when unannotated.
```

Do not persist these in the step as primary data:

```text
target_action_state
derived_events
action_tokens
model tensors
step-level quality flags
```

They are dynamically derived.

Confirmed simplification:

```text
No step-level flags in recorder v0.1.
No fine-grained per-frame quality labels in recorder v0.1.
Whether a trajectory is usable is primarily decided by task_segment.status.
```

## Confirmed input_state Shape

`input_state` is the only authoritative action-related persisted data.

Confirmed first-version shape:

```json
{
  "keys_down": ["KEY_W", "KEY_SHIFT"],
  "mouse_buttons_down": ["MOUSE_LEFT"],
  "cursor": {
    "mode": "absolute_pointer",
    "x": 812,
    "y": 430,
    "coordinate": "recording_viewport_normalized",
    "reference_width": 1500,
    "reference_height": 1500
  },
  "wheel_delta": {
    "dx": 0,
    "dy": 1,
    "unit": "detent",
    "interval": "previous_step_to_current_step"
  },
  "focus": {
    "focused": true,
    "window_title": "GameWindow",
    "process_name": "game.exe"
  }
}
```

Confirmed semantics:

```text
keys_down is a state at timestamp_t.
mouse_buttons_down is a state at timestamp_t.
cursor is a state at timestamp_t.
wheel_delta is not a state; it is the accumulated wheel delta in [t, t+1).
focus helps filter bad/lost-focus data.
```

## Confirmed Key and Mouse Button Names

Recording data should use project-level canonical names.

Do not use platform-specific Windows VK codes as the primary stored key names.

Examples:

```text
KEY_A ... KEY_Z
KEY_0 ... KEY_9
KEY_F1 ... KEY_F12
KEY_SHIFT
KEY_CTRL
KEY_ALT
KEY_TAB
KEY_SPACE
KEY_ENTER
KEY_ESC
KEY_BACKSPACE
KEY_UP
KEY_DOWN
KEY_LEFT
KEY_RIGHT
MOUSE_LEFT
MOUSE_RIGHT
MOUSE_MIDDLE
MOUSE_X1
MOUSE_X2
```

Confirmed first-version rule:

```text
Do not distinguish left/right Shift, Ctrl, Alt in v0.1.
Use KEY_SHIFT / KEY_CTRL / KEY_ALT.
```

Canonical names should map cleanly to model supplemental token ids through the
dataset builder.

Platform mapping belongs in session metadata, for example:

```json
{
  "keymap": {
    "platform": "windows",
    "keys": {
      "KEY_W": {"vk": 87, "display": "W"},
      "KEY_SHIFT": {"vk": 16, "display": "Shift"}
    },
    "mouse_buttons": {
      "MOUSE_LEFT": {"button": "left", "display": "Left Button"}
    }
  }
}
```

## Confirmed Mouse Cursor Semantics

Do not add `relative_locked` or `unknown` cursor modes in this recorder spec.

Confirmed persisted cursor mode:

```text
absolute_pointer
```

Confirmed cursor shape:

```json
{
  "mode": "absolute_pointer",
  "x": 812,
  "y": 430,
  "coordinate": "recording_viewport_normalized",
  "reference_width": 1500,
  "reference_height": 1500
}
```

Confirmed semantics:

```text
Cursor coordinates are relative to the recording viewport top-left origin.
Persisted x/y use the fixed 1500 x 1500 normalized reference space.
Coordinates should not be clamped by default; outside-viewport values may be
meaningful and should be surfaced by the client quality UI.
relative_delta is a dataset-builder action export mode, not a persisted cursor
state.
```

Dataset builder can derive either:

```text
absolute pointer target:
  target_x = cursor_{t+1}.x
  target_y = cursor_{t+1}.y

relative delta target:
  dx = cursor_{t+1}.x - cursor_t.x
  dy = cursor_{t+1}.y - cursor_t.y
```

## Confirmed Recording Viewport Coordinate Standard

The recorder uses a client-rendered recording viewport as the authoritative
capture and coordinate boundary.

Confirmed UI behavior:

```text
The client renders a visible recording viewport.
The viewport can be resized and stretched.
The user aligns the game/window content into this viewport before recording.
Screenshots are captured from the viewport bounds.
The viewport top-left corner is logical coordinate origin (0, 0).
```

Viewport origin and coordinate scale are separate concepts:

```text
recording_viewport:
  defines the physical screen rectangle and top-left origin

recording_viewport_normalized:
  defines the persisted coordinate scale used by model data
```

Confirmed persisted coordinate space:

```json
{
  "coordinate_space": {
    "name": "recording_viewport_normalized",
    "reference_width": 1500,
    "reference_height": 1500,
    "origin": "top_left",
    "unit": "normalized_integer"
  }
}
```

Session metadata should persist the physical viewport used during recording:

```json
{
  "recording_viewport": {
    "left": 100,
    "top": 80,
    "width": 1344,
    "height": 768,
    "resizable": true,
    "origin": "top_left"
  }
}
```

Recording conversion:

```text
local_x = screen_x - recording_viewport.left
local_y = screen_y - recording_viewport.top

normalized_x = round(local_x * 1500 / recording_viewport.width)
normalized_y = round(local_y * 1500 / recording_viewport.height)
```

Playback/executor conversion:

```text
screen_x = playback_viewport.left
         + normalized_x * playback_viewport.width / 1500

screen_y = playback_viewport.top
         + normalized_y * playback_viewport.height / 1500
```

Confirmed replay requirement:

```text
Recording and replay use the same client viewport concept.
The physical recording viewport size and replay viewport size do not need to
match.
The executor maps normalized coordinates back into the current replay viewport.
```

Relative cursor deltas are derived in normalized space:

```text
dx_norm = cursor_{t+1}.x - cursor_t.x
dy_norm = cursor_{t+1}.y - cursor_t.y
```

The client should render both the normalized cursor and the raw screen cursor
for inspection. Raw screen coordinates are diagnostic only; model-facing data
uses `recording_viewport_normalized`.

## Confirmed wheel_delta Semantics

Wheel input has no down/hold state. It is an interval delta.

Confirmed definition:

```text
For step_t, wheel_delta is the accumulated wheel movement in:
  [timestamp_{t-1}, timestamp_t)
```

This differs from keys/buttons/cursor:

```text
keys_down_t             = state at timestamp_t
mouse_buttons_down_t    = state at timestamp_t
cursor_t                = state at timestamp_t
wheel_delta_t           = interval delta from t-1 to t
```

Training target implication:

```text
For step_t:
  key/button target state is derived from input_state_{t+1}
  cursor absolute/delta target is derived from cursor_t and cursor_{t+1}
  wheel target is wheel_delta_{t+1}
```

Use field name `wheel_delta`, not `wheel`, to avoid implying persistent state.

## Confirmed Frame Format

Authoritative raw frames use PNG.

Confirmed frame storage:

```json
{
  "frame_storage": {
    "format": "png",
    "mode": "lossless",
    "extension": ".png",
    "compression_level": 3
  }
}
```

Reason:

```text
PNG is lossless.
UI text, edges, health bars, icons, and small widgets stay inspectable.
Human review is straightforward with standard tools.
Training preprocessing does not inherit lossy compression artifacts.
Disk usage is acceptable for the target local environment.
```

Thumbnails are not authoritative. The client may use PNG/WebP/JPEG thumbnails
for browsing speed, but thumbnails must be rebuildable from `frames/`.

## Confirmed Time Standard

Use millisecond timestamps.

Confirmed fields:

```text
session.created_at:
  wall-clock ISO time for human review

step.timestamp_ms:
  elapsed monotonic time relative to effective session recording start

step.dt_ms:
  elapsed time since previous written step
```

Confirmed behavior:

```text
step 0 uses dt_ms = 0.
Default recording interval is interval_ms = 50.
The client may configure interval_ms.
Do not use timestamp_us / dt_us in recorder v0.1.
```

Example:

```json
{
  "step_index": 123,
  "timestamp_ms": 6150,
  "dt_ms": 50
}
```

## Confirmed Frame / Input-State Alignment

Each step contains a near-synchronous observation.

Confirmed capture order:

```text
1. capture frame_t
2. capture input_state_t
3. write step_t timestamp_ms
```

Confirmed interpretation:

```text
frame_t and input_state_t are the observation at the start of the step.
The action target for step_t is derived later from step_t and step_t+1.
The final step has no step_t+1 and should not produce action loss later.
```

Confirmed wheel alignment:

```text
wheel_delta_t is accumulated over [timestamp_{t-1}, timestamp_t).
Therefore the wheel target for transition step_t -> step_{t+1} is read from wheel_delta_{t+1}.
```

## 2026-06-09 DNF Recorder Sampling Update

The 50ms interval is not a hard product requirement.

For DNF-style human gameplay recording, the practical first target is:

```text
sample interval <= 130ms
```

Reason:

```text
130ms is still near a human keyboard/mouse reaction window.
Stable, inspectable data is more important than forcing 20Hz before the
recorder has a robust client and write pipeline.
```

Confirmed first production sampling loop:

```text
1. wake for step_t
2. capture screenshot frame_t
3. use the input state captured after frame_{t-1} as input_state_t
4. within the post-frame action window, poll keyboard/mouse
5. when the first input change is observed, store that state as input_state_{t+1}
6. if no change is observed before the window ends, store the latest polled state
   as input_state_{t+1}
7. sleep until the next step if time remains
8. repeat
```

This keeps the persisted step shape simple:

```text
step_t:
  frame_t
  input_state_t
```

But changes how `input_state_t` is produced:

```text
input_state_0:
  initial state before the first frame

input_state_{t+1}:
  first changed state observed after frame_t, or the timeout/latest state if
  no change occurred in the action window
```

Training implication remains compatible with the earlier rule:

```text
frame_t + context
  -> target input_state_{t+1}
```

Optional per-step metadata may record how the step input_state was obtained:

```json
{
  "input_observation": {
    "strategy": "first_change_after_frame",
    "source_step": 12,
    "timestamp_ms": 1612,
    "latency_ms": 42,
    "changed": true,
    "poll_interval_ms": 5
  }
}
```

This metadata is diagnostic only. The authoritative action fact remains
`input_state`.

DNF recorder product priority:

```text
1. reliable raw recording
2. easy stop/pause/resume
3. post-recording annotation
4. timeline browsing and quality inspection
5. training export later
```

The recorder client should be allowed to make reasonable UI and engineering
choices as long as it preserves:

```text
raw PNG frames
steps.jsonl
task_segments
intent_segments
input_state as the only authoritative action state
```

## Confirmed Task Segment Semantics

Task segments represent user instructions over the continuous timeline.

Confirmed shape:

```json
{
  "task_id": "task_000001",
  "start_step": 0,
  "end_step": 240,
  "user_instruction": "进图杀怪",
  "status": "achieved",
  "color": "#FF8844",
  "notes": ""
}
```

Confirmed range semantics:

```text
Task ranges use [start_step, end_step).
start_step is included.
end_step is excluded.
```

Confirmed constraints:

```text
Task segments do not overlap in v0.1.
Gaps between task segments are allowed.
Long tasks are represented as one task segment.
Internal phases of a long task are represented by intent_segments.
```

Confirmed statuses:

```text
active
achieved
failed
aborted
invalid
```

Meaning:

```text
active:
  currently recording or not closed yet

achieved:
  task succeeded; this is the default positive trajectory

failed:
  task failed; may still be useful later, but not the default main path

aborted:
  manually interrupted

invalid:
  data should not be used
```

Training note for later components:

```text
Default training should use achieved task segments.
Only achieved segments should normally produce a task-end target.
failed/aborted/invalid are handled by later training configuration, not by the
recorder.
```

## Confirmed Assistant Intent Semantics

Assistant intent is natural language, not a special-token protocol.

Confirmed principle:

```text
Keyboard/mouse actions use special GUI tokens later.
Assistant intent uses short human-language text.
```

Reason:

```text
Intent is semantic and should reuse the language model's existing language
understanding.
Intent vocabulary varies across games/apps/tasks.
Adding special tokens for every possible intent would be brittle and unnecessary.
```

Confirmed top-level range annotation:

```json
{
  "intent_id": "intent_000001",
  "start_step": 10,
  "end_step": 180,
  "text": "杀怪",
  "source": "human",
  "confidence": 1.0,
  "notes": ""
}
```

Confirmed optional step override:

```json
{
  "assistant_intent": {
    "text": "躲避技能",
    "source": "human",
    "confidence": 1.0,
    "notes": ""
  }
}
```

Confirmed behavior:

```text
intent_segments are the normal annotation mechanism.
step assistant_intent is an override for special local cases.
If no intent is annotated, assistant_intent is null.
null means unannotated.
Do not force an "unknown" intent for unannotated data.
```

Confirmed authoring guidance:

```text
Intent text should be short.
Prefer human-readable phrases such as:
  杀怪
  回城
  复活
  接任务
  交任务
  等待加载
  移动到传送门
  清理背包

Long explanations belong in notes, not in intent text.
```

Confirmed source values:

```text
human
auto
model
imported
```

Human annotations normally use confidence `1.0`.

## Confirmed Pause / Resume Semantics

Pause time should not pollute the training timeline.

Confirmed behavior:

```text
Do not write steps while paused.
After resume, timestamp_ms continues in effective recording time.
Pause wall-clock duration is stored separately.
Pause does not automatically end the current task segment.
```

Confirmed top-level field:

```json
{
  "pause_segments": [
    {
      "pause_id": "pause_000001",
      "started_at_wall_time": "2026-06-09T01:23:00+08:00",
      "ended_at_wall_time": "2026-06-09T01:23:10+08:00",
      "duration_ms": 10000,
      "resume_step": 241
    }
  ]
}
```

Example:

```text
Before pause:
  step 240 timestamp_ms = 12000

Pause for 10 seconds wall-clock time.

After resume:
  step 241 timestamp_ms = 12050
```

The client may later offer explicit actions such as:

```text
pause only
pause and end current task
pause and start new task on resume
```

but the default pause operation does not change task boundaries.

## Confirmed Incremental Write / Crash-Recovery Direction

Production recording should be append-friendly.

Confirmed storage split:

```text
session.json:
  schema/version
  session metadata
  task_segments
  intent_segments
  pause_segments
  steps_path

steps.jsonl:
  one TimelineStep per line

frames/:
  authoritative PNG frames

thumbnails/:
  rebuildable client cache
```

Confirmed `session.json` top-level shape after the JSONL split:

```json
{
  "schema": "guipilot.recording_session",
  "version": 1,
  "session": {},
  "task_segments": [],
  "intent_segments": [],
  "pause_segments": [],
  "steps_path": "steps.jsonl"
}
```

Confirmed step write order:

```text
1. save frame PNG
2. append one line to steps.jsonl
3. flush steps.jsonl
```

Reason:

```text
If a step exists in steps.jsonl, its frame should already exist.
Extra orphan frame files are easier to recover from than step records pointing
to missing frames.
```

Confirmed `session.json` write strategy:

```text
Write session.json through a temporary file and atomic replace.
```

Confirmed recovery strategy:

```text
Read session.json.
Scan steps.jsonl.
Validate that step_index is continuous.
Validate that referenced frame files exist.
If the last JSONL line is partial/corrupt, repair by truncating or ignoring it.
Continue from the last valid step_index + 1.
```

## Confirmed Non-Goals for Recorder v0.1

The following are explicitly not part of recorder v0.1:

```text
Dataset builder standards.
Training windowing.
Qwen pixel_values generation.
Openpilot-like YUV420 generation.
Action token export.
Loss-mask construction.
Quantization.
Inference runtime.
Schema migration tooling.
Client interaction standards beyond reflecting the data model.
Step-level quality flags.
Raw input event streams.
```

Recorder v0.1 only owns:

```text
session metadata
raw PNG frames
sampled input_state timeline
task segments
natural-language assistant intent annotations
pause segments
thumbnail cache for browsing
```

Open items for later discussion:

```text
Task segment editing behavior.
Exact thumbnail cache format and size.
Exact canonical key map table.
Exact Windows input polling implementation details.
Whether focus information remains in every input_state or moves to session/app
events later.
Client-side range annotation UX.
```

## 2026-06-09 Implementation v0.1

Implemented production-session recorder backend.

New code:

```text
guipilot/guipilot/capture/session_recording.py
scripts/record_session.py
tests/test_session_recording.py
tests/test_record_session.py
```

Exports added from `guipilot.capture`:

```text
RecordingSessionWriter
RecordingStep
RecordingWriteResult
load_recording_session
iter_recording_steps
input_state_from_snapshot
normalize_recording_input_state
normalize_assistant_intent
normalize_wheel_delta
default_recording_keymap
```

Implemented storage:

```text
session.json
steps.jsonl
frames/frame_XXXXXX.png
thumbnails/frame_XXXXXX.png when thumbnail_enabled=true
```

Implemented writer behavior:

```text
PNG authoritative frame writing
append-only steps.jsonl
session.json atomic temp-file replace
existing session scan and append
frame existence validation during scan
continuous step_index validation
task start/finish
intent range insertion
pause/resume segment recording
no step writing while paused
canonical key conversion from legacy gui_key_NNN to KEY_*
canonical mouse conversion from left/right/... to MOUSE_*
absolute_pointer cursor in recording_viewport_normalized coordinates
wheel_delta normalization
optional step assistant_intent override
```

Implemented CLI:

```text
python scripts/record_session.py \
  --output-dir outputs/session-demo \
  --source synthetic \
  --input scripted \
  --samples 3 \
  --width 16 \
  --height 8 \
  --task "进图杀怪" \
  --intent "杀怪" \
  --thumbnail \
  --overwrite \
  --json
```

Validation:

```text
targeted:
  tests/test_session_recording.py
  tests/test_record_session.py
  tests/test_input_state.py
  tests/test_screen_capture.py

full:
  pytest -q passed

preflight:
  scripts/preflight.py --skip-model-checks --json ok
```

Not implemented yet:

```text
client UI
range annotation UI
thumbnail format/size final UX controls
full canonical key map review beyond current practical mapping
Windows focus detection beyond stored focus fields
dataset builder from production session
training bridge for session format
```

## 2026-06-09 DNF Recorder Product Pass v0.2

Implemented the first DNF-oriented recorder loop update:

```text
scripts/record_session.py
```

New CLI defaults and options:

```text
--interval-ms 130
--action-window-ms 130
--input-poll-ms 5
--sampling-mode first-change
--stop-key <KEY_* or gui_key_NNN>
```

Sampling behavior:

```text
step_0 input_state:
  initial input snapshot

step_{t+1} input_state:
  first changed keyboard/mouse state observed after frame_t, or timeout/latest
  state when no change occurs in the action window
```

Added diagnostic step metadata:

```text
input_observation.strategy:
  initial_snapshot
  first_change_after_frame
  timeout_after_frame
  instant_snapshot

input_observation fields:
  source_step
  timestamp_ms
  latency_ms
  changed
  poll_interval_ms
```

Added recorder robustness checks:

```text
tail-corrupt steps.jsonl truncation on reopen
intent end_step cannot exceed current step_count
recording_metrics in CLI JSON output
```

Implemented first local post-recording annotation client:

```text
python scripts/recording_client.py \
  --session-dir outputs/session-demo \
  --port 8765 \
  --open-browser
```

Client v0.1 provides:

```text
timeline thumbnail browsing
large frame preview
current input_state rendering
derived operation preview from neighboring states
task segment creation/update
intent segment creation/update
task overlap rejection
session.json atomic writeback
```

Validation:

```text
tests/test_session_recording.py
tests/test_record_session.py
tests/test_recording_client.py
```

Current remaining product gaps:

```text
native global hotkey control for stop/pause/resume
async write queue to decouple PNG encoding from sampling
real foreground window/process detection
wheel event accumulation
recording viewport overlay and normalized-coordinate calibration UI
client visual polish beyond v0.1
training bridge from session format
```

## 2026-06-09 Recording Viewport Implementation Pass v0.3

Implemented the first production-oriented viewport coordinate pass.

Data format changes:

```text
input_state.cursor.coordinate:
  recording_viewport_normalized

input_state.cursor.reference_width:
  1500

input_state.cursor.reference_height:
  1500
```

Session metadata now records:

```text
session.capture.recording_viewport:
  physical viewport rectangle used by the recorder

session.capture.coordinate_space:
  fixed model-facing normalized coordinate reference
```

Recorder CLI additions:

```text
--viewport-left
--viewport-top
--viewport-width
--viewport-height
--coordinate-reference-width
--coordinate-reference-height
```

The older `--left`, `--top`, `--capture-width`, and `--capture-height`
arguments remain as compatibility aliases for the same physical capture
rectangle.

Added a first viewport launcher client:

```text
python scripts/recording_viewport_client.py \
  --output-dir outputs/dnf-session \
  --task "进图刷怪" \
  --stop-key KEY_F12 \
  --open-review
```

Client behavior:

```text
shows a resizable viewport selection window
computes the inner viewport screen rectangle
hides itself when recording starts so UI chrome is not captured
launches scripts/record_session.py with viewport arguments
optionally opens scripts/recording_client.py after recording
```

Review client display now includes:

```text
recording_viewport metadata
coordinate_space metadata
cursor x/y with reference coordinate size
```

Validation:

```text
tests/test_session_recording.py
tests/test_record_session.py
tests/test_recording_client.py
tests/test_recording_viewport_client.py
```

Remaining after this pass:

```text
transparent/click-through viewport overlay polish
native pause/resume/stop hotkeys
live recording status metrics
training bridge from session format
```

## 2026-06-09 Recorder To Training Bridge Pass v0.4

Implemented the first stable bridge from recorder session data to the existing
training dataset path.

Bridge command:

```text
python scripts/export_recording_session_actions.py \
  --session-dir outputs/dnf-session \
  --output-jsonl outputs/dnf-session/gui_actions.jsonl \
  --task-token-id 101 \
  --json
```

Bridge semantics:

```text
Each training record is built from step_t -> step_{t+1}.
The current frame path remains raw PNG metadata.
The target action is derived from input_state_{t+1}.
The target action uses absolute_pointer mode in normalized coordinate space.
keys_down and mouse_buttons_down are encoded as the desired next held state.
action_history_ids can include previous emitted action tokens.
task_segment and intent_segment are copied into metadata for later tokenizer work.
```

Important boundary:

```text
This bridge does not preprocess raw screenshots.
It does not tokenize natural-language task/intent text yet.
It produces existing gui_actions.jsonl records so the current training loader
can build supervised action batches immediately.
```

Validated path:

```text
recording session
-> export_recording_session_actions.py
-> gui_actions.jsonl
-> load_gui_action_jsonl
-> GuiActionBatchCycler
-> batch_for_step
```

Remaining after this pass:

```text
real Qwen tokenizer integration for task/intent text
raw PNG image preprocessing inside the training dataloader
native pause/resume/stop hotkeys
transparent/click-through viewport overlay polish
```

## 2026-06-09 Recorder Control Hotkey Pass v0.5

Implemented recorder control hotkeys in the main recording loop.

Recorder CLI additions:

```text
--stop-key
--pause-key
--resume-key
```

Confirmed behavior:

```text
stop-key:
  stops recording after the current frame write

pause-key:
  records the current frame, starts a pause segment, and stops writing frames

resume-key:
  resumes recording after the key is released
```

Data integrity rule:

```text
pause/resume/stop keys are recorder control events.
They are not persisted as model-facing input_state changes.
The resumed step uses input_observation.strategy = resume_snapshot.
pause_segments record the pause duration and resume step.
```

Timestamp rule:

```text
non-scripted recording timestamps subtract paused duration
scripted test mode remains deterministic by step_index * interval_ms
```

Viewport launcher now forwards:

```text
--stop-key
--pause-key
--resume-key
```

Example:

```text
python scripts/recording_viewport_client.py \
  --output-dir outputs/dnf-session \
  --task "进图刷怪" \
  --stop-key KEY_F12 \
  --pause-key KEY_F11 \
  --resume-key KEY_F10 \
  --open-review
```

Validation:

```text
tests/test_record_session.py
tests/test_recording_viewport_client.py
```

Remaining after this pass:

```text
real Qwen tokenizer integration for task/intent text
raw PNG image preprocessing inside the training dataloader
transparent/click-through viewport overlay polish
live viewport status display beyond process started/finished
```

## 2026-06-09 Direct Training Session Source Pass v0.6

Implemented direct training-side consumption of recorder sessions.

Training CLI now accepts:

```text
--recording-session-dir
```

Dataset sources are mutually exclusive:

```text
--text-pair-jsonl
--gui-action-jsonl
--recording-session-dir
```

Direct session behavior:

```text
session steps are converted in memory into GuiActionSupervisedSample records
step_t frame PNG is used as the current Qwen native image
target action is derived from input_state_{t+1}
raw PNG preprocessing happens inside GuiActionBatchCycler.batch_for_step
```

The export bridge now also writes PNG-backed native current image metadata by
default:

```text
native_current_image.path:
  frames/frame_XXXXXX.png

include_current_image_block:
  true

current_image_ids:
  repeated Qwen native image token ids
```

Optional export flag:

```text
--no-native-current-image
```

Validated direct command:

```text
python scripts/train_gui_vla.py \
  --backend qwen \
  --qwen-mode dataset-inspect \
  --recording-session-dir outputs/recorder_production_smoke \
  --max-context-tokens 64 \
  --max-target-loss-tokens 8 \
  --micro-batch-size 1 \
  --device cpu
```

Observed validation output includes:

```text
qwen_dataset_source=recording-session
qwen_dataset_first_batch_pixel_values_shape=(4, 1536)
qwen_dataset_first_batch_image_grid_thw=((1, 2, 2),)
qwen_dataset_first_batch_mm_image_tokens=1
qwen_dataset_inspect=ok
```

Remaining after this pass:

```text
real tokenizer integration for task/intent human text
transparent/click-through viewport overlay polish
live viewport status display beyond process started/finished
DNF real recording quality review
```

## 2026-06-09 Unified Desktop Client Pass v0.7

Public client direction:

```text
Expose one desktop software entrypoint.
Do not expose the web annotation client as the normal workflow.
Keep low-level scripts for debugging and tests.
```

Unified entrypoint:

```text
python scripts/gui_recorder_app.py
```

The desktop app contains:

```text
Record tab:
  resizable recording viewport
  output directory and task controls
  stop/pause/resume hotkey settings
  launches the existing record_session.py backend

Annotation tab:
  loads session.json and steps.jsonl
  previews raw PNG frames
  renders input_state and derived actions
  writes task_segments and intent_segments

Playback tab:
  reserved for later inference replay and executor integration
```

Implementation boundary:

```text
scripts/record_session.py remains the recorder backend.
scripts/recording_client.py remains an internal compatibility/debug web client.
scripts/recording_viewport_client.py remains a minimal viewport debug client.
scripts/gui_recorder_app.py is the user-facing software entrypoint.
```

Validation:

```text
tests/test_gui_recorder_app.py
scripts/gui_recorder_app.py --help
```

Remaining after this pass:

```text
transparent/click-through viewport overlay polish
live recording progress inside the desktop app
real tokenizer integration for task/intent human text
DNF real recording quality review
```

## 2026-06-09 Desktop Control Panel Pass v0.8

Terminology correction:

```text
samples/max-steps is not a training sample count.
The recorder still writes one continuous timeline.
Training sample/chunk construction belongs to the training reader/export path.
```

Default production behavior:

```text
The recorder has no maximum step count by default.
Long recordings stop only through explicit user control: End button, stop hotkey,
or closing the recorder process.
```

Compatibility/debug parameter:

```text
--samples remains accepted by low-level scripts for compatibility.
--max-steps is accepted as an optional debug/test safety cap.
The desktop client does not expose a maximum-step field by default.
```

Desktop control behavior:

```text
After clicking Start Recording, the main setup window hides.
A small always-on-top recording control panel stays visible.
The panel exposes Pause, Resume, and End buttons.
Buttons write recorder control commands through a local control file.
The recording loop consumes those commands as recorder control events.
```

Data rule:

```text
client Pause/Resume/End buttons do not become input_state.
They do not create keyboard/mouse training labels.
They only affect pause_segments and recording loop state.
```

Backend addition:

```text
record_session.py --control-file <path>
```

Control file commands:

```text
pause
resume
stop
```

Validation:

```text
tests/test_record_session.py
tests/test_gui_recorder_app.py
tests/test_recording_viewport_client.py
```

## 2026-06-10 Resume Without Overwrite Rule v0.9

Confirmed behavior rule:

```text
If output_dir already contains a valid recording session and overwrite is false,
the recorder must treat the new recording as resume/append mode.
```

Timestamp rule:

```text
Existing last timestamp: old_last_timestamp_ms
Recording interval: dt_ms
Current process relative timestamp: current_run_relative_ms

new_timestamp_ms = old_last_timestamp_ms + dt_ms + current_run_relative_ms
```

Meaning:

```text
Step index, frame numbering, and timestamp_ms must all continue from the existing
session.

The new process must not restart timestamp_ms at 0 when appending to an existing
session.
```

Data rule:

```text
Not overwriting an existing session is not a new independent session.
It is resume of the same continuous timeline.
```

Pending implementation:

```text
record_session.py should calculate an append timestamp offset before entering
the recording loop.

RecordingSessionWriter already scans existing step_count and last_timestamp_ms;
the loop that passes explicit timestamp_ms must use that prior timestamp to
avoid time-axis rollback.
```

## 2026-06-10 Recording Page Task/Intent Rule v1.0

Confirmed UI rule:

```text
The recording page should keep the top-level task/user instruction field.
The recording page should remove the intent field.
```

Reason:

```text
An intent entered before recording would apply to every recorded operation in
that session, which is usually false for long GUI/game automation recordings.

Long recordings may cover many phases: move, fight, loot, enter next room,
recover, repair, accept quest, finish quest, etc.
```

Task semantics:

```text
The task field represents the user-level long-horizon instruction for the
recording session, for example: run dungeon until fatigue is exhausted.

For the current training direction, the model is expected to learn long-cycle
self-driving behavior under a high-level task, so a multi-hour recording can
belong to one top-level task.
```

Intent semantics:

```text
Intent annotation belongs to the annotation stage.
The annotation client must support splitting a recorded timeline into multiple
intent segments after recording.
```

Segment editing:

```text
The annotation stage should also support splitting the recording into multiple
task segments when a long recording contains multiple user-level tasks.
```

Pending implementation:

```text
Remove the intent input from the recording tab.
Do not pass --intent from the public desktop recording flow.
Keep task as an optional recording-time default segment.
Keep intent creation/editing in the annotation tab only.
```

## 2026-06-10 Recording Timing UI Rule v1.1

Confirmed UI rule:

```text
The recording page should expose dt(ms).
The recording page should not expose action window as a separate parameter.
```

Sampling rule:

```text
action_window_ms = dt_ms
```

Reason:

```text
For the production recorder, one step should have one clear time interval.
The recorder captures the frame at the beginning of the step and observes the
first input-state change within that same dt interval.

Exposing both dt and action_window creates unnecessary ambiguity for the user.
```

Remaining timing parameter:

```text
poll(ms) stays visible as an advanced sensitivity parameter.
It controls how frequently the recorder polls keyboard/mouse state inside each
dt interval.
```

Pending implementation:

```text
Remove action window from the recording tab.
In the public desktop recording flow, pass action_window_ms equal to dt_ms.
Remove --action-window-ms from low-level scripts as well.
The recorder implementation should derive the action observation window directly
from interval_ms/dt_ms.
```

## 2026-06-10 Raw Viewport Frame Rule v1.2

Confirmed UI/data rule:

```text
The recording page should not expose target image width/height.
The recorder should save raw viewport PNG frames at the viewport's captured
resolution.
```

Reason:

```text
Recording is data acquisition, not model preprocessing.
Changing target width/height during recording would create avoidable dataset
inconsistency.

Raw frames are easier to inspect manually and are safer for future model
changes.
```

Separation of responsibilities:

```text
Recorder:
  captures the selected viewport
  saves PNG frames at captured viewport resolution
  records viewport geometry and normalized 1500x1500 pointer coordinates

Training pipeline:
  loads raw PNG frames
  resizes/crops/pads for Qwen native vision input
  resizes/crops/pads for the openpilot_like visual encoder
```

Coordinate rule:

```text
Mouse coordinates remain normalized to the fixed 1500x1500 reference space.
This is independent of the saved PNG frame resolution.
```

Pending implementation:

```text
Remove target width/height from the recording tab.
Remove public desktop configuration for target width/height.
Make record_session.py save viewport-resolution frames by default.
Keep frame width/height in each frame metadata entry.
Move model-specific image resizing fully into the training data reader.
```

## 2026-06-10 Production Backend Rule v1.3

Confirmed production rule:

```text
Remove test/non-production backend switches from both GUI and production script
logic.
```

Screenshot source:

```text
Production recorder source is always the real screen capture of the selected
viewport.

Remove user-facing source selection.
Remove synthetic source from production recording CLI.
```

Input source:

```text
Production recorder input source is always the real Windows keyboard/mouse
state poller.

Remove user-facing input backend selection.
Remove scripted input backend from production recording CLI.
```

Testing rule:

```text
Automated tests should use direct mocks/fakes/fixtures around the capture and
input components.
They should not require product-facing synthetic/scripted CLI switches.
```

Reason:

```text
The recorder is a production data acquisition tool.
Exposing test backends in the product path creates UI confusion and increases
the chance of recording invalid data by mistake.
```

Pending implementation:

```text
Remove source and input controls from the desktop recording tab.
Remove --source and --input from record_session.py production CLI.
Remove synthetic/scripted branches from the production recording path.
Refactor tests to call internal helpers or mocks instead of product CLI
test-backend parameters.
```

## 2026-06-10 Pause-Only Session Continuation Rule v1.4

Confirmed session rule:

```text
Remove Stop as a session/data-state concept.
```

Continuation rule:

```text
If output_dir exists and overwrite is false, recording continues the existing
session timeline.

This continuation should behave conceptually like pause/resume:
  no new session is created
  step_index continues
  timestamp_ms continues
  the gap between processes is not treated as real training time
```

Starting from zero:

```text
To record a new independent video/session from timestamp 0:
  choose a different output directory
  or explicitly overwrite the current output directory
```

UI rule:

```text
The product UI should not present Stop as a semantic recording state.
The control panel should expose pause/resume for temporary interruption.
Ending the recorder process is only a save-and-close operation, not a distinct
training-data state.
```

Data rule:

```text
No "stop" action should become input_state.
No "stop" segment is needed in the training data.
Process boundaries inside the same output_dir are resume boundaries.
```

Pending implementation:

```text
Remove stop hotkey/control semantics from the production recorder.
Rename any necessary process-exit control to a non-semantic action such as
Finish/Save and Close.
When reopening the same output_dir without overwrite, continue from the prior
step_index and timestamp_ms using resume timestamp offset logic.
```

## 2026-06-10 Hotkey Settings Rule v1.5

Confirmed UI rule:

```text
Hotkey configuration should not appear on the main recording page.
```

Default behavior:

```text
Recording hotkeys are disabled by default.
```

Future settings behavior:

```text
Hotkeys may be added later under a Settings/Advanced area.
They must be explicitly enabled by the user.
```

Reason:

```text
Game recording can conflict with global hotkeys.
The primary control surface should be the recorder control panel, not hidden
keyboard shortcuts.
```

Pending implementation:

```text
Remove stop/pause/resume hotkey fields from the recording tab.
Do not pass stop/pause/resume hotkeys from the desktop app by default.
If a settings page is added later, store hotkey enablement separately from the
recording session data.
```

## 2026-06-10 Output Mode And Thumbnail UI Rule v1.6

Confirmed output UI rule:

```text
Overwrite/continue behavior is directly tied to output_dir.
Therefore the overwrite/output-mode control should be placed next to the output
directory field.
```

Recommended wording:

```text
Output directory: <path> [Choose]
Output mode: [Continue existing session] [Overwrite and start from 0]
```

Default:

```text
Continue existing session
```

Meaning:

```text
Continue existing session:
  if output_dir exists, append/resume the existing timeline
  if output_dir does not exist, create a new session

Overwrite and start from 0:
  delete old recording artifacts in output_dir
  create a new timeline from step 0 and timestamp 0
```

Thumbnail UI rule:

```text
Thumbnail generation should move out of the main recording page.
It belongs in Settings/Advanced.
```

Thumbnail default:

```text
Enabled by default.
```

Reason:

```text
Thumbnails improve annotation browsing speed and do not replace raw PNG frames.
They are a cache, not training data preprocessing.
```

Pending implementation:

```text
Move overwrite control next to output_dir.
Prefer explicit output mode wording over a bare "overwrite" checkbox.
Remove thumbnail checkbox from the main recording tab.
Keep thumbnail generation enabled by default unless disabled in a future
settings page.
```

## 2026-06-10 Recording Controls And Viewport UI Rule v1.7

Confirmed recording control panel wording:

```text
Pause
Continue
Save and Close
```

Meaning:

```text
Pause:
  temporarily suspend screenshot/input recording

Continue:
  resume the same recording timeline after pause

Save and Close:
  close the current recorder process and flush session data
  this is not a training-data stop state
  reopening the same output_dir without overwrite continues the timeline
```

Recording page scope:

```text
The recording page should not contain "load output directory" / "open recording"
behavior.

The recording page is for:
  output directory selection
  output mode selection
  task input
  dt/poll timing
  viewport placement/resizing
  starting recording
```

Annotation page scope:

```text
Loading an existing recording directory belongs to the annotation page.
The annotation page should support working with recorded sessions after capture,
including multi-part/multi-session review and segmentation.
```

Viewport visual rule:

```text
Remove the decorative blue frame around the viewport.
```

Viewport resize rule:

```text
The viewport should behave like a common editor selection rectangle.
It should expose draggable resize handles at the four corners.

Dragging a corner handle resizes the viewport rectangle.
The selected rectangle defines the capture region.
```

Reason:

```text
The user should be able to align the game/window content to a clean capture
rectangle without relying only on resizing the whole application window.

The capture rectangle is a functional tool, not a decorative panel.
```

Pending implementation:

```text
Rename the recording control panel buttons to Pause / Continue / Save and Close.
Remove the "load output directory" button from the recording tab.
Move existing-session loading to the annotation tab.
Remove the blue viewport border styling.
Implement four-corner drag handles for resizing the viewport/capture rectangle.
Persist or display the resulting viewport rectangle as the capture region.
```

## 2026-06-10 Recording Page Layout Selection v1.8

Selected draft:

```text
方案 3 / Draft C / Left parameter rail
```

Reference PNG:

```text
docs/recorder/design_drafts/draft_03_left_rail.png
```

Implementation target:

```text
Top navigation:
  Record
  Annotation
  Playback
  Settings

Left rail:
  output directory
  output mode
  task
  dt(ms)
  poll(ms)
  Start Recording

Main area:
  viewport/capture rectangle
  four draggable corner handles
  no decorative blue frame
  show compact viewport size + 1500x1500 coordinate reference
```

Recording tab exclusions:

```text
No intent field.
No action window field.
No target width/height fields.
No source/input backend selectors.
No hotkey fields.
No thumbnail checkbox.
No load-output-directory button.
```

Design direction:

```text
Use a quiet production-tool layout.
Keep recording parameters compact and stable in the left rail.
Give the viewport most of the screen area.
```

## 2026-06-10 Annotation Data-Model Visibility Rule v1.9

Confirmed data-model rule:

```text
task segments and intent segments are storage/data-format concepts.
They should not be presented directly as "segments" in the user interface.
```

Task dimension:

```text
A task range represents the recording interval from one user instruction to the
next user instruction.

It is the user-level goal dimension.
```

Intent dimension:

```text
Intent annotation is a separate dimension used to label repeated or continuous
assistant behavior over a range.

It exists so the user can annotate one range once instead of repeating an intent
label on every frame.
```

UI principle:

```text
The annotation UI should expose workflows such as:
  assign user task to selected range
  assign intent to selected range
  split/change selected range
  review colored annotations on the timeline

The UI should not force the user to think in terms of JSON fields named
task_segments or intent_segments.
```

Reason:

```text
The storage schema can remain explicit and structured, but the client should be
optimized for annotation efficiency and user comprehension.
```

## 2026-06-10 Annotation Player Core Rule v2.0

Confirmed annotation core:

```text
The center of the annotation page should behave like a video player.
```

Player composition:

```text
Main image/video frame preview.
Integrated playback control bar.
Integrated draggable progress bar.
```

Controls:

```text
Play/Pause
Current time / total time
Draggable progress handle
Optional step backward / step forward
Optional playback speed
```

Interaction model:

```text
The user should be able to scrub through the recording like watching a video.
Dragging the progress bar jumps to the corresponding recorded frame.
Play advances through recorded frames at the recorded dt cadence or selected
playback speed.
```

Design reference:

```text
Common video websites/players, such as Bilibili-style player controls:
  image area
  bottom overlay/control strip
  play/pause
  timeline/progress slider
  current time display
```

Reason:

```text
The recorded GUI/game trajectory is easier to inspect as video than as a step
table.
The player should be the primary orientation tool before range annotation.
```

UI demotion:

```text
Single-step debug details should not dominate the annotation page.
They can be available in an inspector/advanced panel.
```

## 2026-06-10 Task Boundary Editing Rule v2.1

Confirmed task model:

```text
Every frame belongs to exactly one task range.
Task ranges are continuous, independent, non-overlapping, and cover the whole
recording timeline.
```

Task editing UI:

```text
The user edits task boundaries, not raw start_step/end_step fields.
```

Operations:

```text
Insert boundary at current frame.
Drag boundary to adjust adjacent task ranges.
Delete boundary to merge adjacent task ranges.
```

Invariant:

```text
The program automatically splits/merges task ranges based on boundary edits.
The user should not manually repair gaps or overlaps.
```

Delete-boundary merge rule:

```text
If both adjacent task descriptions are empty:
  merge directly and keep empty description.

If only one side has a task description:
  merge directly and keep the non-empty description.

If both sides have the same task description:
  merge directly and keep that description.

If both sides have different non-empty task descriptions:
  show a lightweight merge dialog.
```

Merge dialog choices:

```text
Keep left task description.
Keep right task description.
Create/edit merged task description.
```

Reason:

```text
Task descriptions are training-relevant user instructions.
The client should never silently choose between conflicting user instructions.
```

## 2026-06-10 Annotation Thumbnail Gallery Rule v2.2

Confirmed gallery model:

```text
The annotation page should not display every frame as a thumbnail.
It should build a keyframe thumbnail gallery by sampling the recording timeline.
```

Default sampling:

```text
One thumbnail every 10 seconds.
```

UI setting:

```text
The annotation UI should allow changing the keyframe sampling interval.
Example: 1s, 2s, 5s, 10s, 30s, custom.
```

Purpose:

```text
The gallery is for fast navigation and coarse visual orientation.
It reduces visual clutter for long recordings.
```

Gallery behavior:

```text
The thumbnail gallery behaves like a scrollable timeline.
It has its own progress/scroll bar.
Clicking a thumbnail jumps the central player to that time/frame.
```

Task rendering:

```text
Task partitions should be rendered in:
  central video player's progress bar
  thumbnail gallery progress bar
  thumbnail gallery item/background coloring
```

Color rule:

```text
The same task should use the same color in both the player progress bar and
thumbnail gallery.
```

Reason:

```text
For long recordings, the user needs fast visual navigation and clear task
partition awareness without inspecting every frame.
```

## 2026-06-10 Intent Gallery Annotation Rule v2.3

Confirmed interaction split:

```text
Central player:
  task boundary cutting
  actual continuous-frame playback/scrubbing
  single-frame inspection and override

Thumbnail gallery:
  multi-select intent annotation
  drag-select intent annotation
```

Intent range selection:

```text
The user selects keyframe thumbnails in the gallery.
Selection can be:
  multi-select
  drag-select range
```

Range expansion rule:

```text
Gallery thumbnails are sampled keyframes.
When the user selects a range from keyframe A to keyframe B, all actual frames
between A and B are included in the intent annotation range.
```

Reason:

```text
Intent annotation is often coarse and repetitive.
The user should be able to annotate many actual frames through a small number of
keyframe thumbnail operations.
```

Data mapping:

```text
One visually selected gallery range may create one intent range in storage.
Multiple non-contiguous gallery selections with the same intent may create
multiple intent ranges.
```

Example:

```text
Selecting keyframes 1,2,3 and 6,7,8 with the same intent creates two intent
ranges.
```

## 2026-06-10 Single-Frame Intent Override Rule v2.4

Confirmed override model:

```text
Specific actual frames can have frame-level intent overrides.
Frame-level overrides have higher priority than range-level intent annotations.
```

Override source:

```text
The central player works on actual continuous frames, not sampled gallery
keyframes.
The frame currently shown in the central player is the target for frame-level
inspection and override.
```

Override states:

```text
No frame-level override:
  inherit range-level intent if one exists
  otherwise no intent

Text override:
  use this text as the frame's intent
  it overrides any range-level intent

Explicit empty override:
  this frame intentionally has no intent
  it overrides any range-level intent
```

Important distinction:

```text
Explicit empty override is different from not filling anything.
```

Use case:

```text
A gallery range is annotated as "pick up gold".
Near the end of that range, a specific frame already shows pickup complete.
That frame can be overridden with a different intent or explicitly cleared.
```

## 2026-06-10 Frame Inspector Rule v2.5

Confirmed inspector placement:

```text
Below the central player, show readable information for the current actual
frame.
```

Current-frame state:

```text
Show the input_state at the beginning of the current frame.
Render keyboard state as a keyboard UI.
Keys currently down should be highlighted.
Render mouse button state in a clear visual form.
```

Derived action:

```text
Compare current frame input_state with next frame input_state.
Derive the operation that occurred after the current frame.
Render it in readable action form.
```

Example:

```text
KEY_A down
MOUSE_LEFT press
MOVE dx=26 dy=0
```

Intent display/editing:

```text
Show the effective intent for the current frame.
Show whether it comes from:
  range-level annotation
  frame-level text override
  frame-level explicit empty override
  no annotation

Allow editing frame-level override from this inspector.
```

Purpose:

```text
The inspector is for checking data correctness and handling special-case frames.
It should not replace gallery-based bulk annotation.
```

## 2026-06-10 Annotation Page Layout Selection v2.6

Selected draft:

```text
方案 B / Right inspector
```

Reference PNG:

```text
docs/recorder/design_drafts/annotation_02_right_inspector.png
```

Implementation target:

```text
Left rail:
  recording directory loading
  keyframe interval
  task boundary controls
  current task text
  gallery intent input and apply/clear actions

Center:
  actual-frame video player
  player progress bar with task partition coloring
  previous/next actual-frame arrows rendered on the left/right side of the
  player frame

Right inspector:
  current input_state visualization
  derived action after current frame
  current frame effective intent
  frame-level text override
  frame-level explicit empty override

Bottom:
  keyframe thumbnail gallery
  gallery progress bar
  task color rendering
  multi-select / drag-select intent annotation
```

Player arrow rule:

```text
When the central player pauses on a frame, show left/right arrows on the player
image area.
The arrows move to the previous/next actual recorded frame, not sampled
keyframes.
The arrows should be low-contrast and visually quiet.
They must not dominate the player image.
```

Design cleanup:

```text
All visible labels and buttons must fit within their containers.
No text may overflow beyond panel or button boundaries.
Button labels should be vertically centered.
The current input_state visualization should render a complete keyboard layout,
not only a few example keys.
```

Keyboard rendering requirement:

```text
The right inspector keyboard must include:
  Esc
  F1-F12
  number row
  main letter rows
  Space
  arrow keys: up, down, left, right

If the inspector is too small to render these clearly, increase the annotation
page working resolution or allocate more width to the right inspector.
Do not omit function keys or the up arrow for visual convenience.
```

Selected draft update:

```text
annotation_02_right_inspector.png has been redrawn at 2000x1080 so the complete
keyboard and right inspector controls fit without text overflow.
```

Gallery thumbnail card update:

```text
Keyframe thumbnail cards should use task color only as a soft background.
The card background must mix the task color with white so task regions are
visible but do not dominate attention.

Do not draw a separate white thumbnail well inside the task card.
The thumbnail image sits directly on the soft task background.

The timestamp label is reserved at the bottom of the card and uses dark text.
It must not be covered by the thumbnail image or card border.

The click/drag hit region must match the visual card geometry.
Changing card width, height, y-offset, or spacing requires updating the
selection hit-test logic at the same time.
```

Gallery/player axis update:

```text
The central player progress axis and the gallery progress axis must use the
same visual language:
  elapsed segment: blue
  remaining segment: muted grey
  handle: white fill with blue outline

The handle must stay fully inside the containing panel and must not be clipped
by the panel boundary.

Do not draw task segment colors on the progress axis.
Task segment color is represented by the keyframe card background only.

The gallery should not render a second bottom scrollbar/progress axis. The top
gallery axis is the only visible timeline axis in the gallery panel.

Keyframe timestamps should sit outside the thumbnail card, below the card.
This reserves the card area for the actual frame image and prevents the
timestamp from being covered by the thumbnail.
```

Training action-space setting:

```text
The annotation page provides a training coordinate/action-space selector.

Supported values:
  absolute_pointer
  relative_mouse

Default:
  absolute_pointer

The selected value is stored in session.json under:

  training.action_space

Export behavior:
  If the export CLI does not provide an override, it reads
  training.action_space from session.json.

  absolute_pointer:
    target action uses the target frame cursor position in the 1500x1500
    recording viewport reference space.
    If the raw cursor is outside the viewport, absolute target bins are
    clamped to the legal range for training.

  relative_mouse:
    target action uses the difference between target_input_state.cursor and
    current input_state.cursor in the same 1500x1500 reference space.
    dx/dy are clamped to the relative mouse token range.

Raw recorder data:
  Keep signed cursor coordinates in input_state.cursor.
  Do not clamp raw session data, because out-of-window values are useful for
  diagnosing bad recordings and viewport mistakes.
```

Mouse out-of-window warning:

```text
When current input_state.cursor is outside 0..reference_width or
0..reference_height, the annotation inspector should render the mouse coordinate
line in red.

Hovering the red mouse coordinate line shows a warning tooltip:
  the mouse is outside the recording viewport
  raw signed coordinates are preserved
  absolute-pointer training targets are clamped to the legal range

The visual warning is UI-only and must not mutate the raw recording data.
```

Annotation inspector right panel:

```text
The right inspector should use short external labels:

  操作
  意图

These labels are outside their rounded content boxes. Do not use longer labels
such as "该帧后操作" or "当前帧意图" inside the boxes.

The operation preview follows the selected training coordinate/action space.
The wording stays user-readable; the mode only changes the meaning of x/y.

  absolute_pointer:
    x/y are the raw target-frame pointer coordinates in the 1500x1500 reference
    space, even when the pointer is outside the viewport:
      鼠标移动 x=-720 y=-634

  relative_mouse:
    x/y are relative movement values in the 1500x1500 reference space:
      鼠标移动 x=-47 y=0

Training/export code may clamp absolute-pointer targets later, but the
annotation UI operation preview should display the raw human-readable movement
value, not engineering names such as ABS/MOVE/raw.

Examples:

  键盘 A 按下
  键盘 A 保持
  鼠标左键按下
  滚轮 x=0 y=-1

The mouse coordinate line should read:

  鼠标位置: -705,-598 / 1500 * 1500

Mouse state should have a visual mouse diagram, not only text. The diagram
contains five buttons:

  left
  right
  middle/wheel
  side 1
  side 2

Pressed mouse buttons use the same red active style as pressed keyboard keys.

The keyboard diagram must render the whole keyboard within the inspector width,
including F keys, Backspace, Enter, Shift, Ctrl/Alt, Space, and arrow keys.
The keyboard may scale down to fit; it should not be clipped horizontally.

The center player and the right inspector should be separated by a horizontal
resize handle on the inspector's left edge. Dragging the handle left expands the
inspector and shrinks the player; dragging it right shrinks the inspector and
expands the player. This is a user-controlled view ratio only and does not
change recording coordinates or training data.
```

Recording performance preflight:

```text
Production recording prioritizes frame timing over file size.

Frame storage:
  original frames are saved as PNG
  png_compression_level = 0
  thumbnails are not generated synchronously during recording

Reason:
  DNF-like 1344x768 recording at dt=130ms must avoid blocking the next capture
  on PNG compression or thumbnail generation.

Write path:
  the recorder captures the frame
  samples the first input-state change within the step window
  enqueues the frame + input_state to a single background writer thread
  continues the next capture at the scheduled dt

The background writer preserves step order. If the writer queue or disk cannot
keep up, recording blocks instead of silently dropping frames.

Current Windows preflight result on 1344x768:
  interval_ms = 130
  max observed dt_ms = 131
  frame_count = step_count
  thumbnail_count = 0
```

Annotation gallery cache requirement:

```text
The annotation gallery must not repeatedly decode and resize original frame PNGs
during normal interaction.

When a session is loaded, or when the user changes the keyframe extraction
interval and clicks "重建画廊", the application should perform a one-shot gallery
build pass:

  compute all gallery keyframe step indexes
  decode the corresponding original frame PNGs
  resize them into gallery thumbnails
  write the thumbnails into a persistent cache directory
  record enough cache metadata to know whether the cache matches the current
  session and keyframe interval

After the build pass finishes, gallery rendering should use cached thumbnails.
Changing the selected frame, dragging the video progress bar, playing the video,
or editing task/intent labels must not trigger bulk thumbnail regeneration.

The UI must expose gallery build progress. While the gallery is being built,
the user should see a clear progress indicator, for example:

  正在构建画廊 128 / 720

The UI should remain understandable during this state. It is acceptable to
disable gallery selection/edit actions until the cache pass completes, but the
user must not be left with a frozen window and no explanation.

The cache is separate from recording-time thumbnails. Recording-time thumbnail
generation remains disabled to protect frame timing. Annotation-time gallery
cache generation happens after recording, under explicit loading/rebuild
workflow control.
```

Implementation update - input collection:

```text
Formal recording input should not use GetAsyncKeyState as the main source.

Validated DNF behavior:
  GetCursorPos produced a continuous cursor trajectory in DNF recordings.
  Raw Input captured DNF mouse down/up, wheel, and movement events when the
  recorder process was running with administrator privilege.
  GetAsyncKeyState polling missed protected-game keyboard events and almost all
  mouse button down states in the long DNF recording.

Current implementation:
  WindowsRawInputStatePoller is the default Windows input poller.
  Raw Input maintains:
    keys_down
    mouse_buttons_down
    wheel_delta_x/y
  GetCursorPos still provides the absolute pointer position per step.

The recording process therefore writes:
  absolute cursor from GetCursorPos
  keyboard state from Raw Input
  mouse button state from Raw Input
  wheel delta from Raw Input

DNF note:
  the desktop client now warns when recording is started without administrator
  privilege, because protected games may block lower-privilege input collection.
```

Step state principle:

```text
Recording data keeps per-step held/down state only.

The recorder should store:
  keys_down
  mouse_buttons_down
  cursor absolute position
  wheel delta for the step interval

The recorder should not add separate press_edge / release_edge fields for
keyboard or mouse buttons.

Rationale:
  the model output is also defined as the desired next held/down state
  actual operations are derived by diffing adjacent states
  click = previous mouse_buttons_down does not contain button,
          next mouse_buttons_down contains button,
          then a later step no longer contains button
  drag = button remains in mouse_buttons_down while cursor changes

This keeps recording data aligned with the model action representation and
prevents the dataset from carrying two overlapping descriptions of the same
operation.
```

Gallery intent range semantics:

```text
The thumbnail gallery is a segment annotation surface, not a single-frame
annotation surface.

Each gallery thumbnail is a keyframe marker that represents the time range from
that keyframe to the next gallery keyframe.

If one thumbnail is selected:
  selected keyframe i
  -> annotate [keyframe_i, keyframe_(i+1))

If the last thumbnail is selected:
  selected last keyframe
  -> annotate [last_keyframe, recording_end)

If adjacent thumbnails are selected:
  selected keyframes i, i+1, i+2
  -> annotate [keyframe_i, keyframe_(i+3))

If non-adjacent thumbnails are selected:
  selected keyframes i and k
  -> create two independent intent ranges:
     [keyframe_i, keyframe_(i+1))
     [keyframe_k, keyframe_(k+1))

Single-frame intent edits are not performed through the gallery. They are
performed through the current-frame intent override in the frame inspector.
```

Implementation update - annotation gallery cache:

```text
The annotation page now builds persistent gallery thumbnails after loading a
session or rebuilding the gallery interval.

Cache location:
  <session>/thumbnails/gallery_<interval_ms>ms/frame_XXXXXX.png

Current behavior:
  keyframe indexes are computed from timestamp_ms and keyframe_interval_s
  a background thread decodes original PNG frames and writes small cached PNGs
  the status bar and gallery show build progress:
    正在构建画廊 N / M
  normal gallery rendering loads small cached images and keeps PhotoImage
  objects in memory for repeated redraws

Verified with D:\dnf-session:
  keyframe_interval_s = 10
  cache_dir = D:\dnf-session\thumbnails\gallery_10000ms
  cached_thumbnail_count = 445
  UI status = 画廊缓存完成 445 / 445
```
