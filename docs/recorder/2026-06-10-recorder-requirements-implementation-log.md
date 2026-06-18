# Recorder Requirements and Implementation Log

Date: 2026-06-10

This log summarizes the recorder and annotation requirements that have been
confirmed in discussion, plus the implementation state currently reached.

## Product Scope

Confirmed requirement:

The recorder should be a desktop client, not a web page. The external user
surface should be one software client that later contains recording, annotation,
training-data inspection, and playback/inference replay.

Current implementation:

The desktop client is implemented in `scripts/gui_recorder_app.py` with pages
for recording, annotation/review, playback placeholder, and settings.

## Recording Data Principle

Confirmed requirement:

Recording data must remain close to raw facts. The recorder should not split a
long recording into small training samples and should not preprocess images into
model tensors. Training code will consume the original continuous session.

Persisted primary facts:

```text
raw PNG frame
timestamp_ms
dt_ms
input_state
```

`input_state` is the only authoritative action-related persisted state.

The recorder should store:

```text
keys_down
mouse_buttons_down
cursor position
wheel delta for the step interval
```

The recorder should not store separate keyboard or mouse press/release edge
fields. Clicks, releases, holds, and drags are derived by comparing adjacent
`input_state` records.

Current implementation:

The recorder writes continuous `steps.jsonl` entries and frame PNGs. The
annotation UI derives readable actions from adjacent `input_state` values.

## Step Timing

Confirmed requirement:

Default `dt_ms` is 130 ms. Each step is conceptually:

```text
capture current frame
observe input changes during the next dt_ms window
store the resulting state as the next step input_state
sleep / continue
```

The recorder should not impose a maximum recording length. Recording duration is
controlled by the user.

Current implementation:

The recording page exposes `dt(ms)` and no production maximum-step limit is
required. The max-step field is only a development escape hatch and should stay
empty in normal use.

## Resume and Output Directory Semantics

Confirmed requirement:

If the selected output directory already contains a session and overwrite is not
selected, the behavior is resume/continue. A new recording appends to the
existing timeline without preserving real-world idle time during the interruption.

If the user wants a fresh recording starting from timestamp 0, the user should
choose a new output directory or explicitly use overwrite.

Current implementation:

The recording page has output mode controls for continuing an existing session
or overwriting from 0. The stop concept has been removed from the production
recording flow; pause/resume and directory choice define the lifecycle.

## Capture Region and Coordinates

Confirmed requirement:

The recording page should show a resizable capture viewport inside the client.
The game or target window is aligned under this viewport. The viewport top-left
is the local `(0, 0)` origin for recording.

Screenshots are saved as original PNGs from the selected viewport. Cursor
coordinates are normalized into a fixed `1500 x 1500` reference space so that
recording and replay viewports may have different pixel sizes.

Signed cursor coordinates should be preserved. If the cursor is outside the
recording viewport, raw signed values remain in the data; training-time absolute
targets may clamp as needed.

Current implementation:

The recording page has a dark resizable viewport with corner handles. Cursor
positions are stored in the 1500 x 1500 reference system, and the annotation
inspector warns visually when the cursor is outside the valid range.

## Input Backend

Confirmed requirement:

For protected games such as DNF, polling APIs alone are not reliable. Use
Windows Raw Input for keyboard and mouse button state, while using `GetCursorPos`
for absolute cursor position.

The production data rule remains unchanged: store only current down/held state
per step. Raw Input is only an acquisition backend.

Current implementation:

The Windows recorder uses a Raw Input based state poller when available and
falls back to the older polling path when needed. Admin mode is recommended for
protected games. DNF tests confirmed keyboard and mouse button states can be
captured with the Raw Input path.

## Recording Page UI

Confirmed requirement:

The recording page should be visually close to the selected soft desktop design:
rounded panels, muted colors, clear spacing, no test-only controls on the main
page, and a large viewport-first layout.

Main production controls:

```text
output directory
continue / overwrite mode near the output directory
global task text
dt and poll settings
start / pause / resume / save-close lifecycle
resizable capture viewport
```

Hotkeys and thumbnail advanced options belong in settings, not the main page.

Current implementation:

The recording page has the viewport layout, output mode, rounded soft styling,
and settings separation. Further styling polish can continue, but the page now
follows the selected design direction.

## Annotation Page Structure

Confirmed requirement:

Annotation should prioritize speed. The page should be organized as:

```text
left: annotation controls
center: continuous actual-frame video player
right: current-frame inspector
bottom: keyframe thumbnail gallery
```

Task segments and intent segments are data concepts, not raw structures that
should dominate the UI.

Current implementation:

The annotation page follows this layout. The right inspector can be resized so
the user can allocate more or less space to the video and frame inspection.

## Player Behavior

Confirmed requirement:

The central player works on actual continuous frames, not sampled keyframes.
It should provide:

```text
play / pause
speed selection
temporary fast-forward
progress seek
previous / next actual frame
previous / next initial input-down frame
```

`previous / next initial input-down frame` should jump only to frames where a key
or mouse button first becomes down compared with the previous step. Sustained
holds should not be treated as new jump points.

Current implementation:

The player has play/pause, a custom rounded speed dropdown, temporary
fast-forward, a draggable progress axis, previous/next frame arrows, and
previous/next initial input-down jump controls.

Recent UI implementation:

The play and fast-forward controls use icon buttons. Time and speed controls are
right-aligned in the playback control row. The player background uses an
anti-aliased rounded rectangle to reduce corner jaggies.

## Thumbnail Gallery

Confirmed requirement:

The gallery is a sampled keyframe timeline for navigation and bulk intent
annotation. It is not a single-frame annotation surface.

Default keyframe interval is 10 seconds, configurable in the annotation page.
Changing the interval and rebuilding the gallery should generate a persistent
thumbnail cache and show progress to the user.

Gallery progress and interaction requirements:

```text
top gallery progress axis is draggable
no duplicate bottom scrollbar/progress axis
gallery thumbnails use soft task colors
clicking a thumbnail toggles selection
dragging across thumbnails selects a range
clicking safe blank/time area clears selection
clicking gaps between thumbnails should not accidentally clear selection
```

Gallery range semantics:

```text
one selected keyframe i:
  annotate [keyframe_i, keyframe_(i+1))

last selected keyframe:
  annotate [last_keyframe, recording_end)

adjacent selected keyframes:
  merge into one continuous range

non-adjacent selected keyframes:
  create independent ranges
```

Current implementation:

The gallery builds persistent cached thumbnails under:

```text
<session>/thumbnails/gallery_<interval_ms>ms/
```

The UI displays gallery cache progress and uses cached thumbnails during normal
redraw. Selection, drag selection, progress seeking, and range annotation
semantics are implemented.

Pending modification - gallery cache invalidation after overwrite:

Problem:

There are two different thumbnail concepts:

```text
thumbnails/frame_*.png
  legacy/per-frame thumbnails controlled by RecordingSessionWriter
  currently disabled in production recording

thumbnails/gallery_<interval_ms>ms/frame_*.png
  annotation-page keyframe gallery cache
  generated after loading/rebuilding the annotation gallery
```

When recording is overwritten from timestamp 0, the writer clears original
frames and legacy per-frame thumbnails, but old annotation gallery caches can
remain under `thumbnails/gallery_*`. The annotation page currently reuses a
gallery cache image when `cache_path.exists()` without checking whether it still
matches the current original frame.

Observed failure:

After a short test recording is overwritten by a longer recording, the first
gallery thumbnails can still show old content while later thumbnails match the
new recording.

Confirmed fix:

Use two layers of protection:

```text
1. During overwrite recording:
   delete stale annotation gallery cache directories:
     thumbnails/gallery_*

2. During annotation gallery cache build:
   do not trust cache_path.exists() alone.
   Regenerate the thumbnail if:
     cache file does not exist
     cache mtime is older than source frame mtime
```

Expected result:

The gallery cache cannot silently point to thumbnails from an older overwritten
session. Manual frame replacement or external file changes are also handled by
mtime-based cache invalidation.

Implementation update - 2026-06-11:

Both protection layers have been implemented:

```text
RecordingSessionWriter overwrite:
  removes thumbnails/gallery_* directories

annotation gallery cache build:
  regenerates a cached thumbnail when the cache file is missing
  or when cache mtime is older than source frame mtime
```

Regression coverage was added for overwrite cache cleanup and cache staleness
detection.

## Task Annotation

Confirmed requirement:

Task segments are strict, independent, non-overlapping timeline partitions. A
frame belongs to exactly one task segment. The central player is the natural
place for task boundary operations.

If two neighboring task segments are merged by deleting their boundary, the UI
should preserve user intent as much as possible and avoid silent data loss. Task
description merge policy should remain explicit in future refinement.

Current implementation:

The annotation page exposes task boundary operations and current task text
editing. More advanced merge conflict UX remains a future refinement.

## Intent Annotation

Confirmed requirement:

Intent labels should be short human-language descriptions, not special token IDs.
This preserves the pretrained language model's semantic prior.

Intent annotation has two levels:

```text
gallery range intent:
  batch annotation for one or more keyframe ranges

current-frame override:
  explicit single-frame text override or explicit empty override
```

Single-frame intent edits are done through the frame inspector, not the gallery.

Current implementation:

The annotation page supports gallery range intent application/clear and
current-frame intent override modes. The inspector displays the effective intent
source and text.

Implementation update - 2026-06-11:

The current-frame text override dialog is now a larger custom editor instead of
the small native text prompt. It provides:

```text
larger multi-line text input
保留 button to save the current text as a reusable intent preset
saved intent preset list
clicking a preset replaces the current input text
删除选项 button to remove a saved preset
```

Saved intent presets are stored in `session.json` under annotation UI metadata
and are not model-facing action data.

Annotation edits should preserve the current frame position. Saving or clearing
task text, gallery intent, or current-frame intent must reload session metadata
without resetting `selected_step` and the player progress back to the beginning.

## Frame Inspector

Confirmed requirement:

The frame inspector should show:

```text
current input_state
complete keyboard visualization
mouse button visualization
cursor position in the 1500 x 1500 reference space
derived next operation preview
current effective intent
```

Keyboard and mouse state should be rendered visually. Keys/buttons currently
down are highlighted. The mouse should render left, right, middle wheel, and two
side buttons.

When the inspector panel is resized wider, the keyboard and mouse visualizations
should scale with the UI block instead of staying fixed tiny widgets.

Current implementation:

The inspector renders a full keyboard layout, mouse button diagram, cursor
position, derived operation text, and intent controls. The keyboard and mouse
visualizations are responsive to the inspector width.

## Player Cursor Marker

Confirmed requirement:

The central player should help the user visually verify whether recorded cursor
trajectory is correct. When a frame is shown, the player should render the
current frame's mouse position directly over the image.

Display rule:

```text
read input_state.cursor.x/y
read input_state.cursor.reference_width/reference_height
map the normalized 1500 x 1500 cursor position to the currently displayed image
draw a soft gray semi-transparent circular marker
```

If the cursor is outside the recording viewport, do not draw a misleading marker
inside the image; the frame inspector keeps showing the red out-of-range warning.

Current implementation:

The central player overlays a semi-transparent gray cursor dot on the displayed
frame using the current step's normalized cursor state. The overlay is visual
only and does not modify recorded data.

Pending modification 1 - align mouse press coordinates with event timing:

Problem:

The current recorder combines mouse button state and cursor position from two
different timing sources:

```text
mouse button state:
  maintained by the Raw Input event thread

cursor x/y:
  read by GetCursorPos when the outer snapshot poll happens
```

This means a mouse press state and its displayed cursor coordinate may not be
from the exact same instant. In addition, the current 130 ms step window stops
as soon as the first snapshot difference is observed. If the first difference is
only mouse movement, the recorded pending input_state can lock onto an early
cursor position even though the next frame starts later.

Confirmed target behavior:

Raw Input should record event-bound cursor coordinates for mouse press edges.
When the Raw Input mouse handler observes a mouse button press event, it should
immediately read the absolute cursor position and store it with that press
event, for example:

```text
last_mouse_press_position = x, y
last_mouse_press_button
last_mouse_press_event_id / timestamp
```

Snapshot construction should still record cursor x/y normally, but when the
current sampling window contains a mouse press edge, the press-event coordinate
should override the ordinary snapshot cursor coordinate for the pending
input_state.

The override must be tied to a press edge in the current sampling window, not to
a long-lived "button is currently down" state. Otherwise drag movement would
incorrectly keep using the original press-down coordinate.

The 130 ms post-frame sampling strategy should change from:

```text
stop at first snapshot difference
```

to:

```text
if the only difference is cursor movement:
  keep sampling until a non-move input change occurs or the dt window ends

if a mouse press edge occurs:
  use the Raw Input press-event coordinate for the pending input_state cursor
  stop the window

if keyboard/button/wheel non-move input change occurs:
  stop the window with the current snapshot

if the window ends with only cursor movement:
  use the final cursor position at the end of the window
```

Priority rule for cursor stored into pending input_state:

```text
mouse press-edge event coordinate
  > final window GetCursorPos coordinate
  > ordinary snapshot coordinate
```

Expected result:

Mouse click targets should align better with the clicked position, and pure
mouse movement should align better with the next frame because it no longer
freezes at the first tiny movement inside the dt window.

Implementation update - 2026-06-11:

Raw Input mouse press handling now records the absolute cursor position at the
moment a mouse press edge is observed. The next snapshot consumes that
press-edge coordinate once, so click coordinates are tied to the press event
without causing drag frames to remain pinned to the original press point.

The post-frame sampling window no longer stops on cursor-only movement. It
continues sampling until a keyboard/button/wheel change occurs or the dt window
expires. If the window only contains cursor movement, the final cursor position
at the end of the window is used as the next pending input_state.

Pending modification 2 - render and jump by target input state:

Problem:

The current frame inspector renders keyboard and mouse held/down state from the
selected frame's current `input_state_t`. However, when the user is inspecting
frame `t`, the operation preview is derived from:

```text
input_state_t -> input_state_(t+1)
```

For annotation and quality checking, the more useful visual state is therefore
the target held/down state after the selected frame, i.e. `input_state_(t+1)`.
With the current rendering, a press can appear visually red on the later frame
instead of the press-edge frame, and release frames can remain visually
highlighted even though the action after that frame is release.

Confirmed target behavior:

For the frame inspector keyboard and mouse visualization:

```text
press-edge frame:
  render the key/button red

hold-on frame:
  render the key/button red

release-edge frame:
  do not render the key/button red
```

This means the inspector should render the target down state:

```text
visual_state_for_frame_t = input_state_(t+1)
```

for all frames that have a following frame. The final frame has no action
target, so it may fall back to its own current input state.

The `<<` and `>>` player jump controls should jump only to press-edge source
frames:

```text
frame t is a press-edge frame if:
  input_state_t does not contain key/button
  input_state_(t+1) contains key/button
```

Hold-on frames and release-edge frames should not be jump targets for these
controls.

Expected result:

The red keyboard/mouse visualization and the derived action preview should
describe the same frame-level target action. Jump navigation should land on the
frames where a new key or mouse button press begins.

Implementation update - 2026-06-11:

The frame inspector keyboard and mouse button visualizations now render
`input_state_(t+1)` for selected frame `t`, falling back to `input_state_t` only
on the final frame. This makes press-edge and hold-on frames render red while
release-edge frames render unpressed.

The player `<<` and `>>` jump controls now search for press-edge source frames:

```text
input_state_t does not contain key/button
input_state_(t+1) contains key/button
```

They no longer jump to hold frames or release frames.

## Cursor Marker And Action Target State

Confirmed requirement:

The player cursor marker and the frame-inspector cursor text are annotation
inspection aids. They must represent the action target for the selected source
frame, not a mixed current/next-frame view.

For selected source frame `t`, the UI uses:

```text
image: frame_t
cursor marker: input_state_(t+1).cursor
mouse button/key visual state: input_state_(t+1)
action preview: diff(input_state_t, input_state_(t+1))
```

On the final frame, where `input_state_(t+1)` does not exist, the UI falls back
to `input_state_t`.

The original captured PNG does not guarantee that the game or hardware cursor is
embedded in the image. The gray marker is the recorder overlay for checking the
stored cursor trajectory and click targets.

## Manual Cursor Target Correction

Confirmed requirement:

Some human operations contain fast correction inside one recording interval. The
recorder cannot reliably infer which click was semantically effective. The
annotation client therefore provides manual correction for important operations.

Rationale:

Within one recording `dt` window, a player may move to a wrong position, click,
then immediately adjust and click again. The recorder can observe input state
changes, but it cannot know which click was the meaningful one for the task.
This must be solved at annotation time, not by adding fragile inference logic to
the recorder.

Behavior:

```text
selected frame: frame_t
dragged marker: gray cursor marker in the player
edited data: input_state_(t+1).cursor
fallback on final frame: input_state_t.cursor
storage: steps.jsonl is rewritten atomically on drag release
coordinate space: recording_viewport_normalized, 1500 x 1500 reference
```

The correction is intentionally applied to the same state used by the action
preview and training target. It does not edit the PNG frame.

UI requirement:

The gray cursor marker must be draggable in the central player. Dragging it is a
manual data correction operation. It updates the target cursor coordinate for
the selected source frame and refreshes the inspector/action preview so the user
can verify the corrected training target immediately.

Additional target-state correction:

The keyboard and mouse button visualizations in the frame inspector are also
manual correction controls. For selected source frame `frame_t`:

```text
click a highlighted key/button:
  remove it from input_state_(t+1).keys_down or mouse_buttons_down

click an unhighlighted key/button:
  add it to input_state_(t+1).keys_down or mouse_buttons_down
```

This edits the target `press down` state directly. The visible operation text is
still derived from `diff(input_state_t, input_state_(t+1))`, so press/release
events remain a pure consequence of adjacent state differences.

## Task Boundary UI Performance And Color Rendering

Observed issue:

Creating a task boundary or deleting a task boundary caused visible UI stutter
on long sessions. The current session used for testing contained about 26k
steps and hundreds of gallery keyframes.

Root causes:

```text
1. Boundary edits called load_session(preserve_step=True).
2. load_session reread the full steps.jsonl.
3. load_session rebuilt gallery keyframes and cleared gallery PhotoImage cache.
4. The player progress bar did not render task-segment colors at all.
5. Newly split task segments inherited the source segment color, making adjacent
   task segments visually indistinguishable.
```

Required behavior:

```text
Task boundary edits:
  update session.json
  update in-memory review_state.session.task_segments
  preserve loaded steps in memory
  do not rebuild gallery keyframes
  do not clear gallery thumbnail/photo caches
  redraw only task-dependent UI

Player progress bar:
  render task segments as colored spans
  render current progress/handle on top

Gallery progress bar:
  render task segments as colored spans matching player progress bar

New task segment color:
  choose a color different from adjacent task colors when possible
```

This keeps task boundary editing responsive while preserving the same persistent
`task_segments` schema in `session.json`.

## Action Preview

Confirmed requirement:

The action preview should be user-readable. It should not expose internal model
terms such as `ABS` in the UI.

The user may choose whether the training target preview uses:

```text
absolute_pointer:
  鼠标移动 x=<target_x> y=<target_y>

relative_mouse:
  鼠标移动 x=<dx> y=<dy>
```

Both modes use the same 1500 x 1500 coordinate reference. The mode changes the
meaning of x/y, not the stored raw data.

Current implementation:

The annotation controls include absolute/relative action-space choice. The
inspector renders readable Chinese operation previews derived from adjacent
input states.

## UI Style Requirements

Confirmed requirement:

The client should follow the selected soft, modern desktop style:

```text
rounded panels
muted blue/gray palette
soft task colors
custom icon controls where native controls look outdated
clear spacing between sections
no cramped labels
no clipped text
```

Current implementation:

The annotation page now uses rounded panels, softer controls, icon playback
buttons, a custom speed dropdown, anti-aliased player corners, right-aligned
time/speed controls, and responsive frame-inspector visuals.

## Current Verification

Recent verification commands:

```text
.venv\Scripts\python.exe -m py_compile scripts/gui_recorder_app.py
.venv\Scripts\python.exe -m pytest tests/test_gui_recorder_app.py -q
```

Result:

```text
11 tests passed
```

The current GUI client was restarted after the latest UI changes for manual
inspection.

## Task Segmentation Fix

Observed issue:

The annotation gallery still behaved as if task segmentation was unavailable.
Two causes were identified:

```text
1. render_gallery existed twice in the desktop client.
   The later cached-thumbnail implementation overwrote the earlier task-color
   implementation, so gallery progress did not render task segment colors.

2. Existing task_segments could contain adjacent segments with the same color.
   Even when boundaries were written correctly, same-color neighbors looked like
   one continuous task in the progress bar and gallery background.
```

Implementation rule:

```text
Gallery rendering must use a single cached-thumbnail implementation.
The gallery progress track must draw task segments first, then draw only the
current-frame handle on top.

When task segments are normalized or saved, adjacent duplicate colors are
repaired automatically. This changes only visual colors, not start/end steps or
user task text.

## V2 Task Segmentation Visualization

Confirmed requirement:

Task segmentation must be easier to see and easier to operate than the v1
version. The v1 shallow colors were too similar, and task boundaries were not
directly clickable.

### Segment Colors

Progress bars should use high-contrast task colors:

```text
central player progress bar:
  use deep / saturated task colors

gallery progress bar:
  use the same deep / saturated task colors

gallery keyframe cards:
  use a softened version of the corresponding task color
```

Rules:

```text
adjacent task segments must not use the same color
adjacent task segments should avoid visually similar colors when possible
progress bars prioritize readability and segmentation clarity
gallery card backgrounds remain soft to avoid stealing attention from frames
```

### Boundary Controls

The central player progress bar should render task boundary controls.

Boundary control shape:

```text
thin vertical line + short top cap
```

The boundary control must not use a circle, because the existing circular
progress handle already means "current frame position".

Visual meaning:

```text
circular handle:
  current selected / playback frame

vertical boundary mark:
  task segment boundary
```

Boundary mark color:

```text
use deep gray
do not use the task segment color
```

Reason:

Using task colors for boundary marks makes the UI visually noisy. A stable deep
gray boundary mark is easier to distinguish from the colored progress segments.

Interaction:

```text
hover boundary mark:
  emphasize the mark
  show boundary step / timestamp information when tooltip support is available

click boundary mark:
  pause playback
  jump to boundary_step
  refresh current task field and frame inspector
```

This makes "delete current boundary" practical: the user can click the boundary
mark first, then delete it from the task controls.

Dense boundary handling:

```text
if boundaries are very close on screen:
  keep the vertical mark visible when possible
  reduce hover/click target overlap carefully
  the current-frame circular handle always remains visually dominant
```

Current scope:

```text
boundary controls are required on the central player progress bar
gallery remains focused on colored task overview and keyframe navigation
```

## V2 Training Validity Annotation

Confirmed requirement:

Some recorded frames / transitions should be excluded from training without
deleting the raw recording. This is needed for cases such as:

```text
misoperation
recording anomaly
occluded UI
wrong mouse target caused by the 130ms sampling window
segments that should remain visible for review but should not supervise training
```

This feature should reuse the same high-level design as intent annotation:

```text
range-level annotation:
  apply to selected gallery keyframe ranges

single-frame override:
  apply from the current frame inspector

right-side inspector:
  show the resolved training status of the current frame
  allow direct single-frame override
```

### Data Ownership

Do not write training validity markers into `steps.jsonl`.

`steps.jsonl` remains raw recording data:

```text
frame path
timestamp
dt
input_state
```

Training validity annotations belong in `session.json`, because they are
post-recording human annotation metadata.

### Transition Semantics

Training samples are transitions, not isolated images.

For selected frame `step_t`, the training sample is:

```text
frame_t + context -> input_state_(t+1)
```

Therefore, excluding `step_t` means:

```text
skip the transition whose source frame is step_t
```

The final frame has no next step, so it does not produce a normal action
training sample.

### Proposed Schema

`session.json` adds two fields:

```json
{
  "training_segments": [
    {
      "training_segment_id": "trainseg_000001",
      "start_step": 120,
      "end_step": 135,
      "mode": "exclude",
      "reason": "misoperation",
      "notes": ""
    }
  ],
  "frame_training_overrides": {
    "1824": {
      "mode": "include",
      "reason": "manual correction",
      "notes": ""
    },
    "1826": {
      "mode": "exclude",
      "reason": "wrong click target",
      "notes": ""
    }
  }
}
```

Allowed modes:

```text
include:
  force this source step / range to participate in training

exclude:
  force this source step / range to be skipped during training
```

No record means:

```text
inherit default behavior
```

Default behavior:

```text
include
```

### Resolution Priority

Resolved training validity for `step_t`:

```text
1. frame_training_overrides[step_t]
2. latest matching training_segments entry
3. default include
```

Single-frame overrides have the highest priority. This allows a single frame to
be forced back into training even when it lies inside an excluded range.

Range entries may overlap. If multiple range entries cover the same step, the
latest saved entry wins. This keeps gallery-based batch annotation simple and
avoids complicated interval splitting during early v2 implementation.

### GUI Requirements

Left annotation panel:

```text
add a "training validity" block

controls:
  apply exclude to selected gallery range
  apply include to selected gallery range
  clear selected gallery training validity annotation
```

The gallery selection behavior should reuse the current intent annotation
selection model:

```text
click / drag / multi-select keyframes
selected keyframe A to keyframe B represents the real continuous frame range
between them
```

Right current-frame inspector:

```text
show a compact "current frame training" row:
  [resolved status] [force include] [force exclude] [restore inherit]

resolved status examples:
  [default: include]
  [range override: exclude]
  [single-frame override: include]
  [single-frame override: exclude]

control semantics:
  resolved status:
    read-only final state after applying default / range / single-frame priority

  force include:
    write frame_training_overrides[step_t].mode = include

  force exclude:
    write frame_training_overrides[step_t].mode = exclude

  restore inherit:
    remove frame_training_overrides[step_t]
```

The inspector controls edit `frame_training_overrides` only.
Do not present resolved status and "inherit" as peer choices. Inherit is an
operation that clears the single-frame override; it is not the final resolved
state itself.

Visual rendering:

```text
excluded frames / ranges should be visible in the gallery and progress context
without hiding the original frame
```

Suggested rendering:

```text
gallery card:
  add a subtle diagonal stripe or muted overlay for excluded training ranges

current frame inspector:
  use a clear status pill:
    include = green / neutral
    exclude = red / warning
```

This feature is annotation-only. It must not delete image files or mutate raw
recorded input states.

### Training-Time Policy

Confirmed policy:

Excluded frames / transitions should not be used as supervised action targets,
but they should remain available as historical context by default.

Separate two concepts:

```text
participates in loss:
  whether the transition is used as a supervised target

appears in context:
  whether the frame / state remains visible to later training steps
```

For v2:

```text
mode = exclude
  exclude_from_loss = true
  keep_in_context = true

mode = include
  exclude_from_loss = false
  keep_in_context = true
```

Reason:

GUI automation training depends on temporal continuity. If an excluded segment
is physically removed from context, the later frame sequence may jump in a way
that never happened during recording.

Example:

```text
open menu
wrong click
close menu
continue task
```

The wrong click should not supervise the model, but the visual state caused by
that click may still explain the later frames. Therefore it should remain in the
history stream while its action loss is masked out.

Training loader behavior:

```text
for each source step t:
  always feed frame_t / input_state_t according to normal context construction
  if resolved_training_validity(step_t) == exclude:
    action loss mask for transition t -> t+1 = 0
  else:
    action loss mask for transition t -> t+1 = 1
```

Future extension:

```text
mode = drop
```

can be introduced later if the project needs to physically remove a segment
from context. It is intentionally not part of v2 because it introduces sequence
discontinuity and complicates training semantics.

### Exclusion Visualization

Confirmed requirement:

Excluded training ranges / frames must be visible on progress bars.

Suggested visual style:

```text
gray overlay + black diagonal warning stripes
```

Meaning:

```text
this part of the recording remains in the session
but does not participate in supervised action loss
```

This visualization is independent from task segmentation.

Task segmentation:

```text
describes user task ranges
inserting a task boundary splits one task into two tasks
task ranges are mutually exclusive and cover the timeline
```

Training exclusion:

```text
describes trainability of source-step transitions
does not split tasks
does not merge tasks
does not change task colors
does not change task text
can overlap task boundaries freely
```

Rendering rule:

```text
draw task segment colors as the base progress bar
draw excluded training ranges as a warning overlay above the task colors
draw current-frame handle and task-boundary controls above both
```

The same visual language should be used on:

```text
central player progress bar
gallery progress bar
gallery keyframe cards when the keyframe resolves to excluded
```

The warning overlay should remain readable but should not make the timeline
look like separate tasks. It is a training-validity layer only.

### Selected V2 Annotation Layout

Confirmed UI direction:

```text
selected draft:
  docs/recorder/design_drafts/v2_annotation_D_wide_inspector.png
```

Reason:

```text
wide inspector layout
left panel keeps batch annotation controls
center keeps the player and task-boundary progress bar
right inspector has enough space for keyboard, mouse, action preview,
training validity, and intent controls
bottom gallery remains a wide timeline-oriented keyframe browser
```

Final corrections required by the selected draft:

```text
right inspector intent block:
  must stay fully inside the inspector panel
  no text or buttons may cross the panel border

central player progress bar training-exclusion overlay:
  warning stripes must be clipped inside the gray exclusion capsule
  warning stripes must not extend beyond the gray region
```

The generated reference image has been updated after these corrections.
```

## 2026-06-12 V2 Annotation Implementation

Implemented scope:

```text
annotation page V2
training-validity data layer
task-boundary progress controls
training-exclusion timeline overlays
export metadata for future loss masking
```

Data fields:

```json
{
  "training_segments": [
    {
      "training_segment_id": "trainseg_000001",
      "start_step": 0,
      "end_step": 128,
      "mode": "exclude",
      "reason": "manual_gallery_range",
      "notes": ""
    }
  ],
  "frame_training_overrides": {
    "1824": {
      "mode": "include",
      "reason": "manual_frame_override",
      "notes": ""
    }
  }
}
```

Resolution priority:

```text
frame_training_overrides[step]
latest matching training_segments entry
default include
```

Training semantics:

```text
include:
  exclude_from_loss = false
  keep_in_context = true

exclude:
  exclude_from_loss = true
  keep_in_context = true
```

Implemented UI behavior:

```text
left annotation rail:
  selected gallery range -> exclude
  selected gallery range -> include
  selected gallery range -> clear training-validity coverage
  rail is wheel-scrollable when content exceeds available height

right current-frame inspector:
  shows resolved training state
  frame-level force include
  frame-level force exclude
  restore inherit by deleting the frame override
  inspector is wheel-scrollable when content exceeds available height

central progress bar:
  deep task colors as base timeline
  gray diagonal warning overlay for excluded training ranges
  dark-gray task-boundary controls
  clicking a boundary pauses playback and jumps to that boundary step

gallery:
  task colors remain light card backgrounds
  excluded keyframes render warning overlay
  selected outline is redrawn above warning overlay
```

Export behavior:

```text
record metadata now includes:
  training_validity
  exclude_from_loss
  keep_in_context

The exporter does not drop excluded frames. Future training code should use
exclude_from_loss to mask supervised action loss while retaining history
context.
```

Verification:

```text
python -m py_compile scripts/gui_recorder_app.py
python -m py_compile guipilot/guipilot/data/recording_session.py
python -m py_compile guipilot/guipilot/capture/session_recording.py
python -m pytest tests/test_gui_recorder_app.py tests/test_recording_session_export.py -q
python -m pytest -q
```
