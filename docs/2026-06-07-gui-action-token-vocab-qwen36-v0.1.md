# GUI Action Token Vocabulary for Qwen3.6 v0.1

> Historical design draft. The authoritative current protocol is
> `guipilot/guipilot/models/gui_tokens.py`; its streamlined layout removes the
> legacy wrapper/control tokens and extends DT buckets continuously to 3000ms.

Reference model: `Qwen/Qwen3.6-35B-A3B`

Observed tokenizer facts:

- Base BPE vocab entries: `248044`
- Highest base BPE token id: `248043`
- Existing Qwen added tokens: `248044..248069`
- Model `text_config.vocab_size`: `248320`
- Qwen vision tokens:
  - `vision_start_token_id = 248053`
  - `vision_end_token_id = 248054`
  - `image_token_id = 248056`
  - `video_token_id = 248057`

Decision:

- Keep Qwen reserved/unmapped range `248070..248319` untouched.
- Add GUI tokens starting at `GUI_BASE = 248320`.
- GUI tokens are atomic added tokens, formatted as `<|gui_*|>`.
- During parsing, use token ids directly; do not rely on decoded text.

## ID Ranges

`id = GUI_BASE + offset`

| Offset Range | Count | Meaning |
|---:|---:|---|
| `0..31` | 32 | structure, section, control, safety tokens |
| `32..35` | 4 | action mode tokens |
| `36..163` | 128 | keyboard target-down tokens |
| `164..168` | 5 | mouse button target-down tokens |
| `169..1192` | 1024 | absolute pointer X bins |
| `1193..2216` | 1024 | absolute pointer Y bins |
| `2217..3240` | 1024 | relative mouse DX bins |
| `3241..4264` | 1024 | relative mouse DY bins |
| `4265..4329` | 65 | wheel X bins, `-32..+32` |
| `4330..4394` | 65 | wheel Y bins, `-32..+32` |
| `4395..4405` | 11 | dt tokens |
| `4406..4605` | 200 | reserved GUI future tokens |

Total new tokens: `4606`

Final tokenizer size after extension:

`248320 + 4606 = 252926`

## Structure Tokens

Offsets `0..31`:

```text
0  <|gui_context_begin|>
1  <|gui_context_end|>
2  <|gui_task_begin|>
3  <|gui_task_end|>
4  <|gui_visual_memory_begin|>
5  <|gui_visual_memory_end|>
6  <|gui_frame_hidden|>
7  <|gui_frame_dt|>
8  <|gui_frame_index|>
9  <|gui_action_history_begin|>
10 <|gui_action_history_end|>
11 <|gui_action_begin|>
12 <|gui_action_end|>
13 <|gui_keys_begin|>
14 <|gui_keys_end|>
15 <|gui_keys_none|>
16 <|gui_mouse_buttons_begin|>
17 <|gui_mouse_buttons_end|>
18 <|gui_mouse_buttons_none|>
19 <|gui_noop|>
20 <|gui_release_all|>
21 <|gui_exec_commit|>
22 <|gui_exec_cancel|>
23 <|gui_exec_pause|>
24 <|gui_exec_resume|>
25 <|gui_current_image_begin|>
26 <|gui_current_image_end|>
27 <|gui_action_step_begin|>
28 <|gui_action_step_end|>
29 <|gui_frame_memory_pad|>
30 <|gui_frame_sep|>
31 <|gui_reserved_struct_00|>
```

## Mode Tokens

Offsets `32..35`:

```text
32 <|gui_mode_idle|>
33 <|gui_mode_abs_pointer|>
34 <|gui_mode_rel_mouse|>
35 <|gui_mode_wheel|>
```

## Keyboard Tokens

Offsets `36..163`:

```text
<|gui_key_000|> ... <|gui_key_127|>
```

Meaning:

```text
<|gui_keys_begin|> listed key tokens <|gui_keys_end|>
```

The listed keys are the target-down set for the current action step. Missing keys are target-up.

## Mouse Button Tokens

Offsets `164..168`:

```text
164 <|gui_mb_left|>
165 <|gui_mb_right|>
166 <|gui_mb_middle|>
167 <|gui_mb_x1|>
168 <|gui_mb_x2|>
```

Listed buttons are target-down. Missing buttons are target-up.

## Pointer and Movement Tokens

Absolute pointer:

```text
169..1192  <|gui_abs_x_0000|> ... <|gui_abs_x_1023|>
1193..2216 <|gui_abs_y_0000|> ... <|gui_abs_y_1023|>
```

Relative mouse:

```text
2217..3240 <|gui_dx_0000|> ... <|gui_dx_1023|>
3241..4264 <|gui_dy_0000|> ... <|gui_dy_1023|>
```

Coordinate bins are normalized. Relative bins should use a nonlinear mapping with denser resolution near zero.

## Wheel Tokens

```text
4265..4329 <|gui_wheel_x_-32|> ... <|gui_wheel_x_+32|>
4330..4394 <|gui_wheel_y_-32|> ... <|gui_wheel_y_+32|>
```

One wheel unit maps to one executor-defined wheel notch. On Windows, the executor can map one notch to `WHEEL_DELTA = 120`.

## DT Tokens

Offsets `4395..4405`:

```text
4395 <|gui_dt_008ms|>
4396 <|gui_dt_016ms|>
4397 <|gui_dt_025ms|>
4398 <|gui_dt_033ms|>
4399 <|gui_dt_050ms|>
4400 <|gui_dt_067ms|>
4401 <|gui_dt_100ms|>
4402 <|gui_dt_150ms|>
4403 <|gui_dt_200ms|>
4404 <|gui_dt_300ms|>
4405 <|gui_dt_500ms|>
```

## Example Action

```text
<|gui_action_step_begin|>
<|gui_dt_050ms|>
<|gui_mode_rel_mouse|>
<|gui_keys_begin|> <|gui_key_026|> <|gui_key_007|> <|gui_keys_end|>
<|gui_mouse_buttons_begin|> <|gui_mb_left|> <|gui_mouse_buttons_end|>
<|gui_dx_0540|>
<|gui_dy_0490|>
<|gui_exec_commit|>
<|gui_action_step_end|>
```

Executor interprets key/button tokens as target states and derives press/hold/release by comparing with the previous executor state.
