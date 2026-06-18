# guipilot

`guipilot` is an openpilot-style GUI automation study project.

Concept mapping:

```text
camera frame              -> screen observation
driving_vision/modeld     -> GUI vision feature extraction
driving_policy/modeld     -> GUI action prediction
model output tensor       -> cursor, click, key, mode, confidence fields
controlsd                 -> action planner and safety clamp
car actuator              -> keyboard/mouse executor
vehicle safety            -> pointer/key duration/rate limits
SCons                     -> project build coordinator
tinygrad                  -> model JIT and inference backend
```

Build in WSL:

```bash
cd /mnt/c/Users/13642/PycharmProjects/openpilot-like-gui/guipilot
../openplot/.venv/bin/scons
../openplot/.venv/bin/scons run-demo
```
