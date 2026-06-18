#include <algorithm>

extern "C" int clamp_gui_action(int *dx, int *dy, int *scroll, int *duration_ms,
                                int max_mouse_delta, int max_scroll,
                                int min_duration_ms, int max_duration_ms) {
  if (dx == nullptr || dy == nullptr || scroll == nullptr || duration_ms == nullptr) return -1;

  *dx = std::clamp(*dx, -max_mouse_delta, max_mouse_delta);
  *dy = std::clamp(*dy, -max_mouse_delta, max_mouse_delta);
  *scroll = std::clamp(*scroll, -max_scroll, max_scroll);
  *duration_ms = std::clamp(*duration_ms, min_duration_ms, max_duration_ms);
  return 0;
}
