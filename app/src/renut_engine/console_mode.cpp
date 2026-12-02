// tw2de (2026-12-02): console_mode.h.
#include "renut_engine/console_mode.h"

#include <atomic>

#include <rex/cvar.h>
#include <rex/logging.h>
#ifdef __SWITCH__
#include <switch.h>

#include <rex/ui/switch_saltynx.h>  // BaseMode: Reverse-NX's mode
#endif

REXCVAR_DECLARE(int32_t, tw2de_frame_interval);  // renut_engine/frame_interval.cpp
REXCVAR_DECLARE(int32_t, tw2de_diag_output);     // gpu/render/graphics_options.cpp

namespace tw2de::console_mode {

namespace {
Page g_pages[2];                 // 0 handheld, 1 docked; written once, before the renderer's threads read them
std::atomic<bool> g_has{false};
std::atomic<int> g_docked{-1};   // the mode read last: 0 handheld, 1 docked, -1 not read yet
}  // namespace

void SetPages(const Page &handheld, const Page &docked, bool docked_now) {
  g_pages[0] = handheld;
  g_pages[1] = docked;
  g_docked.store(docked_now ? 1 : 0, std::memory_order_release);
  g_has.store(true, std::memory_order_release);
}

bool HasPages() { return g_has.load(std::memory_order_acquire); }

Page PageOf(bool docked) { return g_pages[docked ? 1 : 0]; }

bool DockedNow() {
#ifdef __SWITCH__
  if (REXCVAR_GET(tw2de_diag_output) == 2)
    return true;  // as the boot menu's page and the output (graphics_options.cpp)
  return rex::ui::switch_saltynx::BaseMode(appletGetOperationMode() == AppletOperationMode_Console);
#else
  return false;
#endif
}

bool Docked() {
  int docked = g_docked.load(std::memory_order_acquire);
  if (docked < 0) {
    int none = -1;
    docked = DockedNow() ? 1 : 0;
    if (!g_docked.compare_exchange_strong(none, docked, std::memory_order_acq_rel))
      docked = none;  // another thread's first read
  }
  return docked != 0;
}

bool LatchFrame() {
  const int now = DockedNow() ? 1 : 0;
  const int was = g_docked.exchange(now, std::memory_order_acq_rel);
  if (was < 0 || was == now)
    return false;
  if (!HasPages()) {
    REXLOG_INFO("[mode] now {} (no pages of settings: nothing changes with it)", now ? "docked" : "handheld");
    return true;
  }
  const Page &page = g_pages[now];
  REXCVAR_SET(tw2de_frame_interval, int32_t(page.interval));
  // tw2de (2026-12-03): with the page's resolution (render/dynamic_resolution.cpp draws the scene at its level).
  if (page.dynres)
    REXLOG_INFO("[mode] now {}: its page from this frame on: frame interval {}, resolution {}x{}, dynamic "
                "resolution down to {}%",
                now ? "docked" : "handheld", page.interval, page.width, page.height, page.dynres);
  else
    REXLOG_INFO("[mode] now {}: its page from this frame on: frame interval {}, resolution {}x{}, dynamic "
                "resolution off",
                now ? "docked" : "handheld", page.interval, page.width, page.height);
  return true;
}

}  // namespace tw2de::console_mode
