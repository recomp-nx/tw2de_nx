/**
 * @file    gpu/render/dynamic_resolution.cpp
 * @brief   tw2de (2026-11-07): dynamic resolution of the scene (dynamic_resolution.h).
 */
#include "tw2de_once.h"  // tw2de (2026-12-19, from mf2_nx)
#include <rex/once.h>  // tw2de (2026-12-28, from mf2_nx)
#include "renut_engine/gpu/render/dynamic_resolution.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>

#include <rex/cvar.h>
#include <rex/logging.h>

#include "renut_engine/console_mode.h"  // tw2de (2026-12-02): the console's mode and its page
#include "renut_engine/display_sync.h"
#include "renut_engine/frame_interval.h"
#include "renut_engine/gpu/backend/backend.h"
#include "renut_engine/gpu/render/render_scale.h"

REXCVAR_DEFINE_INT32(tw2de_drs, 0, "Game/Enhancements",
                     "Dynamic resolution (2026-11-07): the scene drawn at a lower resolution while the GPU would not "
                     "make the frame interval's frame rate (with tw2de_drs_margin to spare), down to "
                     "tw2de_drs_min percent of the resolution chosen (its height), in steps of 18 lines; 0 off")
    .range(0, 1)
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
REXCVAR_DEFINE_INT32(tw2de_drs_min, 70, "Game/Enhancements",
                     "Dynamic resolution's lowest height, in percent of the resolution chosen")
    .range(50, 100)
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
// TW2 (2026-11-14): 8 (was 20): the GPU's frame kept under 30.9 ms of frame interval 2's 33.3. TW2's
// Tutorial scene (32.9 ms at the game's own resolution) settles at 648 of 720 lines (a 1152x605 scene), 28.8 ms,
// 30.00 fps; with 20% to spare it would be held under 27.8 ms (612 lines).
REXCVAR_DEFINE_INT32(tw2de_drs_margin, 8, "Game/Enhancements",
                     "Dynamic resolution's margin (1-30 %, xc1fsr's dynres_margin): the GPU's frame time is kept at "
                     "least this much under the frame interval's; over it the resolution drops at once (to about the "
                     "frame time plus twice the margin), it rises when the time predicted for a higher one stays "
                     "under it")
    .range(1, 30)
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
REXCVAR_DEFINE_INT32(tw2de_diag_drs_fixed, 0, "Game/Diagnostics",
                     "Test (2026-11-07): dynamic resolution's machinery at a fixed height, in percent of the "
                     "resolution chosen (50-100, rounded to its steps); 0 off (tw2de_drs decides)")
    .range(0, 100)
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
// TW2 (2026-11-14): see render_scale.h kDrsFirst.
REXCVAR_DEFINE_BOOL(tw2de_drs_sized, true, "Game/Enhancements",
                    "Dynamic resolution's levels as target sizes (2026-11-14; a 720-line scene): the scene's targets "
                    "and what resolves from them are made at the level's size and drawn whole. Off: the way of "
                    "2026-11-07 (targets of the full size drawn in part, the shaders scaling their texture "
                    "coordinates)")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
// TW2 (2026-11-14): the frame's GPU time against the picture's height, measured in one run.
REXCVAR_DEFINE_INT32(tw2de_diag_drs_sweep, 0, "Game/Diagnostics",
                     "Test (2026-11-14): dynamic resolution's levels one after another from the full height down to "
                     "50%, each for this many seconds of 3D gameplay, its GPU time a frame logged ([drs] sweep); then "
                     "the full height. 0 off")
    .range(0, 30)
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

// TW2 (2026-11-15, the lines at the screen's edge at a level change).
REXCVAR_DEFINE_INT32(tw2de_diag_drs_dump, 0, "Game/Diagnostics",
                     "Test (2026-11-15, with tw2de_frame_dump): the frame of dynamic resolution's Nth level change "
                     "and the one after it are dumped, and so are those of the changes that follow while no dump "
                     "runs (twelve dumps at most). 0 off")
    .range(0, 1000)
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

REXCVAR_DECLARE(bool, log_diagnostics);  // tw2de (2026-11-17): sdk/src/system/xobject.cpp
// tw2de (2026-12-03): the size the game's viewport is made at (cpu/tw2de_scene_size.cpp; 0: its own 1280x672).
REXCVAR_DECLARE(int32_t, tw2de_scene_width);
REXCVAR_DECLARE(int32_t, tw2de_scene_height);

namespace tw2de {
uint32_t RenderHeight();  // cpu/tw2de_render_resolution.cpp
namespace renut_gpu {
void RequestFrameDump();  // renut_engine/gpu/tw2de_renut_tuning.h
}
}

namespace renut::gpu {

void BumpSurfaceEpochLocked();  // surfaces.h

float g_drs_factor = 1.0f;
int g_drs_m = 80;  // tw2de (2026-12-03): render_scale.h (Init sets it: the scene's width / 16)

namespace {

// The levels: heights of 9 m lines (16 m x 9 m pixels at 16:9, whole numbers at every level), m from the scene's
// M = height / 9 (64, 80, 100, 120) down in steps of kStep (18 lines: the half-size buffers whole too).
// tw2de (2026-12-03, the user: "change steps in TW2DE to match how it works in XIII-2"): so again, from the scene the
// game really has. Since 2026-11-14 M was 80 whatever the scene (tw2de::RenderHeight() is 720 here: a stub), so the
// levels were 1/40 steps of it (27 lines of a 1920x1080 scene) and, as target sizes, 21 of them. Now M = the scene's
// width / 16 (the game's own 1280x672 is not 16:9: 80, as before, 32 x 16.8 pixels a level), and there are levels
// enough (render_scale.h kDrsLevels) for a smaller page's resolution to be one of a larger scene's, with its own
// dynamic resolution below it.
constexpr int kStep = 2;
constexpr int kMaxLevels = 62;  // codes 1-63 (dynamic_resolution.h)
constexpr int kSettle = 4;           // samples left out after a change (the GPU time arrives a frame or two late)
constexpr int kEarlyN = 4;           // samples enough for an early drop
constexpr float kEarly = 1.15f;      // an early drop: the load this much over the limit
constexpr float kUpMargin = 4.0f;    // a rise: the predicted load this many points under the limit
constexpr float kLighter = 0.9f;     // the scene got lighter: the loads remembered are forgotten
using Clock = std::chrono::steady_clock;
constexpr auto kHold = std::chrono::milliseconds(500);
constexpr auto kMemory = std::chrono::seconds(3);

// tw2de (2026-11-08): geometry draws only now (DrsNoteSceneDraw); 20 was for all draws into the scene's targets with
// depth. Real-time cutscenes' close-ups have 7-19 geometry draws (frames switched to full resolution and back), the
// pause screen and menus none.
constexpr uint32_t kDrsSceneDraws = 4;  // a frame of 3D gameplay draws ~50-140 geometry draws (the field, save 97)

// tw2de (2026-12-02, from FNXF XIII-2): a console mode's part of the levels (console_mode.h: the boot menu's page of
// the mode): from the level of its page's resolution down to the lowest its page's dynamic resolution allows; 'on'
// false: nothing of this runs while the console is in that mode, as at a start without dynamic resolution.
// tw2de (2026-12-03): with 'top', the page's resolution (0 until now: the scene was the start mode's page's and the
// levels were not fine enough for another page's size).
struct ModeRange {
  bool on = false;  // dynamic resolution's machinery runs in this mode
  int top = 0;      // the level of the page's resolution
  int bottom = 0;   // the lowest level the page allows
};

struct State {
  int fixed = 0;      // tw2de_diag_drs_fixed
  int sweep = 0;      // tw2de_diag_drs_sweep
  // tw2de (2026-12-02): [0] handheld, [1] docked; the mode this frame is drawn in and DrsOn's answer for it (set at
  // the frame's start); 'mode_changes' counts the changes for OnGpuFrame, which forgets what it measured then.
  ModeRange mode[2];
  std::atomic<int> docked{0};
  std::atomic<bool> on{false};
  std::atomic<uint32_t> mode_changes{0};
  uint32_t ctl_changes = 0;  // OnGpuFrame's: the mode_changes it has seen
  // tw2de (2026-11-08): this frame's scene draws (DrsNoteSceneDraw), and whether the frame is 3D gameplay (the last
  // frame had enough of them): the frames the GPU times arrive for later, kept by their order.
  uint32_t scene_draws = 0;
  uint32_t other_draws = 0;  // tw2de (2026-11-08): the other draws into the scene's targets with depth (the log's)
  uint32_t last_scene = 0, last_other = 0;  // the last frame's (the 10 s report's)
  bool gameplay = false;
  std::atomic<uint32_t> gameplay_bits{0};  // the last 32 frames, bit 0 the newest
  uint32_t gameplay_frames = 0;
  int big_m = 0;      // M (0: not known yet)
  int min_m = 0;
  int levels = 0;     // the lowest level's index
  // tw2de (2026-12-03): the scene the game made, and whether the screens that are not 3D gameplay (menus, movies,
  // loading) draw into targets that are also the scene's: the 1280x720 ones, at a scene no wider than 1280 (the
  // G-buffer's first target and the finished picture's are the 1280x720 output target there). Those frames are
  // drawn at level 0 then, whatever the mode's page; at a wider scene the 1280x720 targets are never a level's
  // (graphics_options.cpp SurfaceRenderScale) and such a frame stays at the page's level.
  int scene_w = 1280, scene_h = 672;
  bool flat = true;
  std::atomic<int> level{0};
  // OnGpuFrame's (the render thread's)
  int held = 0, n = 0;
  float sum = 0.0f;
  Clock::time_point held_since{};
  float seen[kMaxLevels + 1] = {};
  Clock::time_point seen_at[kMaxLevels + 1] = {};
  int mem_level = -1;
  float mem_load = 0.0f;
  bool mem_arm = false;
  // the log's
  int applied = -1;
  float last_avg = 0.0f;
  uint32_t changes = 0;
  Clock::time_point report_at{};
  double drawn_sum = 0.0;
  uint32_t drawn_n = 0;
};
State g;

int LevelM(int level) { return std::max(g.min_m, g.big_m - kStep * level); }
// tw2de (2026-12-03): a level's size in pixels of the scene's targets (the log's).
int WidthOfM(int m) { return int(std::lround(double(g.scene_w) * m / g.big_m)); }
int LinesOfM(int m) { return int(std::lround(double(g.scene_h) * m / g.big_m)); }
int LevelWidth(int level) { return WidthOfM(LevelM(level)); }
int LevelLines(int level) { return LinesOfM(LevelM(level)); }

// The GPU's frame time the frame interval allows, in ms.
float BudgetMs() {
  const uint64_t period = tw2de::display_sync::RefreshPeriodNs();
  const double refresh_ms = period ? double(period) / 1e6 : 1000.0 / 60.0;
  const uint32_t vblanks = tw2de::frame_interval::GameVblanks();
  return float(refresh_ms * double(std::max(vblanks, 1u)));
}

// tw2de (2026-12-03): the m of the level a page's resolution is drawn at: the scene's level nearest to the page in
// pixels. Where the page has the scene's shape that is the page's own size (1280x720 of a 1920x1080 scene: m 80 of
// 120); the game's own 1280x672 has another shape than the 16:9 rows and comes out at m 78 of any of them, 1248x702
// (the user's choice between that, 1280x720 and 1216x684); 1024x576 of the own 1280x672 by the same rule: 1056x554.
// A page no smaller than the scene (or none: the tests, the options alone): M, the scene itself.
int PageM(int page_w, int page_h) {
  const double scene = double(g.scene_w) * double(g.scene_h), page = double(page_w) * double(page_h);
  if (page_w <= 0 || page_h <= 0 || page >= scene)
    return g.big_m;
  int best = g.big_m;
  double best_d = scene - page;
  for (int m = g.big_m - kStep; m >= 1; m -= kStep) {
    const double d = std::fabs(scene * double(m) * double(m) / (double(g.big_m) * double(g.big_m)) - page);
    if (d < best_d) {
      best = m;
      best_d = d;
    }
  }
  return best;
}

// tw2de (2026-12-03, FNXF XIII-2's): a mode's part of the levels from its page's resolution and dynamic resolution
// ('pct': its lowest height in percent of the page's, 0 none). 'm_out': the lowest level's m.
ModeRange RangeOf(int page_w, int page_h, int pct, bool sized, int &m_out) {
  // The levels as target sizes (DrsSized): no more of them than there are scales (render_scale.h kDrsLevels).
  const int last = sized ? std::min(kMaxLevels, int(RenderScale::kDrsLevels) - 1) : kMaxLevels;
  ModeRange r;
  const int m = PageM(page_w, page_h);
  r.top = std::min((g.big_m - m) / kStep, last);
  int min_m = m;
  if (pct) {
    min_m = (m * std::clamp(pct, 50, 100) + 99) / 100;
    min_m += (g.big_m - min_m) % kStep;  // a level of the steps from M (the page's own is one)
    min_m = std::clamp(min_m, 1, m);
  }
  r.bottom = std::max(std::min((g.big_m - min_m + kStep - 1) / kStep, last), r.top);
  r.on = pct != 0 || r.top != 0;
  m_out = std::max(g.big_m - kStep * r.bottom, 1);
  return r;
}

// tw2de (2026-12-02, from FNXF XIII-2): once, at the first question (after the boot menu's Apply, as DrsOn's own once
// before): the levels, and each mode's part of them. Was Setup at the first frame's start, from the options alone
// (tw2de_drs, tw2de_drs_min: still so without the boot menu's pages, the same in both modes).
// tw2de (2026-12-03): the levels from the scene the game makes (tw2de_scene_width / _height, which Apply sets to the
// larger of the two pages' resolutions), each mode's part from its page's resolution too.
void Init() {
  static const bool done = [] {
    namespace cm = tw2de::console_mode;
    g.sweep = REXCVAR_GET(tw2de_diag_drs_sweep);
    g.fixed = g.sweep ? 0 : REXCVAR_GET(tw2de_diag_drs_fixed);
    const bool able = IsDeko3D();
    const int sw = REXCVAR_GET(tw2de_scene_width), sh = REXCVAR_GET(tw2de_scene_height);
    g.scene_w = sw > 0 && sh > 0 ? sw : 1280;
    g.scene_h = sw > 0 && sh > 0 ? sh : 672;
    g.big_m = std::max(g.scene_w / 16, 2);
    g_drs_m = g.big_m;
    g.flat = g.scene_w <= 1280;
    const bool sized = REXCVAR_GET(tw2de_drs_sized) && tw2de::RenderHeight() == 720;
    int low[2] = {g.big_m, g.big_m};
    for (int d = 0; d < 2; ++d) {
      // The tests' height in both modes, whatever the pages say; else the mode's page's; else the options'.
      if (g.sweep || g.fixed)
        g.mode[d] = RangeOf(0, 0, g.sweep ? 50 : std::clamp(g.fixed, 50, 100), sized, low[d]);
      else if (cm::HasPages())
        g.mode[d] = RangeOf(cm::PageOf(d != 0).width, cm::PageOf(d != 0).height, cm::PageOf(d != 0).dynres, sized,
                            low[d]);
      else
        g.mode[d] = RangeOf(0, 0, REXCVAR_GET(tw2de_drs) != 0 ? REXCVAR_GET(tw2de_drs_min) : 0, sized, low[d]);
      g.mode[d].on = g.mode[d].on && able;
    }
    if (able && !g.fixed && !g.sweep && !cm::HasPages())
      REXLOG_INFO("[drs] no pages of settings (console_mode.h): the options', the same in both modes");
    g.levels = std::max(g.mode[0].bottom, g.mode[1].bottom);
    g.min_m = std::min(low[0], low[1]);
    const int docked = cm::Docked() ? 1 : 0;
    g.docked.store(docked, std::memory_order_relaxed);
    g.on.store(g.mode[docked].on, std::memory_order_relaxed);
    g.level.store(g.fixed ? g.levels : g.mode[docked].top, std::memory_order_relaxed);
    if (g.mode[0].on || g.mode[1].on) {
      for (int d = 0; d < 2; ++d) {
        const ModeRange &r = g.mode[d];
        if (!r.on)
          REXLOG_INFO("[drs] {}: the scene's {}x{}, no dynamic resolution", d ? "docked" : "handheld", g.scene_w,
                      g.scene_h);
        else
          REXLOG_INFO("[drs] {}{}: {}x{} of the scene's {}x{}, down to {}x{} (levels {} to {}, {} pixels of width "
                      "each), margin {}%{}",
                      d ? "docked" : "handheld", g.fixed ? " (fixed: tw2de_diag_drs_fixed)" : "", LevelWidth(r.top),
                      LevelLines(r.top), g.scene_w, g.scene_h, LevelWidth(r.bottom), LevelLines(r.bottom), r.top,
                      r.bottom, WidthOfM(g.big_m) - WidthOfM(g.big_m - kStep), REXCVAR_GET(tw2de_drs_margin),
                      sized ? "; the levels as target sizes (tw2de_drs_sized)" : "");
      }
    }
    return true;
  }();
  (void)done;
}

}  // namespace

// tw2de (2026-12-02): in the console's mode now (its page: dynamic resolution on it or not); it changes only at a
// frame's start (DrsFrameStartLocked), and the scene's targets are then looked up again.
bool DrsOn() {
  // tw2de (2026-12-19, from mf2_nx): Init's function-local guard is a load-acquire at every call (tw2de_once.h); asked at every draw.
  static std::atomic<int8_t> inited{-1};
  tw2de::OnceFlag(inited, [] {
    Init();
    return true;
  });
  return g.on.load(std::memory_order_relaxed);
}

bool DrsSized() {
  static std::atomic<int8_t> sized_once_{-1};  // tw2de (2026-12-28, from mf2_nx): rex/once.h, no guard
  const bool sized = rex::OnceFlag(sized_once_, [&] { return bool(REXCVAR_GET(tw2de_drs_sized) && tw2de::RenderHeight() == 720); });
  return sized && DrsOn();  // tw2de (2026-12-02): DrsOn follows the console's mode
}

RenderScale DrsSceneScale() {
  RenderScale s;
  s.code = RenderScale::kDrsFirst + uint32_t(std::clamp(g.applied, 0, int(RenderScale::kDrsLevels) - 1));
  return s;
}

// tw2de (2026-12-03): dynamic_resolution.h.
RenderScale DrsPageScale() {
  Init();
  RenderScale s;
  s.code = RenderScale::kDrsFirst +
           uint32_t(std::clamp(g.mode[g.docked.load(std::memory_order_relaxed)].top, 0,
                               int(RenderScale::kDrsLevels) - 1));
  return s;
}

bool DrsSceneOwnsOutput() {
  Init();
  return g.flat;
}

RenderScale DrsLargestScale() {
  RenderScale s = DrsPageScale();
  if (g.flat)
    s.code = RenderScale::kDrsFirst;
  return s;
}

void DrsSceneSize(uint32_t &width, uint32_t &height) {
  Init();
  width = uint32_t(g.scene_w);
  height = uint32_t(g.scene_h);
}

uint32_t DrsCode() {
  if (!DrsOn() || !g.big_m || DrsSized())
    return 0;
  return 1u + uint32_t(std::clamp(g.applied, 0, g.levels));
}

// tw2de (2026-12-02): 0 as before when no mode has dynamic resolution (the levels are worked out either way now).
float DrsStep() { return g.big_m && (g.mode[0].on || g.mode[1].on) ? float(kStep) / float(g.big_m) : 0.0f; }

float DrsFillOfCode(uint32_t code) {
  if (!code || !g.big_m)
    return 1.0f;
  return float(LevelM(int(code) - 1)) / float(g.big_m);
}

uint32_t DrsDrawn(uint32_t host) {
  return std::max<uint32_t>(uint32_t(std::lround(double(host) * double(g_drs_factor))), 1u);
}

void DrsNoteSceneDraw(bool geometry) {
  if (geometry)
    ++g.scene_draws;
  else
    ++g.other_draws;
}

void DrsFrameStartLocked() {
  // tw2de (2026-12-02, from FNXF XIII-2): the console's mode, read here once a frame (console_mode.h: the frame
  // interval follows there). A change: the other page's part of the levels from this frame on; where one mode runs
  // without dynamic resolution and the other with it, the scene's targets are looked up again (those of the mode: a
  // level's or the plain ones, graphics_options.cpp SurfaceRenderScale), as when the output's size changes.
  Init();
  {
    const bool changed = tw2de::console_mode::LatchFrame();
    const int docked = tw2de::console_mode::Docked() ? 1 : 0;
    if (changed || docked != g.docked.load(std::memory_order_relaxed)) {
      g.docked.store(docked, std::memory_order_relaxed);
      g.mode_changes.fetch_add(1, std::memory_order_relaxed);
      const ModeRange &r = g.mode[docked];
      if (g.on.exchange(r.on, std::memory_order_relaxed) != r.on)
        BumpSurfaceEpochLocked();
      if (r.on)
        REXLOG_INFO("[drs] {}: {}x{} to {}x{}", docked ? "docked" : "handheld", LevelWidth(r.bottom),
                    LevelLines(r.bottom), LevelWidth(r.top), LevelLines(r.top));
      else if (g.mode[0].on || g.mode[1].on)
        REXLOG_INFO("[drs] {}: no dynamic resolution", docked ? "docked" : "handheld");
    }
  }
  // tw2de (2026-11-08): only 3D gameplay is drawn lower (dynamic_resolution.h DrsNoteSceneDraw).
  const bool was = g.gameplay;
  g.gameplay = g.scene_draws >= kDrsSceneDraws;
  const uint32_t scene_draws = g.scene_draws, other_draws = g.other_draws;
  g.scene_draws = 0;
  g.other_draws = 0;
  g.last_scene = scene_draws;
  g.last_other = other_draws;
  g.gameplay_bits.store((g.gameplay_bits.load(std::memory_order_relaxed) << 1) | (g.gameplay ? 1u : 0u),
                        std::memory_order_relaxed);
  if (!DrsOn() || !g.big_m) {
    g_drs_factor = 1.0f;
    return;
  }
  const ModeRange &range = g.mode[g.docked.load(std::memory_order_relaxed)];
  // tw2de (2026-11-17, the user: no lines printed again and again in a normal run): with log_diagnostics only.
  if (was != g.gameplay && g.changes < 400 && REXCVAR_GET(log_diagnostics))
    REXLOG_INFO("[drs] {} ({} geometry draws, {} others)",
                g.gameplay ? "3D gameplay: dynamic resolution on" : "not 3D gameplay: full resolution", scene_draws,
                other_draws);
  // tw2de (2026-12-02): within the mode's part of the levels.
  // tw2de (2026-12-03, FNXF XIII-2's rule): a frame that is not 3D gameplay at the mode's resolution, or at the
  // scene's where the screens that are not 3D gameplay draw into targets of its size (State::flat).
  const int level = g.gameplay ? std::clamp(g.level.load(std::memory_order_relaxed), range.top, range.bottom)
                               : g.flat ? 0 : range.top;
  const int m = LevelM(level);
  const bool sized = DrsSized();
  g_drs_factor = sized ? 1.0f : float(m) / float(g.big_m);
  if (level != g.applied) {
    if (sized)
      BumpSurfaceEpochLocked();  // the scene's targets are other ones from this frame on (DrsSceneScale)
    if (g.applied >= 0 && was && g.gameplay && g.changes++ < 400 &&
        REXCVAR_GET(log_diagnostics))  // the controller's (not gameplay's on / off); tw2de (2026-11-17): diagnostics
      REXLOG_INFO("[drs] {} -> {} lines (GPU load {:.0f}% of {:.1f} ms)", LevelLines(g.applied), LinesOfM(m),
                  g.last_avg, BudgetMs());
    // tw2de_diag_drs_dump: this frame (the first of the new level) and the next.
    static std::atomic<uint64_t> dump_from_once_{0};  // tw2de (2026-12-28, from mf2_nx): rex/once.h, no guard
    const int dump_from = rex::OnceValue<int>(dump_from_once_, [&] { return REXCVAR_GET(tw2de_diag_drs_dump); });
    static int seen = 0, asked = 0;
    if (dump_from > 0 && g.applied >= 0 && was && g.gameplay && ++seen >= dump_from && asked < 12) {
      ++asked;
      REXLOG_INFO("[drs] frame dump asked for change {}: {} -> {} lines", seen, LevelLines(g.applied), LinesOfM(m));
      tw2de::renut_gpu::RequestFrameDump();
    }
    g.applied = level;
  }
  g.drawn_sum += double(LinesOfM(m));
  ++g.drawn_n;
  const auto now = Clock::now();
  if (now - g.report_at >= std::chrono::seconds(10)) {
    if (g.report_at != Clock::time_point{} && g.drawn_n && REXCVAR_GET(log_diagnostics))  // tw2de (2026-11-17)
      REXLOG_INFO("[drs] last 10 s: {:.0f} lines on average, now {} ({} changes so far; last frame {} geometry draws, {} "
                  "others)",
                  g.drawn_sum / g.drawn_n, LinesOfM(m), g.changes, g.last_scene, g.last_other);
    g.report_at = now;
    g.drawn_sum = 0.0;
    g.drawn_n = 0;
  }
}

// xc1fsr's dynamic resolution (source/program/fsr.cpp GpuCostUpdate, the GPU load rule), on the GPU's frame time.
void DrsOnGpuFrame(double ms) {
  if (!DrsOn() || g.fixed || !g.big_m || ms <= 0.0)
    return;
  const auto now = Clock::now();
  // tw2de (2026-12-02, from FNXF XIII-2): the mode's part of the levels. After a change of mode what was measured is
  // the other mode's (its clocks, its output): forgotten, the level brought into the new part, the hold started again.
  const ModeRange range = g.mode[g.docked.load(std::memory_order_relaxed)];
  if (const uint32_t changes = g.mode_changes.load(std::memory_order_relaxed); changes != g.ctl_changes) {
    g.ctl_changes = changes;
    if (!g.sweep)
      g.level.store(std::clamp(g.level.load(std::memory_order_relaxed), range.top, range.bottom),
                    std::memory_order_relaxed);
    g.held = 0;
    g.n = 0;
    g.sum = 0.0f;
    g.held_since = now;
    for (auto &a : g.seen_at)
      a = Clock::time_point{};
    g.mem_level = -1;
    g.mem_arm = false;
    return;
  }
  if (range.bottom <= range.top && !g.sweep) {  // one level: nothing to steer
    g.level.store(range.top, std::memory_order_relaxed);
    return;
  }
  // tw2de (2026-11-08): frames that are not 3D gameplay (and the two after a change of it: the time arrives a frame
  // or two late) neither count nor move the level; the hold starts again.
  if ((g.gameplay_bits.load(std::memory_order_relaxed) & 7u) != 7u) {
    g.held = 0;
    g.n = 0;
    g.sum = 0.0f;
    g.held_since = now;
    return;
  }
  if (g.sweep) {
    // tw2de_diag_drs_sweep: the level's frames (but the first 8 after the change: the time arrives late, the targets
    // of the new size are made), then the next level.
    static Clock::time_point since{};
    static double sum = 0.0;
    static uint32_t n = 0;
    static int skip = 8;
    static bool done = false;
    if (done)
      return;
    if (skip > 0) {
      --skip;
      since = now;
      return;
    }
    sum += ms;
    ++n;
    if (now - since >= std::chrono::seconds(g.sweep)) {
      const int at = g.level.load(std::memory_order_relaxed);
      REXLOG_INFO("[drs] sweep: {} lines: GPU {:.2f} ms a frame ({} frames)", LevelLines(at), sum / double(n), n);
      sum = 0.0;
      n = 0;
      skip = 8;
      done = at >= g.levels;
      g.level.store(done ? 0 : at + 1, std::memory_order_relaxed);
    }
    return;
  }
  const float load = float(ms) / BudgetMs() * 100.0f;
  const float margin = 1.0f + 0.01f * float(std::clamp(REXCVAR_GET(tw2de_drs_margin), 1, 30));
  const float limit = 100.0f / margin;
  int level = std::clamp(g.level.load(std::memory_order_relaxed), range.top, range.bottom);
  if (g.held_since == Clock::time_point{})
    g.held_since = now;
  if (++g.held > kSettle) {
    g.sum += load;
    ++g.n;
  }
  if (!g.n)
    return;
  const float avg = g.sum / float(g.n);
  const bool early = level < range.bottom && g.n >= kEarlyN && avg > limit * kEarly;
  if (now - g.held_since < kHold && !early)
    return;
  g.last_avg = avg;
  g.seen[level] = avg;
  g.seen_at[level] = now;
  auto forget = [] {
    for (auto &a : g.seen_at)
      a = Clock::time_point{};
  };
  if (g.mem_arm) {
    g.mem_arm = false;
    g.mem_level = level;
    g.mem_load = avg;
  } else if (g.mem_level >= 0) {
    // The load at the remembered level, scaled to this one, is lighter now: the scene changed, the loads seen are old.
    const float hm = float(LevelM(g.mem_level)), ha = float(LevelM(level));
    if (avg * (hm * hm) / (ha * ha) < g.mem_load * kLighter) {
      forget();
      g.mem_level = -1;
    }
  }
  auto fresh = [&](int l) { return g.seen_at[l] != Clock::time_point{} && now - g.seen_at[l] < kMemory; };
  int next = level;
  const float hc = float(LevelM(level));
  if (avg > limit && level < range.bottom) {
    // Down at once, to where the load is predicted at about the frame time plus twice the margin.
    const float aim = 100.0f / (2.0f * margin - 1.0f);
    next = level + 1;
    while (next < range.bottom) {
      const float hn = float(LevelM(next));
      if (avg * (hn * hn) / (hc * hc) <= aim)
        break;
      ++next;
    }
  } else if (level > range.top) {
    // Up while the load predicted (or seen lately, when higher) stays a few points under the limit.
    for (int u = level - 1; u >= range.top; --u) {
      const float hu = float(LevelM(u));
      float pred = avg * (hu * hu) / (hc * hc);
      if (fresh(u) && g.seen[u] > pred)
        pred = g.seen[u];
      if (pred < limit - kUpMargin)
        next = u;
      else
        break;
    }
  }
  if (next > level)
    g.mem_arm = true;
  g.level.store(next, std::memory_order_relaxed);
  g.held = 0;
  g.n = 0;
  g.sum = 0.0f;
  g.held_since = now;
}

}  // namespace renut::gpu
