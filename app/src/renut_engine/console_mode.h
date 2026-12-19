// tw2de (2026-12-02, from FNXF XIII-2): the console's mode in play (handheld or docked) and the boot menu's page of
// settings for each (console_mode.cpp).
//
// Until now the page of the mode the game was started in was applied once (nx_shaders/boot_menu_switch.cpp Apply);
// docking or undocking in play changed the output's size and nothing else. Now the mode is read once a frame (the
// render thread's bookkeeping, through render/dynamic_resolution.cpp DrsFrameStartLocked) and its page rules from
// that frame on:
// - Frame interval: tw2de_frame_interval is set to the page's (frame_interval.cpp reads it at every use).
// - Resolution and dynamic resolution (2026-12-03, as FNXF XIII-2; the user: "change steps in TW2DE to match how it
//   works in XIII-2"): render/dynamic_resolution.cpp. The game's scene has one size for the whole run (its viewport,
//   made once: cpu/tw2de_scene_size.cpp): the larger of the two pages'. The page with the smaller one draws the
//   scene at the level of dynamic resolution that is its size (1280x720 of 1920x1080: level 20), its own dynamic
//   resolution below that. The game's own 1280x672 has another shape than the other sizes (all 16:9): next to a
//   larger page it is the level nearest to it in pixels, 1248x702 (the user's choice of the three nearest).
//   (2026-12-02 this was not so: the levels were 1/40 steps of the scene, 21 of them, and the Resolution stayed the
//   start mode's page's.)
// Anti-aliasing and the upscaler are one choice for both modes (the menu's Shared graphics settings).
#pragma once

namespace tw2de::console_mode {

// A mode's page, as the renderer needs it.
struct Page {
  int interval = 0;  // tw2de_frame_interval's value: 1-4 refreshes a frame
  // tw2de (2026-12-03): the 3D scene's size as the page's Resolution row has it: 1024x576, 1280x672 (the game's
  // own), 1280x720, 1600x900 or 1920x1080.
  int width = 0, height = 0;
  int dynres = 0;    // dynamic resolution: 0 off, else its lowest height in percent of the page's (50-100)
};

// The boot menu's two pages and the mode it applied (before the renderer starts). Without them (no boot menu) the
// options alone rule, the same in both modes, as before.
void SetPages(const Page &handheld, const Page &docked, bool docked_now);
bool HasPages();
Page PageOf(bool docked);

// The mode as the game should take it now: Reverse-NX's when its overlay rules, else the console's
// (tw2de_diag_output 2, the test of a docked output in hand: docked).
bool DockedNow();

// Once a frame: reads the mode. True when it changed since the last frame; the frame interval is the new page's then.
bool LatchFrame();
// The mode read last (the frame's); before the first frame the one the boot menu applied.
bool Docked();

}  // namespace tw2de::console_mode
