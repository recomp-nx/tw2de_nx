// The way draws went until 2026-12-26: Renut's render thread, copies of the D3DDevice made for each draw, and the draw worked out from them. Not
// built: draws are made from what the engine sets (NOTES.md, "every draw is made from what the engine set"). For debugging it can be
// attached again: build_switch.py --old-render-path (CMake: TW2DE_OLD_RENDER_PATH=ON). The new way is the default then too;
// tw2de_native_state = false, or tw2de_renut_direct = false with switch_guest_thread_named = "Render thread:1,Audio data streaming:4", choose the old one.
#pragma once
#ifndef TW2DE_OLD_RENDER_PATH
#define TW2DE_OLD_RENDER_PATH 0
#endif
