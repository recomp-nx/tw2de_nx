/**
 * @file    gpu/backend/render_thread.h
 * @brief   The renderer's own thread: everything that builds host GPU work runs
 *          there, in the order the game issued it.
 *
 * The game's D3D calls (hooks/) queue work instead of doing it: a draw takes a
 * snapshot of the device state it reads and copies of any data the game may
 * change after the call returns, and the render thread records it later. The
 * render thread owns every renderer structure (State(), textures, surfaces,
 * pipelines, the draw path) and takes State().mutex around each piece of work.
 *
 * Guest memory the draws read in place (vertex, index and texture data) stays
 * valid the way it does on the console: the game waits on a fence before
 * reusing it. Fences complete when the render thread has read the data of
 * the work kicked off before them (QueueFenceCompletion), and D3D's fence
 * waits wait for the render thread (hooks/device.cpp, CBlocker::Check).
 */
#pragma once

#include "tw2de_render_path.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>

#include <rex/types.h>

namespace renut::gpu::render_thread {

// Runs 'work' on the render thread after everything queued before it, with
// State().mutex held.
void Queue(std::function<void()> work);

// tw2de (2026-10-22): whether the caller is the render thread (compile_notice.cpp).
bool IsCurrent();
// TW2 (2026-11-13, tw2de_repeat_draw_fast): the number of the item the render thread is running (render thread only).
uint64_t ItemSerial();

// The same without taking State().mutex, for work that takes it itself
// (Video::Present, record destruction).
void QueueUnlocked(std::function<void()> work);
// tw2de (2026-10-20, from sa2-nx, tw2de_renut_prefetch_next): as Queue, and the two addresses (each may be null)
// are prefetched while the item before it runs.
void QueuePrefetched(const void *prefetch0, const void *prefetch1, std::function<void()> work);
// TW2 (2026-11-14, tw2de_lookahead; backend/lookahead.h): as QueuePrefetched ('draw': one of the game's draws, for
// the wake batch) with a lookahead::Tag the render thread can read while the item is still queued. The tag lives
// until the item has run. 'prefetch0' null: the tag itself is prefetched.
void QueueTagged(const void *tag, const void *prefetch0, const void *prefetch1, bool draw,
                 std::function<void()> work);
// Render thread only: the tag of the item being run (nullptr: it has none), and of the item 'ahead' positions after
// it (false: not queued yet; a queued item without a tag gives nullptr).
// tw2de (2026-12-28, from FNXF XIII-LR's of 2026-12-27; a part of Direct3D's drawing replaced, NOTES.md "D3D job"): no thread of its own: the
// renderer's work runs on the thread that asks for it, at once. One thread at a time (whoever holds the renderer); a thread that finds it taken leaves
// its item for the holder, which runs it before it lets go, so nothing waits here with a lock of its own held. Work asked for by running work comes
// after it, as in the queue. (The look-ahead sees nothing ahead then: a copy it cannot prove dead is made.)
constexpr bool Direct() { return !TW2DE_OLD_RENDER_PATH; }
// The renderer for one draw of the calling thread: waits for whoever has it, runs what was left before, takes State().mutex. 'Entered' false: the
// caller is inside the renderer's work already (queue the draw instead).
class DirectScope {
public:
  DirectScope();
  ~DirectScope();
  bool Entered() const { return entered_; }
  DirectScope(const DirectScope &) = delete;
  DirectScope &operator=(const DirectScope &) = delete;

private:
  bool entered_;
};
const void *CurrentTag();
bool PeekTag(uint64_t ahead, const void **tag);

// Writes 'fence' to the guest word at 'completion_va' (the device's fence
// completion, which IsFencePending and BlockOnFence read) once the work queued
// before it has run, and the guest callbacks up to 'after_callback' (see
// QueueCallbackMarker) have run: on the console the GPU calls them on its way
// to the fence, and the game may free what they use once it has passed.
void QueueFenceCompletion(u32 completion_va, u32 fence, uint64_t after_callback);

// Guest callbacks (D3DDevice_InsertCallback) are numbered from 1 by the game
// side (callbacks.h). The render thread reaches callback 'seq' once the work
// queued before this marker has run; a guest thread then runs it and reports
// with CallbacksRun, which writes the fence completions that waited for it.
void QueueCallbackMarker(uint64_t seq);
uint64_t CallbacksReached();
void CallbacksRun(uint64_t seq);

// Waits up to 'timeout' for the render thread to complete another fence or
// reach another callback. Returns false when it is not running (nothing would
// ever complete).
bool WaitForFenceProgress(std::chrono::milliseconds timeout);
// tw2de (2026-10-24): the render thread's queue, fence and callback state, one line for the log (and, given a state,
// the parts the log's counts are made of).
struct FenceWaitState {
  bool idle;                       // waiting for work
  size_t queued;                   // items queued
  size_t callback_held_fences;     // fence completions waiting for a game callback
};
std::string DescribeForFenceWait(FenceWaitState *state = nullptr);

// A guest frame: 'work' (the Swap) is queued; then the game thread waits while
// more than kMaxFramesAhead frames are queued but not yet done. Returns the
// number of frames the render thread has finished.
constexpr uint64_t kMaxFramesAhead = 1;
uint64_t QueueFrame(std::function<void()> work);
// tw2de (2026-10-19, tw2de_late_input): the late input delay (rex::latency's frame read delay), and its line for the
// 10 s report.
void InstallLateInput();
std::string LateInputReport();
uint64_t FramesDone();

// Waits until everything queued so far has run.
void Drain();

// tw2de (2026-10-28): render thread only, inside a frame's work: its time working, and blocked (WaitScope), since
// the last frame ended, as QueueFrame counts them (the [burst] line, render/draw.cpp).
double BusyMsThisFrame();
double WaitedMsThisFrame();

// tw2de (2026-10-28): render thread only: there is idle work (a deferred memexport completion, draw.cpp's
// StepDeferredMemExportsIdle), done a part at a time whenever the thread's queue is empty.
void RequestIdleWork();

// The render thread blocked (on a GPU fence, for a back buffer, in a present
// held to the display's refresh) for the scope: not work, so not counted in
// its busy time (frame_stats' Render). Nothing on other threads.
class WaitScope {
public:
  WaitScope();
  ~WaitScope();
  WaitScope(const WaitScope &) = delete;
  WaitScope &operator=(const WaitScope &) = delete;

private:
  std::chrono::steady_clock::time_point start_;
  bool counted_;
};

// Shutdown: the thread finishes what is queued and ends; nothing waits for it
// any more. Does not wait itself (the thread may be waiting on the UI thread
// for the overlay). Work queued afterwards runs on the calling thread.
void Stop();

} // namespace renut::gpu::render_thread
