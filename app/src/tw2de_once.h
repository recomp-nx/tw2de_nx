// tw2de (2026-12-16, from mf2_nx): a flag computed once and kept in an atomic read without a barrier.
//
// A function-local static's guard is a load-acquire (ldar) at every call, and the A57 holds one until the core's
// earlier stores are out; the game's threads store all the time (their guest stores, the captures). In mf2_nx's run q1
// 4 % of its Render thread's samples sat in 16-byte spans of code holding one (Renut's per-draw switches among them;
// 0.16 % after). A flag here is a byte, -1 until its first call computes it; two first calls racing compute the same
// value (the cvars read are init-only).
#pragma once

#include <atomic>
#include <cstdint>

namespace tw2de {

template <typename F>
[[gnu::always_inline]] inline bool OnceFlag(std::atomic<int8_t> &flag, F &&compute) {
  int8_t v = flag.load(std::memory_order_relaxed);
  if (v < 0) [[unlikely]] {
    v = compute() ? 1 : 0;
    flag.store(v, std::memory_order_relaxed);
  }
  return v != 0;
}

}  // namespace tw2de
