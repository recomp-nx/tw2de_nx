// tw2de (2026-12-28, from mf2_nx's of 2026-12-20): a setting's value computed once and kept in an atomic read without a barrier: app/src/tw2de_once.h's
// OnceFlag for the SDK's code too, and the same for numbers.
//
// A function-local static with a computed initializer (static const bool on = REXCVAR_GET(x);) has a guard that every
// call reads with a load-acquire (ldarb); on the A57 that load waits until the core's earlier stores are out, and the
// game's threads store all the time (such checks were 4 % of the Render thread's samples in mf2_nx). Here
// it is one relaxed load. Two first calls racing compute the same value: what they read are init-only settings.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace rex {

// A flag: -1 until the first call computes it.
template <typename F>
[[gnu::always_inline]] inline bool OnceFlag(std::atomic<int8_t> &flag, F &&compute) {
  int8_t v = flag.load(std::memory_order_relaxed);
  if (v < 0) [[unlikely]] {
    v = compute() ? 1 : 0;
    flag.store(v, std::memory_order_relaxed);
  }
  return v != 0;
}

// A number of at most 32 bits: its bits in the low half and bit 32 set once it is there (one 64-bit load reads both).
template <typename T, typename F>
[[gnu::always_inline]] inline T OnceValue(std::atomic<uint64_t> &slot, F &&compute) {
  static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 4);
  uint64_t s = slot.load(std::memory_order_relaxed);
  if (!(s >> 32)) [[unlikely]] {
    const T v = static_cast<T>(compute());
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(T));
    s = (uint64_t(1) << 32) | bits;
    slot.store(s, std::memory_order_relaxed);
  }
  const uint32_t bits = uint32_t(s);
  T v;
  std::memcpy(&v, &bits, sizeof(T));
  return v;
}

// A double: its bits, kOnceUnset (a NaN no setting has) until it is there.
inline constexpr uint64_t kOnceUnset = 0x7FF8D1E5C0FFEE01ull;
template <typename F>
[[gnu::always_inline]] inline double OnceDouble(std::atomic<uint64_t> &slot, F &&compute) {
  uint64_t s = slot.load(std::memory_order_relaxed);
  if (s == kOnceUnset) [[unlikely]] {
    const double v = double(compute());
    std::memcpy(&s, &v, sizeof(s));
    slot.store(s, std::memory_order_relaxed);
  }
  double v;
  std::memcpy(&v, &s, sizeof(v));
  return v;
}

}  // namespace rex
