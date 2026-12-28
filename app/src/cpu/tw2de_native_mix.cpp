// tw2de (2026-12-23, tw2de_native_mix): the hooks of five functions of FMOD's mixer (gain loops, resampler, low-pass filter).
// What each computes: tw2de_native_mix.h. Proof: _claude/native_pose/test_native.cpp (the generated functions after the
// post-codegen passes and the natives on two guest memories filled alike under qemu-aarch64: the same data and cards).
//
// tw2de_native_mix off: the game's own functions, as before. AArch64 (the Switch) only.
#include "tw2de_native_mix.h"
#include <atomic>
#include <rex/once.h>  // tw2de (2026-12-28, from mf2_nx)

#include <rex/cvar.h>
#include <rex/hook.h>
#include <rex/system/xmemory.h>

REXCVAR_DEFINE_BOOL(tw2de_native_mix, true, "Game/Enhancements",
                    "FMOD's gain loops, 16-bit resampler and low-pass filter as native NEON code (the same results)")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

#if defined(__aarch64__)
namespace {
// The natives never write FPCR: only where the flush mode is not switched (switch_flush_mode_fixed).
bool On() {
  static std::atomic<int8_t> on_once_{-1};  // tw2de (2026-12-28, from mf2_nx): rex/once.h, no guard
  const bool on = rex::OnceFlag(on_once_, [&] { return bool(REXCVAR_GET(tw2de_native_mix) && rex::ppc::g_flush_mode_fixed); });
  return on;
}
}  // namespace

// The native form when it takes the call, the game's function otherwise.
#define TW2DE_NATIVE(addr, form)                                                                                \
  REX_EXTERN(__imp__sub_##addr);                                                                                \
  extern "C" REX_FUNC(sub_##addr) {                                                                             \
    if (On() && tw2de::native_mix::form(ctx, base, [base](uint32_t ea, uint32_t length) {                       \
          rex::memory::MarkStoreCardsAt(base, ea, length);                                                      \
        }))                                                                                                     \
      return;                                                                                                   \
    __imp__sub_##addr(ctx, base);                                                                               \
  }

TW2DE_NATIVE(8297DEF0, SixToSix)
TW2DE_NATIVE(8297DB28, OneToSix)
TW2DE_NATIVE(8297DCE8, TwoToSix)
TW2DE_NATIVE(8295EA60, Resample)
TW2DE_NATIVE(82917380, Filter)
#endif  // __aarch64__
