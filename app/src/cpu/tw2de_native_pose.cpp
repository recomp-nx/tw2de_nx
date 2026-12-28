// tw2de (2026-12-23, tw2de_native_pose): the hooks of four functions of the game's animation jobs (poses, bone matrices, palettes).
// What each computes: tw2de_native_pose.h. Proof: _claude/native_pose/test_native.cpp (the generated functions after the
// post-codegen passes and the natives on two guest memories filled alike under qemu-aarch64: the same data and cards).
//
// tw2de_native_pose off: the game's own functions, as before. AArch64 (the Switch) only.
#include "tw2de_native_pose.h"
#include <atomic>
#include <rex/once.h>  // tw2de (2026-12-28, from mf2_nx)

#include <rex/cvar.h>
#include <rex/hook.h>
#include <rex/system/xmemory.h>

REXCVAR_DEFINE_BOOL(tw2de_native_pose, true, "Game/Enhancements",
                    "The animation jobs' poses, bone matrices and skinning palettes as native NEON code (the same results)")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

#if defined(__aarch64__)
namespace {
// The natives never write FPCR: only where the flush mode is not switched (switch_flush_mode_fixed).
bool On() {
  static std::atomic<int8_t> on_once_{-1};  // tw2de (2026-12-28, from mf2_nx): rex/once.h, no guard
  const bool on = rex::OnceFlag(on_once_, [&] { return bool(REXCVAR_GET(tw2de_native_pose) && rex::ppc::g_flush_mode_fixed); });
  return on;
}
}  // namespace

// The native form when it takes the call, the game's function otherwise.
#define TW2DE_NATIVE(addr, form)                                                                                \
  REX_EXTERN(__imp__sub_##addr);                                                                                \
  extern "C" REX_FUNC(sub_##addr) {                                                                             \
    if (On() && tw2de::native_pose::form(ctx, base, [base](uint32_t ea, uint32_t length) {                       \
          rex::memory::MarkStoreCardsAt(base, ea, length);                                                      \
        }))                                                                                                     \
      return;                                                                                                   \
    __imp__sub_##addr(ctx, base);                                                                               \
  }

TW2DE_NATIVE(82466180, PoseToModel)
TW2DE_NATIVE(824B0968, TransformToMatrix)
TW2DE_NATIVE(8272CC38, MatrixArray)
TW2DE_NATIVE(8272CE78, SkinningPalette)
#endif  // __aarch64__
