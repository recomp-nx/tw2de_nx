// tw2de (2026-12-28): Direct3D's state setters replaced by our own (tw2de_native_setters.h): the game's, the interface's and the movie player's calls all come here.
// A part of one job with the draws made at once from the device's state and Renut's render thread out (NOTES.md, "D3D job").
// Made by _claude/d3d_1228/genhooks.py; each REX_FUNC in full, as the passes over the generated code look for hooks by their text.
#include <rex/hook.h>

#include <cstring>

#include "cpu/tw2de_native_setters.h"
#include "tw2de_render_path.h"

#if !TW2DE_OLD_RENDER_PATH
namespace {
using namespace tw2de::native;

struct Memory {
  uint8_t *base;
  uint32_t Read(uint32_t va) const {
    uint32_t v;
    std::memcpy(&v, base + va, 4);
    return __builtin_bswap32(v);
  }
  void Write(uint32_t va, uint32_t v) {  // (a store marks its page's store card, as the generated code's do)
    v = __builtin_bswap32(v);
    std::memcpy(base + va, &v, 4);
    base[va >> 12] = 0;
  }
};
inline uint32_t A(const auto &r) { return r.u32; }
struct AnisoTable {  // 82167F58, read-only data
  uint32_t v[8] = {0, 0, 2, 2, 3, 3, 3, 4};
};
constexpr AnisoTable kAniso;
}  // namespace

extern "C" REX_FUNC(sub_82D08778) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D08778(r, m, A(ctx.r4), A(ctx.r5), A(ctx.r6));
}
REX_EXTERN(__imp__sub_82D08860);
extern "C" REX_FUNC(sub_82D08860) {
  Record r(base + ctx.r3.u32);
  if (!CanBind(r)) [[unlikely]]
    return __imp__sub_82D08860(ctx, base);
  [[maybe_unused]] Memory m{base};
  Set_82D08860(r, m, A(ctx.r4));
}
REX_EXTERN(__imp__sub_82D08A68);
extern "C" REX_FUNC(sub_82D08A68) {
  Record r(base + ctx.r3.u32);
  if (!CanBind(r)) [[unlikely]]
    return __imp__sub_82D08A68(ctx, base);
  [[maybe_unused]] Memory m{base};
  Set_82D08A68(r, m, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D08C80) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D08C80(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D096D8) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D096D8(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09708) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09708(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09738) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09738(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09770) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09770(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09800) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09800(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09890) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09890(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09920) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09920(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D099B0) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D099B0(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09A20) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09A20(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09A90) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09A90(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09B00) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09B00(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09B98) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09B98(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09BF8) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09BF8(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09D28) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09D28(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09E00) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09E00(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09E40) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09E40(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09E70) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09E70(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09EA8) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09EA8(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09EE8) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09EE8(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09F20) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09F20(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09F50) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09F50(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09F88) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09F88(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09FC0) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09FC0(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D09FF0) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D09FF0(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A020) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A020(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A058) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A058(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A090) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A090(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A0C0) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A0C0(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A0E0) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A0E0(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A100) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A100(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A120) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A120(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A140) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A140(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A160) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A160(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A2A8) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A2A8(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A3A0) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A3A0(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A3E0) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A3E0(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A420) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A420(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A460) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A460(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A908) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A908(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0A958) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0A958(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0AC98) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0AC98(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0ACC8) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0ACC8(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0AE00) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0AE00(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0AE30) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0AE30(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0AE98) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0AE98(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0AEC8) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0AEC8(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0AEF8) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0AEF8(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0AF28) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0AF28(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0AF58) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0AF58(r, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0AF78) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0AF78(r, A(ctx.r4), A(ctx.r5), kAniso.v);
}
extern "C" REX_FUNC(sub_82D0B078) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0B078(r, A(ctx.r4), A(ctx.r5));
}
extern "C" REX_FUNC(sub_82D0B120) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0B120(r, A(ctx.r4), A(ctx.r5), kAniso.v);
}
extern "C" REX_FUNC(sub_82D0B220) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0B220(r, A(ctx.r4), A(ctx.r5));
}
extern "C" REX_FUNC(sub_82D0B318) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0B318(r, A(ctx.r4), A(ctx.r5));
}
extern "C" REX_FUNC(sub_82D0B3C0) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0B3C0(r, A(ctx.r4), A(ctx.r5), kAniso.v);
}
extern "C" REX_FUNC(sub_82D0B9A0) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  const uint32_t p = A(ctx.r4);
  Set_82D0B9A0(r, Rect{int32_t(m.Read(p)), int32_t(m.Read(p + 4)), int32_t(m.Read(p + 8)), int32_t(m.Read(p + 12))});
}
REX_EXTERN(__imp__sub_82D0BA98);
extern "C" REX_FUNC(sub_82D0BA98) {
  Record r(base + ctx.r3.u32);
  if (!CanBind(r)) [[unlikely]]
    return __imp__sub_82D0BA98(ctx, base);
  [[maybe_unused]] Memory m{base};
  Set_82D0BA98(r, m, A(ctx.r4), A(ctx.r5), A(ctx.r6), A(ctx.r7), ctx.r8.u64);
}
REX_EXTERN(__imp__sub_82D0BC40);
extern "C" REX_FUNC(sub_82D0BC40) {
  Record r(base + ctx.r3.u32);
  if (!CanBind(r)) [[unlikely]]
    return __imp__sub_82D0BC40(ctx, base);
  [[maybe_unused]] Memory m{base};
  Set_82D0BC40(r, m, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0BFF0) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0BFF0(r, m, float(ctx.f1.f64), float(ctx.f2.f64), float(ctx.f3.f64), float(ctx.f4.f64), float(ctx.f5.f64), float(ctx.f6.f64));
}
extern "C" REX_FUNC(sub_82D0C258) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  uint32_t v[6];
  for (uint32_t i = 0; i < 6; i++) v[i] = m.Read(A(ctx.r4) + i * 4);
  Set_82D0C258(r, m, v);
}
extern "C" REX_FUNC(sub_82D0C2F8) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0C2F8(r, m, A(ctx.r4));
}
extern "C" REX_FUNC(sub_82D0C388) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0C388(r, m, A(ctx.r4), A(ctx.r5));
}
extern "C" REX_FUNC(sub_82D0C718) {
  Record r(base + ctx.r3.u32);
  [[maybe_unused]] Memory m{base};
  Set_82D0C718(r, m, A(ctx.r4));
}
REX_EXTERN(__imp__sub_82D10200);
extern "C" REX_FUNC(sub_82D10200) {
  Record r(base + ctx.r3.u32);
  if (!CanBind(r)) [[unlikely]]
    return __imp__sub_82D10200(ctx, base);
  [[maybe_unused]] Memory m{base};
  Set_82D10200(r, m, A(ctx.r4), A(ctx.r5), ctx.r6.u64);
}
extern "C" REX_FUNC(sub_82E0CB48) {
  const uint32_t object = Memory{base}.Read(0x837624D8);  // the engine's, its first word the device
  Record r(base + Memory{base}.Read(object));
  [[maybe_unused]] Memory m{base};
  Sampler(r, m, A(ctx.r3), (ctx.r4.u32 & 0xFF) != 0, A(ctx.r5), A(ctx.r6), kAniso.v);
}

REX_EXTERN(__imp__sub_82473A98);
extern "C" REX_FUNC(sub_82473A98) {  // the presentation writes states itself
  __imp__sub_82473A98(ctx, base);
  StateChanged();
}

REX_EXTERN(__imp__sub_82C22838);
extern "C" REX_FUNC(sub_82C22838) {  // the movie player writes states itself
  __imp__sub_82C22838(ctx, base);
  StateChanged();
}
#endif
