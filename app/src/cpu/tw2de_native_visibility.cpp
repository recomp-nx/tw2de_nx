// tw2de (2026-12-28): the hooks of tw2de_native_visibility.h.
#include <rex/hook.h>

#include "cpu/tw2de_native_visibility.h"

REX_EXTERN(sub_82EC5158);
REX_EXTERN(sub_82EC3968);

namespace {
struct Game {
  uint8_t *base;
  PPCContext &ctx;
  void Object(uint32_t out, uint32_t object, uint32_t parameter) {
    ctx.r3.u64 = tw2de::visibility::Read(base, out);
    ctx.r4.u64 = object;
    ctx.r5.u64 = parameter;
    sub_82EC5158(ctx, base);
  }
  void Subtree(uint32_t node, uint32_t out, uint32_t parameter) {
    ctx.r3.u64 = node;
    ctx.r4.u64 = out;
    ctx.r5.u64 = parameter;
    sub_82EC3968(ctx, base);
  }
  void Write(uint32_t va, uint32_t v) {
    v = __builtin_bswap32(v);
    std::memcpy(base + va, &v, 4);
    base[va >> 12] = 0;
  }
};
}  // namespace

extern "C" REX_FUNC(sub_82EC3A20) {
  Game h{base, ctx};
  const uint32_t node = ctx.r3.u32, tree = ctx.r4.u32, out = ctx.r5.u32, box = ctx.r6.u32, index = ctx.r7.u32;
  tw2de::visibility::WalkTree(h, node, tree, out, tw2de::visibility::ReadBox(base, box), index);
}
extern "C" REX_FUNC(sub_82EC3DA0) {
  Game h{base, ctx};
  const uint32_t node = ctx.r3.u32, volumes = ctx.r4.u32, count = ctx.r5.u32, out = ctx.r6.u32, box = ctx.r7.u32;
  tw2de::visibility::WalkVolumes(h, node, volumes, count, out, tw2de::visibility::ReadBox(base, box));
}
