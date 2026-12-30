// tw2de (2026-12-29): the hooks of tw2de_native_draw_list.h.
#include <rex/hook.h>

#include "cpu/tw2de_native_draw_list.h"

REX_EXTERN(sub_823C21B0);
REX_EXTERN(sub_82EBE968);
REX_EXTERN(sub_82EBEA60);
REX_EXTERN(sub_823E1EC8);
REX_EXTERN(sub_82ECDE48);
REX_EXTERN(sub_82ECA148);

namespace {
struct Game {
  uint8_t *base;
  PPCContext &ctx;
  void Write(uint32_t va, uint32_t v) {
    v = __builtin_bswap32(v);
    std::memcpy(base + va, &v, 4);
    base[va >> 12] = 0;  // the store card
  }
  void Multiply(uint32_t out, uint32_t a, uint32_t b) {
    ctx.r3.u64 = out, ctx.r4.u64 = a, ctx.r5.u64 = b;
    sub_823C21B0(ctx, base);
  }
  void Pair(bool first, uint32_t out, uint32_t item) {
    ctx.r3.u64 = out, ctx.r4.u64 = item;
    first ? sub_82EBE968(ctx, base) : sub_82EBEA60(ctx, base);
  }
  void Colour(uint32_t out, uint32_t from) {
    ctx.r3.u64 = out, ctx.r4.u64 = from;
    sub_823E1EC8(ctx, base);
  }
  // 82EE34C0: the bones' texture (82ECDE48, by setters that count their changes) and where in it the object's are.
  void Lights(uint32_t from) {
    using namespace tw2de::draw_list;
    const uint32_t engine = Read(base, kEngine);
    ctx.r3.u64 = Read(base, engine + 164);
    sub_82ECDE48(ctx, base);
    Set(base + Read(base, Read(base, engine + 20)), 0, 70, Load(base, from + 32));
  }
  void Draw(uint32_t mesh, uint32_t part) {
    ctx.r3.u64 = mesh, ctx.r4.u64 = part;
    sub_82ECA148(ctx, base);
  }
};
}  // namespace

extern "C" REX_FUNC(sub_82ED20D0) {
  Game h{base, ctx};
  const uint64_t stack = ctx.r1.u64;
  const uint32_t frame = uint32_t(stack) - 592;
  h.Write(frame, uint32_t(stack));  // the back chain
  ctx.r1.u64 = stack - 592;
  tw2de::draw_list::Run(h, {ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r6.u32, ctx.r7.u32, ctx.r8.u32, ctx.r9.u32, frame});
  ctx.r1.u64 = stack;
}
extern "C" REX_FUNC(sub_82ED4940) {
  tw2de::draw_list::SetMatrix(base + tw2de::draw_list::Read(base, ctx.r3.u32), 0, ctx.r4.u32, base, ctx.r5.u32);
}
extern "C" REX_FUNC(sub_82ED4A90) {
  tw2de::draw_list::SetMatrix(base + tw2de::draw_list::Read(base, ctx.r3.u32), 1, ctx.r4.u32, base, ctx.r5.u32);
}
extern "C" REX_FUNC(sub_82EE34C0) {
  Game{base, ctx}.Lights(ctx.r3.u32);
}
