// tw2de (2026-12-23): four functions of the game's animation jobs as NEON code (tw2de_native_pose), together 6 % of the
// game's memory-model time in the memtrace recording and 20 to 25 % of each job worker's (threads 3 to 5):
//   sub_82466180  a pose from each bone's local transform (48 bytes: translation, rotation quaternion, scale) to model
//                 space, parent by parent (-1: the bone's own), each then written as a 4x4 matrix;
//   sub_824B0968  one such transform as a 4x4 matrix (the scale on the diagonal only, as the game has it);
//   sub_8272CC38  an array of 4x4 matrices, each times one matrix;
//   sub_8272CE78  the skinning palette: a mesh's bones picked by index, times their inverse bind matrices when given
//                 (then also the mesh's bounding box grown by each bone's sphere), as transposed 3x4 matrices; the
//                 identity for a bone outside the pose.
// The same operations in the same order as the game's code, rounding included, so the same bits (only the payload of a
// NaN can be another one). The temporary pose is on the host's stack, not under r1. A matrix that runs into the next
// 4 KB page marks both pages' store cards (the game's grouped stores mark the first: enough for the renderer, which
// reads a page's card together with the page before's).
//
// Each returns false, with nothing written that the game's code would not write again, for a call it does not take
// (outputs over inputs, unaligned vectors, a parent after its child): the caller then runs the game's code.
// Shared with _claude/native_pose/test_native.cpp (the proof under qemu). FPCR.FZ off, as everywhere in this port
// (switch_flush_mode_fixed).
#pragma once
#include <arm_neon.h>

#include <cstdint>
#include <cstring>

#include <rex/ppc/vmx_fp.h>

namespace tw2de::native_pose {

inline uint32_t LoadU32(const uint8_t *p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return __builtin_bswap32(v);
}
// A guest vector with its element n in lane n, and back.
inline float32x4_t Load4(const uint8_t *p) { return vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(p))); }
inline void Store4(uint8_t *p, float32x4_t v) { vst1q_u8(p, vrev32q_u8(vreinterpretq_u8_f32(v))); }
// Four words as they are in memory, for values only moved.
inline float32x4_t LoadRaw(const uint8_t *p) { return vreinterpretq_f32_u8(vld1q_u8(p)); }
inline void StoreRaw(uint8_t *p, float32x4_t v) { vst1q_u8(p, vreinterpretq_u8_f32(v)); }

// [a, a + na) and [b, b + nb) share no byte, and neither wraps past 4 GB.
inline bool Apart(uint32_t a, uint64_t na, uint32_t b, uint64_t nb) {
  if (a + na > 0x100000000ull || b + nb > 0x100000000ull) return false;
  return a + na <= b || b + nb <= a;
}

// (y, z, x, w) and (z, x, y, w): one table lookup each.
struct Orders {
  uint8x16_t yzxw = {4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15};
  uint8x16_t zxyw = {8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15};
};
inline float32x4_t Pick(float32x4_t v, uint8x16_t order) {
  return vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(v), order));
}

// vmsum3fp128: x, z, then y in double, the sum cut to single toward zero (rex/ppc/vmx_fp.h vmx_dot_sum).
inline float Dot3(float32x4_t a, float32x4_t b) {
  const float64x2_t xy = vmulq_f64(vcvt_f64_f32(vget_low_f32(a)), vcvt_f64_f32(vget_low_f32(b)));
  const double z = double(vgetq_lane_f32(a, 2)) * double(vgetq_lane_f32(b, 2));
  return rex::ppc::vmx_dot_sum((vgetq_lane_f64(xy, 0) + z) + vgetq_lane_f64(xy, 1));
}

// A bone's transform: translation, quaternion (x, y, z, w), scale.
struct Bone {
  float32x4_t t, q, s;
};

// sub_824B0968's matrix of it, at out (64 bytes, any alignment). raw_t: the translation's words as in guest memory.
inline void WriteMatrix(uint8_t *out, float32x4_t q, float32x4_t s, float32x4_t raw_t) {
  const float32x4_t q2 = vaddq_f32(q, q);                                       // the game's times 2.0
  const float32x4_t sq = vmulq_f32(q, q2);                                      // xx, yy, zz
  const float32x4_t xxy = vzip1q_f32(q, q);                                     // x, x, y, y
  const float32x4_t yzz = vextq_f32(vdupq_laneq_f32(q2, 1), vdupq_laneq_f32(q2, 2), 3);  // 2y, 2z, 2z, 2z
  const float32x4_t p = vmulq_f32(xxy, yzz);                                    // xy, xz, yz
  const float32x4_t w = vmulq_laneq_f32(q2, q, 3);                              // wx, wy, wz
  const float32x4_t w_rev = vrev64q_f32(w), wr = vextq_f32(w_rev, w_rev, 3);         // wz, wy, wx
  const float32x4_t sum = vaddq_f32(wr, p);                                     // wz + xy, wy + xz, wx + yz
  const float32x4_t dif = vsubq_f32(p, wr);                                     // xy - wz, xz - wy, yz - wx
  const float32x4_t zzy = vextq_f32(vdupq_laneq_f32(sq, 2), vdupq_laneq_f32(sq, 1), 2);  // zz, zz, yy, yy
  const float32x4_t yxx = vextq_f32(vdupq_laneq_f32(sq, 1), vdupq_laneq_f32(sq, 0), 3);  // yy, xx, xx, xx
  const float32x4_t zero = vdupq_n_f32(0.0f);
  float32x4_t d = vmulq_f32(vsubq_f32(vdupq_n_f32(1.0f), vaddq_f32(zzy, yxx)), s);
  d = vcopyq_laneq_f32(d, 3, zero, 3);
  float32x4_t r0 = vcopyq_laneq_f32(vcopyq_laneq_f32(d, 1, sum, 0), 2, dif, 1);
  float32x4_t r1 = vcopyq_laneq_f32(vcopyq_laneq_f32(d, 0, dif, 0), 2, sum, 2);
  float32x4_t r2 = vcopyq_laneq_f32(vcopyq_laneq_f32(d, 0, sum, 1), 1, dif, 2);
  Store4(out, r0);
  Store4(out + 16, r1);
  Store4(out + 32, r2);
  StoreRaw(out + 48, vreinterpretq_f32_u32(vsetq_lane_u32(0x0000803Fu, vreinterpretq_u32_f32(raw_t), 3)));  // 1.0
}

// sub_824B0968: r3 the transform, r4 the matrix.
template <typename Ctx, typename Mark>
inline bool TransformToMatrix(const Ctx &ctx, uint8_t *base, Mark mark) {
  const uint32_t in = ctx.r3.u32, out = ctx.r4.u32;
  if (!Apart(in, 48, out, 64)) return false;
  const uint8_t *p = base + in;
  WriteMatrix(base + out, Load4(p + 16), Load4(p + 32), LoadRaw(p));
  mark(out, 64);
  return true;
}

// sub_82466180: r3 {local transforms, -, count}, r4 the skeleton's holder (+76: the skeleton: +4 parents, +16 their
// number), r5 {matrices, count}.
template <typename Ctx, typename Mark>
inline bool PoseToModel(const Ctx &ctx, uint8_t *base, Mark mark) {
  const uint32_t pose = ctx.r3.u32, holder = ctx.r4.u32, dest = ctx.r5.u32;
  if (!holder) return true;
  const uint32_t skeleton = LoadU32(base + holder + 76);
  if (!skeleton) return true;
  uint32_t n = LoadU32(base + dest + 4);
  if (n != LoadU32(base + pose + 8) || n >= 512) return true;
  const uint32_t bones = LoadU32(base + skeleton + 16);
  if (n > bones) n = bones;
  if (!n) return true;
  const uint32_t locals = LoadU32(base + pose) & ~15u, parents = LoadU32(base + skeleton + 4), out = LoadU32(base + dest);
  const uint64_t size = uint64_t(n) * 64;
  if ((ctx.r1.u32 & 15) || !Apart(out, size, locals, uint64_t(n) * 48) || !Apart(out, size, parents, uint64_t(n) * 2) ||
      !Apart(out, size, pose, 12) || !Apart(out, size, dest, 8) || !Apart(out, size, skeleton, 20))
    return false;
  Bone model[512];
  const Orders o;
  const float32x4_t minus_half = vdupq_n_f32(-0.5f);
  const uint8_t *in = base + locals, *up = base + parents;
  uint8_t *to = base + out;
  for (uint32_t i = 0; i < n; ++i, in += 48, to += 64) {
    uint16_t raw;
    std::memcpy(&raw, up + 2 * i, 2);
    const int32_t parent = int16_t(__builtin_bswap16(raw));
    Bone &b = model[i];
    b.t = Load4(in);
    b.q = Load4(in + 16);
    b.s = Load4(in + 32);
    if (parent != -1) {
      if (uint32_t(parent) >= i) return false;  // the game's code would read what its stack had there
      const Bone &a = model[parent];
      const float32x4_t q = a.q, q_yzx = Pick(q, o.yzxw), q_zxy = Pick(q, o.zxyw);
      const float32x4_t t = b.t, p = b.q;
      // the translation turned: 2 (t (w w - 1/2) + q (q . t) + w (q x t)), then the parent's added
      const float32x4_t cross_t =
          vsubq_f32(vmulq_f32(q_yzx, Pick(t, o.zxyw)), vmulq_f32(q_zxy, Pick(t, o.yzxw)));
      const float32x4_t ww = vdupq_laneq_f32(q, 3);
      float32x4_t r = vmulq_f32(t, vfmaq_f32(minus_half, ww, ww));
      r = vfmaq_n_f32(r, q, Dot3(q, t));
      r = vfmaq_f32(r, ww, cross_t);
      b.t = vaddq_f32(a.t, vaddq_f32(r, r));
      // the quaternions' product
      const float32x4_t cross_q =
          vsubq_f32(vmulq_f32(q_yzx, Pick(p, o.zxyw)), vmulq_f32(q_zxy, Pick(p, o.yzxw)));
      const float32x4_t real = vsubq_f32(vmulq_f32(q, p), vdupq_n_f32(Dot3(q, p)));
      float32x4_t v = vfmaq_f32(cross_q, p, ww);
      v = vfmaq_laneq_f32(v, q, p, 3);
      b.q = vcopyq_laneq_f32(v, 3, real, 3);
      b.s = vmulq_f32(a.s, b.s);
    }
    WriteMatrix(to, b.q, b.s, vreinterpretq_f32_u8(vrev32q_u8(vreinterpretq_u8_f32(b.t))));
  }
  mark(out, uint32_t(size));
  return true;
}

struct Matrix {
  float32x4_t r[4];
};
inline Matrix LoadMatrix(const uint8_t *p) { return {Load4(p), Load4(p + 16), Load4(p + 32), Load4(p + 48)}; }
// row a of m * n without n's last row
inline float32x4_t Turn(float32x4_t a, const Matrix &n) {
  return vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(n.r[0], a, 0), n.r[1], a, 1), n.r[2], a, 2);
}

// sub_8272CC38: r3 matrices in, r4 out, r5 how many, r6 the matrix they are multiplied by.
template <typename Ctx, typename Mark>
inline bool MatrixArray(const Ctx &ctx, uint8_t *base, Mark mark) {
  const uint32_t in = ctx.r3.u32, out = ctx.r4.u32, count = ctx.r5.u32, by = ctx.r6.u32;
  if (!count) return true;
  const uint64_t size = uint64_t(count) * 64;
  if (((in | out | by) & 15) || (in != out && !Apart(in, size, out, size)) || !Apart(by, 64, out, size)) return false;
  const Matrix n = LoadMatrix(base + by);
  const uint8_t *p = base + in;
  uint8_t *q = base + out;
  for (uint32_t i = 0; i < count; ++i, p += 64, q += 64) {
    const Matrix m = LoadMatrix(p);
    Store4(q, Turn(m.r[0], n));
    Store4(q + 16, Turn(m.r[1], n));
    Store4(q + 32, Turn(m.r[2], n));
    Store4(q + 48, vaddq_f32(Turn(m.r[3], n), n.r[3]));
  }
  mark(out, uint32_t(size));
  return true;
}

// The first three columns of four rows, as three rows.
inline void Columns(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d, float32x4_t *x) {
  const float32x4_t ac0 = vzip1q_f32(a, c), ac1 = vzip2q_f32(a, c), bd0 = vzip1q_f32(b, d), bd1 = vzip2q_f32(b, d);
  x[0] = vzip1q_f32(ac0, bd0);
  x[1] = vzip2q_f32(ac0, bd0);
  x[2] = vzip1q_f32(ac1, bd1);
}

// sub_8272CE78: r3 the mesh's bone numbers, r4 how many, r5 their inverse bind matrices (0: none; 80 bytes each: the
// matrix, a sphere's radius), r6 the palette, r7 the bounding box (minimum, maximum), r8 {the pose's matrices, count}.
template <typename Ctx, typename Mark>
inline bool SkinningPalette(const Ctx &ctx, uint8_t *base, Mark mark) {
  const uint32_t picks = ctx.r3.u32, n = ctx.r4.u32, bind = ctx.r5.u32, out = ctx.r6.u32, box = ctx.r7.u32,
                 pose = ctx.r8.u32;
  if (!n) return true;
  const uint32_t from = LoadU32(base + pose), bones = LoadU32(base + pose + 4);
  const uint64_t size = uint64_t(n) * 48;
  if (n > 0xFFFF || bones > 0xFFFF || !Apart(out, size, picks, uint64_t(n) * 4) || !Apart(out, size, pose, 8) ||
      !Apart(out, size, from & ~15u, uint64_t(bones) * 64 + 16))
    return false;
  static const uint32_t kIdentity[12] = {0x803F, 0, 0, 0, 0, 0x803F, 0, 0, 0, 0, 0x803F, 0};  // 1.0 in guest order
  const float32x4_t id0 = vreinterpretq_f32_u32(vld1q_u32(kIdentity)),
                    id1 = vreinterpretq_f32_u32(vld1q_u32(kIdentity + 4)),
                    id2 = vreinterpretq_f32_u32(vld1q_u32(kIdentity + 8));
  uint8_t *q = base + out;
  if (!bind) {
    for (uint32_t i = 0; i < n; ++i, q += 48) {
      const uint32_t k = LoadU32(base + picks + 4 * i);
      float32x4_t x[3] = {id0, id1, id2};
      if (k < bones) {
        const uint8_t *m = base + from + k * 64;
        Columns(LoadRaw(m), LoadRaw(m + 16), LoadRaw(m + 32), LoadRaw(m + 48), x);
      }
      StoreRaw(q, x[0]);
      StoreRaw(q + 16, x[1]);
      StoreRaw(q + 32, x[2]);
    }
    mark(out, uint32_t(size));
    return true;
  }
  if (((bind | from | box) & 15) || !Apart(out, size, bind, uint64_t(n) * 80) || !Apart(out, size, box, 32) ||
      !Apart(box, 32, bind, uint64_t(n) * 80) || !Apart(box, 32, picks, uint64_t(n) * 4) || !Apart(box, 32, pose, 8) ||
      !Apart(box, 32, from, uint64_t(bones) * 64))
    return false;
  float32x4_t low = Load4(base + box), high = Load4(base + box + 16);
  bool grown = false;
  const uint8_t *b = base + bind;
  for (uint32_t i = 0; i < n; ++i, q += 48, b += 80) {
    const uint32_t k = LoadU32(base + picks + 4 * i);
    if (k == 0 || k >= bones) {  // (bone 0 too, only here: as the game has it)
      StoreRaw(q, id0);
      StoreRaw(q + 16, id1);
      StoreRaw(q + 32, id2);
      continue;
    }
    const Matrix m = LoadMatrix(b), w = LoadMatrix(base + from + k * 64);
    float radius;
    const uint32_t bits = LoadU32(b + 64);
    std::memcpy(&radius, &bits, 4);
    const float32x4_t r = vsetq_lane_f32(0.0f, vdupq_n_f32(radius), 3);
    const float32x4_t less = vsubq_f32(w.r[3], r), more = vaddq_f32(w.r[3], r);
    low = vminq_f32(vminq_f32(low, less), more);
    high = vmaxq_f32(vmaxq_f32(high, less), more);
    grown = true;
    float32x4_t x[3];
    Columns(Turn(m.r[0], w), Turn(m.r[1], w), Turn(m.r[2], w), vaddq_f32(Turn(m.r[3], w), w.r[3]), x);
    Store4(q, x[0]);
    Store4(q + 16, x[1]);
    Store4(q + 32, x[2]);
  }
  mark(out, uint32_t(size));
  if (grown) {
    Store4(base + box, low);
    Store4(base + box + 16, high);
    mark(box, 32);
  }
  return true;
}

}  // namespace tw2de::native_pose
