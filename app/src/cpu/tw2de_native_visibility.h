// tw2de (2026-12-28): the scene renderer's two visibility walks (82EC3A20, 82EC3DA0: 3.7 of the drawing thread's 39 ms at the gallows) as native code. Both go
// through the scene's tree: a node (48 bytes) has a chain of objects at + 36 (next at + 120, their boxes' corners at + 16 and + 32) and eight children at
// + 32. The same answers in the same order (_claude/d3d_1228/test/vis.cpp); what is gained: the next object is asked for while the one before is tested (the
// game does too, but its dcbt are only comments in the generated code), nothing goes through the guest's registers and stack.
// 'H': the game's memory and the calls out: base, Object(out, object, parameter) = 82EC5158, Subtree(node, out, parameter) = 82EC3968.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tw2de::visibility {

inline uint32_t Read(const uint8_t *base, uint32_t va) {
  uint32_t v;
  std::memcpy(&v, base + va, 4);
  return __builtin_bswap32(v);
}
inline float ReadF(const uint8_t *base, uint32_t va) {
  const uint32_t v = Read(base, va);
  float f;
  std::memcpy(&f, &v, 4);
  return f;
}
struct Corners { alignas(16) float low[4], high[4]; };
inline void Load4(float *to, const uint8_t *base, uint32_t va) {
#if defined(__aarch64__)
  vst1q_f32(to, vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(base + (va & ~15u)))));
#else
  for (uint32_t i = 0; i < 4; i++) to[i] = ReadF(base, (va & ~15u) + i * 4);
#endif
}

// A box against a plane: bit 0 its far corner is not behind (dot >= 0), bit 1 its near corner is behind (dot < 0). The console's dot product (double, cut to
// single toward zero, below 2^-126 zero, from 2^128 on NaN): so 'behind' begins at -2^-126, and a NaN is neither.
inline uint32_t Side(const Corners &c, const uint8_t *base, uint32_t plane) {
  constexpr double kSmall = 0x1p-126, kLarge = 0x1p128;
  double far, near;
#if defined(__aarch64__)
  const float32x4_t p = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(base + (plane & ~15u))));
  const float32x4_t low = vld1q_f32(c.low), high = vld1q_f32(c.high);
  const uint32x4_t minus = vcltzq_f32(p);
  const float32x4_t f = vbslq_f32(minus, low, high), n = vbslq_f32(minus, high, low);
  const float64x2_t p0 = vcvt_f64_f32(vget_low_f32(p)), p1 = vcvt_high_f64_f32(p);
  const auto dot = [&](float32x4_t v) {
    return vaddvq_f64(vaddq_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(v)), p0), vmulq_f64(vcvt_high_f64_f32(v), p1)));
  };
  far = dot(f), near = dot(n);
#else
  float p[4];
  Load4(p, base, plane);
  double f[4], n[4];
  for (int i = 0; i < 4; i++) {
    f[i] = double(p[i] < 0 ? c.low[i] : c.high[i]) * p[i];
    n[i] = double(p[i] < 0 ? c.high[i] : c.low[i]) * p[i];
  }
  far = (f[0] + f[2]) + (f[1] + f[3]), near = (n[0] + n[2]) + (n[1] + n[3]);
#endif
  return uint32_t(far > -kSmall && far < kLarge) | uint32_t(near <= -kSmall && near > -kLarge) << 1;
}

struct Box { float x, y, z, w, half; };  // a node's: its centre (w: 1), half its side
inline Box ReadBox(const uint8_t *base, uint32_t va) {
  return {ReadF(base, va), ReadF(base, va + 4), ReadF(base, va + 8), ReadF(base, va + 12), ReadF(base, va + 16)};
}
inline Box Child(const Box &b, uint32_t i) {
  const float h = b.half * 0.5f;
  return {std::fma(i & 1 ? 1.0f : -1.0f, h, b.x), std::fma(i & 2 ? 1.0f : -1.0f, h, b.y), std::fma(i & 4 ? 1.0f : -1.0f, h, b.z), 1.0f, h};
}
// The next object of a chain into the cache: its box and its own next.
inline void Ahead(const uint8_t *base, uint32_t object) {
  if (!object) return;
  __builtin_prefetch(base + object);
  __builtin_prefetch(base + object + 64);
}

// 82EC3A20: against a tree of planes (tree + 20: its nodes, 32 bytes: the plane, at + 16 the sum of its |x| |y| |z| for a cube, at + 20 the node in front, at + 24
// the one behind; 0: none).
// Whether any part of the box ends in front of a plane with nothing in front of it.
template <typename H> inline bool InTree(H &h, uint32_t planes, uint32_t index, const Corners &c) {
  uint32_t stack[512];
  uint32_t n = 0;
  uint32_t at = index;
  for (;;) {
    const uint32_t node = planes + at * 32;
    const uint32_t side = Side(c, h.base, node);
    uint32_t next = 0;
    if (side & 2)
      if (const uint32_t behind = Read(h.base, node + 24)) next = behind;
    if (side & 1) {
      const uint32_t front = Read(h.base, node + 20);
      if (!front) return true;
      if (next && n < 512) stack[n++] = next;
      next = front;
    }
    if (next) {
      at = next;
    } else {
      if (!n) return false;
      at = stack[--n];
    }
  }
}
template <typename H> void WalkTree(H &h, uint32_t node, uint32_t tree, uint32_t out, const Box &box, uint32_t index) {
  uint8_t *const base = h.base;
  const uint32_t planes = Read(base, tree + 20);
  for (;;) {
    const uint32_t p = planes + index * 32;
    const float x = ReadF(base, p), y = ReadF(base, p + 4), z = ReadF(base, p + 8), w = ReadF(base, p + 12);
    const float d = std::fma(x, box.x, std::fma(y, box.y, std::fma(w, box.w, z * box.z)));
    const float r = ReadF(base, p + 16) * box.half;
    uint32_t next;
    if (d - r > 0.0f) {
      next = Read(base, p + 20);
      if (!next) return h.Subtree(node, out, 0);
    } else if (r + d < 0.0f) {
      next = Read(base, p + 24);
      if (!next) return;
    } else {
      break;
    }
    index = next;
  }
  for (uint32_t object = Read(base, node + 36); object;) {
    const uint32_t next = Read(base, object + 120);
    Ahead(base, next);
    Corners c;
    Load4(c.low, base, object + 16);
    Load4(c.high, base, object + 32);
    if (InTree(h, planes, index, c)) h.Object(out, object, 0);
    object = Read(base, object + 120);
  }
  const uint32_t children = Read(base, node + 32);
  if (!children) return;
  for (uint32_t i = 0; i < 8; i++) {
    Ahead(base, Read(base, children + i * 48 + 36));
    WalkTree(h, children + i * 48, tree, out, Child(box, i), index);
  }
}

// 82EC3DA0: against several volumes at once ('volumes': their planes' address and a mask of the planes no longer to be tested, bit 31: not at all; two words each).
// 0: outside; 1: cut by a plane; 2: inside. 'mask' gets the planes the box is wholly in front of.
template <typename H> inline uint32_t InVolume(H &h, uint32_t planes, uint32_t &mask, const Corners &c) {
  const uint32_t count = Read(h.base, planes + 96);
  uint32_t result = 2;
  for (uint32_t k = 0, bit = 1; k < count; k++, bit <<= 1) {
    if (mask & bit) continue;
    const uint32_t side = Side(c, h.base, planes + k * 16);
    if (side == 2) return 0;
    if (side == 1) mask |= bit;
    else result = 1;
  }
  return result;
}
template <typename H> void WalkVolumes(H &h, uint32_t node, uint32_t volumes, uint32_t count, uint32_t out, const Box &box) {
  uint8_t *const base = h.base;
  for (uint32_t object = Read(base, node + 36); object;) {
    Ahead(base, Read(base, object + 120));
    Corners c;
    Load4(c.low, base, object + 16);
    Load4(c.high, base, object + 32);
    uint32_t in = 0;
    for (uint32_t j = 0; j < count; j++) {
      uint32_t mask = Read(base, volumes + j * 8 + 4);
      in <<= 2;
      if (!(mask >> 31)) in |= InVolume(h, Read(base, volumes + j * 8), mask, c);
    }
    for (uint32_t j = count; j-- > 0; in >>= 2)
      if (!(Read(base, volumes + j * 8 + 4) >> 31) && in & 3) h.Object(out, object, Read(base, Read(base, out + 4) + j * 4));
    object = Read(base, object + 120);
  }
  const uint32_t children = Read(base, node + 32);
  if (!children) return;
  uint32_t kept[3] = {};
  for (uint32_t j = 0; j < 3 && j < count; j++) kept[j] = Read(base, volumes + j * 8 + 4);
  for (uint32_t i = 0; i < 8; i++) {
    const uint32_t child = Read(base, node + 32) + i * 48;
    const Box b = Child(box, i);
    const Corners c = {{b.x - b.half, b.y - b.half, b.z - b.half, 1.0f}, {b.x + b.half, b.y + b.half, b.z + b.half, 1.0f}};
    uint32_t in = 0;
    for (uint32_t j = 0; j < count; j++) {
      uint32_t mask = Read(base, volumes + j * 8 + 4);
      in <<= 2;
      if (mask >> 31) continue;
      in |= InVolume(h, Read(base, volumes + j * 8), mask, c);
      h.Write(volumes + j * 8 + 4, mask);
    }
    bool done = true;
    for (uint32_t j = count; j-- > 0; in >>= 2) {
      const uint32_t at = volumes + j * 8 + 4;
      if (Read(base, at) >> 31) continue;
      if (in & 2) h.Subtree(child, out, Read(base, Read(base, out + 4) + j * 4));
      if (in & 2 || !(in & 1)) h.Write(at, Read(base, at) | 0x80000000u);
      else done = false;
    }
    if (!done) {
      Ahead(base, Read(base, child + 36));
      WalkVolumes(h, child, volumes, count, out, b);
    }
    for (uint32_t j = 0; j < 3 && j < count; j++) h.Write(volumes + j * 8 + 4, kept[j]);
  }
}

}  // namespace tw2de::visibility
