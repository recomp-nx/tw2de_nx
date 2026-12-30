// tw2de (2026-12-23): five functions of FMOD's mixer as NEON code (tw2de_native_mix), together 27 % of the audio
// thread's memory-model time in the memtrace recording:
//   sub_8295EA60  the resampler, for 16-bit samples of 1 and 2 channels (the other formats stay the game's);
//   sub_82917380  the low-pass filter (two one-pole stages a channel), for 2, 6 and 8 channels all switched on;
// and three gain loops. Each of these adds an input times fixed gains to a 6-channel output, r5 frames:
//   sub_8297DEF0  6 channels in, channel by channel: out[c] += in[c] * gain[c];
//   sub_8297DB28  1 channel in: out[c] += in * gain[c];
//   sub_8297DCE8  2 channels in: out[c] += left * gain_left[c] + right * gain_right[c].
// The game's vector loops take 4 (2 for the last) frames a pass with fused multiply-adds, and the frames left over one
// sample at a time (fused in double, then rounded to single): the same here, so the same bits (a NaN's payload aside).
// In the first two the gains are 12 values the vector loop runs through in order (the caller repeats the 6).
// Each returns false, with nothing written, for a call it does not take (vectors not on 16 bytes, the output over the
// input or the gains): the caller then runs the game's code. Shared with _claude/native_pose/test_native.cpp (the proof
// under qemu). FPCR.FZ off, as everywhere in this port (switch_flush_mode_fixed).
#pragma once
#include "tw2de_native_pose.h"

namespace tw2de::native_mix {
using native_pose::Apart;
using native_pose::Load4;
using native_pose::LoadU32;
using native_pose::Store4;

inline float LoadF32(const uint8_t *p) {
  const uint32_t v = LoadU32(p);
  float f;
  std::memcpy(&f, &v, 4);
  return f;
}
inline void StoreF32(uint8_t *p, float f) {
  uint32_t v;
  std::memcpy(&v, &f, 4);
  v = __builtin_bswap32(v);
  std::memcpy(p, &v, 4);
}
inline float Fmadds(float a, float b, float c) { return float(__builtin_fma(double(a), double(b), double(c))); }

struct Call {
  uint32_t in, out, frames;
};
template <typename Ctx>
inline bool Take(const Ctx &ctx, uint32_t channels, bool in_place, Call &c) {
  c.in = ctx.r3.u32;
  c.out = ctx.r4.u32;
  c.frames = ctx.r5.u32;
  const uint64_t ni = uint64_t(c.frames) * 4 * channels, no = uint64_t(c.frames) * 24;
  return !((c.in | c.out) & 15) && ((in_place && c.in == c.out) || Apart(c.in, ni, c.out, no)) &&
         Apart(ctx.r6.u32, 16, c.out, no) && Apart(ctx.r7.u32, 16, c.out, no) && Apart(ctx.r8.u32, 16, c.out, no);
}

// sub_8297DEF0: r3 in, r4 out, r5 frames, r6 / r7 / r8 the gains 0-3 / 4-7 / 8-11.
template <typename Ctx, typename Mark>
inline bool SixToSix(const Ctx &ctx, uint8_t *base, Mark mark) {
  Call c;
  if (!Take(ctx, 6, true, c)) return false;
  if (!c.frames) return true;
  const uint8_t *in = base + c.in;
  uint8_t *out = base + c.out;
  const float32x4_t g0 = Load4(base + ctx.r6.u32), g1 = Load4(base + ctx.r7.u32), g2 = Load4(base + ctx.r8.u32);
  for (uint32_t k = c.frames / 4; k; --k, in += 96, out += 96) {
    const float32x4_t a = vfmaq_f32(Load4(out), Load4(in), g0), b = vfmaq_f32(Load4(out + 16), Load4(in + 16), g1),
                      d = vfmaq_f32(Load4(out + 32), Load4(in + 32), g2),
                      e = vfmaq_f32(Load4(out + 48), Load4(in + 48), g0),
                      f = vfmaq_f32(Load4(out + 64), Load4(in + 64), g1),
                      h = vfmaq_f32(Load4(out + 80), Load4(in + 80), g2);
    Store4(out, a); Store4(out + 16, b); Store4(out + 32, d); Store4(out + 48, e); Store4(out + 64, f); Store4(out + 80, h);
  }
  float g[8];
  vst1q_f32(g, g0);
  vst1q_f32(g + 4, g1);
  for (uint32_t k = c.frames & 3; k; --k, in += 24, out += 24)
    for (uint32_t i = 0; i < 6; ++i) StoreF32(out + 4 * i, Fmadds(LoadF32(in + 4 * i), g[i], LoadF32(out + 4 * i)));
  mark(c.out, c.frames * 24);
  return true;
}

// sub_8297DB28: the same registers.
template <typename Ctx, typename Mark>
inline bool OneToSix(const Ctx &ctx, uint8_t *base, Mark mark) {
  Call c;
  if (!Take(ctx, 1, false, c)) return false;
  if (!c.frames) return true;
  const uint8_t *in = base + c.in;
  uint8_t *out = base + c.out;
  const float32x4_t g0 = Load4(base + ctx.r6.u32), g1 = Load4(base + ctx.r7.u32), g2 = Load4(base + ctx.r8.u32);
  for (uint32_t k = c.frames / 4; k; --k, in += 16, out += 96) {
    const float32x4_t x = Load4(in);
    const float32x4_t a = vfmaq_laneq_f32(Load4(out), g0, x, 0), b = vfmaq_f32(Load4(out + 16), vzip1q_f32(x, x), g1),
                      d = vfmaq_laneq_f32(Load4(out + 32), g2, x, 1),
                      e = vfmaq_laneq_f32(Load4(out + 48), g0, x, 2),
                      f = vfmaq_f32(Load4(out + 64), vzip2q_f32(x, x), g1),
                      h = vfmaq_laneq_f32(Load4(out + 80), g2, x, 3);
    Store4(out, a); Store4(out + 16, b); Store4(out + 32, d); Store4(out + 48, e); Store4(out + 64, f); Store4(out + 80, h);
  }
  float g[8];
  vst1q_f32(g, g0);
  vst1q_f32(g + 4, g1);
  for (uint32_t k = c.frames & 3; k; --k, in += 4, out += 24)
    for (uint32_t i = 0; i < 6; ++i) StoreF32(out + 4 * i, Fmadds(LoadF32(in), g[i], LoadF32(out + 4 * i)));
  mark(c.out, c.frames * 24);
  return true;
}

// sub_8297DCE8: r3 in, r4 out, r5 frames, r6 / r8 the left channel's gains 0-3 / 4-5, r7 / r9 the right one's.
template <typename Ctx, typename Mark>
inline bool TwoToSix(const Ctx &ctx, uint8_t *base, Mark mark) {
  Call c;
  if (!Take(ctx, 2, false, c) || !Apart(ctx.r9.u32, 16, c.out, uint64_t(c.frames) * 24) ||
      ((ctx.r6.u32 | ctx.r7.u32 | ctx.r8.u32 | ctx.r9.u32) & 15))
    return false;
  if (!c.frames) return true;
  const uint8_t *in = base + c.in;
  uint8_t *out = base + c.out;
  const float32x4_t l0 = Load4(base + ctx.r6.u32), r0 = Load4(base + ctx.r7.u32), l1 = Load4(base + ctx.r8.u32),
                    r1 = Load4(base + ctx.r9.u32);
  const float32x4_t l2 = vextq_f32(l0, l1, 2), r2 = vextq_f32(r0, r1, 2);  // gains 2, 3, then 4, 5
  for (uint32_t k = c.frames / 2; k; --k, in += 16, out += 48) {
    const float32x4_t x = Load4(in);  // left, right, left, right
    // out 4-7: the first frame's channels 4 and 5, the second's 0 and 1 (the gains as the caller lays them out)
    const float32x4_t left = vtrn1q_f32(x, x), right = vtrn2q_f32(x, x);  // l l l' l', r r r' r'
    const float32x4_t a = vfmaq_laneq_f32(vfmaq_laneq_f32(Load4(out), l0, x, 0), r0, x, 1),
                      b = vfmaq_f32(vfmaq_f32(Load4(out + 16), left, l1), right, r1),
                      d = vfmaq_laneq_f32(vfmaq_laneq_f32(Load4(out + 32), l2, x, 2), r2, x, 3);
    Store4(out, a); Store4(out + 16, b); Store4(out + 32, d);
  }
  if (c.frames & 1) {
    float gl[8], gr[8];
    vst1q_f32(gl, l0); vst1q_f32(gl + 4, l1); vst1q_f32(gr, r0); vst1q_f32(gr + 4, r1);
    const float l = LoadF32(in), r = LoadF32(in + 4);
    for (uint32_t i = 0; i < 6; ++i) StoreF32(out + 4 * i, Fmadds(r, gr[i], Fmadds(l, gl[i], LoadF32(out + 4 * i))));
  }
  mark(c.out, c.frames * 24);
  return true;
}

inline uint64_t LoadU64(const uint8_t *p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return __builtin_bswap64(v);
}
inline void StoreU64(uint8_t *p, uint64_t v) {
  v = __builtin_bswap64(v);
  std::memcpy(p, &v, 8);
}

// sub_8295EA60: r3 out (floats), r4 frames, r5 the samples, r6 their format (2: 16-bit), r7 the position (32.32), r8 its
// step, r9 channels. out = here * (1 - f) + next * f, f the position's fraction; the position moves on by a step a
// frame. The game's vector loops start at an output on 16 (1 channel) or 32 bytes (2) and leave up to 7 or 3 frames;
// those and the ones before go through its scalar code (the multiply-add rounded once more, from double).
template <typename Ctx, typename Mark>
inline bool Resample(const Ctx &ctx, uint8_t *base, Mark mark) {
  const uint32_t out = ctx.r3.u32, frames = ctx.r4.u32, src = ctx.r5.u32, where = ctx.r7.u32, by = ctx.r8.u32,
                 channels = ctx.r9.u32;
  if (ctx.r6.u32 != 2 || (channels != 1 && channels != 2) || frames > 0xFFFFF) return false;
  if (!frames) return true;
  const uint32_t frame = 4 * channels, line = channels == 1 ? 16 : 32;
  uint64_t pos = LoadU64(base + where);
  const uint64_t step = LoadU64(base + by);
  // positions that stay in order and far from the ends of what an address can hold
  if ((out & (frame - 1)) || step >> 40 || pos >> 60) return false;
  const uint64_t last = (pos + step * (frames - 1)) >> 32, size = uint64_t(frames) * frame;
  const uint64_t first_at = uint64_t(src) + (pos >> 32) * 2 * channels, end_at = uint64_t(src) + (last + 2) * 2 * channels;
  if (end_at > 0x100000000ull || !Apart(uint32_t(first_at), end_at - first_at, out, size) || !Apart(where, 8, out, size) ||
      !Apart(by, 8, out, size) || !Apart(by, 8, where, 8))
    return false;
  const uint8_t *in = base + src;
  uint8_t *to = base + out;
  uint32_t left = frames;
  auto single = [&](uint32_t n) {
    for (; n; --n, pos += step) {
      const uint8_t *p = in + (pos >> 32) * 2 * channels;
      const float f = float(uint32_t(pos)) * 0x1p-32f, g = 1.0f - f;
      for (uint32_t c = 0; c < channels; ++c, p += 2, to += 4) {
        uint16_t a, b;
        std::memcpy(&a, p, 2);
        std::memcpy(&b, p + 2 * channels, 2);
        const float here = float(int16_t(__builtin_bswap16(a))) * 0x1p-15f,
                    next = float(int16_t(__builtin_bswap16(b))) * 0x1p-15f;
        // (which of the two products is the fused one: the left of two channels has the other)
        StoreF32(to, channels == 2 && c == 0 ? Fmadds(next, f, here * g) : Fmadds(here, g, next * f));
      }
    }
  };
  uint32_t head = ((0u - out) & (line - 1)) / frame;
  if (head > left) head = left;
  single(head);
  left -= head;
  const float32x4_t one = vdupq_n_f32(1.0f);
  if (channels == 1) {
    const uint64x2_t two = vdupq_n_u64(step * 2), four = vdupq_n_u64(step * 4);
    uint64x2_t at0 = vcombine_u64(vcreate_u64(pos), vcreate_u64(pos + step)), at1 = vaddq_u64(at0, two);
    for (uint32_t k = left / 8 * 2; k; --k, to += 16) {
      // each lane: the sample here and the next one, 16 bits each
      uint32x4_t v = vdupq_n_u32(0);
      v = vld1q_lane_u32(reinterpret_cast<const uint32_t *>(in + (pos >> 32) * 2), v, 0);
      pos += step;
      v = vld1q_lane_u32(reinterpret_cast<const uint32_t *>(in + (pos >> 32) * 2), v, 1);
      pos += step;
      v = vld1q_lane_u32(reinterpret_cast<const uint32_t *>(in + (pos >> 32) * 2), v, 2);
      pos += step;
      v = vld1q_lane_u32(reinterpret_cast<const uint32_t *>(in + (pos >> 32) * 2), v, 3);
      pos += step;
      const int32x4_t pair = vreinterpretq_s32_u8(vrev16q_u8(vreinterpretq_u8_u32(v)));
      const float32x4_t here = vcvtq_n_f32_s32(vshrq_n_s32(vshlq_n_s32(pair, 16), 16), 15),
                        next = vcvtq_n_f32_s32(vshrq_n_s32(pair, 16), 15);
      const float32x4_t f = vcvtq_n_f32_u32(vuzp1q_u32(vreinterpretq_u32_u64(at0), vreinterpretq_u32_u64(at1)), 32);
      Store4(to, vfmaq_f32(vmulq_f32(next, f), here, vsubq_f32(one, f)));
      at0 = vaddq_u64(at0, four);
      at1 = vaddq_u64(at1, four);
    }
    left &= 7;
  } else {
    const uint64x2_t two = vdupq_n_u64(step * 2);
    uint64x2_t at = vcombine_u64(vcreate_u64(pos), vcreate_u64(pos + step));
    for (uint32_t k = left / 4 * 2; k; --k, to += 16) {
      // each half: left and right here, left and right next
      const uint8_t *p = in + (pos >> 32) * 4;
      pos += step;
      const uint8_t *q = in + (pos >> 32) * 4;
      pos += step;
      const int32x4_t v = vreinterpretq_s32_u8(vrev16q_u8(vcombine_u8(vld1_u8(p), vld1_u8(q))));
      const float32x4_t here = vcvtq_n_f32_s32(vmovl_s16(vreinterpret_s16_s32(vget_low_s32(vuzp1q_s32(v, v)))), 15),
                        next = vcvtq_n_f32_s32(vmovl_s16(vreinterpret_s16_s32(vget_low_s32(vuzp2q_s32(v, v)))), 15);
      const uint32x4_t low = vreinterpretq_u32_u64(at);
      const float32x4_t f = vcvtq_n_f32_u32(vtrn1q_u32(low, low), 32);
      Store4(to, vfmaq_f32(vmulq_f32(next, f), here, vsubq_f32(one, f)));
      at = vaddq_u64(at, two);
    }
    left &= 3;
  }
  single(left);
  StoreU64(base + where, pos);
  mark(where, 8);
  mark(out, uint32_t(size));
  return true;
}

inline float32x2_t Load2(const uint8_t *p) { return vreinterpret_f32_u8(vrev32_u8(vld1_u8(p))); }
inline void Store2(uint8_t *p, float32x2_t v) { vst1_u8(p, vrev32_u8(vreinterpret_u8_f32(v))); }
// fmadds in two lanes: fused in double, then to single, as the game's scalar code is compiled.
inline float32x2_t Fmadds2(float32x2_t a, float64x2_t k, float32x2_t c) {
  return vcvt_f32_f64(vfmaq_f64(vcvt_f64_f32(c), vcvt_f64_f32(a), k));
}

// Frames of 2 * kPairs channels through the filter. state: a channel's two stages, channel by channel.
template <int kPairs>
inline float LowPass(const uint8_t *in, uint8_t *out, uint32_t frames, uint8_t *state, float gain, float nudge) {
  float32x2_t s[kPairs], t[kPairs];
#pragma GCC unroll 4
  for (int i = 0; i < kPairs; ++i) {
    const float32x2_t a = Load2(state + 16 * i), b = Load2(state + 16 * i + 8);
    s[i] = vzip1_f32(a, b);
    t[i] = vzip2_f32(a, b);
  }
  const float64x2_t k = vdupq_n_f64(double(gain));
  float32x2_t up = vdup_n_f32(nudge);
  for (; frames; --frames, in += 8 * kPairs, out += 8 * kPairs) {
    float32x2_t x[kPairs];
#pragma GCC unroll 4
    for (int i = 0; i < kPairs; ++i) x[i] = vadd_f32(Load2(in + 8 * i), up);
    up = vneg_f32(up);
#pragma GCC unroll 4
    for (int i = 0; i < kPairs; ++i) {
      s[i] = Fmadds2(vsub_f32(x[i], s[i]), k, s[i]);
      t[i] = Fmadds2(vsub_f32(s[i], t[i]), k, t[i]);
      Store2(out + 8 * i, t[i]);
    }
  }
#pragma GCC unroll 4
  for (int i = 0; i < kPairs; ++i) {
    Store2(state + 16 * i, vzip1_f32(s[i], t[i]));
    Store2(state + 16 * i + 8, vzip2_f32(s[i], t[i]));
  }
  return vget_lane_f32(up, 0);
}

// sub_82917380: r3 the filter (+36 the channels switched on, +308 / +312 the cutoff in use / asked for, +316 the
// stages, +444 the gain), r4 in, r5 out, r6 frames, r7 channels; returns 0 in r3. The small number added to every
// sample (against denormals) changes its sign each frame and lives in the game's data.
template <typename Ctx, typename Mark>
inline bool Filter(Ctx &ctx, uint8_t *base, Mark mark) {
  const uint32_t filter = ctx.r3.u32, in = ctx.r4.u32, out = ctx.r5.u32, frames = ctx.r6.u32, channels = ctx.r7.u32;
  constexpr uint32_t kNudge = 0x8355'0000u - 15760u;
  if (!in || (channels != 2 && channels != 6 && channels != 8) || !frames || frames > 0xFFFFF)
    return false;
  const uint8_t *f = base + filter;
  const float gain = LoadF32(f + 444);
  if (!(LoadF32(f + 308) == LoadF32(f + 312)) || gain == 1.0f || gain == 0.0f) return false;  // (set up again; copy; mute)
  const uint32_t all = (1u << channels) - 1;
  if (((uint32_t(f[36]) << 8 | f[37]) & all) != all) return false;
  const uint64_t size = uint64_t(frames) * 4 * channels;
  if ((in != out && !Apart(in, size, out, size)) || !Apart(filter, 448, out, size) || !Apart(kNudge, 4, out, size))
    return false;
  uint8_t *state = base + filter + 316, *nudge = base + kNudge;
  const float was = LoadF32(nudge);
  if (!(__builtin_fabsf(was) >= 0x1p-126f)) return false;  // (0 or a denormal: never seen)
  const float now = channels == 2   ? LowPass<1>(base + in, base + out, frames, state, gain, was)
                    : channels == 6 ? LowPass<3>(base + in, base + out, frames, state, gain, was)
                                    : LowPass<4>(base + in, base + out, frames, state, gain, was);
  StoreF32(nudge, now);
  mark(kNudge, 4);
  mark(out, uint32_t(size));
  mark(filter + 316, 8 * channels);
  ctx.r3.u64 = 0;
  return true;
}

}  // namespace tw2de::native_mix
