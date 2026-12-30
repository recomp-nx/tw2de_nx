// tw2de (2026-12-28): Direct3D's state setters (the library's 82D08xxx-82D10xxx) as our own code. They work in place: the state's words stay where the
// D3DDevice has them, so what else writes or reads there (the movie player, the tiled scene, the float constants, the renderer) needs nothing told.
// Each does exactly what the game's function does (_claude/d3d_1228/test compares them), but for packets into the console's ring.
#pragma once
#include <bit>
#include <cstdint>
#include <cstring>
#include <initializer_list>

namespace tw2de::native {

// Counts every change of the state a draw's name is made of (render/native_state.inl): a setter that sets what is there already does not count, a mesh's
// buffers do not. What changes it past the setters has to count too (StateChanged: the renderer's records, the tiled scene, once a frame).
// The textures apart (2026-12-29): a bit for each fetch constant, set when its words or its texture change; the name's maker clears those it has looked at.
inline uint32_t g_state_changes = 1;
inline uint32_t g_texture_changes = ~0u;
inline const uint8_t *g_device = nullptr;
inline void StateChanged() {
  ++g_state_changes;
  g_texture_changes = ~0u;
}
inline void WordChanged(const void *at) {
  const uint32_t offset = uint32_t(static_cast<const uint8_t *>(at) - g_device);
  if (offset - 0x480u < 32u * 24u)
    g_texture_changes |= 1u << ((offset - 0x480u) / 24u);
  else if (offset - 0x3278u < 26u * 4u)
    g_texture_changes |= 1u << ((offset - 0x3278u) / 4u);
  else
    ++g_state_changes;
}

// A word as the game keeps it.
struct Word {
  uint32_t raw;
  operator uint32_t() const { return __builtin_bswap32(raw); }
  Word &operator=(uint32_t v) {
    v = __builtin_bswap32(v);
    if (raw != v)
      WordChanged(this);
    raw = v;
    return *this;
  }
  Word &operator=(const Word &o) { return *this = uint32_t(o); }
  Word &operator|=(uint32_t v) { return *this = *this | v; }
  Word &operator&=(uint32_t v) { return *this = *this & v; }
};
struct Mark {
  uint64_t raw;
  Mark &operator|=(uint64_t v) { raw |= __builtin_bswap64(v); return *this; }
  Mark &operator&=(uint64_t v) { raw &= __builtin_bswap64(v); return *this; }
};

struct Record {  // the D3DDevice
  static constexpr uint32_t kFetch = 0x480, kFetchEnd = 0x780, kWords = 0x2780, kWordsEnd = 0x3500;
  uint8_t *const bytes;
  Word *const fetch;              // 32 fetch constants of six words
  Mark *const constant_marks;     // + 0, + 8: float constants, vertex and pixel, a bit for four
  Mark *const marks;              // + 0x10 to + 0x28
  explicit Record(uint8_t *device)
      : bytes(device), fetch(reinterpret_cast<Word *>(device + kFetch)), constant_marks(reinterpret_cast<Mark *>(device)),
        marks(reinterpret_cast<Mark *>(device + 0x10)) {
    g_device = device;
  }
  Word &W(uint32_t offset) { return *reinterpret_cast<Word *>(bytes + offset); }
  uint8_t B(uint32_t offset) const { return bytes[offset]; }
  void SetB(uint32_t offset, uint32_t v) {
    g_state_changes += bytes[offset] != uint8_t(v);
    bytes[offset] = uint8_t(v);
  }
};

inline void Put(Word &w, uint32_t v, uint32_t shift, uint32_t bits) {
  const uint32_t m = ((1u << bits) - 1) << shift;
  w = (w & ~m) | (v << shift & m);
}

// One field of one word: the word, the field's shift and bits, the marks at + 0x10.
#define TW2DE_FIELD_SETTERS(X) \
  X(82D09708, 0x2948, 3, 8, 0x40) X(82D09738, 0x293C, 3, 1, 0x40200) X(82D09E40, 0x2934, 2, 1, 0x800) X(82D09E70, 0x2934, 4, 3, 0x20800) \
  X(82D09EE8, 0x2934, 7, 1, 0x20800) X(82D09F20, 0x2934, 8, 3, 0x800) X(82D09F50, 0x2934, 11, 3, 0x20800) X(82D09F88, 0x2934, 17, 3, 0x20800) \
  X(82D09FC0, 0x2934, 14, 3, 0x800) X(82D09FF0, 0x2934, 20, 3, 0x800) X(82D0A020, 0x2934, 23, 3, 0x20800) X(82D0A058, 0x2934, 29, 3, 0x20800) \
  X(82D0A090, 0x2934, 26, 3, 0x800) X(82D0AC98, 0x2948, 21, 1, 0x40) X(82D0AE00, 0x2FFC, 20, 3, 0x20000) X(82D0AE98, 0x2940, 3, 1, 0x100) \
  X(82D0AEC8, 0x2940, 2, 1, 0x100) X(82D0AEF8, 0x2940, 5, 1, 0x100) X(82D0AF58, 0x2FFC, 23, 7, 0) X(82D0A0C0, 0x2900, 0, 8, 0x10000000) \
  X(82D0A0E0, 0x2900, 8, 8, 0x10000000) X(82D0A100, 0x2900, 16, 8, 0x10000000) X(82D0A120, 0x28FC, 0, 8, 0x20000000) \
  X(82D0A140, 0x28FC, 8, 8, 0x20000000) X(82D0A160, 0x28FC, 16, 8, 0x20000000) X(82D0AF28, 0x2940, 8, 8, 0x100) \
  X(82D096D8, 0x2948, 0, 3, 0x40) X(82D09BF8, 0x293C, 0, 3, 0x200)
#define X(name, offset, shift, bits, marks10) \
  inline void Set_##name(Record &r, uint32_t v) { Put(r.W(offset), v, shift, bits); r.marks[0] |= marks10; }
TW2DE_FIELD_SETTERS(X)
#undef X

inline void Set_82D09D28(Record &r, uint32_t v) { Put(r.W(0x29B8), v, 10, 1); r.marks[2] |= 1ull << 37; }
inline void Set_82D0ACC8(Record &r, uint32_t v) { r.W(0x28D8) = v; r.marks[0] |= 1ull << 38; }
inline void Set_82D08C80(Record &r, uint32_t v) { r.W(0x2FD0) = v; r.marks[0] |= 0x80000; }  // the vertex declaration
// The depth test and the stencil test: kept, and on only with a depth surface (0x3220).
inline void Set_82D09E00(Record &r, uint32_t v) { r.W(0x3014) = v; Put(r.W(0x2934), r.W(0x3220) ? v : 0, 1, 1); r.marks[0] |= 0x20800; }
inline void Set_82D09EA8(Record &r, uint32_t v) { r.W(0x3018) = v; Put(r.W(0x2934), r.W(0x3220) ? v : 0, 0, 1); r.marks[0] |= 0x20800; }
// The colour mask: only with a colour surface (0x3210).
inline void Set_82D0A3A0(Record &r, uint32_t v) { r.W(0x3004) = v; Put(r.W(0x28DC), r.W(0x3210) ? v : 0, 0, 4); r.marks[0] |= 1ull << 37; }
inline void Set_82D09B98(Record &r, uint32_t v) { r.W(0x2904) = std::bit_cast<uint32_t>(float(double(v)) * (1.0f / 255.0f)); r.marks[0] |= 0x8000000; }  // alpha ref
inline void Set_82D0A908(Record &r, uint32_t v) { r.W(0x294C) = v ? 1087 : 1024; Put(r.W(0x2944), v == 0, 16, 1); r.marks[0] |= 0xA0; }
// The depth bias: on for a face where either value of it is not 0.
inline void Set_82D0A2A8(Record &r, uint32_t v) {
  const auto on = [&](uint32_t other) { return uint32_t(std::bit_cast<float>(uint32_t(r.W(other))) != 0.0f || std::bit_cast<float>(v) != 0.0f); };
  Put(r.W(0x2948), on(0x2A50), 11, 1);
  Put(r.W(0x2948), on(0x2A58), 12, 1);
  r.W(0x2A54) = v, r.W(0x2A5C) = v;
  r.marks[2] |= 1ull << 44 | 1ull << 42;
  r.marks[0] |= 0x40;
}
inline void Set_82D0AE30(Record &r, uint32_t v) {
  Put(r.W(0x2FFC), v, 17, 3);
  if (!(r.B(0x2B3F) & 0x20) && (r.W(0x2FFC) & 0xE0000) == 0x40000) r.marks[3] &= ~uint64_t(256);
  else r.marks[3] |= 256;
  r.marks[0] |= 0x100;
}
// High precision blending: four of the first target's formats have another one for it.
inline void Set_82D0A958(Record &r, uint32_t v) {
  r.W(0x3078) = v;
  if (!r.W(0x3210)) return;
  const uint32_t c = r.W(0x2884), f = c >> 16 & 15;
  if ((f != 2 && f != 3 && f != 10 && f != 12) || !((c >> 19 & 1) ^ v)) return;
  const uint32_t x = (((f + 3) << 17) & (~(v - 1) << 16)) | (((f >> 1) - 3) & (v - 1)) << 16;
  r.W(0x2884) = (c & ~0xF0000u) | (x & 0xF0000u);
  r.marks[0] |= 1ull << 56;
}

// Blending: 0x2FF8 the factors as set (colour in the low half, alpha in the high one), 0x2FFC bit 31 on, bit 30 the alpha apart.
inline uint32_t BlendOfColour(uint32_t s) { return (s & 0xFFFF) | (std::rotl((s & 0x1010) | (std::rotl(s, 4) & 0xFFFF0), 12) & 0xFFFF0000u & ~0x10100000u); }
inline void BlendWrite(Record &r) {
  const uint32_t s = r.W(0x2FF8), m = r.W(0x2FFC);
  const uint32_t x = !(m >> 31) ? 0x00010001u : m >> 30 & 1 ? s : BlendOfColour(s);
  for (uint32_t o : {0x2938, 0x2958, 0x295C, 0x2960}) r.W(o) = x;
  r.marks[0] |= 0x407;
}
// (an 'on' that is neither 0 nor 1 counts by its lowest bit in the mode and as a whole for the word, as in the game's code)
inline void BlendMode(Record &r, uint32_t bit, uint32_t v) {
  Put(r.W(0x2FFC), v, bit, 1);
  const uint32_t s = r.W(0x2FF8), m = r.W(0x2FFC);
  const bool on = bit == 31 ? v != 0 : m >> 31, apart = bit == 30 ? v != 0 : m >> 30 & 1;
  for (uint32_t o : {0x2938, 0x2958, 0x295C, 0x2960}) r.W(o) = !on ? 0x00010001u : apart ? s : BlendOfColour(s);
  r.marks[0] |= 0x407;
}
inline void BlendPart(Record &r, uint32_t v, uint32_t shift, uint32_t bits, bool alpha) {
  Put(r.W(0x2FF8), v, shift, bits);
  if (r.W(0x2FFC) >> 31 && (!alpha || r.W(0x2FFC) >> 30 & 1)) BlendWrite(r);
}
inline void Set_82D09770(Record &r, uint32_t v) { BlendMode(r, 31, v); }
inline void Set_82D09B00(Record &r, uint32_t v) { BlendMode(r, 30, v); }
inline void Set_82D09800(Record &r, uint32_t v) { BlendPart(r, v, 5, 3, false); }
inline void Set_82D09890(Record &r, uint32_t v) { BlendPart(r, v, 0, 5, false); }
inline void Set_82D09920(Record &r, uint32_t v) { BlendPart(r, v, 8, 5, false); }
inline void Set_82D099B0(Record &r, uint32_t v) { BlendPart(r, v, 21, 3, true); }
inline void Set_82D09A20(Record &r, uint32_t v) { BlendPart(r, v, 16, 5, true); }
inline void Set_82D09A90(Record &r, uint32_t v) { BlendPart(r, v, 24, 5, true); }

// Sampler states (slot, value): the fetch constant's words 3 and 4. 0x2A70 + slot the anisotropy asked for, 0x2A8A + slot how the filter
// between a volume's layers is made: bits 0 and 1 its own ones, bit 2 whether they count. 'aniso' the game's table (82167F58).
inline void LayerFilter(Record &r, uint32_t slot, uint32_t mode) {
  Word *f = r.fetch + slot * 6;
  const uint32_t k = (mode >> 2) - 1, x = (std::rotr(uint32_t(f[3]), 1) & ~0x80080000u) | (f[3] & 0x80080000u);
  f[4] = (f[4] & ~3u) | (((mode & ~k) + (std::rotl(x, 13) & 0xFFF & k)) & 3u);
}
inline void MarkSlot(Record &r, uint32_t slot) { r.marks[1] |= (1ull << 63) >> (slot + 32); }
inline void LayerMode(Record &r, uint32_t slot, uint32_t mode) { LayerFilter(r, slot, mode); r.SetB(0x2A8A + slot, mode); MarkSlot(r, slot); }
inline void Set_82D0B220(Record &r, uint32_t slot, uint32_t v) { LayerMode(r, slot, (r.B(0x2A8A + slot) & ~1u) | v); }
inline void Set_82D0B078(Record &r, uint32_t slot, uint32_t v) { LayerMode(r, slot, (r.B(0x2A8A + slot) & ~2u) | v << 1); }
inline void Set_82D0B318(Record &r, uint32_t slot, uint32_t v) { LayerMode(r, slot, (r.B(0x2A8A + slot) & ~4u) | v << 2); }
inline void FilterOf(Record &r, uint32_t slot, uint32_t v, const uint32_t *aniso, bool mag) {
  Word *f = r.fetch + slot * 6;
  const uint32_t other = f[4] >> (mag ? 11 : 10) & 1, a = v >> 2;
  Put(f[4], a, mag ? 10 : 11, 1);
  const uint32_t x = (aniso[r.B(0x2A70 + slot)] & ~((other | a) - 1)) << (mag ? 6 : 4) | a | v;
  Put(f[3], x, mag ? 19 : 21, 2);
  f[3] = (f[3] & ~0x0E000000u) | (std::rotl(x, mag ? 19 : 21) & 0x0E000000u);
  LayerFilter(r, slot, r.B(0x2A8A + slot));
  MarkSlot(r, slot);
}
inline void Set_82D0AF78(Record &r, uint32_t slot, uint32_t v, const uint32_t *aniso) { FilterOf(r, slot, v, aniso, false); }
inline void Set_82D0B120(Record &r, uint32_t slot, uint32_t v, const uint32_t *aniso) { FilterOf(r, slot, v, aniso, true); }
inline void Set_82D0B3C0(Record &r, uint32_t slot, uint32_t v, const uint32_t *aniso) {
  Word *f = r.fetch + slot * 6;
  if (f[4] & 0xC00) {
    Put(f[3], aniso[v], 25, 3);
    MarkSlot(r, slot);
  }
  r.SetB(0x2A70 + slot, v);
}

// Resources. 'M': the game's memory (uint32_t Read(va), void Write(va, v)). A resource taken off the device gets the number of the fence to come at + 8 (the game's Lock waits by it). Only while the
// device has such a number (0x2B1C): without one (a command buffer being made) the caller has to leave the call to the game's function.
inline bool CanBind(Record &r) { return r.W(0x2B1C) != 0; }
template <typename M> inline void Bind(Record &r, M &m, uint32_t offset, uint32_t va) {
  Word &slot = r.W(offset);
  if (slot) m.Write(slot + 8, r.W(0x2B1C));
  slot = va;
}
// A guest address as the GPU's: the 0xE0000000 view lies 4 KB further.
inline uint32_t GpuAddress(uint32_t a) { return (((a >> 20) + 512) & 0x1000) + (a & 0x1FFFFFFF); }

template <typename M> inline void Set_82D10200(Record &r, M &m, uint32_t slot, uint32_t va, uint64_t mark) {  // a texture
  Word *f = r.fetch + slot * 6;
  if (va) {
    uint32_t t[6];
    for (uint32_t i = 0; i < 6; i++) t[i] = m.Read(va + 28 + i * 4);
    const auto keep = [](Word &w, uint32_t v, uint32_t mask) { w = (v & ~mask) | (w & mask); };  // 'mask': the sampler's own bits
    keep(f[0], t[0], 0x003FFC00);
    keep(f[1], GpuAddress(t[1]), 0x800);
    f[2] = t[2];
    keep(f[3], t[3], 0x7FF80000);
    const uint32_t least = t[4] >> 2 & 15, most = t[4] >> 6 & 15, a = r.B(0x3044 + slot), b = r.B(0x305E + slot);
    f[4] = (f[4] & ~0x3FCu) | (least > a ? least : a) << 2 & 0x3C | (most < b ? most : b) << 6 & 0x3C0;
    keep(f[5], (((t[5] >> 20) + 512) & 0x1000) + (t[5] & 0x1FFFFE00), 0x1FF);
    r.marks[1] |= mark;
  } else {
    f[0] &= ~3u;
  }
  Bind(r, m, 0x3278 + slot * 4, va);
}
template <typename M> inline void Set_82D0BA98(Record &r, M &m, uint32_t stream, uint32_t va, uint32_t offset, uint32_t stride, uint64_t mark) {
  const uint32_t changes = g_state_changes;  // (the buffer is the mesh's; the stride counts)
  if (va) {
    Word *f = r.fetch + (0x778 - stream * 8 - Record::kFetch) / 4;
    f[0] = GpuAddress(m.Read(va + 24) + offset);
    f[1] = m.Read(va + 28) - offset;
    r.marks[1] |= mark;
  }
  Bind(r, m, 0x3224 + stream * 4, va);
  g_state_changes = changes;
  r.SetB(0x3268 + stream, stride >> 2);
  if (stride >> 2 && stride >> 2 != r.B(0x2FE8 + stream)) r.marks[0] |= 0x80000;
}
template <typename M> inline void Set_82D0BC40(Record &r, M &m, uint32_t va) {
  const uint32_t changes = g_state_changes;
  Bind(r, m, 0x320C, va);
  g_state_changes = changes;
}  // the index buffer

// A shader's own constants: words for the device from + 0x480 on; then single words by a mask and a value.
template <typename M> inline void ShaderConstants(Record &r, M &m, uint32_t p, Mark &marks) {
  marks &= ~(uint64_t(m.Read(p)) << 32 | m.Read(p + 4));
  if (m.Read(p + 8) | m.Read(p + 12)) r.marks[2] |= 1ull << 56;
  uint32_t a = p + 20;
  const uint32_t end = a + m.Read(p + 16);
  while (a < end) {  // (a list this code does not need)
    const uint32_t n = m.Read(a) & 0xFFFF;
    a += 4;
    if (!n) break;
    a += 4;
  }
  while (a < end) {
    const uint32_t h = m.Read(a), n = h & 0xFFFF;
    a += 4;
    if (!n) break;
    for (uint32_t i = 0; i < n; i++, a += 4) r.W(0x480 + (h >> 16) + i * 4) = m.Read(a);
  }
  while (a < end) {
    const uint32_t h = m.Read(a), n = h & 0xFFFF;
    a += 4;
    if (!n) return;
    for (uint32_t i = 0; i < n / 2; i++, a += 8) {  // (the count is the list's words, two a constant)
      const uint32_t o = 0x480 + (h >> 16) + i * 4;
      r.W(o) = (r.W(o) & m.Read(a)) | m.Read(a + 4);
    }
  }
}
template <typename M> inline void Set_82D08860(Record &r, M &m, uint32_t va) {  // the pixel shader
  Bind(r, m, 0x330C, va);
  r.marks[0] |= 0x120000;
  if (va)
    if (const uint32_t c = m.Read(va + 60)) ShaderConstants(r, m, va + 40 + c, r.constant_marks[1]);
}
template <typename M> inline void Set_82D08A68(Record &r, M &m, uint32_t va) {  // the vertex shader
  if (va) r.marks[0] |= 0x80000;
  Bind(r, m, 0x3310, va);
  r.SetB(0x2B3E, r.B(0x2B3E) & 0x7F);
  if (va)
    if (const uint32_t c = m.Read(va + 892)) ShaderConstants(r, m, va + 872 + c, r.constant_marks[0]);
}

// Targets, viewport and scissor. The game's functions also write packets into the console's command ring (82D093F0): nothing reads them here.
inline float F(uint32_t bits) { return std::bit_cast<float>(bits); }
inline uint32_t U(float v) { return std::bit_cast<uint32_t>(v); }
inline int32_t Whole(float v) {  // fctiwz
  if (v != v) return INT32_MIN;
  return v >= 2147483648.0f ? INT32_MAX : v <= -2147483648.0f ? INT32_MIN : int32_t(v);
}
// Whether the bound targets are the ones of a tiled scene (its settings at 0x2B3C, 0x3330, 0x34EC on).
inline bool Tiled(Record &r) {
  const uint32_t f = r.B(0x2B3C);
  if (f & 0x10) return true;
  if (!(f & 0x20)) return false;
  for (uint32_t i = 0; i < 20; i += 4)
    if (r.W(0x3210 + i) != r.W(0x3330 + i) && r.W(0x3210 + i)) return false;
  return true;
}
struct Rect { int32_t left, top, right, bottom; };
inline constexpr Rect kNoScissor = {0, 0, 65535, 65535};  // 82167F44
inline void Set_82D0B9A0(Record &r, const Rect &c) {  // the scissor
  int32_t x = Whole(F(r.W(0x32E0))), y = Whole(F(r.W(0x32E4)));
  int32_t x2 = int32_t(uint32_t(Whole(F(r.W(0x32E8)))) + uint32_t(x)), y2 = int32_t(uint32_t(Whole(F(r.W(0x32EC)))) + uint32_t(y));
  r.W(0x32FC) = uint32_t(c.left), r.W(0x3300) = uint32_t(c.top), r.W(0x3304) = uint32_t(c.right), r.W(0x3308) = uint32_t(c.bottom);
  if (r.W(0x3000)) {
    if (x <= c.left) x = c.left;
    if (y <= c.top) y = c.top;
    if (x2 >= c.right) x2 = c.right;
    if (y2 >= c.bottom) y2 = c.bottom;
  }
  Put(r.W(0x28C4), uint32_t(y), 16, 15), Put(r.W(0x28C4), uint32_t(x), 0, 15);
  Put(r.W(0x28C8), uint32_t(y2), 16, 15), Put(r.W(0x28C8), uint32_t(x2), 0, 15);
}
template <typename M> inline void Set_82D0BFF0(Record &r, M &m, float x, float y, float w, float h, float near, float far) {  // the viewport
  const uint32_t surface = r.W(0x3210) ? r.W(0x3210) : r.W(0x3220);
  if (!surface) return;
  int32_t width, height;
  if (Tiled(r)) {
    width = int32_t(r.W(0x34F4)), height = int32_t(r.W(0x34F8));
  } else {
    const uint32_t size = m.Read(surface + 36);
    width = int32_t(size >> 18) + 1, height = int32_t(size >> 3 & 0x7FFF) + 1;
  }
  const uint32_t ix = uint32_t(Whole(x)), iy = uint32_t(Whole(y));
  int32_t right = int32_t(uint32_t(Whole(w)) + ix), bottom = int32_t(uint32_t(Whole(h)) + iy);
  if (right >= width) right = width;
  if (bottom >= height) bottom = height;
  int32_t cw = int32_t(uint32_t(right) - ix), ch = int32_t(uint32_t(bottom) - iy);
  if (cw < 0 || ch < 0) cw = ch = 0;
  const float fw = float(cw), fh = float(ch);
  r.W(0x32E0) = U(x), r.W(0x32E4) = U(y), r.W(0x32E8) = U(fw), r.W(0x32EC) = U(fh), r.W(0x32F0) = U(near), r.W(0x32F4) = U(far), r.W(0x32F8) = 0;
  Set_82D0B9A0(r, Rect{int32_t(r.W(0x32FC)), int32_t(r.W(0x3300)), int32_t(r.W(0x3304)), int32_t(r.W(0x3308))});
  const float hw = fw * 0.5f, hh = fh * 0.5f;
  r.W(0x2918) = U(far - near), r.W(0x291C) = U(near), r.W(0x2908) = U(hw), r.W(0x290C) = U(hw + x), r.W(0x2910) = U(-hh), r.W(0x2914) = U(hh + y);
  r.marks[0] |= 0x7E00000;
}
template <typename M> inline void Set_82D0C258(Record &r, M &m, const uint32_t v[6]) {  // D3DDevice_SetViewport: four whole numbers, two floats
  Set_82D0BFF0(r, m, float(v[0]), float(v[1]), float(v[2]), float(v[3]), F(v[4]), F(v[5]));
}
template <typename M> inline void Set_82D0C2F8(Record &r, M &m, uint32_t surface) {  // the samples and the pitch; viewport and scissor anew
  const uint32_t v = m.Read(surface + 24), samples = v >> 16 & 3;
  r.W(0x29BC) = !samples ? 0 : samples == 1 ? 0x8001 : 0xC003;
  r.W(0x2880) = v;
  r.marks[0] |= 1ull << 57;
  r.marks[2] |= 1ull << 36;
  r.W(0x32FC) = 0, r.W(0x3300) = 0, r.W(0x3304) = 65535, r.W(0x3308) = 65535;
  static constexpr uint32_t kWhole[6] = {0, 0, 65535, 65535, 0, 0x3F800000};  // 82167F2C
  Set_82D0C258(r, m, kWhole);
}
// The bit of 0x2B3C that says the tiled scene's targets are bound and nothing speaks against drawing them so.
inline void TiledNote(Record &r) {
  const uint32_t f = r.B(0x2B3C);
  r.SetB(0x2B3C, (f & ~1u) | (!r.W(0x3324) && !(f & 12) && !r.B(0x3113) && Tiled(r)));
}
template <typename M> inline void Set_82D0C388(Record &r, M &m, uint32_t i, uint32_t surface) {  // a colour target
  StateChanged();  // (another surface at the same address)
  r.W(0x3210 + i * 4) = surface;
  if (surface) {
    const uint32_t k = i ? i + 1 : 0;
    Word &info = r.W(0x2884 + k * 4);
    info = m.Read(surface + 28);
    const uint32_t v = r.W(0x3078 + i * 4), f = info >> 16 & 15;
    if ((f == 2 || f == 3 || f == 10 || f == 12) && (info >> 19 & 1) ^ v) {  // (as Set_82D0A958)
      const uint32_t x = (((f + 3) << 17) & (~(v - 1) << 16)) | (((f >> 1) - 3) & (v - 1)) << 16;
      info = (info & ~0xF0000u) | (x & 0xF0000u);
    }
    r.marks[0] |= 1ull << (56 - k);
  }
  const auto whole = [](uint32_t f) { return f == 5 || f == 7 || f == 15; };
  if (i == 0) {
    if (!surface && whole(r.W(0x2884) >> 16 & 15)) {
      r.W(0x2884) &= ~0xF0000u;
      r.marks[0] |= 1ull << 56;
    }
    r.SetB(0x2B3F, r.B(0x2B3F) & 0xF7);
    if (surface && whole(m.Read(surface + 28) >> 16 & 15)) {
      r.SetB(0x2B3F, r.B(0x2B3F) | 8);
      r.marks[0] |= 0x100000;
    }
    if (const uint32_t s = surface ? surface : r.W(0x3220)) Set_82D0C2F8(r, m, s);
    TiledNote(r);
  }
  if (i > 3) return;
  Put(r.W(0x28DC), r.W(0x3210 + i * 4) ? r.W(0x3004 + i * 4) : 0, i * 4, 4);
  r.marks[0] |= 1ull << 37;
}
template <typename M> inline void Set_82D0C718(Record &r, M &m, uint32_t surface) {  // the depth surface
  StateChanged();
  r.W(0x3220) = surface;
  if (surface) {
    if (!r.W(0x3210)) Set_82D0C2F8(r, m, surface);
    r.W(0x2888) = m.Read(surface + 28);
    const uint32_t v = m.Read(surface + 32);
    r.W(0x2940) = v;
    r.SetB(0x2B3E, (r.B(0x2B3E) & ~0x20u) | (v & 1) << 5);
    if (r.B(0x2B3F) & 0x20 && Tiled(r)) Put(r.W(0x2880), r.W(0x34EC), 18, 14);
    r.marks[0] |= 1ull << 55 | 0x20100;
  } else {
    r.W(0x2940) &= ~15u;
    r.SetB(0x2B3E, r.B(0x2B3E) & 0xDF);
    r.marks[0] |= 0x100;
  }
  TiledNote(r);
  Put(r.W(0x2934), surface ? r.W(0x3014) : 0, 1, 1);
  Put(r.W(0x2934), surface ? r.W(0x3018) : 0, 0, 1);
  r.marks[0] |= 0x20800;
}

// The colour masks of targets 1 to 3.
inline void ColourMask(Record &r, uint32_t i, uint32_t v) {
  r.W(0x3004 + i * 4) = v;
  Put(r.W(0x28DC), r.W(0x3210 + i * 4) ? v : 0, i * 4, 4);
  r.marks[0] |= 1ull << 37;
}
inline void Set_82D0A3E0(Record &r, uint32_t v) { ColourMask(r, 1, v); }
inline void Set_82D0A420(Record &r, uint32_t v) { ColourMask(r, 2, v); }
inline void Set_82D0A460(Record &r, uint32_t v) { ColourMask(r, 3, v); }
// The vertex shader's bool constants, from 'first' on.
template <typename M> inline void Set_82D08778(Record &r, M &m, uint32_t first, uint32_t from, uint32_t count) {
  do {  // (as the game's code: at least one)
    Put(r.W(0x2790 + (first >> 5) * 4), m.Read(from) & 1, first & 31, 1);
    first++, from += 4;
  } while (--count);
  r.marks[2] |= 1ull << 56;
}
// The engine's own functions that write the device without a call.
// 82E0CB48: a sampler from its state object (vertex shaders' ones from slot 16 on).
template <typename M> inline void Sampler(Record &r, M &m, uint32_t slot, bool vertex, uint32_t anisotropy, uint32_t state, const uint32_t *aniso) {
  if (vertex) slot += 16;
  Word *f = r.fetch + slot * 6;
  const uint32_t least = m.Read(state);
  Put(f[0], m.Read(state + 12), 10, 3), Put(f[0], m.Read(state + 20), 16, 3), Put(f[0], m.Read(state + 16), 13, 3);
  Set_82D0B120(r, slot, m.Read(state + 4), aniso);
  Set_82D0AF78(r, slot, least, aniso);
  Put(f[3], m.Read(state + 8), 23, 2);
  Set_82D0B3C0(r, slot, least == 4 ? m.Read(anisotropy + 4) : 1, aniso);
  if (m.Read(state + 24) >> 24) {
    Set_82D0B318(r, slot, 1);
    Set_82D0B220(r, slot, 0);
    Set_82D0B078(r, slot, 0);
  } else {
    Set_82D0B318(r, slot, 0);
  }
}

}  // namespace tw2de::native
