// tw2de (2026-12-29): the scene renderer's list of things to draw (82ED20D0) and its two matrix setters (82ED4940, 82ED4A90) as native code.
// An item (next at + 20, its object at + 8, its kind at + 24, flags at + 32) gets its shader constants in the D3DDevice, then its draw (82ECA148). The same
// constants and the same draws in the same order (_claude/d3d_1228/test/list.cpp); what is gained: the next item and its object are asked for ahead, and a
// constant that has the value already is not marked as changed (m_Pending: the renderer then looks at nothing for it).
// 'H': the game's memory and the calls out (below: Multiply 823C21B0, Pair 82EBE968 / 82EBEA60, Colour 823E1EC8, Lights 82EE34C0, really the bones, Draw 82ECA148) and Mark.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace tw2de::draw_list {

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
inline uint32_t Raw(float f) {  // as the game's memory has it
  uint32_t v;
  std::memcpy(&v, &f, 4);
  return __builtin_bswap32(v);
}

struct Four { uint32_t w[4]; };  // a constant register, as the game's memory has it
inline Four Load(const uint8_t *base, uint32_t va) {
  Four f;
  std::memcpy(&f, base + va, 16);
  return f;
}
inline Four Of(float x, float y, float z, float w) { return {{Raw(x), Raw(y), Raw(z), Raw(w)}}; }

// The D3DDevice's float constants: 'pixel' 0 or 1; the 64 bits of m_Pending are one for each four registers.
inline void Set(uint8_t *device, uint32_t pixel, uint32_t reg, const Four &v) {
  uint8_t *const at = device + 0x780 + (pixel * 256 + reg) * 16;
  uint64_t a[2], b[2];
  std::memcpy(a, at, 16);
  std::memcpy(b, &v, 16);
  if (((a[0] ^ b[0]) | (a[1] ^ b[1])) == 0)
    return;
  std::memcpy(at, b, 16);
  uint64_t pending;
  std::memcpy(&pending, device + pixel * 8, 8);
  pending |= __builtin_bswap64((uint64_t(1) << 63) >> (reg >> 2));
  std::memcpy(device + pixel * 8, &pending, 8);
}
// 82ED4940 (vertex), 82ED4A90 (pixel): a matrix, its columns the registers.
inline void SetMatrix(uint8_t *device, uint32_t pixel, uint32_t reg, const uint8_t *base, uint32_t matrix) {
  uint32_t m[16];
  std::memcpy(m, base + matrix, 64);
  for (uint32_t i = 0; i < 4; i++)
    Set(device, pixel, reg + i, {{m[i], m[4 + i], m[8 + i], m[12 + i]}});
}

constexpr uint32_t kEngine = 0x8355B94Cu;    // its first word an object, that one's + 20 what holds the device
constexpr uint32_t kFade = 0x8376CB78u;      // a float the draws read
constexpr uint32_t kZeroes = 0x8376CFA0u;    // four floats for an object without its own
constexpr uint32_t kUnit = 0x8376FF60u;      // a matrix for an object without its own
constexpr uint32_t kSkinned = 0x02000000u;   // an item's kind (its top byte)

struct List {
  uint32_t shared;   // r3: + 32 the object whose matrix is set
  uint32_t view;     // r4
  uint32_t pass;     // r5
  uint32_t mesh, part;  // r6, r7: what 82ECA148 draws
  uint32_t flags;    // r8
  uint32_t first;    // r9: the list, and whose flags say what of the colours
  uint32_t stack;    // 592 bytes of the game's stack
};

template <typename H> void Run(H &h, const List &l) {
  uint8_t *const base = h.base;
  const auto word = [&](uint32_t va) { return Read(base, va); };
  const auto ahead = [&](uint32_t va) { __builtin_prefetch(base + va); };
  const uint32_t first_flags_at = l.first + 32;
  for (uint32_t next = l.first; next;) {
    const uint32_t item = next;
    next = word(item + 20);
    h.Write(item + 20, 0);
    ahead(next), ahead(next + 64);
    uint8_t *const device = base + word(word(word(kEngine) + 20));
    const uint32_t kind = word(item + 24) & 0xFF000000u, flags = word(item + 32);
    const bool skinned = kind == kSkinned;
    const uint32_t object = word(item + 8);
    const auto skin = [&] {
      const uint32_t fade = Load(base, item + 44).w[0];
      Set(device, 1, 47, {{fade, fade, fade, fade}});
      SetMatrix(device, 0, 182, base, item + 48);
    };
    if (skinned && !(flags & 0x800)) {
      SetMatrix(device, 0, 0, base, object + 48);
      skin();
      h.Draw(l.mesh, l.part);
      continue;
    }
    if (object != word(l.shared + 32)) {
      const float x = ReadF(base, l.view + 596) * ReadF(base, object + 100);
      const float y = std::fma(ReadF(base, l.view + 600), ReadF(base, object + 104), x);
      const float z = std::fma(ReadF(base, l.view + 592), ReadF(base, object + 96), y);
      const float low = z >= 0.0f ? z : 0.0f;
      h.Write(kFade, __builtin_bswap32(Raw(low - 1000.0f >= 0.0f ? 1000.0f : low)));
      if (flags & 1) {
        if (flags & 2) {
          h.Multiply(l.stack + 256, l.view + 192, object + 48);
          SetMatrix(device, 0, 0, base, l.stack + 256);
        } else {
          for (uint32_t i = 0; i < 16; i++)
            h.Write(l.stack + 192 + i * 4, i % 5 == 0 ? 0x3F800000u : i == 12 || i == 13 || i == 14 ? word(l.view + (i - 12) * 4) : 0u);
          h.Multiply(l.stack + 320, l.stack + 192, object + 48);
          SetMatrix(device, 0, 0, base, l.stack + 320);
        }
      } else {
        SetMatrix(device, 0, 0, base, object + 48);
      }
      h.Write(l.shared + 32, object);
    }
    if (next) {  // (its first line is here by now)
      const uint32_t o = word(next + 8);
      ahead(o + 48), ahead(o + 96), ahead(o + 144);
    }
    if (l.flags & 1) {
      h.Pair((l.flags & 4) != 0, l.stack + 112, item);
      Set(device, 0, 36, Load(base, l.stack + 112));
    }
    if (flags & 8) {
      const uint32_t m = word(object + 148);
      SetMatrix(device, 1, 18, base, m ? m : kUnit);
      SetMatrix(device, 1, 22, base, m ? m + 64 : kUnit);
    }
    const uint32_t kind_of_pass = word(l.pass + 20);
    if (kind_of_pass == 11)
      Set(device, 0, 37, {{Load(base, object + 248).w[0], 0, 0, 0}});
    if (base[l.pass + 30])
      if (const uint32_t lights = word(object + 304))
        h.Lights(lights);
    if (!(flags & 4)) {
      const uint32_t own = word(object + 144);
      if (flags & 0x20)
        Set(device, 1, 32, Load(base, own ? own : kZeroes));
      if (flags & 0x40)
        Set(device, 1, 33, Load(base, own ? own + 16 : kZeroes));
      if (flags & 0x200)
        Set(device, 1, 32, Load(base, own ? own + 32 : kZeroes));
      if (skinned)
        skin();
      const uint32_t colours = word(first_flags_at);
      if (colours & 0x80) {
        if (colours & 0x100) {
          h.Colour(l.stack + 96, object + 308);
          Set(device, 0, 41, Of(ReadF(base, l.stack + 96) * 2.0f, ReadF(base, l.stack + 100) * 2.0f, ReadF(base, l.stack + 104) * 2.0f, ReadF(base, l.stack + 108) * 2.0f));
        } else {
          Set(device, 0, 41, Of(1.0f, 1.0f, 1.0f, 1.0f));
        }
      }
      if (kind_of_pass == 5)
        Set(device, 0, 40, Load(base, object + 192));
      h.Draw(l.mesh, l.part);
    } else if (const uint32_t copies = word(object + 300)) {  // up to 16 of it, each with its own weight
      for (uint32_t i = 0; i < 16; i++) {
        const uint32_t at = copies + i * 48;
        if (!(ReadF(base, at + 32) > 0.001f))
          continue;
        Set(device, 1, 32, Load(base, at));
        Set(device, 1, 33, Load(base, at + 16));
        Set(device, 1, 47, {{Load(base, at + 32).w[0], 0, 0, 0}});
        h.Draw(l.mesh, l.part);
      }
    }
  }
}

}  // namespace tw2de::draw_list
