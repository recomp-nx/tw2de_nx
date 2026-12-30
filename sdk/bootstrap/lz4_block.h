// tw2de (2026-12-30, from fnxf_xiii_lr): LZ4 blocks (the format of lz4_Block_format.md), our own few lines: unpacking for the bootstrapper, packing for the PC tool.
#pragma once
#include <stdint.h>
#include <string.h>

// 1: 'src' gave exactly 'dst_size' bytes; 0: it is damaged (nothing is written outside of dst).
static inline int Lz4Unpack(const uint8_t *src, uint32_t src_size, uint8_t *dst, uint32_t dst_size) {
  const uint8_t *in = src, *const in_end = src + src_size;
  uint8_t *out = dst, *const out_end = dst + dst_size;
  for (;;) {
    if (in >= in_end) return 0;
    const uint32_t token = *in++;
    uint32_t literals = token >> 4, more;
    if (literals == 15)
      do {
        if (in >= in_end) return 0;
        literals += more = *in++;
      } while (more == 255 && literals < 0x7F000000u);
    if (literals > (uint64_t)(in_end - in) || literals > (uint64_t)(out_end - out)) return 0;
    if ((uint64_t)(in_end - in) >= literals + 16ull && (uint64_t)(out_end - out) >= literals + 16ull) {
      for (uint32_t k = 0; k < literals; k += 16) memcpy(out + k, in + k, 16);
    } else {
      memcpy(out, in, literals);
    }
    in += literals;
    out += literals;
    if (in == in_end) return out == out_end;  // the last sequence: literals alone
    if (in_end - in < 2) return 0;
    const uint32_t offset = in[0] | (uint32_t)in[1] << 8;
    in += 2;
    uint32_t length = token & 15;
    if (length == 15)
      do {
        if (in >= in_end) return 0;
        length += more = *in++;
      } while (more == 255 && length < 0x7F000000u);
    length += 4;
    if (!offset || offset > (uint64_t)(out - dst) || length > (uint64_t)(out_end - out)) return 0;
    const uint8_t *from = out - offset;
    if (offset >= 16 && (uint64_t)(out_end - out) >= length + 16ull) {
      for (uint32_t k = 0; k < length; k += 16) memcpy(out + k, from + k, 16);
    } else {
      for (uint32_t k = 0; k < length; ++k) out[k] = from[k];
    }
    out += length;
  }
}
