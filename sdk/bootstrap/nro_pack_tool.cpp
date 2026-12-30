// tw2de (2026-12-30, from fnxf_xiii_lr): the PC tool: nro_pack <program.nro> <program.npk>. See nro_pack.h; the console's side: bootstrap.c.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "lz4_block.h"
#include "nro_pack.h"

namespace {
uint32_t Read32(const uint8_t *p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

uint32_t Crc32(const uint8_t *p, size_t n) {
  static uint32_t table[256];
  if (!table[1])
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ c >> 1 : c >> 1;
      table[i] = c;
    }
  uint32_t c = ~0u;
  while (n--) c = table[(c ^ *p++) & 255] ^ c >> 8;
  return ~c;
}

// A block by hash chains, the next position looked at too before a match is taken (the greatest one of 128 tries).
class Packer {
 public:
  std::vector<uint8_t> Pack(const uint8_t *src, uint32_t size) {
    out_.clear();
    src_ = src, size_ = size, next_ = 0;
    head_.assign(1u << kHashBits, -1);
    prev_.assign(size, -1);
    uint32_t at = 0, anchor = 0;
    const uint32_t match_limit = size > 5 ? size - 5 : 0, last_start = size > 12 ? size - 12 : 0;
    while (at < last_start) {
      uint32_t offset = 0, length = Find(at, match_limit, &offset);
      if (length < 4) { ++at; continue; }
      for (uint32_t later_offset = 0; at + 1 < last_start;) {
        const uint32_t later = Find(at + 1, match_limit, &later_offset);
        if (later <= length) break;
        ++at, length = later, offset = later_offset;
      }
      while (at > anchor && at > offset && src[at - 1] == src[at - 1 - offset]) --at, ++length;
      Sequence(src + anchor, at - anchor, offset, length);
      at += length, anchor = at;
    }
    Sequence(src + anchor, size - anchor, 0, 0);
    return out_;
  }

 private:
  static constexpr int kHashBits = 17;
  uint32_t Hash(uint32_t at) const { return Read32(src_ + at) * 2654435761u >> (32 - kHashBits); }
  uint32_t Find(uint32_t at, uint32_t limit, uint32_t *offset) {
    for (; next_ < at; ++next_) prev_[next_] = head_[Hash(next_)], head_[Hash(next_)] = int32_t(next_);
    uint32_t best = 0;
    int tries = 128;
    for (int32_t from = head_[Hash(at)]; from >= 0 && at - uint32_t(from) <= 65535 && tries--; from = prev_[from]) {
      if (best && src_[from + best] != src_[at + best]) continue;
      uint32_t n = 0;
      while (at + n < limit && src_[from + n] == src_[at + n]) ++n;
      if (n > best) best = n, *offset = at - uint32_t(from);
      if (at + best >= limit) break;
    }
    return best;
  }
  void Length(uint32_t n) { for (; n >= 255; n -= 255) out_.push_back(255); out_.push_back(uint8_t(n)); }
  void Sequence(const uint8_t *literals, uint32_t count, uint32_t offset, uint32_t length) {
    const uint32_t m = length ? length - 4 : 0;
    out_.push_back(uint8_t((count < 15 ? count : 15) << 4 | (m < 15 ? m : 15)));
    if (count >= 15) Length(count - 15);
    out_.insert(out_.end(), literals, literals + count);
    if (!length) return;
    out_.push_back(uint8_t(offset)), out_.push_back(uint8_t(offset >> 8));
    if (m >= 15) Length(m - 15);
  }
  const uint8_t *src_ = nullptr;
  uint32_t size_ = 0, next_ = 0;
  std::vector<int32_t> head_, prev_;
  std::vector<uint8_t> out_;
};
}  // namespace

int main(int argc, char **argv) {
  if (argc != 3) return std::fprintf(stderr, "nro_pack <program.nro> <program.npk>\n"), 2;
  std::vector<uint8_t> nro;
  if (FILE *f = std::fopen(argv[1], "rb")) {
    std::fseek(f, 0, SEEK_END);
    nro.resize(size_t(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(nro.data(), 1, nro.size(), f) != nro.size()) nro.clear();
    std::fclose(f);
  }
  if (nro.size() < 0x80 || std::memcmp(nro.data() + 16, "NRO0", 4) != 0) return std::fprintf(stderr, "nro_pack: %s is no NRO\n", argv[1]), 1;
  const uint32_t size = Read32(nro.data() + 24);
  if (size > nro.size()) return std::fprintf(stderr, "nro_pack: %s is cut off\n", argv[1]), 1;
  constexpr uint32_t kBlock = 4u << 20;
  NroPackHeader h{NRO_PACK_MAGIC, size, kBlock, (size + kBlock - 1) / kBlock};
  std::vector<NroPackBlock> entries(h.blocks);
  std::vector<uint8_t> all, back(kBlock);
  Packer packer;
  for (uint32_t i = 0; i < h.blocks; ++i) {
    const uint8_t *const from = nro.data() + size_t(i) * kBlock;
    const uint32_t n = i + 1 < h.blocks ? kBlock : size - i * kBlock;
    const std::vector<uint8_t> packed = packer.Pack(from, n);
    if (!Lz4Unpack(packed.data(), uint32_t(packed.size()), back.data(), n) || std::memcmp(back.data(), from, n) != 0)
      return std::fprintf(stderr, "nro_pack: block %u does not come out as it went in\n", i), 1;
    const bool smaller = packed.size() < n;
    entries[i] = {smaller ? uint32_t(packed.size()) : n, Crc32(from, n)};
    if (smaller) all.insert(all.end(), packed.begin(), packed.end());
    else all.insert(all.end(), from, from + n);
  }
  FILE *f = std::fopen(argv[2], "wb");
  if (!f || std::fwrite(&h, sizeof(h), 1, f) != 1 || std::fwrite(entries.data(), sizeof(entries[0]), entries.size(), f) != entries.size() ||
      std::fwrite(all.data(), 1, all.size(), f) != all.size() || std::fclose(f) != 0)
    return std::fprintf(stderr, "nro_pack: %s could not be written\n", argv[2]), 1;
  std::printf("nro_pack: %.1f MB -> %.1f MB\n", size / 1048576.0, all.size() / 1048576.0);
  return 0;
}
