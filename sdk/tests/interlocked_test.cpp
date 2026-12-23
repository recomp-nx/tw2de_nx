// tw2de (2026-12-23, from FNXF XIII-LR's of 2026-12-20, mf2_nx's): rex/ppc/interlocked.h (tools/interlocked.py) against the generated loop's results, and under
// contention. The loop: lwarx T; [add S = T + K]; stwcx. (S or V) until it holds. After it: T the word as it was (zero-extended),
// S the 64-bit sum, `reserved` the word as it lay in memory (big-endian), the memory the new word. Exit 1 on a difference.
//   aarch64 g++ -std=c++23 -O2 -I sdk/include sdk/tests/interlocked_test.cpp -o t -lpthread && ./t
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

union PPCRegister {
  uint64_t u64;
  int64_t s64;
  uint32_t u32;
  int32_t s32;
  uint8_t u8;
};
extern "C" unsigned char g_rex_atomic_legacy_barrier;
unsigned char g_rex_atomic_legacy_barrier = 0;
alignas(64) static uint8_t g_mem[4096];
static uint8_t* base = g_mem;
#define REX_RAW_ADDR(x) (base + (uint32_t)(x))
static long g_cards = 0;
#define REX_CARD(ea) ((void)++g_cards)
#include <rex/ppc/interlocked.h>
#if !defined(REX_INTERLOCKED)
#error "rex/ppc/interlocked.h: the exclusive forms are off in this build"
#endif

static uint32_t Word(uint32_t ea) { uint32_t w; std::memcpy(&w, g_mem + ea, 4); return __builtin_bswap32(w); }
static void SetWord(uint32_t ea, uint32_t v) { v = __builtin_bswap32(v); std::memcpy(g_mem + ea, &v, 4); }

int main() {
  std::mt19937_64 rng(7);
  long bad = 0, n = 0;
  const int32_t ks[] = {1, -1, 2, -2, 16, -16, 4095, -4096, 32767, -32768};
  for (int i = 0; i < 20000; ++i) {
    const uint32_t ea = 64 + 4 * (rng() % 900);
    const uint32_t w = (uint32_t)rng();
    for (int32_t k : ks) {  // addi with a constant
      SetWord(ea, w);
      PPCRegister t{}, s{}, res{}, e{};
      t.u64 = rng(); s.u64 = rng();
      e.u32 = ea;
      REX_INTERLOCKED_ADD(t, s, res, e.u32, k, REX_CARD);
      const uint64_t want_t = w, want_s = (uint64_t)((int64_t)w + k);
      bad += t.u64 != want_t || s.u64 != want_s || res.u32 != __builtin_bswap32(w) || Word(ea) != (uint32_t)want_s;
      ++n;
    }
    {  // add with a register (its 64 bits)
      SetWord(ea, w);
      PPCRegister t{}, s{}, res{}, r{};
      r.u64 = rng();
      REX_INTERLOCKED_ADD(t, s, res, ea, r.s64, REX_CARD);
      const uint64_t want_s = (uint64_t)w + r.u64;
      bad += t.u64 != w || s.u64 != want_s || res.u32 != __builtin_bswap32(w) || Word(ea) != (uint32_t)want_s;
      ++n;
    }
    {  // exchange
      SetWord(ea, w);
      PPCRegister t{}, res{}, v{};
      v.u64 = rng();
      REX_INTERLOCKED_SET(t, res, ea, v.u32, (void));
      bad += t.u64 != w || res.u32 != __builtin_bswap32(w) || Word(ea) != v.u32;
      ++n;
    }
  }
  // contention: four threads, +1 / -1 / +3 on one word
  SetWord(128, 0);
  std::vector<std::thread> th;
  for (int k = 0; k < 4; ++k)
    th.emplace_back([k] {
      for (int i = 0; i < 100000; ++i) {
        PPCRegister t{}, s{}, res{};
        REX_INTERLOCKED_ADD(t, s, res, 128u, k == 1 ? -1 : k == 2 ? 3 : 1, REX_CARD);
      }
    });
  for (auto& x : th) x.join();
  const uint32_t want = 100000u * (1 - 1 + 3 + 1);
  bad += Word(128) != want;
  std::printf("%ld cases, %ld different; contention: %u (want %u); cards %ld\n", n, bad, Word(128), want, g_cards);
  std::printf(bad ? "FAIL\n" : "PASS\n");
  return bad ? 1 : 0;
}
