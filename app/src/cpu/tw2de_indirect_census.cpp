// tw2de (2026-12-23, from FNXF XIII-LR, FNXF XIII-2's 2026-11-18, tw2de_diag_indirect_census): a measurement, no change in behaviour. Where each indirect
// call (`bctrl`: a virtual call, a call through a pointer) of the game goes and how often, per call site, in the
// format tools/indirect_promotions.py reads: `<function> <site> <calls> <target>:<calls> ... other:<calls>`.
// tools/indirect_calls.py tags every site; the census is compiled into the Switch build only with
// REX_INDIRECT_CENSUS_ON (app/CMakeLists.txt: the file app/indirect_census_on.txt exists), otherwise this file is
// only the cvar. The file is written every 20 s to /switch/tw2de_nx/tw2de_indirect_census.txt (cumulative
// from the moment the first save's scene is up is not known here, so: from the start of the process).
#include <rex/cvar.h>
#include <rex/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

REXCVAR_DEFINE_BOOL(tw2de_diag_indirect_census, false, "tw2de",
                    "Diagnostic (needs a build with app/indirect_census_on.txt): counts every indirect call of the "
                    "game per call site and target, written every 20 s to tw2de_indirect_census.txt. Slow")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

extern "C" {
unsigned char g_rex_indirect_census = 0;
volatile unsigned long long g_rex_promoted_calls = 0;
}

namespace {
constexpr uint32_t kSlots = 1u << 19;
struct Slot {
  std::atomic<uint64_t> key{0};
  std::atomic<uint64_t> calls{0};
};
Slot *g_table = nullptr;
std::atomic<uint64_t> g_lost{0};

// function: 24 bits above 0x82000000; site: 12 bits; target: 28 bits (0 = not in 0x80000000..0x8FFFFFFF)
inline uint64_t Pack(uint32_t function, uint32_t site, uint32_t target) {
  const uint64_t t = (target >> 28) == 0x8 ? (target & 0x0FFFFFFFu) : 0;
  return (uint64_t((function - 0x82000000u) & 0xFFFFFFu) << 40) | (uint64_t(std::min(site, 4095u)) << 28) | t |
         (1ull << 63) * 0;  // function offsets are never 0 (the image starts with data), so a key is never 0
}

// Written by whichever game thread notices that 20 s have passed (std::thread is not available on the Switch).
void Write() {
  {
    std::map<uint64_t, std::vector<std::pair<uint64_t, uint32_t>>> sites;  // function:site -> (calls, target)
    uint64_t total = 0;
    for (uint32_t i = 0; i < kSlots; ++i) {
      const uint64_t key = g_table[i].key.load(std::memory_order_relaxed);
      if (!key)
        continue;
      const uint64_t calls = g_table[i].calls.load(std::memory_order_relaxed);
      total += calls;
      const uint32_t t = uint32_t(key & 0x0FFFFFFFu);
      sites[key >> 28].emplace_back(calls, t ? (0x80000000u | t) : 0);
    }
    FILE *f = std::fopen("sdmc:/switch/tw2de_nx/tw2de_indirect_census.tmp", "w");
    if (!f)
      return;
    std::fprintf(f, "# indirect-call census: %llu calls, %zu sites, %llu lost (table full)\n",
                 (unsigned long long)total, sites.size(), (unsigned long long)g_lost.load());
    for (auto &[site, targets] : sites) {
      std::sort(targets.begin(), targets.end(), [](auto &a, auto &b) { return a.first > b.first; });
      uint64_t calls = 0, other = 0;
      for (auto &t : targets)
        calls += t.first;
      std::fprintf(f, "%08X %u %llu", 0x82000000u + uint32_t(site >> 12), uint32_t(site & 0xFFF),
                   (unsigned long long)calls);
      for (size_t i = 0; i < targets.size(); ++i) {
        if (i < 6 && targets[i].second)
          std::fprintf(f, " %08X:%llu", targets[i].second, (unsigned long long)targets[i].first);
        else
          other += targets[i].first;
      }
      std::fprintf(f, " other:%llu\n", (unsigned long long)other);
    }
    std::fclose(f);
    std::remove("sdmc:/switch/tw2de_nx/tw2de_indirect_census.txt");
    std::rename("sdmc:/switch/tw2de_nx/tw2de_indirect_census.tmp",
                "sdmc:/switch/tw2de_nx/tw2de_indirect_census.txt");
    REXLOG_INFO("[census] {} indirect calls so far, {} sites", total, sites.size());
  }
}

std::atomic<int64_t> g_next_write{0};
std::atomic<bool> g_writing{false};
int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
void MaybeWrite() {
  const int64_t now = NowNs();
  if (now < g_next_write.load(std::memory_order_relaxed) || g_writing.exchange(true))
    return;
  g_next_write.store(now + 20'000'000'000ll, std::memory_order_relaxed);
  Write();
  g_writing.store(false);
}
}  // namespace

extern "C" void RexIndirectCensus(unsigned function, unsigned site, unsigned target) noexcept {
  thread_local uint32_t calls = 0;
  if ((++calls & 0x3FFF) == 0)
    MaybeWrite();
  const uint64_t key = Pack(function, site, target);
  uint32_t i = uint32_t((key * 0x9E3779B97F4A7C15ull) >> 45) & (kSlots - 1);
  for (uint32_t probe = 0; probe < 64; ++probe, i = (i + 1) & (kSlots - 1)) {
    uint64_t have = g_table[i].key.load(std::memory_order_relaxed);
    if (have == 0 && g_table[i].key.compare_exchange_strong(have, key, std::memory_order_relaxed))
      have = key;
    if (have == key) {
      g_table[i].calls.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
  g_lost.fetch_add(1, std::memory_order_relaxed);
}

extern "C" void RexPromotedMismatch(unsigned target) noexcept {
  static std::atomic<bool> once{false};
  if (!once.exchange(true))
    REXLOG_ERROR("[census] a promoted indirect call's table entry is not its function: target {:08X}", target);
}

namespace tw2de {
void IndirectCensusInit() {
  if (!REXCVAR_GET(tw2de_diag_indirect_census))
    return;
#if defined(REX_INDIRECT_CENSUS_ON)
  g_table = new Slot[kSlots];
  g_next_write.store(NowNs() + 20'000'000'000ll);
  g_rex_indirect_census = 1;
  REXLOG_INFO("[census] indirect-call census on");
#else
  REXLOG_WARN("[census] tw2de_diag_indirect_census is set, but this build has no census (app/indirect_census_on.txt)");
#endif
}
}  // namespace tw2de
