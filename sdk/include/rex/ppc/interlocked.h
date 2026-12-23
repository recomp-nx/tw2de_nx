// renut-ultimate (2026-12-13, game-code idea 207): the 360 compiler's interlocked loops (lwarx; addi; stwcx.; bne-) as one pair
// of exclusives. tools/interlocked.py writes REX_INTERLOCKED_ADD / _SET in their place, the old statements behind #else.
//
// The generator's form reads the word (a plain load, which brings the line in to be read), swaps, adds, and gives both values
// to a compare-and-swap: a second, exclusive load, a compare, a store that needs the line again, now to be written. A word two
// cores count in (an object's reference count, a lock's owner) moved between them twice a turn. Here the line is asked for once,
// to be written (prfm pst, as the Linux kernel's atomics do on this core), and the sum is made between the exclusive load and
// the exclusive store: five instructions fewer a turn, no compare that can fail.
//
// The same result as a turn of the old loop that got through: the word, the register with the sum, `reserved` with the word as
// it was. The order is the compare-and-swap's (REX_GUEST_CAS_ORDER, tools/guest_cas.py): relaxed, or acquire in a game that has
// isync. The PC keeps the old form (its lock prefix does all this), and so do builds with the copies' guard forms
// (CMake: REX_INTERLOCKED_OFF), whose bodies have to log each access.
//
// tw2de (2026-12-23, from FNXF XIII-LR's of 2026-12-20, mf2_nx's, from renut_nx_ultimate_base, ports up to 987): Mafia II's pch (and LR's) has no REX_GUEST_CAS_ORDER; its
// RexGuestCas is sequentially consistent (GCC's ldaxr / stlxr loop on ARMv8.0) with a run-time trailing barrier
// (g_rex_atomic_legacy_barrier). So without REX_GUEST_CAS_ORDER the exclusives here are ldaxr / stlxr, and the barrier
// follows when that flag is set: the order the loop had.
#pragma once

#include <cstdint>

#if defined(__aarch64__) && !defined(REX_GUEST_CAS_LEGACY) && !defined(REX_GUEST_CAS_SEQ_CST) && !defined(REX_NX_CENSUS_ON) && \
    !defined(REX_INTERLOCKED_OFF)
#define REX_INTERLOCKED 1

namespace rex::ppc {

// The word before, as it lies in memory (big-endian); the sum is stored. Sub: a constant below zero as a subtraction, so that
// it fits into the instruction.
#define REX_IL_ASM_(LOAD, OP, STORE)                                                                                    \
  __asm__ __volatile__("prfm pstl1keep, %3\n1:\t" LOAD " %w0, %3\n\trev %w1, %w0\n\t" OP " %w1, %w1, %w4\n\trev %w1, %w1\n\t" \
                       STORE " %w2, %w1, %3\n\tcbnz %w2, 1b"                                                             \
                       : "=&r"(old), "=&r"(sum), "=&r"(failed), "+Q"(*p)                                                \
                       : "rI"(k)                                                                                        \
                       : "memory")
// tw2de: kRelease, the store as a store-release (stlxr), and "memory": with ldaxr / stlxr the pair orders other
// accesses as the sequentially consistent compare-and-swap did, so the compiler must not move them across it either.
template <bool kAcquire, bool kRelease, bool kSub>
[[gnu::always_inline]] inline uint32_t InterlockedAdd(uint32_t* p, uint32_t k) {
  uint32_t old, sum, failed;
  if constexpr (kAcquire && kRelease && kSub) REX_IL_ASM_("ldaxr", "sub", "stlxr");
  else if constexpr (kAcquire && kRelease) REX_IL_ASM_("ldaxr", "add", "stlxr");
  else if constexpr (kAcquire && kSub) REX_IL_ASM_("ldaxr", "sub", "stxr");
  else if constexpr (kAcquire) REX_IL_ASM_("ldaxr", "add", "stxr");
  else if constexpr (kSub) REX_IL_ASM_("ldxr", "sub", "stxr");
  else REX_IL_ASM_("ldxr", "add", "stxr");
  return old;
}
#undef REX_IL_ASM_
// Game-code idea 253 (2026-12-14): both values out of the loop that makes them, the word before (its 32 bits, the rest zero) and
// the sum (all 64 bits, as addi gives it): the swap and the sum were made again behind the loop, at every reference count.
struct InterlockedPair {
  uint64_t before, sum;
};
#define REX_IL_ASM_(LOAD, OP, STORE)                                                                                    \
  __asm__ __volatile__("prfm pstl1keep, %4\n1:\t" LOAD " %w0, %4\n\trev %w0, %w0\n\t" OP " %x1, %x0, %x5\n\trev %w2, %w1\n\t" \
                       STORE " %w3, %w2, %4\n\tcbnz %w3, 1b"                                                             \
                       : "=&r"(out.before), "=&r"(out.sum), "=&r"(stored), "=&r"(failed), "+Q"(*p)                       \
                       : "rI"(k)                                                                                        \
                       : "memory")
template <bool kAcquire, bool kRelease, bool kSub>
[[gnu::always_inline]] inline InterlockedPair InterlockedAddBoth(uint32_t* p, uint64_t k) {
  InterlockedPair out;
  uint32_t stored, failed;
  if constexpr (kAcquire && kRelease && kSub) REX_IL_ASM_("ldaxr", "sub", "stlxr");
  else if constexpr (kAcquire && kRelease) REX_IL_ASM_("ldaxr", "add", "stlxr");
  else if constexpr (kAcquire && kSub) REX_IL_ASM_("ldaxr", "sub", "stxr");
  else if constexpr (kAcquire) REX_IL_ASM_("ldaxr", "add", "stxr");
  else if constexpr (kSub) REX_IL_ASM_("ldxr", "sub", "stxr");
  else REX_IL_ASM_("ldxr", "add", "stxr");
  return out;
}
#undef REX_IL_ASM_
// The word before; `to` (as it shall lie in memory) is stored.
template <bool kAcquire, bool kRelease>
[[gnu::always_inline]] inline uint32_t InterlockedSet(uint32_t* p, uint32_t to) {
  uint32_t old, failed;
  if constexpr (kAcquire && kRelease)
    __asm__ __volatile__("prfm pstl1keep, %2\n1:\tldaxr %w0, %2\n\tstlxr %w1, %w3, %2\n\tcbnz %w1, 1b" : "=&r"(old), "=&r"(failed), "+Q"(*p) : "r"(to) : "memory");
  else if constexpr (kAcquire)
    __asm__ __volatile__("prfm pstl1keep, %2\n1:\tldaxr %w0, %2\n\tstxr %w1, %w3, %2\n\tcbnz %w1, 1b" : "=&r"(old), "=&r"(failed), "+Q"(*p) : "r"(to) : "memory");
  else
    __asm__ __volatile__("prfm pstl1keep, %2\n1:\tldxr %w0, %2\n\tstxr %w1, %w3, %2\n\tcbnz %w1, 1b" : "=&r"(old), "=&r"(failed), "+Q"(*p) : "r"(to) : "memory");
  return old;
}

}  // namespace rex::ppc

#if defined(REX_GUEST_CAS_ORDER)
#define REX_INTERLOCKED_ACQUIRE_ (REX_GUEST_CAS_ORDER != __ATOMIC_RELAXED)
#define REX_INTERLOCKED_RELEASE_ (REX_GUEST_CAS_ORDER == __ATOMIC_SEQ_CST)
#define REX_INTERLOCKED_LEGACY_ ((void)0)
#else  // tw2de: the pch's sequentially consistent RexGuestCas and its run-time legacy barrier
#define REX_INTERLOCKED_ACQUIRE_ true
#define REX_INTERLOCKED_RELEASE_ true
// tw2de (2026-12-23, from FNXF XIII-LR's of 2026-12-20, mf2_nx's): the barrier's run-time test only with REX_ATOMIC_LEGACY_BARRIER_SWITCH (as tools/guest_cas.py's
// RexGuestCas): nothing in MF2 or LR sets the byte, so by default no load and branch after every pair.
#if defined(REX_ATOMIC_LEGACY_BARRIER_SWITCH)
extern "C" unsigned char g_rex_atomic_legacy_barrier;
#define REX_INTERLOCKED_LEGACY_ \
  do { if (__builtin_expect(g_rex_atomic_legacy_barrier, 0)) __asm__ __volatile__("dmb ish" ::: "memory"); } while (0)
#else
#define REX_INTERLOCKED_LEGACY_ ((void)0)
#endif
#endif
// T: the register that gets the word as it was, S: the one that gets the sum (T itself, mostly), K: a constant, or another
// register's 64 bits; CARD: the store's mark.
#if !defined(REX_INTERLOCKED_SUM_AGAIN)  // (CMake RENUT_INTERLOCKED_PAIR=OFF: the sum made again)
#define REX_INTERLOCKED_ADD(T, S, RES, EA, K, CARD)                                                                     \
  do {                                                                                                                  \
    const uint32_t rex_il_ea_ = (EA);                                                                                   \
    const int64_t rex_il_k_ = (int64_t)(K);                                                                             \
    uint32_t* const rex_il_p_ = reinterpret_cast<uint32_t*>(REX_RAW_ADDR(rex_il_ea_));                                  \
    CARD(rex_il_ea_);                                                                                                   \
    const rex::ppc::InterlockedPair rex_il_o_ =                                                                         \
        __builtin_constant_p(rex_il_k_) && rex_il_k_ < 0                                                                \
            ? rex::ppc::InterlockedAddBoth<REX_INTERLOCKED_ACQUIRE_, REX_INTERLOCKED_RELEASE_, true>(                   \
                  rex_il_p_, (uint64_t)-rex_il_k_)                                                                      \
            : rex::ppc::InterlockedAddBoth<REX_INTERLOCKED_ACQUIRE_, REX_INTERLOCKED_RELEASE_, false>(                  \
                  rex_il_p_, (uint64_t)rex_il_k_);                                                                      \
    REX_INTERLOCKED_LEGACY_;                                                                                            \
    (RES).u32 = __builtin_bswap32((uint32_t)rex_il_o_.before);                                                          \
    (T).u64 = rex_il_o_.before;                                                                                         \
    (S).u64 = rex_il_o_.sum;                                                                                            \
    (void)(RES);                                                                                                        \
  } while (0)
#else
#define REX_INTERLOCKED_ADD(T, S, RES, EA, K, CARD)                                                                     \
  do {                                                                                                                  \
    const uint32_t rex_il_ea_ = (EA);                                                                                   \
    const int64_t rex_il_k_ = (int64_t)(K);                                                                             \
    uint32_t* const rex_il_p_ = reinterpret_cast<uint32_t*>(REX_RAW_ADDR(rex_il_ea_));                                  \
    CARD(rex_il_ea_);                                                                                                   \
    if (__builtin_constant_p(rex_il_k_) && rex_il_k_ < 0)                                                               \
      (RES).u32 = rex::ppc::InterlockedAdd<REX_INTERLOCKED_ACQUIRE_, REX_INTERLOCKED_RELEASE_, true>(            \
          rex_il_p_, (uint32_t)-rex_il_k_);                                                                             \
    else                                                                                                                \
      (RES).u32 = rex::ppc::InterlockedAdd<REX_INTERLOCKED_ACQUIRE_, REX_INTERLOCKED_RELEASE_, false>(           \
          rex_il_p_, (uint32_t)rex_il_k_);                                                                              \
    REX_INTERLOCKED_LEGACY_;                                                                                            \
    (T).u64 = __builtin_bswap32((RES).u32);                                                                             \
    (S).s64 = (T).s64 + rex_il_k_;                                                                                      \
  } while (0)
#endif
// T: the register that gets the word as it was, V: what is stored (the register's low 32 bits).
#define REX_INTERLOCKED_SET(T, RES, EA, V, CARD)                                                                        \
  do {                                                                                                                  \
    const uint32_t rex_il_ea_ = (EA);                                                                                   \
    uint32_t* const rex_il_p_ = reinterpret_cast<uint32_t*>(REX_RAW_ADDR(rex_il_ea_));                                  \
    CARD(rex_il_ea_);                                                                                                   \
    (RES).u32 = rex::ppc::InterlockedSet<REX_INTERLOCKED_ACQUIRE_, REX_INTERLOCKED_RELEASE_>(rex_il_p_,                  \
                                                                                __builtin_bswap32((uint32_t)(V))); \
    REX_INTERLOCKED_LEGACY_;                                                                                            \
    (T).u64 = __builtin_bswap32((RES).u32);                                                                             \
  } while (0)
// In front of any other lwarx loop: its line, to be written.
#define REX_INTERLOCKED_SOON(EA) __asm__ __volatile__("prfm pstl1keep, %0" : : "Q"(*reinterpret_cast<const uint32_t*>(REX_RAW_ADDR(EA))))
#endif
#if !defined(REX_INTERLOCKED_SOON)
#define REX_INTERLOCKED_SOON(EA) ((void)0)
#endif
