#!/usr/bin/env python3
"""tw2de (2026-12-23, from FNXF XIII-LR's of 2026-12-20, from mf2_nx's, from renut_nx_ultimate_base's tools/prefetch_ahead.py, game-code ideas 174-177): prefetches of the
lines a guest load's pointer is about to miss, put into the generated code right at the load.

More than half of the hottest threads' time on the Switch can be loads waiting for memory. The A57 starts another miss
while one is open only for instructions within its 128-entry window, and its stride prefetcher does not follow
pointers: a walk over objects waits for each object's lines one after another. Which loads fetch such pointers, which
lines behind them miss and how far apart was measured on two Xenia recordings of the release game (the memtrace
patch), run through the base's model of the Switch's caches (miss_replay.exe, prefetch_tune.py). The rules, by the
address of the guest load (app/config/prefetch_ahead.txt; TW2's from the memtrace kit's search on two recordings of TW2):

    <address> lines <offset> ...          the loaded pointer's lines at these offsets
    <address> ahead <offset> ...          the lines so far from the load's own address (a walk through memory)
    <address> array <step> <offset> ...   and the lines of the pointer <step> bytes further on in the array the load reads
                                          (only on the same 4 KB page as the load's own word: that page is mapped)

An offset with an f behind it (2032f) goes into the L2 only. `lines` goes right after the load (it needs the pointer),
`ahead` and `array` right in front of it (the load may overwrite its own index: lwzx r9,r9,r11). The base's other
kinds (list, via, path, log, trail, fan, run) read memory behind a guessed pointer or need a helper thread: not here
(MF2's exception handler has no table of loads allowed to fault).

A prefetch is a hint: it changes no guest state and cannot fault. `array` reads one more word of the page the game is
about to read, and uses it as a prefetch's address and for nothing else.

The address of an instruction: its function's address, or the last label's (loc_XXXXXXXX:), plus 4 for each
instruction note after it (the generator writes one `// <instruction>` per instruction). The other passes add notes of
their own in a few places, so a rule whose file line says which instruction it is for (`# lwz r11,104(r31) ...`) goes
in only where the note at that address is that instruction; a rule whose note differs, or whose load is not a plain
REX_LOAD, is named at the end and left out.

Compiled in with CMake TW2DE_PREFETCH_AHEAD (ON; OFF: the statements are nothing). TW2DE_PREFETCH_AHEAD_L2 (CMake): every
line into the L2 only. No run-time test: mf2_nx's first form read a byte before every statement; once the rules were
tested on the console there (2026-12-20, the user: "game works fine, so you can remove those runtime flags") it went.

Runs last of tools/post_codegen_switch.py's passes (the load statements as the build compiles them; --restore at the
start takes the statements out, so no other pass sees them). Idempotent. TW2DE_PREFETCH_AHEAD=0 in the environment, or
no rules file: no statements.

  python tools/prefetch_ahead.py --gen app/generated/release [--rules FILE] [--restore] [--check]
"""
import argparse
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# tw2de: in app/config as in mf2_nx (not in app/: tools/leaf_dead_stores.py takes every address an app/*.txt names
# for a function whose address is taken, and the rules name their functions)
RULES = os.path.join(ROOT, 'app', 'config', 'prefetch_ahead.txt')
FUNC = re.compile(r'^DEFINE_REX_FUNC\w*\(sub_([0-9A-F]{8})\) \{')
LABEL = re.compile(r'^loc_([0-9A-F]{8}):')
NOTE = re.compile(r'^\t// ([a-z][\w.]*)(?: (.*))?$')
LOAD = re.compile(r'^\t((?:ctx\.|l_|ll_)?r\d+)\.u64 = REX_LOAD(?P<d>_D)?_U32\((?P<args>.+)\);\s*$')
# Any plain load, for the rules that need its address only.
FROM = re.compile(r'^\t[^/]*\bREX_LOAD(?P<d>_D)?_[UF](?:8|16|32|64)(?:_R)?\((?P<args>[^()]+(?:\([^()]*\)[^()]*)*)\)')
OURS = re.compile(r'^\tREX_PF_(?:LINES|AHEAD|ARRAY)\(.*\);\s*$')
IN_FRONT = ('ahead', 'array')
KINDS = {'lines': 0, 'ahead': 0, 'array': 1}    # the numbers in front of the offsets
MARKER = '// tw2de: the lines a guest load is about to miss (tools/prefetch_ahead.py, app/config/prefetch_ahead.txt)\n'
END = '// (end of tools/prefetch_ahead.py)\n'
BLOCK = MARKER + '''#if defined(TW2DE_PREFETCH_AHEAD)
// Into the L1 (pldl1keep), or with TW2DE_PREFETCH_AHEAD_L2 the L2 only (pldl2keep); an offset with REX_PF_FAR: the L2.
#if defined(TW2DE_PREFETCH_AHEAD_L2)
#define REX_PF_ONE_(h) __builtin_prefetch((h), 0, 2)
#else
#define REX_PF_ONE_(h) __builtin_prefetch((h), 0, 3)
#endif
#define REX_PF_TWO_(h) __builtin_prefetch((h), 0, 2)
#define REX_PF_FAR 0x1000000
[[gnu::always_inline]] static inline void rex_pf_one_(const uint8_t* host, int off) {
  if (off >= REX_PF_FAR / 2)
    REX_PF_TWO_(host + (off - REX_PF_FAR));
  else
    REX_PF_ONE_(host + off);
}
// All lines of one target (constants: one prefetch each is left).
template <class... O>
[[gnu::always_inline]] static inline void rex_pf_lines_(const uint8_t* base, u32 p, O... off) {
  const uint8_t* const host = (const uint8_t*)REX_RAW_ADDR(p);
  (rex_pf_one_(host, off), ...);
}
// An array of pointers: the entry `step` bytes after the one at ea, when it is on the same 4 KB page (the game reads there).
template <class... O>
[[gnu::always_inline]] static inline void rex_pf_array_(const uint8_t* base, u32 ea, u32 step, O... off) {
  if (((ea ^ (ea + step)) >> 12) == 0) [[likely]] {
    const u32 q = __builtin_bswap32(*(const volatile u32*)REX_RAW_ADDR(ea + step));
    rex_pf_lines_(base, q, off...);
  }
}
#define REX_PF_IF_(...) ((void)(__VA_ARGS__))
#define REX_PF_LINES(p, site, ...) REX_PF_IF_(rex_pf_lines_(base, (u32)(p), __VA_ARGS__))
#define REX_PF_AHEAD(ea, site, ...) REX_PF_IF_(rex_pf_lines_(base, (u32)(ea), __VA_ARGS__))
#define REX_PF_ARRAY(ea, site, step, ...) REX_PF_IF_(rex_pf_array_(base, (u32)(ea), (u32)(step), __VA_ARGS__))
#else
#define REX_PF_LINES(p, site, ...) ((void)0)
#define REX_PF_AHEAD(ea, site, ...) ((void)0)
#define REX_PF_ARRAY(ea, site, step, ...) ((void)0)
#endif
''' + END


def spell(x):
    """A rule's number in the generated code: an offset as it is, one into the L2 (a tuple) with REX_PF_FAR."""
    return 'REX_PF_FAR %s %d' % ('-' if x[0] < 0 else '+', abs(x[0])) if isinstance(x, tuple) else str(x)


def number(x, far):
    if x.endswith('f') and not x.startswith('0x'):
        assert far
        return (int(x[:-1], 0),)
    return int(x, 0)


def squeeze(text):
    return re.sub(r'\s+', '', text)


def load_rules(path):
    """{address: [(kind, numbers, the instruction the line names or None)]}"""
    rules = {}
    for n, raw in enumerate(open(path, encoding='utf-8'), 1):
        q, _, note = raw.partition('#')
        q = q.split()
        if not q:
            continue
        try:
            at, kind = int(q[0], 16), q[1]
            own = KINDS[kind]
            num = [number(x, k >= own) for k, x in enumerate(q[2:])]
            assert len(num) > own
            assert all(-65536 < (x[0] if isinstance(x, tuple) else x) < 65536 for x in num)
        except (ValueError, IndexError, KeyError, AssertionError):
            sys.exit(f'prefetch_ahead: {os.path.basename(path)}:{n}: not a rule (lines, ahead, array): {raw.strip()}')
        m = re.match(r'\s*([a-z][\w.]*\s+[^\s:]+)', note)
        rules.setdefault(at, []).append((kind, num, squeeze(m.group(1)) if m else None))
    return rules


def statement(kind, num, reg, ea, at):
    n = ', '.join(spell(x) for x in num) or '0'
    if kind == 'lines':
        return f'\tREX_PF_LINES({reg}.u32, 0x{at:08X}u, {n});'
    return f'\tREX_PF_{kind.upper()}({ea}, 0x{at:08X}u, {n});'


def one(text, rules, done, wrong, off):
    out, func, k = [], None, 0
    for l in text.split('\n'):
        if OURS.match(l):
            continue
        out.append(l)
        m = FUNC.match(l)
        if m:
            func, k, note = int(m.group(1), 16), 0, None
            continue
        if func is None:
            continue
        m = LABEL.match(l)
        if m:
            func, k, note = int(m.group(1), 16), 0, None
            continue
        m = NOTE.match(l)
        if m:
            k, note = k + 1, squeeze(l[4:])
            continue
        if off or not k:
            continue
        at = func + 4 * (k - 1)
        if at not in rules or at in done:
            continue
        if any(want is not None and want != note for _, _, want in rules[at]):
            wrong.add(at)
            continue
        if all(kind == 'ahead' for kind, _, _ in rules[at]):
            m, reg = FROM.match(l), ''
        else:
            m = LOAD.match(l)
            reg = m.group(1) if m else ''
        if not m:
            continue
        ea = m.group('args')
        if m.group('d'):
            a, _, d = ea.rpartition(', ')
            ea = f'{a} + {d}'
        # (those in front of the load first: after one behind it, the last line is not the load any more)
        for kind, num, _ in sorted(rules[at], key=lambda r: r[0] not in IN_FRONT):
            new = statement(kind, num, reg, ea, at)
            if kind in IN_FRONT:
                out.insert(len(out) - 1, new)
            else:
                out.append(new)
        done.add(at)
        wrong.discard(at)
    return '\n'.join(out)


def write_pch(gen, text, check=False):
    """The block of the pch replaced by text ('' takes it out); a change of the pch rebuilds the tree."""
    pch = glob.glob(os.path.join(gen, '*_pch.h'))[0]
    old = new = open(pch, encoding='utf-8', newline='').read()
    if MARKER in new:
        i = new.index(MARKER)
        new = new[:i] + text + new[new.index(END, i) + len(END):]
    elif text:
        new = new.rstrip('\n') + '\n' + text
    if new != old and not check:
        open(pch, 'w', encoding='utf-8', newline='').write(new)
    return new != old


def module_span(gen):
    """The guest addresses of the tree's module: its lowest declared function's 16 MB (each module's image starts on such a
    boundary: 0x82000000, 0x88000000); None when the tree declares none."""
    low = None
    for f in glob.glob(os.path.join(gen, '*_funcs*.h')):
        for m in re.finditer(r'DECLARE_REX_FUNC\(sub_([0-9A-F]{8})\)', open(f, encoding='utf-8', errors='ignore').read()):
            a = int(m.group(1), 16)
            low = a if low is None else min(low, a)
    return None if low is None else (low & ~0xFFFFFF, (low & ~0xFFFFFF) + 0x1000000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gen', required=True)
    ap.add_argument('--rules', default=RULES)
    ap.add_argument('--restore', action='store_true')
    ap.add_argument('--check', action='store_true', help='change nothing, say what would change')
    a = ap.parse_args()
    off = a.restore or os.environ.get('TW2DE_PREFETCH_AHEAD', '1') == '0' or not os.path.isfile(a.rules)
    rules, done, wrong, files = {} if off else load_rules(a.rules), set(), set(), 0
    span = module_span(a.gen)
    if span:      # one rules file for every module: here only this module's (none: nothing put in, the pch as it was)
        rules = {at: r for at, r in rules.items() if span[0] <= at < span[1]}
        if not rules:
            off = True
    for path in sorted(glob.glob(os.path.join(a.gen, '*_recomp[._]*.cpp'))):
        old = open(path, encoding='utf-8', newline='').read()
        if off and 'REX_PF_' not in old:
            continue
        new = one(old, rules, done, wrong, off)
        if new != old:
            files += 1
            if not a.check:
                open(path, 'w', encoding='utf-8', newline='').write(new)
    pch = write_pch(a.gen, '' if off else BLOCK, a.check)
    if wrong - done:
        print('prefetch_ahead: another instruction at ' + ', '.join('%08X' % x for x in sorted(wrong - done)) + ': left out')
    gone = sorted(set(rules) - done - wrong)
    if gone:
        print('prefetch_ahead: no plain load (a 32-bit one, but for ahead) at ' + ', '.join('%08X' % x for x in gone))
    print('prefetch_ahead: %s%s' % ('restored' if a.restore else 'no rules for this module' if off else
                                    '%d of %d places in' % (len(done), len(rules)),
                                    (' (would change %d files%s)' % (files, ' and the pch' if pch else '')) if a.check else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
