#!/usr/bin/env python3
"""Return addresses no code reads, left out (post-codegen step; tw2de, 2026-12-19, from mf2_nx of 2026-12-18).

Why. Every guest `bl` becomes `ctx.lr = <return address>;` and the call: a 64-bit constant built in two or three
instructions and stored to the context (288,824 of them in mf2_nx's release DLL's tree). Most are read by nothing:
  - the save / restore helpers (__savegprlr_N and the others) whose calls the generator leaves out (their registers
    are locals): the `ctx.lr = K;` of their `bl` stays, and nothing after it reads lr before the next call writes it;
  - calls of functions that never read lr: a function reads lr with `mflr` in its prologue (r12, for the save helper
    or its own stack slot), and in the functions whose save helper is left out that r12 is a local nothing reads.
In mf2_nx's car scene of chapter 2 (its run c2m) these stores and their constants were about 3 % of the main thread's samples in
recompiled code and 2 % of the game's Render thread's (mf2_nx's NOTES.md, 2026-12-18).

What. Per function, a backward liveness of lr over its guest instructions (tools/leaf_dead_stores.py's parser: the
instruction comments, labels, gotos, switches, tail calls), with the statements' own lr effects in order:
  - written: `ctx.lr = <anything>;` (bl, mtlr), and a call of __restgprlr_N (it does `ctx.lr = ctx.r12`); a write
    inside an `if (...)` line kills nothing;
  - read: any other statement naming ctx.lr, except `rN.u64 = ctx.lr;` into a local of the function nothing else in
    the body reads (mflr whose register is dead in the C++ code); every call of something not in the tree, not direct
    (a hooked sub_X, an import, a host helper other than the save / restore helpers, REX_CALL_INDIRECT, a promoted
    call, a mid-asm hook): a hook may read the caller's return address (mf2_nx's native collide, job wake and
    movie wait hooks do). A trap reads nothing (ppc_trap logs and goes on; __builtin_trap ends the game);
  - a direct call of an unhooked function (__imp__sub_X) reads lr exactly when lr is live at that function's entry
    (to a fixed point over the call graph: a tail call passes the caller's lr on).
At a function's exit lr is live only if a caller reads lr after a call before writing it again (none in the trees of
2026-12-18: the one read after a call, blrl's `old_lr`, follows its own write); the step checks this on the whole tree
and, where a caller does, keeps lr live at the callee's exits (or at every exit, for an indirect or host caller).
A `ctx.lr = 0x...;` statement whose value nothing can read becomes REX_LR_DEAD(0x...): nothing, or the store again
with REX_LR_DEAD_KEEP. Where the left-out store was a save helper's, lr after the function's return is now the
caller's own return address, as on the 360 (the helper's restore, left out with it, would have put it back).

Every run first turns REX_LR_DEAD back into the store and decides again (a re-run follows a changed tree: a new hook).

  python tools/dead_lr_stores.py --gen app/generated/release [--check] [--list FILE] | --restore
"""
import argparse
import collections
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leaf_dead_stores as lds  # noqa: E402

CONST_STORE = re.compile(r'^\tctx\.lr = (0x[0-9A-Fa-f]+);$')
DEAD = re.compile(r'^\tREX_LR_DEAD\((0x[0-9A-Fa-f]+)\);$')
WRITE = re.compile(r'(?<![\w.])ctx\.lr\s*=(?!=)')
MFLR_LOCAL = re.compile(r'^(r\d+)\.u64 = ctx\.lr;$')
CALL = re.compile(r'\b(__imp__)?sub_([0-9A-F]{8})\(ctx, base\)')
OTHER_CALL = re.compile(r'\b(\w+)\(ctx, base\)')
RESTORE_LR = re.compile(r'^__restgprlr_\d+$')
HELPERS = re.compile(r'^__(?:save|rest)(?:vmx|gprlr|fpr)_\d+$')
# Calls of unknown targets. A trap reads no lr: ppc_trap logs and goes on, __builtin_trap ends the program.
UNKNOWN = ('REX_CALL_INDIRECT', 'REX_PROMOTED')

W, R, U, C = 'W', 'R', 'U', 'C'  # write, read, unknown call (reads), direct call of a function of the tree


def chunks_of(lines):
    """The statement lines of each guest instruction, in parse_function's order (the same chunking)."""
    lines = lds.resolve_stubs(lines)
    out, cur = [], None
    for idx, line in enumerate(lines):
        if lds.LABEL.match(line):
            continue
        if lds.COMMENT.match(line):
            out.append([])
            cur = len(out) - 1
            continue
        if cur is not None and line.strip():
            out[cur].append((idx, line.strip()))
    return out


def dead_locals(lines):
    """The locals `PPCRegister rN{}` of a body that no statement reads (only assigned)."""
    declared = set(re.findall(r'^\tPPCRegister (r\d+)\{\};$', '\n'.join(lines), re.M))
    dead = set()
    for r in declared:
        tok = re.compile(r'(?<![\w.])%s\b' % r)
        target = re.compile(r'^\t%s\.\w+ = (.*)$' % r)
        read = False
        for line in lines:
            if line == '\tPPCRegister %s{};' % r or lds.COMMENT.match(line):
                continue
            t = target.match(line)
            text = t.group(1) if t else line
            if tok.search(text):
                read = True
                break
        if not read:
            dead.add(r)
    return dead


def events(line, dead):
    """The lr effects of one statement line, in order: (W, conditional) / (R,) / (U,) / (C, address)."""
    ev = []
    cond = line.startswith('if') or line.startswith('else')
    m = WRITE.search(line)
    if m:
        rhs = line[m.end():]
        if 'ctx.lr' in rhs:
            ev.append((R,))
        ev.append((W, cond))
        rest = line[:m.start()] + rhs
    else:
        rest = line
        if 'ctx.lr' in line:
            mm = MFLR_LOCAL.match(line)
            if not (mm and mm.group(1) in dead):
                ev.append((R,))
    # tw2de (2026-12-23): a promoted call (tools/indirect_calls.py) is one call, direct or else indirect: one unknown call. Its
    # parts taken one after the other looked like lr read after a call, which kept lr live at every function's exits (in
    # TW2's tree 84,576 stores left out instead of 149,789).
    if 'REX_PROMOTED_IS(' in rest and 'ctx.lr' not in line:
        return [(U,)]
    if any(u in rest for u in UNKNOWN):
        ev.append((U,))
    h = lds.HOOK_CALL.match(rest)
    if h and h.group(1) in (lds.MID_ASM_HOOKS or ()):
        ev.append((U,))
    calls = 0
    for mc in OTHER_CALL.finditer(rest):
        calls += 1
        name = mc.group(1)
        if re.match(r'^(?:__imp__)?sub_[0-9A-F]{8}$', name):
            ev.append((C, int(name[-8:], 16)) if name.startswith('__imp__') else (U,))  # sub_X: may be hooked
        elif RESTORE_LR.match(name):
            ev.append((W, cond))
        elif HELPERS.match(name):
            pass
        else:
            ev.append((U,))       # an import or a host function
    if rest.count('(ctx, base)') > calls:
        ev.append((U,))           # a call form not recognised (e.g. through a macro)
    return ev


class Fn:
    __slots__ = ('addr', 'path', 'start', 'nodes', 'ev', 'sites', 'callees', 'live_in', 'exit_live', 'ev_text')

    def __init__(self, addr, path, start):
        self.addr, self.path, self.start = addr, path, start
        self.exit_live = False


def load(gen):
    """address -> Fn, with each node's events and the const stores' places (file line indexes)."""
    lds.load_mid_asm_hooks(gen)
    fns = {}
    for path in sorted(glob.glob(os.path.join(gen, '*_recomp[._]*.cpp'))):
        lines = open(path, encoding='utf-8').read().split('\n')
        i = 0
        while i < len(lines):
            m = lds.HEAD.match(lines[i])
            if not m:
                i += 1
                continue
            j = i + 1
            while j < len(lines) and lines[j] != '}':
                j += 1
            body = lines[i + 1:j]
            f = Fn(int(m.group(1), 16), path, i + 1)
            f.nodes = lds.parse_function(body)
            dead = dead_locals(body)
            f.ev, f.sites, f.callees, f.ev_text = [], {}, set(), {}
            for n, chunk in enumerate(chunks_of(body)):
                evs = []
                for idx, text in chunk:
                    e = events(text, dead)
                    if CONST_STORE.match(body[idx]) and e == [(W, False)]:
                        f.sites[(n, len(evs))] = f.start + idx
                        f.ev_text[(n, len(evs))] = CONST_STORE.match(body[idx]).group(1)
                    for x in e:
                        if x[0] == C:
                            f.callees.add(x[1])
                    evs += e
                f.ev.append(evs)
            if len(f.ev) != len(f.nodes):
                sys.exit('dead_lr_stores: sub_%08X: %d nodes, %d chunks' % (f.addr, len(f.nodes), len(f.ev)))
            fns[f.addr] = f
            i = j + 1
    return fns


def transfer(evs, live, L, upto=0):
    """lr liveness before events evs[upto:], given the liveness after them (backward)."""
    for e in reversed(evs[upto:]):
        if e[0] == W:
            if not e[1]:
                live = False
        elif e[0] in (R, U):
            live = True
        elif L.get(e[1], True):   # a callee not in the tree reads everything
            live = True
    return live


def liveness(f, L):
    """Per node, lr live at its entry; returns live at the function's entry."""
    n = len(f.nodes)
    live_in = [False] * n
    changed = True
    while changed:
        changed = False
        for k in range(n - 1, -1, -1):
            node = f.nodes[k]
            out = (node.exit and f.exit_live) or any(live_in[s] for s in node.succ)
            v = transfer(f.ev[k], out, L)
            if v != live_in[k]:
                live_in[k] = v
                changed = True
    f.live_in = live_in
    return live_in[0] if n else False


def solve(fns):
    """L: address -> lr live at entry, to a fixed point (False first; a function turning live re-runs its callers)."""
    L = {a: False for a in fns}
    callers = collections.defaultdict(set)
    for f in fns.values():
        for c in f.callees:
            callers[c].add(f.addr)
    work = collections.deque(fns)
    queued = set(fns)
    while work:
        a = work.popleft()
        queued.discard(a)
        v = liveness(fns[a], L)
        if v and not L[a]:
            L[a] = True
            for c in callers[a]:
                if c not in queued:
                    queued.add(c)
                    work.append(c)
    return L


def after(f, n, i, L):
    """lr live right after event i of node n."""
    node = f.nodes[n]
    out = (node.exit and f.exit_live) or any(f.live_in[s] for s in node.succ)
    return transfer(f.ev[n], out, L, i + 1)


def post_call_reads(fns, L):
    """The calls after which lr is read before being written: [(caller, callee address or None for an unknown call)]."""
    found = []
    for f in fns.values():
        for n, evs in enumerate(f.ev):
            for i, e in enumerate(evs):
                if e[0] in (C, U) and after(f, n, i, L):
                    found.append((f.addr, e[1] if e[0] == C else None))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gen', required=True)
    ap.add_argument('--check', action='store_true', help='count only, write nothing')
    ap.add_argument('--restore', action='store_true', help='only turn REX_LR_DEAD back into the stores')
    ap.add_argument('--list', help='write every return-address store with its verdict to this file')
    a = ap.parse_args()
    if a.restore:
        print('dead_lr_stores: %d files restored' % restore(a.gen))
        return
    if not a.check:
        restore(a.gen)
    fns = load(a.gen)
    L = solve(fns)
    # exits: live where a caller reads lr after the call (the callee's exits; through a tail call, its callee's too),
    # at every exit after an unknown call that is followed by a read (its callee is not known)
    while True:
        marked = 0
        for caller, callee in post_call_reads(fns, L):
            targets = fns.values() if callee is None else [fns[callee]] if callee in fns else []
            for g in targets:
                if not g.exit_live:
                    g.exit_live = True
                    marked += 1
                    if marked <= 20:
                        print('dead_lr_stores: lr read after a call in sub_%08X: lr live at the exits of %s'
                              % (caller, 'every function' if callee is None else 'sub_%08X' % callee))
        if not marked:
            break
        L = solve(fns)
    dead = collections.defaultdict(list)
    sites = kept = 0
    listing = []
    for f in fns.values():
        for (n, i), line in sorted(f.sites.items()):
            sites += 1
            live = after(f, n, i, L)
            if live:
                kept += 1
            else:
                dead[f.path].append(line)
            if a.list:
                listing.append('sub_%08X %s %s' % (f.addr, f.ev_text[(n, i)], 'read' if live else 'dead'))
    if a.list:
        with open(a.list, 'w', encoding='utf-8') as out:
            out.write('\n'.join(listing) + '\n')
    print('dead_lr_stores: %d functions (%d with lr live at entry); %d return-address stores, %d read, %d left out'
          % (len(fns), sum(L.values()), sites, kept, sites - kept))
    if a.check:
        return
    install(a.gen, dead)


MARKER = '// tw2de: return addresses no code reads (tools/dead_lr_stores.py)'
END = '// (end of the macros of tools/dead_lr_stores.py)\n'
MACROS = MARKER + '''
#ifndef REX_LR_DEAD
#if defined(REX_LR_DEAD_KEEP)
#define REX_LR_DEAD(k) (ctx.lr = (k))
#else
#define REX_LR_DEAD(k) ((void)0)
#endif
#endif
''' + END


def restore(gen):
    n = 0
    for path in sorted(glob.glob(os.path.join(gen, '*_recomp[._]*.cpp'))):
        text = open(path, encoding='utf-8').read()
        new = re.sub(r'^\tREX_LR_DEAD\((0x[0-9A-Fa-f]+)\);$', r'\tctx.lr = \1;', text, flags=re.M)
        if new != text:
            open(path, 'w', encoding='utf-8', newline='\n').write(new)
            n += 1
    return n


def install(gen, dead):
    changed = 0
    for path, idxs in sorted(dead.items()):
        lines = open(path, encoding='utf-8').read().split('\n')
        for k in idxs:
            m = CONST_STORE.match(lines[k])
            if not m:
                sys.exit('dead_lr_stores: %s:%d is not a return-address store: %r' % (path, k + 1, lines[k]))
            lines[k] = '\tREX_LR_DEAD(%s);' % m.group(1)
        open(path, 'w', encoding='utf-8', newline='\n').write('\n'.join(lines))
        changed += 1
    pch = glob.glob(os.path.join(gen, '*_pch.h'))[0]
    text = open(pch, encoding='utf-8').read()
    if MACROS not in text:
        anchor = '#define REX_LOAD_U8(x)'
        if MARKER in text:
            start = text.index(MARKER)
            text = text[:start] + MACROS + text[text.index(END, start) + len(END):]
        elif anchor in text:
            text = text.replace(anchor, MACROS + anchor, 1)
        else:
            sys.exit('dead_lr_stores: no REX_LOAD_U8 in %s' % pch)
        open(pch, 'w', encoding='utf-8', newline='\n').write(text)
    print('dead_lr_stores: %d files written' % changed)


if __name__ == '__main__':
    main()
