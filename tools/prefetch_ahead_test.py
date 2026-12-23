#!/usr/bin/env python3
"""tw2de (2026-12-23, from FNXF XIII-LR's): tools/prefetch_ahead.py on a small tree: where each kind's statement goes, the note check, the
label counting, another module's tree, --restore and a second run.

  python tools/prefetch_ahead_test.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prefetch_ahead.py')

FUNCS = 'DECLARE_REX_FUNC(sub_88001000);\nDECLARE_REX_FUNC(sub_88002000);\n'
PCH = '#pragma once\n// the pch\n'
CODE = '''#include "t_funcs.0.h"

DEFINE_REX_FUNC(sub_88001000) {
	REX_FUNC_PROLOGUE();
	// mr r31,r3
	r31.u64 = ctx.r3.u64;
	// lwz r11,104(r31)
	r11.u64 = REX_LOAD_U32(r31.u32 + 104);
	// lwzx r9,r9,r11
	ctx.r9.u64 = REX_LOAD_U32(ctx.r9.u32 + r11.u32);
loc_88001010:
	REX_LOOP_BARRIER();
	// lfs f13,4(r10)
	ctx.f13.f64 = double(REX_LOAD_F32(ctx.r10.u32 + 4));
	// lwz r3,8(r31)
	ctx.r3.u64 = REX_LOAD_U32(r31.u32 + 8);
	// stw r3,12(r31)
	REX_STORE_U32(r31.u32 + 12, ctx.r3.u32);
	// blr
	return;
}

DEFINE_REX_FUNC(sub_88002000) {
	// lwz r4,0(r5)
	ctx.r4.u64 = REX_LOAD_U32(ctx.r5.u32 + 0);
	// blr
	return;
}
'''
RULES = '''# a test's rules
88001004 lines 0 64 128f    # lwz r11,104(r31) in sub_88001000
88001004 ahead -128         # lwz r11,104(r31) in sub_88001000
88001008 array 4 0 32       # lwzx r9,r9,r11 in sub_88001000
88001010 ahead 128f         # lfs f13,4(r10) in sub_88001000
88001014 lines 16           # lwz r3,99(r31) in sub_88001000: the note says otherwise: left out
88001018 lines 0            # stw r3,12(r31): a store: no load there
88002000 lines 8            # lwz r4,0(r5)
82001000 lines 8            # lwz r4,0(r5): another module's address, not in this tree
'''
WANT = '''	// lwz r11,104(r31)
	REX_PF_AHEAD(r31.u32 + 104, 0x88001004u, -128);
	r11.u64 = REX_LOAD_U32(r31.u32 + 104);
	REX_PF_LINES(r11.u32, 0x88001004u, 0, 64, REX_PF_FAR + 128);
	// lwzx r9,r9,r11
	REX_PF_ARRAY(ctx.r9.u32 + r11.u32, 0x88001008u, 4, 0, 32);
	ctx.r9.u64 = REX_LOAD_U32(ctx.r9.u32 + r11.u32);
loc_88001010:
	REX_LOOP_BARRIER();
	// lfs f13,4(r10)
	REX_PF_AHEAD(ctx.r10.u32 + 4, 0x88001010u, REX_PF_FAR + 128);
	ctx.f13.f64 = double(REX_LOAD_F32(ctx.r10.u32 + 4));
	// lwz r3,8(r31)
	ctx.r3.u64 = REX_LOAD_U32(r31.u32 + 8);
	// stw r3,12(r31)
'''


def run(gen, rules, *more):
    r = subprocess.run([sys.executable, TOOL, '--gen', gen, '--rules', rules] + list(more), capture_output=True, text=True)
    if r.returncode:
        sys.exit('prefetch_ahead_test: the tool failed:\n' + r.stdout + r.stderr)
    return r.stdout


def main():
    tmp = tempfile.mkdtemp()
    try:
        gen = os.path.join(tmp, 'gen')
        os.makedirs(gen)
        files = {'t_funcs.0.h': FUNCS, 't_pch.h': PCH, 't_recomp.0.cpp': CODE}
        for name, text in files.items():
            open(os.path.join(gen, name), 'w', newline='').write(text)
        rules = os.path.join(tmp, 'rules.txt')
        open(rules, 'w').write(RULES)
        out = run(gen, rules)
        code = open(os.path.join(gen, 't_recomp.0.cpp')).read()
        pch = open(os.path.join(gen, 't_pch.h')).read()
        bad = []
        if WANT not in code:
            bad.append('the statements of sub_88001000 are not where they belong:\n' + code)
        if '\tREX_PF_LINES(ctx.r4.u32, 0x88002000u, 8);\n' not in code:
            bad.append('no lines statement in sub_88002000')
        if 'another instruction at 88001014' not in out or 'no plain load (a 32-bit one, but for ahead) at 88001018' not in out:
            bad.append('the left-out rules are not named:\n' + out)
        if '82001000' in out or '4 of 6 places in' not in out:
            bad.append('another module\'s rule counted, or a wrong count:\n' + out)
        if 'pf_on_' in pch or '#define REX_PF_LINES' not in pch:
            bad.append('the pch has no block')
        once = {n: open(os.path.join(gen, n)).read() for n in files}
        run(gen, rules)
        if any(open(os.path.join(gen, n)).read() != once[n] for n in files):
            bad.append('a second run changed the tree')
        run(gen, rules, '--restore')
        if any(open(os.path.join(gen, n), newline='').read() != files[n] for n in files):
            bad.append('--restore did not give the tree back')
        other = os.path.join(tmp, 'other')
        os.makedirs(other)
        for name, text in files.items():
            open(os.path.join(other, name), 'w', newline='').write(text.replace('sub_8800', 'sub_8300'))
        if 'no rules for this module' not in run(other, rules) or open(os.path.join(other, 't_pch.h')).read() != PCH:
            bad.append("another module's tree was changed")
        os.environ['TW2DE_PREFETCH_AHEAD'] = '0'
        if 'no rules' not in run(gen, rules) or 'REX_PF_' in open(os.path.join(gen, 't_recomp.0.cpp')).read():
            bad.append('TW2DE_PREFETCH_AHEAD=0 put statements in')
        if bad:
            print('prefetch_ahead_test: FAIL\n' + '\n'.join(bad))
            return 1
        print('prefetch_ahead_test: PASS')
        return 0
    finally:
        shutil.rmtree(tmp)


if __name__ == '__main__':
    sys.exit(main())
