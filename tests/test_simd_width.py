"""Tests V15 — multi-largeur (BitVec 8/16/32/64/128) + SIMD 4×32.

Sémantique SWAR vérifiée contre une référence par voie ; émission Lean
(extractLsb'/++) ; compatibilité byte-exacte width=64 avec la V13 ; preuves
réelles bv_decide en 32 et 128 bits (0 skip en CI : lean/bitwuzla installés).
"""

import os
import random
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AEGIS = os.path.join(ROOT, "aegis_bv")
for _p in (AEGIS, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ir import (MASK, MASK128, SIMD_L32, SIMD_H32, ir_eval, parse_spec_ir,
                prog_on_tests, prog_to_lean, simd_lane_mask,
                simd_width_ok)  # noqa: E402

HAVE_LEAN = shutil.which("lean") is not None
try:
    import bitwuzla  # noqa: F401
    from smt_synth import symbolic_equiv_ir
    HAVE_BZ = True
except Exception:
    HAVE_BZ = False

RNG = random.Random(2026)


def ref_lanes(op, a, b):
    r = 0
    for k in range(4):
        la = (a >> (32 * k)) & 0xFFFFFFFF
        lb = (b >> (32 * k)) & 0xFFFFFFFF
        v = (la + lb) if op == "vadd32" else (la - lb)
        r |= (v & 0xFFFFFFFF) << (32 * k)
    return r


class TestSIMDSemantics(unittest.TestCase):
    def test_vadd_vsub_vs_lane_reference(self):
        for _ in range(2000):
            a, b = RNG.getrandbits(128), RNG.getrandbits(128)
            self.assertEqual(ir_eval("vadd32", a, b, 0, 128),
                             ref_lanes("vadd32", a, b))
            self.assertEqual(ir_eval("vsub32", a, b, 0, 128),
                             ref_lanes("vsub32", a, b))

    def test_vxor128(self):
        a, b = RNG.getrandbits(128), RNG.getrandbits(128)
        self.assertEqual(ir_eval("vxor128", a, b, 0, 128), a ^ b)

    def test_vshl32_all_amounts(self):
        for k in range(32):
            a = RNG.getrandbits(128)
            got = ir_eval("vshl32", a, k, 0, 128)
            exp = 0
            for i in range(4):
                exp |= (((a >> (32 * i)) & 0xFFFFFFFF) << k
                        & 0xFFFFFFFF) << (32 * i)
            self.assertEqual(got, exp, msg=f"k={k}")

    def test_vpshufb_high_bit_zeroes(self):
        a = RNG.getrandbits(128)
        idx = 0x80 | 3  # octet 0 : bit7 → 0 ; autres octets idx=0 → byte 0 de a
        idx = 0x00000000000000000000000000000083
        got = ir_eval("vpshufb", a, idx, 0, 128)
        self.assertEqual(got & 0xFF, 0)
        for i in range(1, 16):
            self.assertEqual((got >> (8 * i)) & 0xFF, a & 0xFF)

    def test_simd_rejected_outside_128(self):
        with self.assertRaises(ValueError):
            ir_eval("vadd32", 1, 2, 0, 64)

    def test_lane_mask(self):
        self.assertEqual(simd_lane_mask(0), MASK128)
        self.assertEqual(simd_lane_mask(31),
                         0x80000000800000008000000080000000)


class TestWidthEmission(unittest.TestCase):
    def test_width32_signature(self):
        code = prog_to_lean(parse_spec_ir("add:0,0"), [0, 1], 1, width=32)
        self.assertIn("+", code)
        from lean_judge import build_lean
        thm = build_lean("w32", code, code, 1, width=32)
        self.assertIn("(x : BitVec 32)", thm)
        self.assertNotIn("BitVec 64", thm)

    def test_width64_byte_compat_v13(self):
        # Émission V13 attendue, calculée à la main (chaîne exacte).
        # r2 pointe le registre constant contenant 3 (source de vérité du
        # shift, cf. ir.shift_amt) ; reg4 est le temporaire (x <<< 3).
        prog = [("shl", 0, 3, 0, 3), ("add", 4, 0, 0, 0)]
        consts = [0, 1, 3]
        expected = ("((x <<< 3) + x)")
        self.assertEqual(prog_to_lean(prog, consts, 1), expected)

    def test_simd_lean_uses_slices(self):
        prog = [("vadd32", 0, 1, 0, 0)]
        code = prog_to_lean(prog, [0, 1], 2, width=128)
        self.assertIn("BitVec.extractLsb'", code)
        self.assertIn("++", code)

    def test_vpshufb_static_emission(self):
        prog = [("vpshufb", 0, 1, 0, 0)]
        code = prog_to_lean(prog, [0x0F0E0D0C0B0A09080706050403020100], 1,
                            width=128)
        self.assertIn("BitVec.extractLsb'", code)
        self.assertIn("(0 : BitVec 8)", prog_to_lean(
            prog, [0x80808080808080808080808080808080], 1, width=128))


@unittest.skipUnless(HAVE_BZ, "bitwuzla indisponible")
class TestWidthSymbolic(unittest.TestCase):
    def test_width32_double_is_shl1(self):
        cand = [("shl", 0, 2, 0, 1)]
        spec = [("add", 0, 0, 0, 0)]
        ok, cex = symbolic_equiv_ir(cand, spec, [0, 1], 1, width=32,
                                    timeout_s=60)
        self.assertTrue(ok, msg=str(cex))

    def test_width128_vxor_self_is_zero(self):
        cand = [("vxor128", 0, 0, 0, 0)]
        spec = [("sub", 0, 0, 0, 0)]
        ok, cex = symbolic_equiv_ir(cand, spec, [0, 1], 1, width=128,
                                    timeout_s=60)
        self.assertTrue(ok, msg=str(cex))


@unittest.skipUnless(HAVE_LEAN, "lean indisponible")
class TestWidthLeanProofs(unittest.TestCase):
    def _prove(self, targ, cand, consts_t, consts_c, arity, width, name):
        from lean_judge import build_lean, run_lean
        code = build_lean(name,
                          prog_to_lean(targ, consts_t, arity, width=width),
                          prog_to_lean(cand, consts_c, arity, width=width),
                          arity, width=width)
        path = os.path.join(tempfile.mkdtemp(prefix="v15_simd_"),
                            f"{name}.lean")
        status, info, _dt = run_lean(code, path, arity, timeout=300)
        self.assertEqual(status, "OK", msg=str(info)[-400:])

    def test_lean32_double(self):
        self._prove([("add", 0, 0, 0, 0)], [("shl", 0, 2, 0, 1)],
                    [0, 1], [0, 1], 1, 32, "v15_w32_double")

    def test_lean128_vxor_self(self):
        self._prove([("sub", 0, 0, 0, 0)], [("vxor128", 0, 0, 0, 0)],
                    [0, 1], [0, 1], 1, 128, "v15_vxor_self")

    def test_lean128_vadd32_matches_swar(self):
        # spec = formule SWAR scalaire 128 bits ; cand = vadd32 (tranches).
        consts = [0, 1, SIMD_L32, SIMD_H32]
        spec = [("and", 0, 3, 0, 0), ("and", 1, 3, 0, 0),
                ("add", 5, 6, 0, 0), ("and", 0, 4, 0, 0),
                ("and", 1, 4, 0, 0), ("xor", 7, 8, 0, 0),
                ("xor", 10, 9, 0, 0)]
        # registres : 0=x 1=y 2=0 3=1 4=L 5=H ; t5=and x,L? — reconstruit :
        spec = [("and", 0, 4, 0, 0),   # 6 : x&L
                ("and", 1, 4, 0, 0),   # 7 : y&L
                ("add", 6, 7, 0, 0),   # 8
                ("and", 0, 5, 0, 0),   # 9 : x&H
                ("and", 1, 5, 0, 0),   # 10 : y&H
                ("xor", 8, 9, 0, 0),   # 11
                ("xor", 11, 10, 0, 0)] # 12
        cand = [("vadd32", 0, 1, 0, 0)]
        self._prove(spec, cand, consts, [0, 1], 2, 128, "v15_vadd_swar")


class TestLaneSynth041(unittest.TestCase):
    """0.4.1 (roadmap 8) — vpshufb 256/512 par blocs 128 bits + synthèse
    SIMD multi-instructions par voies (propose_lane_seq)."""

    def test_vpshufb_wide_is_per_128_lane(self):
        from ir import MASK128
        idx = (0x0F0E0D0C0B0A09080706050403020100
               | (0x000102030405060708090A0B0C0D0E0F0 << 128))
        a = RNG.getrandbits(256)
        got = ir_eval("vpshufb", a, idx, 0, 256)
        lo = ir_eval("vpshufb", a & int(MASK128), idx & int(MASK128), 0, 128)
        hi = ir_eval("vpshufb", (a >> 128) & int(MASK128),
                     (idx >> 128) & int(MASK128), 0, 128)
        self.assertEqual(got, (hi << 128) | lo)
        self.assertTrue(simd_width_ok("vpshufb", 256))
        self.assertTrue(simd_width_ok("vpshufb", 512))
        self.assertFalse(simd_width_ok("vpshufb", 64))
        self.assertFalse(simd_width_ok("vpmovmskb", 256))

    def test_vpshufb_wide_lean_emission_per_lane(self):
        from ir import MASK128
        mask = 0x0F | (0x0F << 128)
        code = prog_to_lean([("vpshufb", 0, 1, 0, 0)], [mask], 1, width=256)
        self.assertIn("extractLsb' 248 8", code)
        code128 = prog_to_lean([("vpshufb", 0, 1, 0, 0)],
                               [mask & int(MASK128)], 1, width=128)
        self.assertIn("extractLsb' 120 8", code128)
        self.assertNotIn("extractLsb' 128", code128)

    def test_vpshufb_simd_emission(self):
        from emit_simd import emit_simd_c, emit_simd_rust
        from ir import MASK128
        mask = 0x0F | (0x0F << 128)
        res = {"status": "PROVED", "width": 256, "hypotheses": [],
               "prog": [("vpshufb", 0, 1, 0, 0)], "consts": [mask],
               "lean": "cert"}
        c = emit_simd_c(res, 1)
        self.assertIn("_mm256_shuffle_epi8(x, c0)", c)
        rs = emit_simd_rust(res, 1)
        self.assertIn("_mm256_shuffle_epi8(x, c0)", rs)
        res128 = dict(res, width=128, consts=[mask & int(MASK128)])
        rs128 = emit_simd_rust(res128, 1)
        self.assertIn("_mm_shuffle_epi8(x, c0)", rs128)
        self.assertIn("ssse3", rs128)

    def test_lane_seq_multi_instruction_256(self):
        from lut3_synth import propose_lane_seq, _pshufb_rot_mask
        spec = [("vshl32", 0, 4, 0, 0), ("xor", 5, 1, 0, 0)]
        r = propose_lane_seq(spec, [0, 1, 4], 2, width=256)
        self.assertEqual(
            r, ([("vshl32", 0, 2, 0, 0), ("vxor256", 3, 1, 0, 0)], [4], 2))
        r2 = propose_lane_seq([("vpshufb", 0, 2, 0, 0)],
                              [_pshufb_rot_mask(8, 2)], 2, width=256)
        self.assertIsNotNone(r2)
        self.assertEqual(r2[0], [("vpshufb", 0, 2, 0, 0)])

    def test_lane_seq_generic_widths(self):
        from lut3_synth import propose_lane_seq
        self.assertEqual(
            propose_lane_seq([("vadd32", 0, 1, 0, 0)], [0, 1], 2, width=512),
            ([("vadd32", 0, 1, 0, 0)], [], 1))
        self.assertEqual(
            propose_lane_seq([("xor", 0, 1, 0, 0)], [0, 1], 2, width=512),
            ([("vxor512", 0, 1, 0, 0)], [], 1))
        self.assertEqual(
            propose_lane_seq([("vadd32", 0, 1, 0, 0)], [0, 1], 2, width=128),
            ([("vadd32", 0, 1, 0, 0)], [], 1))

    def test_lane_seq_rejects_cross_lane_specs(self):
        """Fail-closed : un add scalaire (retenu inter-voies) ou un shl
        scalaire (bits traversant les frontières de voies 32) n'est JAMAIS
        remplacé par une séquence par voies."""
        from lut3_synth import propose_lane_seq
        self.assertIsNone(
            propose_lane_seq([("add", 0, 1, 0, 0)], [0, 1], 2, width=256))
        self.assertIsNone(
            propose_lane_seq([("shl", 0, 4, 0, 0), ("xor", 5, 1, 0, 0)],
                             [0, 1, 4], 2, width=256))
        self.assertIsNone(propose_lane_seq([("add", 0, 1, 0, 0)], [0, 1],
                                           3, width=256))


if __name__ == "__main__":
    unittest.main()
