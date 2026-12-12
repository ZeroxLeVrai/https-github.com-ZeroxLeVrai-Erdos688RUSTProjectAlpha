"""Tests 0.4.1 (roadmap 10) — banc « Aegis-bv vs Clang -O3 ».

La sandbox CI n'a ni clang ni llvm-mca : les tests vérifient le CONTENU
déterministe du banc (50 blocs, 5 familles, parseables/évaluables,
émission C correcte) et le fail-soft du runner (aucune mesure inventée).
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "aegis_bv")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import suite  # noqa: E402
from ir import base_tests, prog_on_tests, validate_regs  # noqa: E402


class TestBenchSuite(unittest.TestCase):
    def test_exactly_50_benches_in_6_families(self):
        bs = suite.benches()
        self.assertEqual(len(bs), 50)
        fams = {}
        for b in bs:
            fams.setdefault(b["family"], 0)
            fams[b["family"]] += 1
        self.assertEqual(set(fams), {"hash", "crypto_ct", "div", "utf8",
                                     "base64", "simd"})
        self.assertTrue(all(v >= 8 for v in fams.values()))

    def test_all_benches_parse_and_evaluate(self):
        for b in suite.benches():
            validate_regs(b["prog"], b["consts"], b["n_inputs"])
            tests = base_tests(b["n_inputs"], b["width"])
            vals = prog_on_tests(b["prog"], b["consts"], b["n_inputs"],
                                 tests, b["width"])
            self.assertEqual(len(vals), len(tests), msg=b["name"])

    def test_suite_deterministic(self):
        a = suite.benches()
        b = suite.benches()
        self.assertEqual(a, b)

    def test_c_emission_non_simd(self):
        for b in suite.benches():
            if b["family"] == "simd":
                continue
            src = suite.c_source(b)
            self.assertIsNotNone(src, msg=b["name"])
            self.assertIn("return", src)
            self.assertNotIn(" xor ", src)
            self.assertNotIn(" mul ", src)

    def test_simd_family_has_no_c_port(self):
        """Fail-soft assumé : pas de portage C trivial pour les voies."""
        simd = [b for b in suite.benches() if b["family"] == "simd"]
        self.assertTrue(simd)
        for b in simd:
            self.assertIsNone(suite.c_source(b))

    def test_clang_metrics_fail_soft_without_tools(self):
        import shutil
        if shutil.which("clang") and shutil.which("llvm-mca"):
            self.skipTest("clang/llvm-mca présents : test de repli "
                          "inapplicable")
        b = suite.benches()[0]
        self.assertIsNone(suite.clang_metrics(b))

    def test_run_suite_without_optimize_fn(self):
        rows = suite.run_suite(limit=3)
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertIn("name", r)
            self.assertNotIn("aegis_after", r)


if __name__ == "__main__":
    unittest.main()
