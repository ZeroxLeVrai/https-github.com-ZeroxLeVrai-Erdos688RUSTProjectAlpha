import os
import tempfile
import unittest


class TestPhase23Features(unittest.TestCase):
    def test_sqlite_cache_round_trip(self):
        import cache
        old = os.environ.get("AEGIS_CACHE")
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "verified.sqlite3")
            os.environ["AEGIS_CACHE"] = path
            cache.clear()
            fp = "012345"
            entry = {"cost": 4, "prog": [["add", 0, 1, 0, 0]],
                     "consts": [0, 1], "n_inputs": 1}
            cache.store(fp, entry)
            self.assertEqual(cache._load()[fp]["cost"], 4)
            cache.clear()
        if old is None:
            os.environ.pop("AEGIS_CACHE", None)
        else:
            os.environ["AEGIS_CACHE"] = old

    def test_frontend_scalar_conversion_and_freeze(self):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                        "aegis_bv"))
        from frontend import parse_ll
        text = (
            "define i64 @f(i32 noundef %x) {\n"
            "entry:\n"
            "  %z = zext i32 %x to i64\n"
            "  %f = freeze i64 poison\n"
            "  %y = add i64 %z, %f\n"
            "  ret i64 %y\n"
            "}\n")
        prog, consts, n_inputs = parse_ll(text)
        self.assertEqual(n_inputs, 1)
        self.assertTrue(prog)
        self.assertTrue(all(op in ("add", "sub", "mul", "and", "or", "xor")
                            for op, *_ in prog))

    def test_vector_and_modern_attributes_accepted(self):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                        "aegis_bv"))
        from frontend import parse_ll
        text = (
            "define <8 x i32> @f(<8 x i32> noundef %x) {\n"
            "  %y = add <8 x i32> %x, %x\n"
            "  ret <8 x i32> %y\n"
            "}\n")
        prog, consts, n_inputs = parse_ll(text)
        self.assertEqual(n_inputs, 1)
        self.assertTrue(prog)

    def test_slicer_supports_six_inputs(self):
        from slicer import slice_prog
        prog = []
        n_base = 6
        for i in range(3):
            prog.append(("add", i, (i + 1) % 6,
                         0, 0))
        slices = slice_prog(prog, [0, 1], 6, max_ops=10, max_inputs=6)
        self.assertTrue(slices)
        self.assertLessEqual(slices[0]["n_inputs"], 6)

    def test_constant_time_rejects_division(self):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                        "aegis_bv"))
        from pipeline import optimize
        res = optimize([("udiv", 0, 1, 0, 0)], [0, 1], 2,
                       use_cache=False, lean="defer", constant_time=True,
                       verbose=False)
        self.assertEqual(res["status"], "FAILED")

    def test_polymorphic_lean_contains_forall_width(self):
        from lean_judge import build_polymorphic_lean
        code = build_polymorphic_lean(
            "phase23_generic", "(x + 1)", "(x + 1)", 1)
        self.assertIn("(w : Nat)", code)
        self.assertIn("BitVec w", code)

    def test_polymorphic_ring_mode_uses_omega(self):
        """0.4.1 — mode paramétrique algébrique : transfert toNat + omega,
        plus bv_decide (à la demande). Fail-closed : sans Lean réel, seule la
        forme du code généré est vérifiée ici."""
        from lean_judge import build_polymorphic_lean
        code = build_polymorphic_lean(
            "phase23_ring", "(x * 315)", "(x * 315)", 1, mode="ring")
        self.assertIn("BitVec.eq_of_toNat_eq", code)
        self.assertIn("omega", code)
        self.assertIn("(w : Nat)", code)

    def test_four_inputs_end_to_end_no_index_error(self):
        """0.4.1 — régression IndexError : egraph/pipeline supposaient 2
        entrées max ; le frontend LLVM accepte jusqu'à 6 paramètres. Chaîne
        complète (parse → e-graph → diff_check → Lean → export) sur 4 vars,
        sans Lean ni Bitwuzla (les oracles externes restent facultatifs)."""
        import random
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                        "aegis_bv"))
        from egraph import optimize_ir
        from frontend import parse_ll
        from ir import base_tests, input_names, prog_cost, prog_on_tests
        from lean_judge import build_lean
        from pipeline import diff_check
        from emitcode import emit_rust

        text = (
            "define i64 @f(i64 %a, i64 %b, i64 %c, i64 %d) {\n"
            "entry:\n"
            "  %x = xor i64 %a, %b\n"
            "  %y = xor i64 %c, %d\n"
            "  %r = add i64 %x, %y\n"
            "  ret i64 %r\n"
            "}\n")
        prog, consts, n = parse_ll(text)
        self.assertEqual(n, 4)

        for k in (1, 2, 3, 4, 5, 6):
            tests = base_tests(k)
            self.assertTrue(tests)
            for t in tests:
                if k >= 2:
                    self.assertEqual(len(t), k)
                else:
                    self.assertGreaterEqual(len(t), 1)

        got = optimize_ir(prog, consts, n)
        if got is not None:
            p2, c2, cost2 = got
            self.assertLessEqual(cost2, prog_cost(prog))
            tests = list(base_tests(n)) + \
                [tuple(random.Random(i).getrandbits(64) for _ in range(n))
                 for i in range(64)]
            self.assertEqual(prog_on_tests(p2, c2, n, tests),
                             prog_on_tests(prog, consts, n, tests))

        self.assertIsNone(diff_check(prog, consts, prog, consts, n, []))
        bad = [("add", 0, 1, 0, 0)]
        cex = diff_check(bad, consts, prog, consts, n, [])
        self.assertIsNotNone(cex)
        self.assertEqual(len(cex), 4)

        targ = "(x + y) + (z + t)"
        code = build_lean("four_vars", targ, targ, n)
        for name in input_names(4):
            self.assertIn(f"({name} : BitVec 64)", code)

        res = {"status": "PROVED", "prog": prog, "consts": consts,
               "hypotheses": [], "lean": "theorem t: True := trivial"}
        src = emit_rust(res, n, name="four_vars")
        for name in input_names(4):
            self.assertIn(f"{name}: u64", src)


if __name__ == "__main__":
    unittest.main()
