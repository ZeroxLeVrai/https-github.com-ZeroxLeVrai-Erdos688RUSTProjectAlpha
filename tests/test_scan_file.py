"""Tests V15 — scanner multi-blocs : découpe de fichiers COMPLETS (.ll/.wat),
réutilisation intégrale de parse_ll/parse_wat, rapport honnête, artefact
global uniquement si toute la suite Lean passe."""

import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AEGIS = os.path.join(ROOT, "aegis_bv")
for _p in (AEGIS, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontend import scan_ll_blocks, scan_wat_blocks, scan_blocks  # noqa: E402
from ir import prog_on_tests  # noqa: E402

HAVE_ALL = all(shutil.which(t) for t in ("lean", "rustc"))

LL_FULL = """
define i64 @f1(i64 %x) {
  %a = mul i64 %x, 2
  ret i64 %a
}
define i64 @f2(i64 %x) {
  %a = mul i64 %x, 4
  ret i64 %a
}
define i64 @imp(i64 %x, ptr %q) {
entry:
  %a = add i64 %x, 3
  %p = load i64, ptr %q
  store i64 %a, ptr %q
  %b = mul i64 %a, 2
  ret i64 %b
}
"""

WAT_FULL = """
(module
  (func (export "f") (param i64) (result i64)
    (i64.mul (local.get 0) (i64.const 2)))
  (func (export "g") (param i64) (result i64)
    (i64.add (local.get 0) (local.get 0))))
"""


class TestScanLL(unittest.TestCase):
    def test_rustc_function_attributes_are_scanned(self):
        ll = ("define noundef i64 @rust_mul315(i64 noundef %x) "
              "local_unnamed_addr #0 {\n"
              "entry:\n"
              "  %m = mul i64 %x, 315\n"
              "  ret i64 %m\n}\n")
        blocks, skipped = scan_ll_blocks(ll)
        self.assertFalse(skipped)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["func"], "rust_mul315")
        self.assertEqual(blocks[0]["inputs"], ["x"])

    def test_pure_and_impure_functions_split(self):
        blocks, skipped = scan_ll_blocks(LL_FULL)
        names = [b["func"] for b in blocks]
        self.assertIn("f1", names)
        self.assertIn("f2", names)
        self.assertEqual(names.count("imp"), 2,
                         msg="load/store doivent couper en 2 segments purs")

    def test_block_semantics_preserved(self):
        blocks, _ = scan_ll_blocks(LL_FULL)
        b = next(b for b in blocks if b["func"] == "f1")
        got = prog_on_tests(b["prog"], b["consts"], b["n_inputs"],
                            [(21, 0)])[0]
        self.assertEqual(got, 42)

    def test_free_var_order_and_typing(self):
        ll = ("define i64 @h(i64 %x, i64 %y) {\n"
              "  %a = add i64 %x, 1\n"
              "  %s = add i64 %y, %a\n"
              "  ret i64 %s\n}\n")
        blocks, _ = scan_ll_blocks(ll)
        self.assertEqual(len(blocks), 1)
        b = blocks[0]
        # La chaîne transitive de %s inclut %a : les seules variables libres
        # sont les paramètres %x et %y, dans l'ordre de première utilisation.
        self.assertEqual(b["inputs"], ["x", "y"])
        self.assertEqual(b["n_inputs"], 2)
        got = prog_on_tests(b["prog"], b["consts"], 2, [(7, 5)])[0]
        self.assertEqual(got, 13)  # (x+1)+y avec p0=x=7, p1=y=5

    def test_three_free_vars_supported(self):
        ll = ("define i64 @h(i64 %x, i64 %y, i64 %z) {\n"
              "  %a = add i64 %x, %y\n"
              "  %b = add i64 %a, %z\n"
              "  ret i64 %b\n}\n")
        blocks, skipped = scan_ll_blocks(ll)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["n_inputs"], 3)
        self.assertEqual(blocks[0]["inputs"], ["x", "y", "z"])

    def test_icmp_select_block(self):
        ll = ("define i64 @h(i64 %x) {\n"
              "  %c = icmp ult i64 %x, 10\n"
              "  %r = select i1 %c, i64 %x, i64 10\n"
              "  ret i64 %r\n}\n")
        blocks, _ = scan_ll_blocks(ll)
        self.assertEqual(len(blocks), 1)
        got = prog_on_tests(blocks[0]["prog"], blocks[0]["consts"], 1,
                            [(3, 0), (50, 0)])
        self.assertEqual(got, [3, 10])


class TestScanWAT(unittest.TestCase):
    def test_two_functions_extracted(self):
        blocks, skipped = scan_wat_blocks(WAT_FULL)
        self.assertEqual(len(blocks), 2)
        for b in blocks:
            self.assertEqual(b["n_inputs"], 1)
        got = prog_on_tests(blocks[0]["prog"], blocks[0]["consts"], 1,
                            [(21, 0)])[0]
        self.assertEqual(got, 42)

    def test_dispatcher_rejects_unknown_kind(self):
        with self.assertRaises(ValueError):
            scan_blocks("", "c")


@unittest.skipUnless(HAVE_ALL, "lean/rustc indisponibles")
class TestScanCLI(unittest.TestCase):
    def test_scan_file_produces_certified_project(self):
        import io
        from contextlib import redirect_stdout
        import cli
        tmp = tempfile.mkdtemp(prefix="v15_scan_")
        try:
            src = os.path.join(tmp, "prog.ll")
            with open(src, "w") as f:
                f.write("define i64 @f1(i64 %x) {\n"
                        "  %a = mul i64 %x, 2\n  ret i64 %a\n}\n"
                        "define i64 @f2(i64 %x) {\n"
                        "  %a = mul i64 %x, 4\n  ret i64 %a\n}\n")
            out = os.path.join(tmp, "Certified_Project.lean")
            js = os.path.join(tmp, "scan_report.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli.main(["--scan-file", src, "--out", out,
                                 "--json", js, "--fresh-cache",
                                 "--max-cost", "4", "--smt-instrs", "4"])
            self.assertEqual(code, 0, msg=buf.getvalue()[-800:])
            self.assertTrue(os.path.exists(out))
            with open(out) as f:
                content = f.read()
            self.assertIn("theorem blk_f1_0", content)
            self.assertIn("theorem blk_f2_0", content)
            # 0.4.1 : juge ring/omega pour les const_mul, bv_decide sinon —
            # l'artefact certifié contient toujours l'un des deux.
            self.assertRegex(content, r"bv_decide|omega")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_impure_only_writes_nothing(self):
        import io
        from contextlib import redirect_stdout
        import cli
        tmp = tempfile.mkdtemp(prefix="v15_scan_")
        try:
            src = os.path.join(tmp, "imp.ll")
            with open(src, "w") as f:
                f.write("define i64 @h(i64 %x, ptr %q) {\n"
                        "  %p = load i64, ptr %q\n"
                        "  ret i64 %p\n}\n")
            out = os.path.join(tmp, "Certified_Project.lean")
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli.main(["--scan-file", src, "--out", out])
            self.assertEqual(code, 2)
            self.assertFalse(os.path.exists(out))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestScanDedup(unittest.TestCase):
    """Dédup des blocs identiques d'un même fichier scanné : un seul appel
    optimize() par empreinte, mais chaque bloc reste nommé et re-vérifié
    par Lean dans la suite finale (zéro preuve sautée)."""

    def test_identical_blocks_optimize_once_both_proved(self):
        import io
        import json
        from contextlib import redirect_stdout
        import cli
        from ir import prog_to_lean

        calls = {"n": 0}

        def fake_optimize(prog, consts, n_inputs, **kw):
            calls["n"] += 1
            lean_txt = prog_to_lean(prog, consts, n_inputs, None, 64)
            return {"status": "CANDIDATE", "cost": kw.get("max_cost", 6) - 1,
                    "spec_cost": 5, "stage": "constmul", "prog": prog,
                    "consts": consts, "lean": None, "lean_s": 0.0,
                    "seconds": 0.1, "width": 64, "targ_lean": lean_txt,
                    "cand_lean": lean_txt}

        def fake_certify_batch(group, path, timeout=900, width=64):
            with open(path, "w", encoding="utf-8") as f:
                f.write("-- suite factice (Lean mocké)\n")
                for e in group:
                    f.write(f"-- theorem {e[0]}\n")
            return ({e[0]: ("OK", "", 0.1) for e in group}, "", 0.2)

        tmp = tempfile.mkdtemp(prefix="scan_dedup_")
        try:
            src = os.path.join(tmp, "dup.ll")
            body = ("define i64 @f1(i64 %x) {\n"
                    "  %a = mul i64 %x, 315\n  ret i64 %a\n}\n")
            with open(src, "w") as f:
                f.write(body + body.replace("@f1", "@f2"))
            out = os.path.join(tmp, "Certified_Project.lean")
            js = os.path.join(tmp, "scan_report.json")
            buf = io.StringIO()
            with mock.patch.object(cli, "optimize",
                                   side_effect=fake_optimize), \
                    mock.patch.object(cli, "certify_batch",
                                      side_effect=fake_certify_batch), \
                    redirect_stdout(buf):
                code = cli.main(["--scan-file", src, "--out", out,
                                 "--json", js, "--no-cache",
                                 "--max-cost", "6", "--smt-instrs", "4"])
            self.assertEqual(code, 0, msg=buf.getvalue()[-800:])
            self.assertEqual(calls["n"], 1,
                             "2 blocs identiques : optimize doit être "
                             f"appelé 1 fois (appelé {calls['n']} fois)")
            self.assertTrue(os.path.exists(out))
            with open(out) as f:
                content = f.read()
            self.assertIn("theorem blk_f1_0", content,
                          "bloc 1 absent de la suite re-vérifiée")
            self.assertIn("theorem blk_f2_0", content,
                          "bloc 2 absent de la suite re-vérifiée")
            with open(js) as f:
                report = json.load(f)
            self.assertEqual(len(report["blocks"]), 2)
            self.assertEqual(report["lean_status"], "OK")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
