"""Sonde diagnostic 0.4.1 — sortie Lean INTÉGRALE des fichiers ring.

La CI rejette les fichiers ring (returncode=1) alors que le théorème est
prouvé (rapport #print axioms imprimé) : l'erreur réelle est tronquée par
la fenêtre de diagnostic. Cette sonde exécute les fichiers ring exacts et
imprime stdout+stderr SANS troncature, plus des variantes de bissection.
Elle n'est jamais un oracle : elle n'échoue pas, elle rapporte."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AEGIS = os.path.join(ROOT, "aegis_bv")
for _p in (AEGIS, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lean_judge import build_lean, build_suite  # noqa: E402

HAVE_LEAN = shutil.which("lean") is not None


def _run_lean_full(code, tag):
    with tempfile.TemporaryDirectory(prefix="aegis_probe_") as tmp:
        path = os.path.join(tmp, f"{tag}.lean")
        with open(path, "w") as f:
            f.write(code)
        r = subprocess.run(["lean", path], capture_output=True, text=True,
                           timeout=300)
        print(f"\n===== PROBE {tag} : returncode={r.returncode} =====")
        print("--- stdout ---")
        print(r.stdout)
        print("--- stderr ---")
        print(r.stderr)
        print(f"===== FIN PROBE {tag} =====")
        return r.returncode


@unittest.skipUnless(HAVE_LEAN, "lean indisponible")
class TestRingProbe(unittest.TestCase):
    def test_probe_ring_full_output(self):
        targ = "(x * (1 : BitVec 64))"
        cand = "x"
        variants = []

        variants.append(("ring_exact", build_lean(
            "aegis_mul", targ, cand, 1, width=64, nat_mode="ring")))

        code = build_lean("aegis_mul", targ, cand, 1, width=64,
                          nat_mode="ring")
        variants.append(("ring_no_linter_warn", code.replace(
            "set_option linter.unusedVariables false",
            "set_option linter.unusedVariables false\n"
            "set_option linter.unusedSimpArgs false")))

        variants.append(("nat_mode_same_pair", build_lean(
            "aegis_mul", targ, cand, 1, width=64, nat_mode="nat")))

        suite_code = build_suite(
            [("blk_mul4", "(x * (4 : BitVec 64))",
              "(x + (x + (x + x)))", 1, "batch")], 64)
        variants.append(("suite_ring_mul4", suite_code))

        results = {}
        for tag, code in variants:
            try:
                results[tag] = _run_lean_full(code, tag)
            except Exception as exc:
                print(f"===== PROBE {tag} : EXCEPTION {exc!r} =====")
                results[tag] = repr(exc)
        print("PROBE RESULTS:", results)
