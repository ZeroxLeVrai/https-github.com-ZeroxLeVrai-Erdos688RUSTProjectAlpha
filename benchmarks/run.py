#!/usr/bin/env python3
"""0.4.1 (roadmap 10) — runner « Aegis-bv vs Clang -O3 ».

Usage :
    python3 benchmarks/run.py [--limit N] [--json CHEMIN] [--cpu CPU]

Pour chacun des 50 benchmarks : clang -O3 -S -emit-llvm → llvm-mca
(mesure clang), puis pipeline Aegis-bv complet → llvm-mca sur l'IR
AVANT et APRÈS optimisation. Fail-soft : llvm-mca ou clang absent →
mesure None, comptée honnêtement dans le résumé ; l'équivalence du
candidat reste prouvée par les oracles du pipeline (Lean 4 inclus) —
aucune ligne n'est produite pour un candidat non prouvé.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, os.path.join(ROOT, "aegis_bv")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import suite  # noqa: E402


def _optimize(bench):
    """Pipeline Aegis-bv complet sur une spec du banc (oracles + Lean)."""
    from pipeline import optimize
    return optimize(bench["prog"], bench["consts"], bench["n_inputs"],
                    name=f"bench_{bench['name']}", width=bench["width"],
                    use_cache=False, verbose=False, lean="inline")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None,
                    help="limite le nombre de benchmarks mesurés")
    ap.add_argument("--json", default=None, metavar="CHEMIN",
                    help="écrit aussi les résultats bruts en JSON")
    ap.add_argument("--cpu", default=None, metavar="CPU",
                    help="-mcpu transmis à llvm-mca (défaut : llvm-mca natif)")
    ap.add_argument("--clang", default="clang", metavar="EXE")
    args = ap.parse_args(argv)

    rows = suite.run_suite(clang=args.clang, cpu=args.cpu,
                           limit=args.limit, optimize_fn=_optimize)
    measured_clang = sum(1 for r in rows if r.get("clang"))
    aegis_rows = [r for r in rows if "aegis_after" in r]
    measured_aegis = sum(1 for r in aegis_rows if r.get("aegis_after"))
    gains = [r["aegis_after"][0] - r["aegis_before"][0]
             for r in aegis_rows
             if r.get("aegis_after") and r.get("aegis_before")]
    print(f"{'bench':<12} {'family':<10} {'clang':>8} "
          f"{'before':>8} {'after':>8} {'gain':>8}")
    for r in rows:
        fmt = lambda m: f"{m[0]:8.2f}" if m else "     n/a"
        after = r.get("aegis_after")
        before = r.get("aegis_before")
        gain = f"{before[0] - after[0]:8.2f}" if after and before else "     n/a"
        print(f"{r['name']:<12} {r['family']:<10} {fmt(r.get('clang'))} "
              f"{fmt(before)} {fmt(after)} {gain}")
    print(f"\n{len(rows)} benchmarks — clang mesuré : {measured_clang}, "
          f"aegis mesuré : {measured_aegis} "
          f"(llvm-mca/clang absents → n/a ; fail-soft)")
    if gains:
        mean_gain = sum(gains) / len(gains)
        print(f"gain RThroughput moyen Aegis : {mean_gain:+.3f} "
              f"sur {len(gains)} bloc(s) prouvé(s) et mesuré(s)")
    if args.json:
        out = {"rows": rows, "measured_clang": measured_clang,
               "measured_aegis": measured_aegis}
        d = os.path.dirname(os.path.abspath(args.json)) or "."
        os.makedirs(d, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)
        print(f"JSON → {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
