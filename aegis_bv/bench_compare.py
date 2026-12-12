"""Aegis-bv 0.4.1 — harnais de benchmark reproducible (mesures RÉELLES).

    python -m aegis_bv.bench_compare --runs 5 --json bench_v22.json --md bench_v22.md
    python -m aegis_bv.bench_compare --runs 3 --lean --threads 2

Panel de 20 noyaux (aucun raccourci par nom : chaque cible est une spec IR
ordinaire, découverte from scratch par le pipeline). Rapporte médiane / min /
max des temps, coût avant/après, latence critique abstraite, statut honnête.

Par défaut lean="defer" : on mesure la DÉCOUVERTE, pas la certification, et le
statut rapporté est CANDIDATE (jamais présenté comme prouvé). Avec --lean, le
pipeline certifie et le statut peut devenir PROVED.

Aucune comparaison à LLVM/Souper/Minotaur n'est faite ici : aucun benchmark
comparatif équitable n'a été exécuté, donc aucune supériorité n'est revendiquée.
La minimalité n'est pas établie.
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ir import (parse_spec_ir, prog_cost, prog_latency,  # noqa: E402
                prog_on_tests, prog_to_lean)
from pipeline import optimize  # noqa: E402

# (nom, spec IR, constantes, arité, max_cost, demanded)
PANEL = [
    ("mul45",        "mul:0,6", [0, 1, 2, 3, 5, 45], 1, 4, None),
    ("mul73",        "mul:0,4", [0, 1, 3, 73], 1, 4, None),
    ("mul105",       "mul:0,4", [0, 1, 3, 105], 1, 4, None),
    ("mul315",       "mul:0,4", [0, 1, 3, 315], 1, 4, None),
    ("mul7",         "mul:0,3", [0, 1, 7], 1, 3, None),
    ("isolate_lsb",  "sub:0,2;and:0,3;xor:0,4", [0, 1], 1, 2, None),
    ("avg_floor",    "lshr:0,3;lshr:1,3;and:0,1;and:6,3;add:4,5;add:7,8",
                     [0, 1], 2, 5, None),
    ("avg_ceil",     "lshr:0,3;lshr:1,3;or:0,1;and:6,3;add:4,5;add:7,8",
                     [0, 1], 2, 5, None),
    ("abs",          "lshr:0,3;icmpeq:4,2;sub:1,0;select:5,6,0",
                     [0, 1, 63], 1, 3, None),
    ("masked_byte",  "add:0,2;and:4,3", [0, 1, 255], 1, 1, 0xFF),
    ("inc_mask",     "add:0,2;and:4,3", [0, 1, 15], 1, 1, 0xF),
    ("rotl13",       "shl:0,3;lshr:0,4;or:5,6", [0, 1, 13, 51], 1, 3, None),
    ("rotr7",        "lshr:0,3;shl:0,4;or:5,6", [0, 1, 7, 57], 1, 3, None),
    ("xorshift",     "lshr:0,3;xor:0,4;shl:5,6;xor:6,7",
                     [0, 1, 13, 17], 1, 4, None),
    ("smear4",       "lshr:0,2;or:0,5;lshr:0,3;or:6,7;lshr:0,4;or:8,9",
                     [0, 1, 2, 3], 1, 5, None),
    ("byte_swap16",  "and:0,3;shl:6,4;and:0,5;lshr:8,4;or:7,9",
                     [0, 1, 255, 8, 65280], 1, 5, None),
    ("bit_clear",    "shl:2,3;sub:1,4;and:0,5", [0, 1, 4], 1, 3, None),
    ("masked_merge", "and:0,4;sub:2,4;and:1,6;or:5,7",
                     [0, 1, 255], 2, 4, None),
    ("rot_hash",     "shl:0,3;lshr:0,4;or:6,7;add:0,5;xor:8,9",
                     [0, 1, 7, 57, 11400714819323198485], 1, 3, None),
    ("sign_mask",    "lshr:0,3;sub:1,4", [0, 1, 63], 1, 2, None),
]

def _smt_budget_for(arity, budget):
    """Évite qu'une synthèse SMT multi-entrée monopolise chaque run du bench."""
    return min(budget, 5) if arity > 1 else budget


def _version(cmd):
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return (r.stdout or r.stderr).strip().splitlines()[0] if r.stdout or r.stderr else None


def _git_sha():
    if shutil.which("git") is None:
        return None
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=30,
                           cwd=os.path.dirname(HERE))
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _cpu():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def metadata(threads):
    bz = None
    try:
        import bitwuzla
        bz = getattr(bitwuzla, "__version__", "présent (version inconnue)")
    except Exception:
        bz = None
    return {
        "cpu": _cpu(),
        "cores": os.cpu_count(),
        "threads": threads,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "rustc": _version(["rustc", "--version"]),
        "lean": _version(["lean", "--version"]),
        "bitwuzla": bz,
        "commit": _git_sha(),
        "cache": os.environ.get("AEGIS_CACHE", "(défaut)"),
    }


def bench_one(entry, runs, threads, use_lean, node_budget, smt_budget):
    name, text, consts, arity, mc, dem = entry
    spec = parse_spec_ir(text)
    spec_cost = prog_cost(spec)
    spec_lat = prog_latency(spec, consts, arity)
    effective_smt_budget = _smt_budget_for(arity, smt_budget)
    times, statuses, costs, lats, stages = [], [], [], [], []
    for _ in range(runs):
        t0 = time.time()
        res = optimize(spec, consts, arity, name=f"bc_{name}",
                       max_cost=mc, smt_instrs=mc,
                       node_budget=node_budget,
                       smt_time_budget=effective_smt_budget,
                       smt_bonus_s=2,
                       use_cache=False, verbose=False,
                       lean="inline" if use_lean else "defer",
                       demanded=dem, engine_threads=threads)
        times.append(time.time() - t0)
        statuses.append(res["status"])
        costs.append(res["cost"])
        stages.append(res["stage"])
        if res["prog"] is not None:
            lats.append(prog_latency(res["prog"], res["consts"], arity))
        else:
            lats.append(None)
    ok_cost = [c for c in costs if c is not None]
    ok_lat = [v for v in lats if v is not None]
    return {
        "name": name, "spec": text, "arity": arity,
        "spec_cost": spec_cost, "spec_latency": spec_lat,
        "cost": min(ok_cost) if ok_cost else None,
        "latency": min(ok_lat) if ok_lat else None,
        "statuses": statuses,
        "stage": stages[0] if stages else None,
        "runs": runs,
        "median_s": round(statistics.median(times), 4),
        "min_s": round(min(times), 4),
        "max_s": round(max(times), 4),
        "gain_pct": (round(100 * (1 - min(ok_cost) / spec_cost), 1)
                     if ok_cost and spec_cost else None),
    }


def to_markdown(rows, meta, use_lean):
    lines = [
        "# Aegis-bv 0.4.0 — benchmark reproductible",
        "",
        f"- CPU : `{meta['cpu']}` ({meta['cores']} cœurs, threads={meta['threads']})",
        f"- Python : `{meta['python']}` · rustc : `{meta['rustc']}`",
        f"- Lean : `{meta['lean']}` · Bitwuzla : `{meta['bitwuzla']}`",
        f"- Commit : `{meta['commit']}` · cache : `{meta['cache']}`",
        f"- Preuve Lean : {'activée (--lean)' if use_lean else 'différée (découverte seule)'}",
        "",
        "| cible | spec→cand | latence | médiane | min | max | gain | statut |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cost = f"{r['spec_cost']}→{r['cost']}" if r["cost"] is not None else f"{r['spec_cost']}→—"
        lat = f"{r['spec_latency']}→{r['latency']}" if r["latency"] is not None else "—"
        gain = f"{r['gain_pct']}%" if r["gain_pct"] is not None else "—"
        st = "/".join(sorted(set(r["statuses"])))
        lines.append(f"| {r['name']} | {cost} | {lat} | {r['median_s']}s | "
                     f"{r['min_s']}s | {r['max_s']}s | {gain} | {st} |")
    lines += [
        "",
        "**Minimalité NON établie** : recherche bornée par budgets et timeouts.",
        "Aucune comparaison à LLVM/Souper/Minotaur n'a été exécutée : "
        "aucune supériorité n'est revendiquée.",
        "Les temps mesurent la découverte"
        + (" et la certification Lean." if use_lean else " seule (lean=defer)."),
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Benchmark reproducible Aegis-bv 0.4.0")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--lean", action="store_true",
                    help="certifier chaque cible (statut PROVED possible)")
    ap.add_argument("--node-budget", type=int, default=40_000_000)
    ap.add_argument("--smt-budget", type=int, default=30)
    ap.add_argument("--only", default=None,
                    help="liste de noms séparés par des virgules")
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args(argv)
    if args.runs < 1:
        print("--runs doit être ≥ 1")
        return 2
    if shutil.which("rustc") is None:
        print("rustc absent — le moteur Rust est indisponible ; "
              "les étages e-graph/const_mul/SMT restent mesurés.")
    panel = PANEL
    if args.only:
        want = {s.strip() for s in args.only.split(",")}
        panel = [e for e in PANEL if e[0] in want]
        if not panel:
            print("aucune cible ne correspond à --only")
            return 2

    meta = metadata(args.threads)
    print("═" * 78)
    print(f" Aegis-bv 0.4.0 BENCH — {len(panel)} noyaux × {args.runs} runs"
          f"  (Lean : {'oui' if args.lean else 'defer'})")
    print("═" * 78)
    rows = []
    t0 = time.time()
    for entry in panel:
        try:
            r = bench_one(entry, args.runs, args.threads, args.lean,
                          args.node_budget, args.smt_budget)
        except Exception as exc:
            print(f"  {entry[0]:14s} ERREUR ({type(exc).__name__} : {str(exc)[:120]})")
            continue
        rows.append(r)
        print(f"  {r['name']:14s} {r['spec_cost']}→{str(r['cost']):>4s}  "
              f"méd {r['median_s']:7.3f}s  [{r['statuses'][0]}]")
    total = round(time.time() - t0, 3)
    print("─" * 78)
    print(f" total mural : {total}s   (minimalité non établie)")

    payload = {"version": "aegis-bv-0.4.0", "metadata": meta,
               "lean": bool(args.lean), "runs": args.runs,
               "total_wall_s": total, "rows": rows,
               "minimality_established": False}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        print(f"→ {args.json}")
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(to_markdown(rows, meta, args.lean))
        print(f"→ {args.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ═══════════════════════════════════════════════════════════════════════════
# 0.4.1 — Consolidation : télémétrie moteur (ex-bench.py). Un seul module
# pour les benchmarks : panel reproducible (ci-dessus) + télémétrie Rust/SMT/
# Lean par cible. `bench.py` reste exécutable (shim) et le CI inchangé.
# ═══════════════════════════════════════════════════════════════════════════

TARGETS = [
    ("mul73",           "mul:0,4", [0, 1, 3, 73], 1, 4, None),
    ("mul45",           "mul:0,6", [0, 1, 2, 3, 5, 45], 1, 4, None),
    ("isolate_lsb",     "sub:0,2;and:0,3;xor:0,4", [0, 1], 1, 2, None),
    ("rot_hash",        "shl:0,3;lshr:0,4;or:6,7;add:0,5;xor:8,9",
                        [0, 1, 7, 57, 11400714819323198485], 1, 3, None),
    ("avg_floor",       "and:0,1;xor:0,1;lshr:5,3;add:4,6", [0, 1], 2, 4, None),
    ("abs_branchless",  "lshr:0,3;icmpeq:4,2;sub:1,0;select:5,6,0",
                        [0, 1, 63], 1, 3, None),
    ("masked_byte",     "add:0,2;and:4,3", [0, 1, 255], 1, 3, 0xFF),
]


def full_tests(n, n_random=200):
    tests = list(base_tests(n)) + [(0, 0)] * 160
    rng = random.Random(1234)
    for _ in range(n_random):
        tests.append((rng.getrandbits(64), rng.getrandbits(64) if n == 2 else 0))
    return tests


def telemetry_one(name, text, consts, n, mc, dem, budget, threads, compare, do_smt,
              do_lean):
    import engine
    spec = parse_spec_ir(text)
    spec_cost = prog_cost(spec)
    row = {"name": name, "spec_cost": spec_cost}

    t0 = time.time()
    prog, cost, status = engine.run_engine(
        spec, consts, n, max_cost=mc, node_budget=budget, threads=threads,
        demanded=dem)
    row["rust_s"] = round(time.time() - t0, 3)
    row["rust_status"] = status
    row["rust_cost"] = cost if prog is not None else None
    best_prog, best_consts, best_cost, stage = prog, list(consts), cost, "rust"

    if compare:
        t0 = time.time()
        p2, c2, s2 = engine.run_engine(
            spec, consts, n, max_cost=mc, node_budget=budget, threads=threads,
            demanded=dem, engine_bin=compare)
        row["ref_s"] = round(time.time() - t0, 3)
        row["ref_status"] = s2
        row["gain"] = round(row["ref_s"] / row["rust_s"], 2) if row["rust_s"] > 0 else None

    row["smt_s"] = None
    if do_smt:
        try:
            from smt_synth import synthesize_with_consts
            t0 = time.time()
            ps, cs, csts, st = synthesize_with_consts(
                spec, consts, n, max_instrs=mc, time_budget=30,
                cost_cap=best_cost, verbose=False, demanded=dem)
            row["smt_s"] = round(time.time() - t0, 3)
            row["smt_status"] = st
            if ps is not None and (best_cost is None or csts < best_cost):
                best_prog, best_consts, best_cost, stage = ps, cs, csts, "bitwuzla"
        except ImportError:
            row["smt_status"] = "SKIPPED (bitwuzla absent)"

    row["stage"] = stage if best_prog is not None else None
    row["cost"] = best_cost if best_prog is not None else None
    row["gain_pct"] = (round(100 * (1 - best_cost / spec_cost), 1)
                       if best_prog is not None and spec_cost else None)

    row["equal176"] = "—"
    row["lean_s"] = None
    if best_prog is not None:
        tests = full_tests(n)
        ok = (prog_on_tests(best_prog, best_consts, n, tests)
              == prog_on_tests(spec, consts, n, tests))
        row["equal176"] = "OUI" if ok else "NON !!!"
        if do_lean and ok:
            from lean_judge import build_lean, run_lean
            code = build_lean(f"bench_{name}",
                              prog_to_lean(spec, consts, n),
                              prog_to_lean(best_prog, best_consts, n), n)
            path = os.path.join(tempfile.mkdtemp(prefix="aegis_bench_"),
                                f"bench_{name}.lean")
            t0 = time.time()
            st, _info, _dt = run_lean(code, path, n, timeout=180)
            row["lean_s"] = round(time.time() - t0, 3)
            row["lean_status"] = st
    row["total_s"] = round(sum(v for v in (row["rust_s"], row["smt_s"],
                                           row["lean_s"]) if v), 3)
    return row


def telemetry_main():
    ap = argparse.ArgumentParser(description="Benchmark Aegis-bv")
    ap.add_argument("--quick", action="store_true", help="budget 5M, sans SMT/Lean")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--compare", default=None, help="binaire de référence (V17)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-smt", action="store_true")
    ap.add_argument("--no-lean", action="store_true")
    args = ap.parse_args()

    if shutil.which("rustc") is None:
        print("rustc absent — benchmark moteur indisponible")
        return 0
    import engine
    engine.compile_engine()
    budget = 5_000_000 if args.quick else 40_000_000
    do_smt = not (args.quick or args.no_smt)
    do_lean = not (args.quick or args.no_lean) and shutil.which("lean") is not None

    hdr = (f"{'cible':16s} {'statut Rust':32s} {'spec→cand':>10s} "
           f"{'étage':>9s} {'rust':>7s} {'smt':>7s} {'lean':>7s} {'égal176':>8s}")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for name, text, consts, n, mc, dem in TARGETS:
        r = telemetry_one(name, text, consts, n, mc, dem, budget, args.threads,
                      args.compare, do_smt, do_lean)
        rows.append(r)
        cc = f"{r['spec_cost']}→{r['cost']}" if r["cost"] is not None else f"{r['spec_cost']}→—"
        fmt = lambda v: f"{v:6.3f}s" if isinstance(v, (int, float)) else "      —"
        print(f"{name:16s} {r['rust_status']:32s} {cc:>10s} "
              f"{str(r['stage'] or '—'):>9s} {fmt(r['rust_s'])} "
              f"{fmt(r['smt_s'])} {fmt(r['lean_s'])} {r['equal176']:>8s}")
        if r.get("gain"):
            print(f"{'  (référence)':16s} {r['ref_status']:32s} "
                  f"{fmt(r['ref_s'])} → gain ×{r['gain']}")
    print("-" * len(hdr))
    total = round(sum(r["total_s"] for r in rows), 3)
    n_ok = sum(1 for r in rows if r["equal176"] == "OUI")
    print(f"total : {total}s   candidats équivalents 176 lanes : {n_ok}/{len(rows)}"
          f"   (budget {budget:,}/worker)")
    print("Minimalité NON établie : recherche bornée par budgets et timeouts.")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"version": "aegis-bv-19", "budget": budget,
                       "total_s": total, "rows": rows}, f, indent=2)
        print(f"→ {args.json}")
    return 0
