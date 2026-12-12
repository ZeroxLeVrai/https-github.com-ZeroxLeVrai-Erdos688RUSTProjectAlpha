"""Aegis-bv — Point d'entrée universel (aegis-bv).

Auto-injection PATH (~/.elan/bin, ~/.cargo/bin) au démarrage : évite NO_LEAN
sur Colab / terminal neuf. Codes retour 0/2/3/4 inchangés. Scan par bloc.
"""

import argparse
import json
import os
import re
import sys
import time

# ── Chantier 4.1 : auto-injection du PATH Rust & Lean ──
_HOME = os.path.expanduser("~")
for _d in (os.path.join(_HOME, ".elan", "bin"), os.path.join(_HOME, ".cargo", "bin")):
    if os.path.isdir(_d) and _d not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _d + os.pathsep + os.environ.get("PATH", "")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from i18n import tr  # noqa: E402
from ir import MASK, mask_for, prog_cost, prog_to_lean  # noqa: E402
from lean_judge import build_suite, run_lean, certify_batch, \
    _is_solver_exhaustion  # noqa: E402
from pipeline import optimize  # noqa: E402
from resources import (resolve_resource_plan, apply_resource_plan,  # noqa: E402
                       telemetry)


def _fmt_nodes(n):
    if n % 1_000_000_000 == 0 and n:
        return f"{n // 1_000_000_000}G"
    if n % 1_000_000 == 0 and n:
        return f"{n // 1_000_000}M"
    return str(n)


def _auto_name(spec_prog):
    ops = "+".join(p[0] for p in spec_prog[:3])
    return "aegis_" + "".join(ch for ch in ops if ch.isalpha())[:16]


def _write_json(args, name, spec_cost, res, lean_status, artifact_written, artifact=None):
    if not args.json:
        return
    payload = {"name": name, "spec_cost": spec_cost,
               "result": {k: v for k, v in res.items() if k != "lean"},
               "lean_status": lean_status, "artifact_written": artifact_written}
    if artifact is not None:
        payload["artifact"] = artifact
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def _parse_demanded(text):
    if text is None:
        return None
    if text.strip().lower() == "auto":
        return "auto"
    return int(text, 0)


def _certify_scan_entries(entries, sources, path, timeout=900, width=64,
                          max_calls=64):
    """Preuve en lot, puis repli dichotomique et portable individuel.

    `certify_batch` est fail-closed : un returncode non nul marque TOUT le lot
    FAIL. On bisecte donc pour isoler le bloc fautif, puis on retente le
    singleton avec LeanConfig(use_slt=False, use_sshr=False) — le repli
    portable déjà éprouvé dans ci_smoke.py.

    entries : [(name, targ_lean, cand_lean, arity)]
    sources : name -> (spec_prog, spec_consts, cand_prog, cand_consts, arity)
              (nécessaire pour régénérer l'émission portable).

    Retourne (statuses, proved_entries, dt_total, used_fallback, calls).
    proved_entries ne contient QUE les théorèmes réellement prouvés, avec
    l'émission qui a réussi. Le budget `max_calls` borne le nombre
    d'invocations Lean ; au-delà, les blocs non résolus restent FAIL
    (honnête, jamais converti en succès).
    """
    from ir import LeanConfig

    proved = {}
    statuses = {}
    state = {"dt": 0.0, "fallback": False, "calls": 0}

    def resolve(group):
        if not group:
            return
        if state["calls"] >= max_calls:
            for e in group:
                statuses.setdefault(
                    e[0], ("FAIL", tr("cli.scan_fallback_budget")))
            return
        state["calls"] += 1
        batch, _code, dt = certify_batch(group, path, timeout=timeout,
                                         width=width)
        state["dt"] += dt
        bad = []
        for e in group:
            st, info, _d = batch.get(e[0], ("FAIL", tr("cli.scan_batch_missing"), 0.0))
            if st == "OK":
                proved[e[0]] = e
                statuses[e[0]] = ("OK", info)
            else:
                bad.append((e, st, info))
        if not bad:
            return
        if len(group) > 1:
            state["fallback"] = True
            mid = len(group) // 2
            resolve(group[:mid])
            resolve(group[mid:])
            return
        entry, st, info = bad[0]
        name, _t, _c, arity = entry
        src = sources.get(name)
        if src is None or state["calls"] >= max_calls:
            statuses[name] = (st, info)
            return
        state["fallback"] = True
        spec_prog, spec_consts, cand_prog, cand_consts, _n = src
        cfg = LeanConfig(use_slt=False, use_sshr=False)
        e2 = (name,
              prog_to_lean(spec_prog, spec_consts, arity, cfg, width),
              prog_to_lean(cand_prog, cand_consts, arity, cfg, width),
              arity)
        state["calls"] += 1
        b2, _c2, dt2 = certify_batch([e2], path, timeout=timeout, width=width)
        state["dt"] += dt2
        st2, info2, _d2 = b2.get(name, ("FAIL", tr("cli.scan_fallback_missing"), 0.0))
        if st2 == "OK":
            proved[name] = e2
            statuses[name] = ("OK", tr("cli.scan_fallback_ok"))
        else:
            statuses[name] = (st2, info2)

    resolve(list(entries))
    final = [proved[e[0]] for e in entries if e[0] in proved]
    return statuses, final, state["dt"], state["fallback"], state["calls"]


_KERNEL_MARKS = ("kernel", "deep recursion", "error", "fatal")
_AXIOM_MARKS = ("axiom", "propext", "classical.choice", "quot.sound",
                "sorryax", "ofreducebool", "trustcompiler")
_VERDICT_MARKS = ("proved", "counterexample", "cex")


def _format_lean_info(info, limit=400):
    """P0.4 : sortie Lean séparée en trois blocs lisibles [kernel] /
    [axioms] / [verdict] (le reste sous [lean]).

    Pourquoi : en cas d'échec, stdout+stderr Lean arrivaient mélangés —
    le fail-closed fonctionnait (aucun axiome hors allowlist accepté)
    mais l'affichage rendait le diagnostic difficile. Classification par
    ligne, déterministe, sans interprétation du contenu."""
    text = str(info or "")
    if not text.strip():
        return ""
    blocks = {"[kernel]": [], "[axioms]": [], "[verdict]": [], "[lean]": []}
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        low = ln.lower()
        if any(m in low for m in _AXIOM_MARKS):
            blocks["[axioms]"].append(ln)
        elif any(m in low for m in _KERNEL_MARKS):
            blocks["[kernel]"].append(ln)
        elif any(m in low for m in _VERDICT_MARKS):
            blocks["[verdict]"].append(ln)
        else:
            blocks["[lean]"].append(ln)
    out = []
    for key in ("[kernel]", "[axioms]", "[verdict]", "[lean]"):
        if blocks[key]:
            out.append(key)
            out.extend("  " + l for l in blocks[key])
    return "\n".join(out)[:limit]


def _run_scan(args):
    from frontend import scan_file
    import cache as cache_mod
    t0 = time.time()
    # V24.1 : vectorisation mémoire PRÉALABLE — appliquée à TOUT le fichier
    # .ll (y compris les fonctions `define void` que le scan scalaire i64
    # ignore), AVANT le scan scalaire. Fail-closed : sans groupe certifié,
    # le fichier reste strictement inchangé.
    vec_fused = []
    if getattr(args, "vectorize_mem", False) and getattr(args, "rewrite_ir", None):
        try:
            from mem_vec import vectorize_file
            # V24.1.1 : quand --rewrite-ir désigne un AUTRE chemin que
            # --scan-file, le fichier source n'est JAMAIS modifié : on
            # copie d'abord scan_file → rewrite_ir, puis on vectorise la
            # copie. Chemins identiques : vectorisation in-place comme
            # avant (écriture atomique de mem_vec).
            target = args.rewrite_ir
            if os.path.abspath(target) != os.path.abspath(args.scan_file):
                tdir = os.path.dirname(os.path.abspath(target))
                os.makedirs(tdir, exist_ok=True)
                import tempfile
                cfd, ctmp = tempfile.mkstemp(prefix="aegis_vec_",
                                             dir=tdir)
                try:
                    with open(args.scan_file, "r", encoding="utf-8") as f:
                        src = f.read()
                    with os.fdopen(cfd, "w", encoding="utf-8") as f:
                        f.write(src)
                    os.replace(ctmp, target)
                    ctmp = None
                finally:
                    if ctmp and os.path.exists(ctmp):
                        os.unlink(ctmp)
                vec_fused, _fused2 = vectorize_file(target, certify=True,
                                                    verbose=True)
            else:
                vec_fused, _fused2 = vectorize_file(args.scan_file,
                                                    certify=True,
                                                    verbose=True)
        except (OSError, ValueError) as e:
            print(tr("cli.vectorize_error", e=e))
            vec_fused = []
        if vec_fused:
            print(tr("cli.vectorize_prescan", n=len(vec_fused)))
    plan = getattr(args, "_plan", None)
    node_budget = plan["node_budget"] if plan else 60_000_000
    plan_threads = plan["threads"] if plan else (os.cpu_count() or 1)
    out = args.out or "Certified_Project.lean"
    try:
        blocks, skipped = scan_file(args.scan_file)
    except (OSError, ValueError) as e:
        print(tr("cli.scan_impossible", e=e))
        return 0 if vec_fused else 2
    print("═" * 70)
    print(tr("cli.scan_header", path=args.scan_file, n_blocks=len(blocks),
             n_skipped=len(skipped)))
    print("═" * 70)
    for s in skipped:
        print(tr("cli.scan_skipped", func=s["func"], reason=s["reason"]))
    if not blocks:
        print(tr("cli.scan_no_blocks"))
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump({"mode": "scan-file", "blocks": [], "skipped": skipped,
                           "artifact_written": False, "lean_status": "NO_ARTIFACT"}, f, indent=2)
        if vec_fused:
            print(tr("cli.vectorize_only_ok", n=len(vec_fused)))
            return 0
        return 2
    workers = max(1, min(4, plan_threads, len(blocks)))
    per_threads = max(1, plan_threads // workers)

    # Dédup des blocs identiques du même fichier scanné : UN seul appel
    # optimize() par empreinte (prog, consts, n_inputs, width). Chaque bloc
    # reste nommé individuellement et re-vérifié par Lean dans la suite
    # finale (fail-closed : zéro preuve sautée — seul le travail de
    # RECHERCHE est mutualisé, pas la certification).
    fp_of = {}
    uniq = {}
    for i, b in enumerate(blocks):
        fp = cache_mod.fingerprint(b["prog"], b["consts"], b["n_inputs"], 64)
        fp_of[i] = fp
        uniq.setdefault(fp, b)
    workers = max(1, min(4, plan_threads, len(uniq)))

    def work(b):
        name = "blk_" + re.sub(r"[^\w]", "_", f"{b['func']}_{b['index']}")
        return optimize(b["prog"], b["consts"], b["n_inputs"], name=name,
                        max_cost=args.max_cost, smt_instrs=args.smt_instrs,
                        node_budget=node_budget,
                        smt_time_budget=(plan["smt_budget"] if plan else 300),
                        use_cache=not args.no_cache, verbose=False, lean="defer",
                        width=64, engine_threads=per_threads,
                        seen_bits=(plan["seen_bits"] if plan else None),
                        constant_time=bool(getattr(args, "constant_time", False)),
                        use_lean_db=bool(getattr(args, "lean_db", False)))

    res_by_fp = {}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fp, res in ex.map(lambda item: (item[0], work(item[1])),
                              list(uniq.items())):
            res_by_fp[fp] = res
    rows = []
    for i, b in enumerate(blocks):
        name = "blk_" + re.sub(r"[^\w]", "_", f"{b['func']}_{b['index']}")
        res = res_by_fp[fp_of[i]]
        rows.append((b, name, res))
        print(tr("cli.scan_row", name=name, spec=prog_cost(b["prog"]),
                 status=res["status"], cost=res["cost"]))
    entries = []
    sources = {}
    for b, name, res in rows:
        if res["status"] == "CANDIDATE":
            entries.append((name, res["targ_lean"], res["cand_lean"],
                            b["n_inputs"]))
            sources[name] = (b["prog"], b["consts"], res["prog"],
                             res["consts"], b["n_inputs"])
        elif res["status"] in ("CACHED", "CACHED_EXHAUSTIVE"):
            fp = cache_mod.fingerprint(b["prog"], b["consts"], b["n_inputs"])
            entry = cache_mod._load().get(fp)
            if entry is not None:
                cprog = [tuple(p) for p in entry["prog"]]
                entries.append((name,
                                prog_to_lean(b["prog"], b["consts"], b["n_inputs"]),
                                prog_to_lean(cprog, entry["consts"], b["n_inputs"]),
                                b["n_inputs"]))
                sources[name] = (b["prog"], b["consts"], cprog,
                                 entry["consts"], b["n_inputs"])

    report = {"mode": "scan-file", "skipped": skipped, "blocks": [],
              "artifact_written": False, "lean_status": "NO_ARTIFACT"}
    for b, name, res in rows:
        sc = prog_cost(b["prog"])
        gain = (100 * (1 - res["cost"] / sc)
                if res["cost"] is not None and sc else None)
        report["blocks"].append({"name": name, "func": b["func"],
                                 "inputs": b["inputs"],
                                 "status": res["status"], "spec_cost": sc,
                                 "cost": res["cost"],
                                 "gain_pct": round(gain, 1) if gain is not None else None,
                                 "stage": res["stage"]})
    if not entries:
        print(tr("cli.scan_no_candidates"))
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, default=str)
        if vec_fused:
            print(tr("cli.vectorize_only_ok", n=len(vec_fused)))
            return 0
        return 2

    out_dir = os.path.dirname(os.path.abspath(out))
    import tempfile
    fd, tmp = tempfile.mkstemp(prefix="aegis_scan_", suffix=".lean", dir=out_dir)
    os.close(fd)
    try:
        statuses, proved, dt, used_fallback, calls = _certify_scan_entries(
            entries, sources, tmp, timeout=900)
        for name, (st, info) in statuses.items():
            if st != "OK":
                print(tr("cli.scan_lean_fail", name=name, status=st,
                         info=_format_lean_info(info)))
        report["lean_calls"] = calls
        report["lean_fallback"] = used_fallback

        if not proved or len(proved) != len(entries):
            missing = [e[0] for e in entries if e[0] not in
                       {p[0] for p in proved}]
            print(tr("cli.scan_partial", dt=f"{dt:.1f}s", missing=missing))
            report["lean_status"] = "PARTIAL"
            report["unproved"] = missing
            if args.json:
                with open(args.json, "w", encoding="utf-8") as f:
                    json.dump(report, f, indent=2, default=str)
            return 4

        if used_fallback:
            # Les sous-lots ont été prouvés SÉPARÉMENT : la concaténation
            # finale doit être re-vérifiée en une passe (fail-closed).
            code = build_suite([(n, t, c, a, "scan-repli")
                                for (n, t, c, a) in proved], 64)
            st, info, dt2 = run_lean(code, tmp, 1, keep=True, timeout=900)
            dt += dt2
            if st != "OK" and _is_solver_exhaustion(info):
                # V24.1.1 : épuisement du solveur SAT interne — une seule
                # relance avec la config renforcée. Jamais de statut OK
                # sans preuve bv_decide complète.
                code = build_suite([(n, t, c, a, "scan-repli-boost")
                                    for (n, t, c, a) in proved], 64,
                                   boost=True)
                st, info, dt2 = run_lean(code, tmp, 1, keep=True, timeout=900)
                dt += dt2
            if st != "OK":
                print(tr("cli.scan_recomposed_refused", status=st,
                         info=str(info)[:300]))
                report["lean_status"] = "PARTIAL"
                if args.json:
                    with open(args.json, "w", encoding="utf-8") as f:
                        json.dump(report, f, indent=2, default=str)
                return 4

        os.replace(tmp, out)
        tmp = None
        report.update(artifact_written=True, lean_status="OK", artifact=out)
        how = tr("cli.scan_how_batch_fallback") if used_fallback else tr("cli.scan_how_batch")
        print(tr("cli.scan_ok", out=out, n=len(proved), how=how,
                 calls=calls, dt=f"{dt:.1f}s"))
        # V23 : réécriture IR in-place — UNIQUEMENT les blocs Lean OK
        # (fail-closed : tout bloc non prouvé reste inchangé, et toute
        # erreur d'E/S laisse le fichier source intact).
        if getattr(args, "rewrite_ir", None):
            try:
                from slicer import rewrite_ll_blocks
                proved_names = {p[0] for p in proved}
                omap = {}
                for b, name, _res in rows:
                    if name in proved_names and name in sources:
                        omap[(b["func"], b["index"])] = {
                            "prog": sources[name][2],
                            "consts": sources[name][3],
                            "n_inputs": sources[name][4]}
                with open(args.scan_file, "r", encoding="utf-8") as f:
                    src_text = f.read()
                new_text, rw = rewrite_ll_blocks(src_text, omap)
                # V24 : coalescing mémoire SLP (fail-closed, noyau certifié
                # Lean) — appliqué APRÈS la réécriture des blocs prouvés,
                # sur le texte résultant.
                fused = []
                if getattr(args, "vectorize_mem", False):
                    from mem_vec import vectorize_mem
                    new_text, fused = vectorize_mem(new_text, certify=True,
                                                    verbose=True)
                    if fused:
                        print(tr("cli.memvec_done", n=len(fused)))
                if rw or fused:
                    rdir = os.path.dirname(os.path.abspath(args.rewrite_ir))
                    os.makedirs(rdir, exist_ok=True)
                    import tempfile
                    rfd, rtmp = tempfile.mkstemp(prefix="aegis_rw_",
                                                 dir=rdir)
                    try:
                        with os.fdopen(rfd, "w", encoding="utf-8") as f:
                            f.write(new_text)
                        os.replace(rtmp, args.rewrite_ir)
                        rtmp = None
                    finally:
                        if rtmp and os.path.exists(rtmp):
                            os.unlink(rtmp)
                    print(tr("cli.rewrite_done", path=args.rewrite_ir,
                             n=len(rw) + len(fused)))
                else:
                    print(tr("cli.rewrite_none"))
            except Exception as e:
                print(tr("cli.rewrite_error", e=e))
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, default=str)
        return 0
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


def main(argv=None):
    try:
        from aegis_bv import __version__ as _ver
    except ImportError:
        _ver = "0.4.0"
    ap = argparse.ArgumentParser(
        description="Aegis-bv — Superoptimiseur BitVec certifié Lean 4",
        epilog="exemples :\n"
               "  aegis-bv --expr 'x*45+y*73' --arity 2\n"
               "  aegis-bv --scan-file fichier.ll --rewrite-ir out.ll "
               "--vectorize-mem\n"
               "  aegis-bv --spec 'udiv:0,3' --consts 0,1,3\n"
               "  aegis-bv --version",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version",
                    version=f"Aegis-bv {_ver}",
                    help="affiche la version et sort")
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--expr"); src.add_argument("--spec"); src.add_argument("--wat")
    src.add_argument("--ll"); src.add_argument("--scan-file")
    ap.add_argument("--arity", type=int, default=1, choices=(1, 2))
    ap.add_argument("--consts", default="0,1")
    ap.add_argument("--max-cost", type=int, default=6)
    ap.add_argument("--smt-instrs", type=int, default=6)
    ap.add_argument("--width", type=int, default=64,
                    choices=(8, 16, 32, 64, 128, 256, 512))
    ap.add_argument("--free-consts", type=int, default=0)
    ap.add_argument("--demanded", default=None)
    ap.add_argument("--engine-threads", type=int, default=None)
    ap.add_argument("--sketch", action="store_true",
                    help="B3 : verrouiller le candidat e-graph comme esquisse SMT")
    ap.add_argument("--fast", action="store_true",
                    help="V22.2 : mode rapide (DÉFAUT, accepté pour "
                         "rétrocompatibilité) — sauter Rust/SMT dès qu'un "
                         "gain strict est trouvé à l'étage 0 (preuve "
                         "inchangée)")
    ap.add_argument("--exhaustive", action="store_true",
                    help="forcer la recherche complète (Rust ∥ Bitwuzla "
                         "même après un gain d'étage 0 ; exclusif de --fast)")
    ap.add_argument("--constant-time", action="store_true",
                     help="refuser divisions/remainders et candidats à latence variable")
    ap.add_argument("--emit-simd-c", default=None, metavar="CHEMIN")
    ap.add_argument("--emit-simd-rust", default=None, metavar="CHEMIN")
    ap.add_argument("--rewrite-ir", default=None, metavar="CHEMIN",
                    help="(avec --scan-file, .ll) réécrit in-place les blocs "
                         "prouvés OK par Lean ; fail-closed sinon")
    ap.add_argument("--prove-optimal", action="store_true",
                    help="V21.3 : optimalité SCOPÉE (jamais absolue)")
    ap.add_argument("--export-rules", default=None, metavar="DIR")
    ap.add_argument("--ll-flags", action="store_true",
                    help="V21.3 : nsw/nuw/exact + diamants (preuve CONDITIONNELLE)")
    ap.add_argument("--no-race", action="store_true",
                    help="A7 : désactiver la course Rust ∥ Bitwuzla")
    ap.add_argument("--vectorize-mem", action="store_true",
                    help="V24 : (avec --scan-file, .ll) coalescing SLP "
                         "scalaire → <4 x i32> (add/sub/xor contigus, "
                         "alignement prouvé, noyau certifié Lean 4 ; "
                         "fail-closed : refus si le moindre critère "
                         "d'aliasing/alignement n'est pas prouvable)")
    ap.add_argument("--mca-cpu", default=None, metavar="CPU",
                    help="V24 : classement des candidats par coût matériel "
                         "réel via llvm-mca -mcpu=CPU (ex. x86-64, native ; "
                         "fail-soft : repli sur le coût abstrait si llvm-mca "
                         "est absent)")
    ap.add_argument("--bench-vs-llvm", action="store_true",
                    help="V25 : mesure llvm-mca (cycles CPU, débit "
                         "Block RThroughput) du programme AVANT et APRÈS "
                         "optimisation et affiche le gain matériel exact "
                         "(fail-soft : silencieux si llvm-mca est absent)")
    ap.add_argument("--prove-all-widths", action="store_true",
                    help="V24 : (scalaire) après une preuve OK, prouve la "
                         "règle sur les largeurs 8/16/32/64 et n'enregistre "
                         "dans learned_rules.json que les largeurs réellement "
                         "prouvées OK par Lean 4 (fail-closed)")
    ap.add_argument("--mine-rules", type=int, default=0, metavar="N",
                    help="0.4.1 : mineur hors-ligne « Ruler/babble » — "
                         "examine N specs engendrées, extrait les identités "
                         "minimales non redondantes via l'e-graph puis quitte "
                         "(hors-ligne, aucun oracle externe ; les règles "
                         "restent UNPROVED sauf preuve Lean 4 réelle avec "
                         "--mine-rules-prove)")
    ap.add_argument("--mine-rules-out", default="aegis_rulepack.json",
                    metavar="CHEMIN",
                    help="0.4.1 : chemin du pack JSON écrit par --mine-rules "
                         "(défaut : aegis_rulepack.json ; un pack existant "
                         "est rechargé pour un mining incrémental)")
    ap.add_argument("--mine-rules-prove", action="store_true",
                    help="0.4.1 : avec --mine-rules, relance le pipeline "
                         "COMPLET (diff_check + Bitwuzla + Lean 4) sur chaque "
                         "candidate retenue ; seules les preuves réellement "
                         "OK passent à LEAN_OK (fail-closed)")
    ap.add_argument("--profile", default="balanced",
                    choices=("eco", "balanced", "max", "extreme"),
                    help="V24.1 : profil de puissance — eco (2 threads, "
                         "RAM ≤ 256 Mo), balanced (défaut), max (500M nœuds), "
                         "extreme (2G nœuds + accélérateurs opt-in). Ne "
                         "change JAMAIS la force des oracles")
    ap.add_argument("--max-ram-mb", type=int, default=None, metavar="MO",
                    help="V24.1 : plafond RAM personnalisé (surcharge le "
                         "profil) ; node_budget recalculé proportionnellement")
    ap.add_argument("--node-budget", type=int, default=None, metavar="N",
                    help="V24.1 : budget de nœuds du moteur Rust (surcharge "
                         "le profil)")
    ap.add_argument("--smt-budget", type=int, default=None, metavar="S",
                    help="V24.1 : budget Bitwuzla en secondes (surcharge le "
                         "profil)")
    ap.add_argument("--lean-db", action="store_true", default=False,
                    help="V24.1 : mine d'or formelle Lean 4 (DÉSACTIVÉ par "
                         "défaut ; opt-in) — propose des candidats à l'étage "
                         "'lean_db', ensuite intégralement re-vérifiés par "
                         "diff_check + Bitwuzla + bv_decide + #print axioms")
    ap.add_argument("--sync-lean-db", nargs="?", const="", default=None,
                    metavar="CHEMIN",
                    help="V24.1 : importe/synchronise un pack "
                         "lean_bitvec_db.json dans ~/.cache/aegis-bv/ "
                         "(ON-DEMAND uniquement) puis quitte ; défaut : "
                         "AEGIS_LEAN_DB_PATH")
    ap.add_argument("--proof-mode", default="auto",
                    choices=("auto", "nat", "split", "bv"),
                    help="P0.1 : mode de preuve du chemin nat (constdiv/"
                         "udiv) — auto : escalade nat→split→bv (défaut) ; "
                         "nat : strips omega inline ; split : strips en "
                         "théorèmes auxiliaires exportés (contourne le "
                         "rejet kernel 'deep recursion') ; bv : bv_decide "
                         "direct (peut exploser sur le produit 2w bits)")
    ap.add_argument("--keep-lean-files", action="store_true",
                    help="P2.3 : conserve les fichiers .lean générés même "
                         "en échec (diagnostic d'un rejet kernel ; équivaut "
                         "à AEGIS_KEEP_LEAN=1)")
    ap.add_argument("--strict-tcb", action="store_true",
                    help="0.2.0 : mode chaîne complète (choix documenté) — "
                         "REFUSE tout PROVED fast-path et tout PROVED sans "
                         "audit TCB (équivalent à AEGIS_STRICT_TCB=1). Seul, "
                         "il implique une recherche exhaustive ; combiné à "
                         "--fast explicite, tout PROVED fast-path est REFUSÉ "
                         "(FAILED reason=strict_fast_path_refused, sortie 2) "
                         "— relancer sans --fast. S'applique aux preuves "
                         "fraîches ET aux cache hits : une entrée de cache "
                         "produite en mode fast (ou de mode inconnu) est "
                         "refusée en strict — utiliser --fresh-cache")
    ap.add_argument("--arch", default=None,
                    choices=("x86_64_zen4", "x86_64_golden_cove",
                             "arm64_neoverse_v2", "riscv64_u74"),
                    help=tr("cli.flag_arch"))
    ap.add_argument("--omega-brain", default=None, metavar="CHEMIN",
                    help="Aegis-bv 0.4.0 : boucle méta-cognitive sur un fichier "
                         "IR source (JSON du rapport sur stdout ; code 0 "
                         "uniquement si évidence validée, 1 non prouvé, "
                         "2 structurel)")
    ap.add_argument("--lang", default=None, choices=("en", "fr"),
                    help="langue de l'interface (en/fr) ; défaut : sélection "
                         "interactive ou fr")
    ap.add_argument("--name", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-cache", action="store_true"); ap.add_argument("--fresh-cache", action="store_true")
    ap.add_argument("--trust-cache", action="store_true",
                    help="0.4.1 : mode confiance disque optionnelle — un "
                         "cache hit portant une signature SHA-256 valide "
                         "(cert_sha : preuve + programme + constantes + "
                         "coût) est servi SANS re-jouer Lean (< 5 ms au "
                         "lieu de ~0,9 s/bloc). Défaut : re-vérification "
                         "Lean à chaque hit ; ignoré en --strict-tcb")
    ap.add_argument("--emit-c", default=None, metavar="CHEMIN",
                    help="V20 : exporter le programme prouvé en C99 "
                         "(fail-closed : refusé si non prouvé)")
    ap.add_argument("--emit-rust", default=None, metavar="CHEMIN",
                    help="V20 : exporter le programme prouvé en Rust "
                         "(fail-closed : refusé si non prouvé)")
    args = ap.parse_args(argv)
    if args.lang:
        from i18n import set_lang as _set_lang
        _set_lang(args.lang)
    if args.keep_lean_files:
        os.environ["AEGIS_KEEP_LEAN"] = "1"
    if args.strict_tcb:
        os.environ["AEGIS_STRICT_TCB"] = "1"
    if args.proof_mode != "auto":
        os.environ["AEGIS_PROOF_MODE"] = args.proof_mode
    # Ω 0.2.0a0 : orchestrateur méta-cognitif — mode dédié, sortie immédiate.
    if args.omega_brain:
        try:
            with open(args.omega_brain, "r", encoding="utf-8") as handle:
                source_ir = handle.read()
        except OSError:
            print(tr("omega_brain.error.source_unreadable"), file=sys.stderr)
            return 2
        from pipeline import run_omega_brain, omega_exit_code
        report = run_omega_brain(source_ir, args.width,
                                 max_rounds=None, max_candidates=None,
                                 max_wall_seconds=None,
                                 memory_path=None, seed=0)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return omega_exit_code(report)
    # V24.1 : --sync-lean-db — import ON-DEMAND d'un pack JSON externe,
    # puis sortie immédiate (jamais appelé implicitement).
    if args.sync_lean_db is not None:
        from lean_library import sync_lean_db
        path = args.sync_lean_db or os.environ.get("AEGIS_LEAN_DB_PATH")
        if not path:
            print(tr("cli.sync_need_path"))
            return 2
        try:
            accepted, rejected, out = sync_lean_db(path, verbose=True)
        except (OSError, ValueError, KeyError) as e:
            print(tr("cli.sync_error", e=e))
            return 2
        print(tr("cli.sync_done", accepted=accepted, rejected=rejected,
                 path=out))
        return 0
    # 0.4.1 : --mine-rules — mineur hors-ligne « Ruler/babble », puis
    # sortie immédiate (jamais appelé implicitement ; aucun oracle externe
    # sans --mine-rules-prove, et une règle UNPROVED n'est jamais applicable).
    if args.mine_rules and args.mine_rules > 0:
        from rulepack import export_pack, load_pack, mine_pack
        out_path = args.mine_rules_out
        exclude = set()
        if os.path.isfile(out_path):
            try:
                exclude = {r.get("key")
                           for r in load_pack(out_path, proved_only=False)}
            except (OSError, ValueError, KeyError):
                exclude = set()
        rules, stats = mine_pack(budget_specs=args.mine_rules,
                                 width=args.width,
                                 prove=bool(args.mine_rules_prove),
                                 exclude_keys=exclude)
        export_pack(rules, out_path)
        print(tr("cli.mine_rules_done", examined=stats["examined"],
                 candidates=stats["candidates"], proved=stats["proved"],
                 path=out_path))
        return 0
    # V24.1 : plan de ressources (profil + surcharges) — borne la RECHERCHE
    # (threads, budgets), jamais les oracles. extreme active les
    # accélérateurs opt-in via l'environnement (AEGIS_KB, MULTIWIDTH, SIMD).
    plan = resolve_resource_plan(profile=args.profile, max_ram_mb=args.max_ram_mb,
                                 threads=args.engine_threads,
                                 node_budget=args.node_budget,
                                 smt_budget=args.smt_budget)
    apply_resource_plan(plan)
    args._plan = plan
    if args.fresh_cache:
        import tempfile
        os.environ["AEGIS_CACHE"] = os.path.join(tempfile.mkdtemp(prefix="aegis_cache_"), "verified_cache.json")
    if args.free_consts < 0 or args.free_consts > 4:
        print(tr("cli.free_consts_range")); return 2
    if args.engine_threads is not None and args.engine_threads < 1:
        print(tr("cli.engine_threads_range")); return 2
    if args.fast and args.exhaustive:
        print(tr("cli.fast_exclusive")); return 2
    if args.ll_flags:
        os.environ["AEGIS_LLVM_FLAGS"] = "1"
    if args.export_rules:
        from rulepack import load_proved_rules, export_instcombine, export_isle
        rs = load_proved_rules()
        os.makedirs(args.export_rules, exist_ok=True)
        with open(os.path.join(args.export_rules, "aegis_instcombine.inc"),
                  "w", encoding="utf-8") as f:
            f.write(export_instcombine(rs, None))
        with open(os.path.join(args.export_rules, "aegis_rules.isle"),
                  "w", encoding="utf-8") as f:
            f.write(export_isle(rs))
        print(tr("cli.export_rules_done", n=len(rs)))
        return 0
    if args.rewrite_ir and (not args.scan_file
                            or not args.scan_file.lower().endswith(".ll")):
        print(tr("cli.rewrite_requires_scan"))
        return 2
    if not (args.expr or args.spec or args.wat or args.ll or args.scan_file):
        ap.error(tr("cli.source_required"))
    if (args.emit_c or args.emit_rust) and args.scan_file:
        print(tr("cli.emit_single_target"))
        return 2
    if args.scan_file:
        return _run_scan(args)
    out = args.out or "Optimized.lean"
    mask = mask_for(args.width)
    consts = [int(c, 0) & mask for c in args.consts.split(",") if c.strip()]
    demanded = _parse_demanded(args.demanded)
    if args.expr:
        from frontend import parse_expr
        spec_prog, consts, n_inputs = parse_expr(args.expr, args.arity, extra_consts=consts, width=args.width)
    elif args.spec:
        from ir import parse_spec_ir
        spec_prog = parse_spec_ir(args.spec); n_inputs = args.arity
    elif args.wat:
        from frontend import parse_wat
        with open(args.wat) as f:
            spec_prog, consts, n_inputs = parse_wat(f.read())
    else:
        from frontend import parse_ll
        with open(args.ll) as f:
            spec_prog, consts, n_inputs = parse_ll(f.read())
    if 0 not in consts:
        consts = [0] + consts
    if 1 not in consts:
        consts = [consts[0], 1] + consts[1:]
    name = args.name or _auto_name(spec_prog)
    spec_cost = prog_cost(spec_prog)
    print("═" * 70)
    print(tr("cli.header", name=name, spec_cost=spec_cost, n_inputs=n_inputs,
             width=args.width))
    print(tr("cli.consts_line", consts=consts))
    print(tr("cli.telemetry_line", profile=plan["profile"],
             threads=plan["threads"], ram=plan["ram_cap_mb"],
             nodes=_fmt_nodes(plan["node_budget"]), smt=plan["smt_budget"],
             seen=plan["seen_bits"]))
    if bool(args.lean_db):
        print(tr("cli.lean_db_on"))
    print("═" * 70)
    res = optimize(spec_prog, consts, n_inputs, name=name, max_cost=args.max_cost,
                   smt_instrs=args.smt_instrs, use_cache=not args.no_cache, width=args.width,
                   free_consts=args.free_consts, demanded=demanded, engine_threads=args.engine_threads,
                   race=not args.no_race, use_sketch=args.sketch,
                   # --strict-tcb : la recherche complète est OBLIGATOIRE
                   # (un PROVED fast-path ne démontre pas la chaîne
                   # différentielle). --fast explicite + --strict-tcb est
                   # gardé tel quel : le pipeline REFUSE alors tout PROVED
                   # fast-path (verdict=REJECTED, reason=
                   # strict_fast_path_refused, code de sortie 2).
                   fast=(args.fast or (not args.exhaustive
                                       and not args.strict_tcb)),
                   mca_cpu=getattr(args, "mca_cpu", None),
                   node_budget=plan["node_budget"],
                   smt_time_budget=plan["smt_budget"],
                   seen_bits=plan["seen_bits"],
                   proof_mode=args.proof_mode,
                   arch=getattr(args, "arch", None),
                   constant_time=bool(args.constant_time),
                   use_lean_db=bool(args.lean_db),
                   trust_cache=bool(args.trust_cache))
    print(tr("cli.status_line", status=res["status"]))
    if res["status"] in ("PROVED", "CACHED", "CACHED_EXHAUSTIVE", "CANDIDATE"):
        gain = 100 * (1 - res["cost"] / spec_cost) if spec_cost else 0
        print(tr("cli.cost_line", spec_cost=spec_cost, cost=res["cost"],
                 gain=f"{gain:.0f}", stage=res["stage"]))
        print(tr("cli.proof_line", lean_s=res["lean_s"]))
        print(tr("cli.minimality_note"))
        ua = res.get("uarch")
        if ua and ua.get("ok"):
            print(tr("cli.uarch_line", arch=ua["arch"],
                     cycles=ua["after"]["cycles"],
                     crit=ua["after"]["critical_path"],
                     uops=ua["after"]["uops"],
                     energy=ua["after"]["energy_pj"],
                     before=ua["before"]["cycles"]))
        elif ua:
            print(tr("cli.uarch_none", codes=",".join(ua.get("codes") or [])))
        if getattr(args, "bench_vs_llvm", False):
            # V25 : gain matériel exact avant/après via llvm-mca (fail-soft).
            try:
                from mca_cost import bench_before_after
                bench = bench_before_after(spec_prog, consts, res["prog"],
                                           res["consts"], n_inputs,
                                           args.width,
                                           cpu=getattr(args, "mca_cpu", None))
            except Exception:
                bench = None
            if bench is None:
                print(tr("cli.bench_none"))
            else:
                print(tr("cli.bench_before", rt=bench["before"][0],
                         cycles=bench["before"][1], cpu=bench["cpu"]))
                print(tr("cli.bench_after", rt=bench["after"][0],
                         cycles=bench["after"][1]))
                print(tr("cli.bench_gain", rt=bench["gain_rthroughput"],
                         cycles=bench["gain_cycles"],
                         uops=bench["gain_uops"]))
    elif res["status"] == "FAILED":
        print(tr("cli.failed_note1"))
        print(tr("cli.failed_note2"))
        # V22.2 : diagnostic actionnable (n'affaiblit jamais le statut).
        diag = res.get("diagnosis") or {}
        if diag.get("code"):
            print(tr("diagnose.header", code=diag["code"]))
            print(tr(diag["hint_key"], **diag.get("params", {})))
            if diag.get("suggestion"):
                print(tr("diagnose.suggestion_cmd", cmd=diag["suggestion"]))
    print(tr("cli.time_line", s=res["seconds"]))
    if res["status"] not in ("PROVED", "CACHED", "CACHED_EXHAUSTIVE", "CANDIDATE") or res["prog"] is None:
        print(tr("cli.no_artifact", status=res["status"]))
        _write_json(args, name, spec_cost, res, "NO_ARTIFACT", False); return 2
    actual_cost = prog_cost(res["prog"])
    if actual_cost != res["cost"]:
        print(tr("cli.cost_mismatch", engine_cost=res["cost"], ir_cost=actual_cost))
        _write_json(args, name, spec_cost, res, "COST_MISMATCH", False); return 3
    if (getattr(args, "prove_all_widths", False) and args.width in (8, 16, 32, 64)
            and res["status"] in ("PROVED", "CACHED", "CACHED_EXHAUSTIVE")):
        # V24 : preuve multi-largeur en lot — uniquement après une optimisation
        # scalaire prouvée ; seules les largeurs réellement prouvées OK par
        # Lean 4 sont enregistrées (fail-closed, cf. B5).
        from lean_judge import certify_widths, certify_polymorphic_ex
        def _t_for(w):
            return prog_to_lean(spec_prog, consts, n_inputs, None, w)
        def _c_for(w):
            return prog_to_lean(res["prog"], res["consts"], n_inputs, None, w)
        # 0.4.1 — d'abord la preuve PARAMÉTRIQUE ∀ (w : Nat) (toNat + omega,
        # puis bv_decide) : une seule preuve vaut pour toute largeur là où
        # Minotaur/Alive2 re-prouvent largeur par largeur. Fail-closed :
        # seules les preuves réellement acceptées par Lean sont enregistrées ;
        # sans OK polymorphe, repli sur la preuve largeur par largeur (B5).
        poly_status, _poly_info, poly_mode = certify_polymorphic_ex(
            name, _t_for(args.width), _c_for(args.width), n_inputs)
        proved_ws = None
        if poly_status == "OK":
            print(tr("cli.prove_widths_done",
                     widths=f"∀ (w : Nat) [mode={poly_mode}]"))
            try:
                from egraph import record_rule
                record_rule(name, spec_prog, consts, res["prog"], res["consts"],
                            n_inputs, build_lean(name, _t_for(args.width),
                                                 _c_for(args.width), n_inputs,
                                                 width=args.width),
                            width=args.width, widths=(8, 16, 32, 64),
                            proof_scope="PARAMETRIC_LEAN_OK")
            except Exception:
                pass
        else:
            proved_ws = certify_widths(name, _t_for, _c_for, n_inputs,
                                       widths=(8, 16, 32, 64))
        if proved_ws:
            try:
                from egraph import record_rule
                record_rule(name, spec_prog, consts, res["prog"], res["consts"],
                            n_inputs, build_lean(name, _t_for(args.width),
                                                 _c_for(args.width), n_inputs,
                                                 width=args.width),
                            width=args.width, widths=proved_ws,
                            proof_scope="WIDTHS_LEAN_OK")
            except Exception:
                pass
            print(tr("cli.prove_widths_done", widths=proved_ws))
        else:
            print(tr("cli.prove_widths_none"))
    entries = [(name, prog_to_lean(spec_prog, consts, n_inputs, None, args.width),
                prog_to_lean(res["prog"], res["consts"], n_inputs, None, args.width), n_inputs,
                f"coût={actual_cost} étage={res['stage']} width={args.width}")]
    # La preuve n'est jamais affaiblie : si le pipeline a déjà prouvé avec la
    # config renforcée (BV_BOOST_CFG / acNf dans le fichier renvoyé), on
    # construit directement la suite boostée — pas de tentative standard
    # condamnée à refaire le même épuisement du solveur SAT interne.
    # P0.1 : sur le chemin nat, la re-vérification finale rejoue le mode qui
    # a RÉELLEMENT prouvé côté pipeline (proof_mode) — sinon l'export
    # re-jouerait le mode nat inline que le kernel vient de rejeter.
    res_lean = str(res.get("lean") or "")
    nat_mode = res.get("proof_mode")
    if "BV_BOOST_CFG" in res_lean or "acNf := true" in res_lean:
        code = build_suite(entries, args.width, boost=True)
    elif nat_mode in ("nat", "split", "bv", "ring") and nat_mode != "nat":
        code = build_suite(entries, args.width, nat_mode=nat_mode)
    else:
        code = build_suite(entries, args.width)
    out_dir = os.path.dirname(os.path.abspath(out))
    import tempfile
    fd, tmp_path = tempfile.mkstemp(prefix="aegis_check_", suffix=".lean", dir=out_dir)
    os.close(fd)
    try:
        status, info, _ = run_lean(code, tmp_path, n_inputs, keep=True)
        if status != "OK" and _is_solver_exhaustion(info):
            # V24.1.1 : épuisement du solveur SAT interne (timeout SAT /
            # maxheartbeats) — une seule relance avec la config renforcée
            # (bv_decide boost + acNf). C'est cette relance qui garantit
            # qu'un mul_315 légitime écrit son .lean et retourne 0. Le
            # statut reste honnête : jamais de OK sans preuve complète.
            # 0.4.1 : nat_mode="bv" escalade AUSSI les entrées nat/ring
            # (constdiv/constmul) vers bv_decide renforcé — dernier maillon
            # de la chaîne d'escalade P0.1, jamais un affaiblissement.
            code = build_suite(entries, args.width, boost=True, nat_mode="bv")
            status, info, _ = run_lean(code, tmp_path, n_inputs, keep=True)
        if status != "OK":
            print(tr("cli.artifact_refused", status=status,
                     info=_format_lean_info(info)))
            _write_json(args, name, spec_cost, res, status, False)
            return 4

        # ── V20 : export C/Rust — génération EN MÉMOIRE avant toute écriture.
        # Lean vient d'être re-vérifié OK ci-dessus : le statut est PROVED
        # de fait. Tout refus (SIMD, shift non constant, SSA invalide)
        # n'écrit AUCUN fichier, pas même le .lean.
        emit_jobs = []
        if args.emit_c or args.emit_rust:
            from emitcode import EmitRefused, emit_c, emit_rust, write_emitted
            proved = dict(res)
            proved["status"] = "PROVED"
            proved["lean"] = code
            try:
                if args.emit_c:
                    emit_c(proved, n_inputs, name=name, width=args.width)
                if args.emit_rust:
                    emit_rust(proved, n_inputs, name=name, width=args.width)
            except EmitRefused as exc:
                print(tr("cli.export_refused", exc=exc))
                _write_json(args, name, spec_cost, res, "EMIT_REFUSED", False)
                return 2
            if args.emit_c:
                emit_jobs.append((args.emit_c, "c"))
            if args.emit_rust:
                emit_jobs.append((args.emit_rust, "rust"))

        # ── V21.3 : export SIMD intrinsics (fail-closed) ──
        if args.emit_simd_c or args.emit_simd_rust:
            from emit_simd import SimdEmitRefused, write_simd
            try:
                proved_simd = dict(res)
                proved_simd["status"] = "PROVED"
                proved_simd["lean"] = code
                if args.emit_simd_c:
                    write_simd(proved_simd, args.emit_simd_c, "c", n_inputs, name)
                if args.emit_simd_rust:
                    write_simd(proved_simd, args.emit_simd_rust, "rust", n_inputs, name)
            except SimdEmitRefused as exc:
                print(tr("cli.simd_refused", exc=exc))
                _write_json(args, name, spec_cost, res, "SIMD_REFUSED", False)
                return 2
        # ── V21.3 : optimalité scopée (jamais absolue) ──
        if args.prove_optimal:
            from optimal import prove_optimal_in_space
            st_opt, cert_opt = prove_optimal_in_space(
                spec_prog, consts, n_inputs, actual_cost, width=args.width)
            print(tr("cli.optimality_line", status=st_opt))
            res["optimality"] = {"status": st_opt, "certificate": cert_opt}

        os.replace(tmp_path, out)
        tmp_path = None
        print(tr("cli.artifact_ok", out=out))
        for path_emit, lang in emit_jobs:
            write_emitted(proved, path_emit, lang, n_inputs,
                          name=name, width=args.width)
            print(tr("cli.export_ok", path=path_emit, lang=lang))
        _write_json(args, name, spec_cost, res, "OK", True, artifact=out)
        return 0
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    sys.exit(main())
