"""Aegis-bv — Pipeline CEGIS.

A7 : course parallèle Rust ∥ Bitwuzla quand les deux étages sont utiles ; le
meilleur candidat valide est transmis à Lean. La chaîne d'oracles est
inchangée : différentiel → équivalence symbolique COMPLÈTE → bv_decide + audit.

B3/B4/B5/B6 : esquisse optionnelle, demanded automatique, largeurs prouvées
enregistrées avec la règle, banque de CEX persistante (côté smt_synth).
Le cache ne stocke que du déjà-prouvé et rejoue la preuve à chaque hit.
"""

import os
from functools import lru_cache
import time

import cache as cache_mod
import const_div
import const_mul
import engine
import tcb_guard
import uarch_twin
from egraph import optimize_ir, record_rule
from ir import (LeanConfig, MASK, SIMD_OPS, base_tests, op_cost,
                simd_width_ok,
                parse_spec_ir, prog_on_tests, prog_to_lean, prog_cost,
                prog_demanded_bits, prog_latency)
from lean_judge import certify, certify_ex, run_lean, build_lean
from smt_synth import (synthesize_with_consts, symbolic_equiv_ir,
                       symbolic_equiv_ir_status)

DIFF_SEED = 0xC0FFEE
N_RANDOM_TESTS = 256
MAX_CEX_ITER = 16


def _random_tests(n_inputs, n, seed, width=64):
    import random
    rng = random.Random(seed)
    return [tuple(rng.getrandbits(width) for _ in range(n_inputs))
            for _ in range(n)]


def _adaptive_search_plan(spec_prog, width, rust_ok, best_known,
                          rust_cap, smt_cap, fast, candidate_sufficient=False):
    """Sélectionne les moteurs réellement utiles avant toute exécution.

    Le plan est une heuristique de ressources, jamais une preuve d'équivalence
    ou d'optimalité. Toute réponse PROVED continue de passer par les oracles
    différentiel, SMT/arithmétique exact et Lean 4.
    """
    ops = tuple(dict.fromkeys(p[0] for p in spec_prog))
    if "udiv" in ops or "urem" in ops:
        family = "constdiv"
        priority = ["constdiv", "egraph", "rust", "smt"]
    elif any(p[0] == "mul" for p in spec_prog):
        family = "constmul"
        priority = ["constmul", "egraph", "rust", "smt"]
    elif any(p[0] in ("shl", "lshr", "and", "or", "xor") for p in spec_prog):
        family = "bitwise"
        priority = ["egraph", "rust", "constmul", "smt"]
    else:
        family = "general"
        priority = ["egraph", "rust", "smt", "constmul"]

    do_rust = bool(rust_ok and rust_cap >= 1)
    do_smt = bool(smt_cap >= 1)
    stopped = []
    if fast and best_known is not None:
        stopped.append("fast_known_candidate")
    elif candidate_sufficient:
        do_rust = False
        do_smt = False
        stopped.append("specialized_candidate_available")
    if best_known == 1:
        do_rust = False
        do_smt = False
        stopped.append("cost_model_lower_bound_1")
    if not rust_ok:
        stopped.append("rust_width_or_unsupported_ir")

    return {
        "family": family,
        "priority": priority,
        "do_rust": do_rust,
        "do_smt": do_smt,
        "rust_cap": rust_cap if do_rust else 0,
        "smt_cap": smt_cap if do_smt else 0,
        "stopped": stopped,
        "optimality": "cost_model_lower_bound" if best_known == 1
                       else "unknown",
    }


@lru_cache(maxsize=None)
def _diff_tests_cached(n_inputs, width):
    """Vecteurs de test déterministes de `diff_check` (base + aléatoires à
    graine fixe DIFF_SEED), mis en cache immuablement par (entrées, largeur).

    Perf : avant, CHAQUE appel de `diff_check` (oracle 1, exécuté sur chaque
    candidat du pipeline) régénérait 256 `getrandbits` + la liste de base —
    pur gaspillage puisque la graine est fixe et que les vecteurs sont
    bit-à-bit identiques d'un appel à l'autre. Retourne des TUPLES immuables
    : un appelant ne peut pas corrompre le cache."""
    return (tuple(base_tests(n_inputs, width)),
            tuple(_random_tests(n_inputs, N_RANDOM_TESTS, DIFF_SEED, width)))


def diff_check(cand_prog, cand_consts, spec_prog, spec_consts, n_inputs, cexs,
               width=64):
    """Oracle 1 : test différentiel (base + CEX + aléatoire)."""
    tb, tr = _diff_tests_cached(n_inputs, width)
    tests = list(tb) + list(cexs) + list(tr)
    got = prog_on_tests(cand_prog, cand_consts, n_inputs, tests, width)
    exp = prog_on_tests(spec_prog, spec_consts, n_inputs, tests, width)
    for t, g, e in zip(tests, got, exp):
        if g != e:
            if n_inputs <= 2:
                return (t[0], t[1] if n_inputs == 2 else 0)
            return tuple(t)[:n_inputs]
    return None


def verify_candidate(cand_prog, cand_consts, spec_prog, spec_consts, n_inputs,
                     cexs, width=64, timeout_s=300):
    """Oracles 1 + 2. Retourne (True, None) ou (False, cex).

    Si diff_check passe et que Bitwuzla ne tranche pas (UNKNOWN/TIMEOUT —
    p. ex. grosse multiplication), le candidat passe au juge final Lean 4
    bv_decide, qui reste fail-closed : aucun PROVED sans bv_decide +
    #print axioms."""
    cex = diff_check(cand_prog, cand_consts, spec_prog, spec_consts,
                     n_inputs, cexs, width)
    if cex is not None:
        return (False, cex)
    status, cex2 = symbolic_equiv_ir_status(
        cand_prog, spec_prog, cand_consts, n_inputs, timeout_s=timeout_s,
        spec_consts=spec_consts, width=width)
    if status in ("UNKNOWN", "TIMEOUT"):
        return (True, None)
    return (status == "UNSAT", cex2)


def _lean_path(name):
    """Chemin du fichier .lean sans double préfixe (P1.1) : le nom peut
    déjà valoir « aegis_<auto> » (cli._auto_name) — émettre « aegis_ » une
    seule fois, sinon le fichier s'appelle aegis_aegis_udiv.lean."""
    return (name if name.startswith("aegis_") else f"aegis_{name}") + ".lean"


def optimize(spec_prog, consts, n_inputs, name="opt", max_cost=6, smt_instrs=6,
             node_budget=60_000_000, engine_timeout=600, smt_time_budget=300,
             smt_bonus_s=5, use_cache=True, verbose=True, lean="inline",
             width=64, free_consts=0, demanded=None, engine_threads=None,
             race=True, use_sketch=False, rule_widths=None, proof_scope=None,
             fast=False, mca_cpu=None, use_lean_db=False, seen_bits=None,
             proof_mode="auto", arch=None, constant_time=False,
             trust_cache=False):
    """Retourne {status, cost, spec_cost, stage, prog, consts, lean, lean_s,
    seconds, width}.

    A7 race        : Rust ∥ Bitwuzla en parallèle quand les deux sont utiles.
    B3 use_sketch  : verrouille les instructions du candidat e-graph comme
                     esquisse SMT (RESTREINT la recherche SMT — générateur de
                     candidats, jamais une preuve d'absence).
    B5 rule_widths : largeurs réellement prouvées, enregistrées avec la règle.
    """
    t0 = time.time()
    spec_cost = prog_cost(spec_prog)
    spec_latency = prog_latency(spec_prog, consts, n_inputs, width)
    # Observabilité TCB : référence du compteur d'audits à l'entrée —
    # un PROVED sorti avec 0 audit depuis t0 serait un bypass (impossible
    # par construction fail-closed, mais on le rend vérifiable, pas cru).
    tcb_audits0 = _tcb_audit_count

    # V22.2 : suivi des étages pour le diagnostiqueur d'échec (diagnose.py).
    # Aucun effet sur la recherche : simple observation, consommée par
    # diagnose_failure() dans fail() — le statut FAILED reste FAILED.
    stage_stats = {"rust_status": None, "smt_status": None,
                   "fast_skipped": False, "sketch": bool(use_sketch),
                   "diff_status": None, "smt_no_strict_gain": False,
                   "strict_refused": False,
                   "max_cost": max_cost, "node_budget": node_budget,
                   "engine_timeout": engine_timeout,
                   "smt_time_budget": smt_time_budget}

    def log(msg):
        if verbose:
            print(f"    {msg}")

    # Motif d'échec lisible pour la ligne [TCB] pipeline (verdict=REJECTED) —
    # émise sur TOUS les FAILED : sans elle, impossible de distinguer « le TCB
    # a intercepté quelque chose » d'un « échec purement pipeline » (review).
    def _tcb_fail_reason():
        if stage_stats.get("strict_refused"):
            return ("strict_fast_path_refused" if stage_stats.get("fast_skipped")
                    else "strict_no_tcb_audit")
        ls = stage_stats.get("lean_status")
        if ls == "CEX":
            return "lean_cex"
        if ls == "NO_LEAN":
            return "lean_unavailable"
        if ls in ("FAIL", "TIMEOUT"):
            return "lean_" + str(ls).lower()
        if stage_stats.get("smt_no_strict_gain"):
            return "no_strict_gain"
        ss = stage_stats.get("smt_status")
        if ss not in (None, "OK", "FOUND", "NO_CANDIDATE", "NO_SMT"):
            return "smt_incomplete"
        return "no_candidate"

    def fail(reason=None):
        if reason:
            log(reason)
        res = {"status": "FAILED", "cost": None, "spec_cost": spec_cost,
               "stage": None, "prog": None, "consts": None, "lean": None,
               "lean_s": 0.0, "latency": None, "spec_latency": spec_latency,
               "width": width, "proof_mode": stage_stats.get("proof_mode"),
               "minimality": "unknown",
               "seconds": round(time.time() - t0, 1)}
        # V22.2 : diagnostic actionnable (ne change JAMAIS le statut).
        try:
            from diagnose import diagnose_failure
            res["diagnosis"] = diagnose_failure(
                spec_prog, consts, n_inputs, width, max_cost, free_consts,
                stage_stats)
        except Exception:
            pass
        import sys as _sys
        _sys.stderr.write(
            f"[TCB] pipeline {name} | "
            f"diff={stage_stats.get('diff_status') or 'SKIPPED'} "
            f"rust={stage_stats.get('rust_status') or 'SKIPPED'} "
            f"bz={stage_stats.get('smt_status') or 'SKIPPED'} "
            f"lean={stage_stats.get('lean_status') or 'SKIPPED'} "
            f"| audits={_tcb_audit_count - tcb_audits0} "
            f"| verdict=REJECTED(reason={_tcb_fail_reason()}) "
            f"| t={round(time.time() - t0, 1)}s\n")
        return res

    if width not in (8, 16, 32, 64, 128, 256, 512):
        return fail(f"largeur non supportée : {width}")
    # B2 (review 0.2.0) : fingerprint APRÈS les gardes — cache_mod.fingerprint
    # lèverait sinon une ValueError brute sur une width invalide (trace
    # Python) au lieu du refus propre FAILED + diagnostic + [TCB] pipeline.
    fp = cache_mod.fingerprint(spec_prog, consts, n_inputs, width)
    # V24 : validité SIMD par (op, largeur) — fail-closed (simd_width_ok).
    for p in spec_prog:
        if p[0] in SIMD_OPS and not simd_width_ok(p[0], width):
            return fail(f"opération {p[0]} invalide à width={width}")
    if constant_time and any(p[0] in ("udiv", "urem") for p in spec_prog):
        return fail("mode constant-time : division/remainder variable interdite")
    # Ω 0.2.0a0 — intégrité de l'IR spec (fail-closed, après le garde SIMD pour
    # conserver le diagnostic existant sur les ops SIMD hors largeur).
    _tcb_spec = tcb_guard.validate_ir(spec_prog, consts, n_inputs, width)
    stage_stats["tcb_ir_spec"] = _tcb_spec
    if not _tcb_spec["ok"]:
        return fail("tcb_guard IR spec : " + ", ".join(_tcb_spec["codes"]))

    def lean_verify(code, path, arity):
        return run_lean(code, path, arity)

    if use_cache:
        # 0.4.1 — --trust-cache : signature SHA-256 du certificat stocké
        # (cache.cert_sha) au lieu du re-joue Lean systématique. JAMAIS en
        # mode strict TCB : la re-vérification Lean y reste obligatoire.
        trust = bool(trust_cache) and os.environ.get("AEGIS_STRICT_TCB") != "1"
        entry = cache_mod.lookup(fp, name, spec_prog, consts, n_inputs, lean_verify,
                                 width=width, trust=trust)
        if entry is not None and not fast and \
                entry.get("search_mode") != "exhaustive":
            entry = None
        if entry is not None:
            log(f"✓ cache ({fp[:12]}) — preuve Lean rejouée en "
                f"{entry.get('replay_s', '?')}s")
            # C1/C2 (review cache×strict) : un cache hit n'est PAS un angle
            # mort. La garde stricte s'applique AUSSI ici — un PROVED
            # fast-path servi du cache est refusé comme un PROVED fast-path
            # frais — et la ligne [TCB] pipeline est émise, sinon il est
            # impossible de savoir si la garde a tourné ou été sautée.
            # `search_mode` (écrit depuis ce fix) distingue une entrée
            # produite en recherche exhaustive (CACHED_EXHAUSTIVE) d'une
            # entrée fast ; les entrées antérieures n'ont pas ce champ
            # (mode inconnu → refusées en strict, CACHED sinon + mention).
            entry_mode = entry.get("search_mode")
            stage_stats["fast_skipped"] = bool(fast) or entry_mode == "fast"
            stage_stats["diff_status"] = "CACHED"
            stage_stats["lean_status"] = "OK"
            tcb_audits = _tcb_audit_count - tcb_audits0
            stage_stats["tcb_audits"] = tcb_audits
            _strict_reason = _tcb_strict_refusal(stage_stats, tcb_audits)
            if _strict_reason is None and \
                    os.environ.get("AEGIS_STRICT_TCB") == "1" and \
                    entry_mode not in ("fast", "exhaustive"):
                # Entrée sans search_mode (antérieure au champ) : le mode
                # qui a produit la preuve est inconnu — un strict ne peut
                # pas démontrer la chaîne complète, donc il refuse.
                _strict_reason = "strict_cache_mode_unknown"
            if _strict_reason is not None:
                stage_stats["strict_refused"] = True
                return fail("AEGIS_STRICT_TCB : CACHED refusé ("
                            + _strict_reason + ") — supprimer le cache "
                            "(--fresh-cache) ou relancer sans --fast")
            import sys as _sys
            _trusted = bool(entry.get("trusted"))
            _sys.stderr.write(
                f"[TCB] pipeline {name} | diff=CACHED rust=CACHED bz=CACHED "
                f"lean={'TRUSTED(cert_sha)' if _trusted else 'OK(cached,mode=' + str(entry_mode or 'unknown') + ')'} "
                f"| audits={tcb_audits} "
                f"| verdict={'CACHED_EXHAUSTIVE' if entry_mode == 'exhaustive' else 'CACHED'} "
                f"| t={round(time.time() - t0, 1)}s\n")
            return {"status": "CACHED_EXHAUSTIVE" if entry_mode == "exhaustive"
                    else "CACHED", "cost": entry["cost"],
                    "spec_cost": spec_cost, "stage": "cache",
                    "prog": [tuple(p) for p in entry["prog"]],
                    "consts": entry["consts"], "lean": entry["lean"],
                    "lean_s": entry.get("replay_s", 0.0),
                    "trusted": _trusted,
                    "latency": prog_latency([tuple(p) for p in entry["prog"]],
                                            entry["consts"], n_inputs, width),
                    "spec_latency": spec_latency, "width": width,
                    "minimality": "unknown",
                    "seconds": round(time.time() - t0, 1)}

    cexs = []
    candidates = []

    # ── Étage 0 : règles apprises + e-graph (+ fusion sémantique B1) ──
    # Une spec malformée (registre hors portée…) ne doit JAMAIS crasher le
    # pipeline : statut FAILED honnête, comme tout autre échec d'étage.
    # L'e-graph pré-résout lui-même les chaînes des mul constants utiles ;
    # le pipeline ne fait pas un second warmup redondant.
    try:
        eg = optimize_ir(spec_prog, consts, n_inputs, width=width)
    except Exception as exc:
        return fail(f"erreur e-graph : {type(exc).__name__} : {exc}")
    if eg is not None:
        p2, c2, cost2 = eg
        log(f"étage e-graph : coût {spec_cost} → {cost2}")
        candidates.append(("egraph", p2, c2, cost2))

    # ── Étage constmul : x * C via chaîne add/sub/shl (générateur — les
    # oracles Bitwuzla + Lean revalident le candidat comme les autres) ──
    specialized_candidate = False
    try:
        cm = const_mul.synthesize(spec_prog, consts, n_inputs, width=width)
    except Exception:
        cm = None
    if cm is not None and cm[2] < spec_cost:
        p3, c3, cost3 = cm
        log(f"étage constmul : coût {cost3}")
        candidates.append(("constmul", p3, c3, cost3))
        specialized_candidate = True

    # ── V25 : division/modulo par constante (Granlund-Montgomery, HD
    # ch. 10-9) — udiv/urem à diviseur constant → mulhu + shifts/adds.
    # Générateur comme constmul : les oracles revalident intégralement. ──
    try:
        cd = const_div.synthesize(spec_prog, consts, n_inputs, width=width)
    except Exception:
        cd = None
    if cd is not None and cd[2] < spec_cost:
        log(f"étage constdiv : coût {cd[2]}")
        candidates.append(("constdiv", cd[0], cd[1], cd[2]))

    # ── V24.1 : mine d'or formelle Lean 4 (STRICTEMENT opt-in) ──
    # Propose UNIQUEMENT un candidat à l'étage "lean_db" ; il est ensuite
    # intégralement re-vérifié par les oracles habituels (diff_check +
    # Bitwuzla + Lean 4 bv_decide + #print axioms). Jamais de PROVED direct.
    if use_lean_db and spec_cost >= 4:
        try:
            from lean_library import propose_lean_db
            ldb = propose_lean_db(spec_prog, consts, n_inputs, width=width,
                                  use_lean_db=True)
            if ldb is not None and ldb[2] < spec_cost:
                log(f"étage lean_db : coût {ldb[2]}")
                candidates.append(("lean_db", ldb[0], ldb[1], ldb[2]))
        except Exception:
            pass  # étage optionnel : jamais d'impact sur les autres étages

    # V21.3 chantiers 10/11 : découverte lut3/SWAR opt-in (AEGIS_SIMD_SYNTH=1).
    # V24.1 : chemin rapide SIMD étendu — garde `logic` valable en 128/256/512
    # (diff_check puis preuve directe Lean 4 bv_decide, cf. boucle d'oracles).
    if os.environ.get("AEGIS_SIMD_SYNTH") == "1" and width in (128, 256, 512):
        try:
            from lut3_synth import propose_lane_seq, propose_lut3, propose_swar
            for _propose in (propose_lut3, propose_swar, propose_lane_seq):
                try:
                    r = _propose(spec_prog, consts, n_inputs)
                    if r is not None and r[2] < spec_cost:
                        candidates.append(("logic", r[0], r[1], r[2]))
                except (ValueError, KeyError, IndexError):
                    pass  # découverte heuristique : étage ignoré, jamais faux
        except ImportError:
            pass

    best_known = min((c for _, _, _, c in candidates), default=None)
    rust_cap = max_cost if best_known is None else min(max_cost, best_known - 1)
    smt_cap = smt_instrs if best_known is None else min(smt_instrs, best_known - 1)
    # V21.1 chantier 2 : --fast — gain STRICT déjà obtenu à l'étage 0 :
    # on saute la course Rust/SMT et on va directement aux oracles + Lean.
    # La preuve n'est JAMAIS affaiblie (mêmes oracles, même juge, mêmes
    # statuts) ; seule la recherche de candidats MEILLEURS est tronquée.
    if fast and best_known is not None:
        log("mode --fast : gain strict à l'étage 0 — Rust/SMT sautés")
        rust_cap = 0
        smt_cap = 0
        stage_stats["fast_skipped"] = True
    # V21.2b : chemin Rust multi-largeur opt-in (64 bits reste sur V20).
    import os as _osw
    _mw = _osw.environ.get("AEGIS_ENGINE_MULTIWIDTH") == "1"
    rust_ok = (width == 64 or (_mw and width in (8, 16, 32, 128))) \
        and not any(p[0] in SIMD_OPS for p in spec_prog)

    dem = demanded
    if dem == "auto":
        # Fail-soft : demanded-bits est une OPTIMISATION de recherche — un
        # calcul impossible retombe sur None (masque complet), jamais un crash.
        try:
            dem = prog_demanded_bits(spec_prog, consts, n_inputs, width)
        except Exception:
            dem = None
        if dem == MASK:
            dem = None
        elif dem is not None:
            log(f"demanded-bits auto : 0x{dem:x}")
        else:
            log("demanded-bits auto : indisponible (masque complet)")
    elif isinstance(dem, int):
        dem &= MASK

    sketch = None
    if use_sketch and eg is not None:
        sketch = list(eg[0])
        log(f"esquisse SMT : {len(sketch)} instr. verrouillées (e-graph)")

    def rust_job():
        # V24.1 : --retry-noseen autorisé aussi à gros budget (>= 200M nœuds),
        # même à max_cost 5-6 — le moteur Rust borne son passage exact au
        # reliquat du budget global (jamais de dépassement).
        # Fail-soft (review « marche parfois ») : une exception du moteur
        # (compilation rustc, OSError…) ne doit JAMAIS tuer le run — l'étage
        # est un GÉNÉRATEUR de candidats, les oracles revalident tout ; on
        # perd au pire une optimisation, jamais une preuve.
        try:
            return engine.run_engine(
                spec_prog, consts, n_inputs, rust_cap, cexs=cexs,
                node_budget=node_budget,
                retry_noseen=(max_cost <= 4 or node_budget >= 200_000_000),
                timeout=engine_timeout, demanded=dem, threads=engine_threads,
                seen_bits=seen_bits, width=width)
        except Exception as exc:
            return (None, 0, "CRASH:" + type(exc).__name__)

    def smt_job(cap, budget):
        # V24.1 : fail-soft — Bitwuzla absent (module non installé) n'est pas
        # une erreur du pipeline : l'étage est simplement indisponible. Aucun
        # candidat n'en sort, aucune preuve n'est affaiblie.
        # Fail-soft étendu (review « marche parfois ») : tout crash Bitwuzla
        # (OSError, segfault du binaire, watch-dog) écarte l'étage — jamais
        # un traceback Python à la place d'un statut honnête.
        try:
            return synthesize_with_consts(
                spec_prog, consts, n_inputs, max_instrs=cap, time_budget=budget,
                cost_cap=best_known, verbose=verbose, free_consts=free_consts,
                width=width, sketch_prefix=sketch, demanded=dem)
        except ImportError:
            return (None, None, 0, "NO_SMT")
        except Exception as exc:
            return (None, None, 0, "CRASH:" + type(exc).__name__)

    def take_rust(res):
        prog_r, cost_r, rust_status = res
        stage_stats["rust_status"] = rust_status
        if prog_r is not None:
            log(f"étage rust : coût {cost_r}")
            candidates.append(("rust", prog_r, list(consts), cost_r))
        else:
            log(f"étage rust : aucun candidat ({rust_status})")

    def take_smt(res):
        prog_s, consts_s, cost_s, smt_status = res
        stage_stats["smt_status"] = smt_status
        if prog_s is not None and cost_s < spec_cost:
            log(f"étage bitwuzla : coût {cost_s}")
            candidates.append(("bitwuzla", prog_s, consts_s, cost_s))
        elif prog_s is not None:
            # FOUND mais non strictement meilleur : ce n'est ni un bug ni une
            # « recherche incomplète » — le candidat ne bat pas la spec.
            # Sans cette ligne, FOUND+FAILED était illisible (avg_floor).
            stage_stats["smt_no_strict_gain"] = True
            log(f"étage bitwuzla : candidat trouvé à coût {cost_s} "
                f"(spec : {spec_cost}) — non strictement meilleur, non retenu")
        elif verbose and smt_status != "NO_CANDIDATE":
            log(f"étage bitwuzla : recherche incomplète ({smt_status})")

    adaptive = _adaptive_search_plan(
        spec_prog, width, rust_ok, best_known,
        rust_cap, smt_cap, fast,
        candidate_sufficient=specialized_candidate and arch is None)
    rust_cap = adaptive["rust_cap"]
    smt_cap = adaptive["smt_cap"]
    do_rust = adaptive["do_rust"]
    do_smt = adaptive["do_smt"]
    stage_stats["search_plan"] = adaptive
    if adaptive["stopped"]:
        log("plan adaptatif : " + ", ".join(adaptive["stopped"]))
    log("plan adaptatif : famille=" + adaptive["family"] +
        " priorité=" + "→".join(adaptive["priority"]))

    # Fail-soft compilation (review « marche parfois ») : un échec rustc
    # (OOM, disque, concurrence) écarte l'étage Rust — jamais un traceback.
    def _compile_engine_soft():
        try:
            engine.compile_engine()
            return True
        except Exception as exc:
            log(f"étage rust : compilation impossible "
                f"({type(exc).__name__}) — étage écarté")
            return False

    raced = False
    if do_rust and do_smt and race:
        # ── A7 : course parallèle Rust ∥ Bitwuzla ──
        if _compile_engine_soft():
            raced = True
            log("course parallèle : Rust ∥ Bitwuzla")
            # Un candidat déjà connu (e-graph/constmul) sera certifié quoi
            # qu'il arrive : la course SMT ne cherche qu'à le BATTRE →
            # budget bonus, aligné sur le chemin séquentiel (jamais de
            # preuve affaiblie).
            smt_budget = (smt_time_budget if best_known is None
                          else min(smt_time_budget, smt_bonus_s))
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=2) as ex:
                fr = ex.submit(rust_job)
                fs = ex.submit(smt_job, smt_cap, smt_budget)
                take_rust(fr.result())
                take_smt(fs.result())
        else:
            do_rust = False
    if not raced:
        if do_rust:
            if _compile_engine_soft():
                take_rust(rust_job())
            else:
                do_rust = False
        elif not rust_ok:
            log(f"étage rust : ignoré (width={width} — chemin e-graph + SMT)")
        if do_smt:
            known = min((c for _, _, _, c in candidates), default=None)
            cap = smt_instrs if known is None else min(smt_instrs, known - 1)
            if cap >= 1:
                budget = smt_time_budget if known is None \
                    else min(smt_time_budget, smt_bonus_s)
                take_smt(smt_job(cap, budget))

    # ── Oracles 1+2 puis juge Lean, du meilleur coût au moins bon ──
    best = None
    # Ω it.3 : candidats PROUVÉS collectés pour le classement uarch (--arch).
    proved_candidates = []
    targ_lean = cand_lean = None
    # V20 (opt-in AEGIS_LATENCY_TIEBREAK=1) : à COÛT ÉGAL, préférer le DAG au
    # chemin critique le plus court (ILP). Le coût reste la clé PRIMAIRE :
    # aucun candidat plus cher ne passe devant, aucune preuve affaiblie.
    # V24 (--mca-cpu) : modèle de coût matériel RÉEL via llvm-mca en clé de
    # classement prioritaire des candidats valides (block RThroughput puis
    # Total Cycles). Les oracles Bitwuzla + Lean 4 restent les juges finaux
    # à l'identique — ceci ne change QUE l'ordre de présentation. Sans
    # métrique (llvm-mca absent/erreur), repli fail-soft sur le coût abstrait.
    import os as _os
    if mca_cpu:
        try:
            from mca_cost import rank_key_fn
            _mca_key = rank_key_fn(mca_cpu, n_inputs, width)
        except Exception:
            _mca_key = None
    else:
        _mca_key = None
    if _mca_key is not None:
        def cand_key(x):
            return _mca_key(x)
    elif _os.environ.get("AEGIS_LATENCY_TIEBREAK") == "1":
        def cand_key(x):
            return (x[3], prog_latency(x[1], x[2], n_inputs, width))
    else:
        def cand_key(x):
            return x[3]
    for stage, cand, cconsts, cost in sorted(candidates, key=cand_key):
        if constant_time and any(p[0] in ("udiv", "urem") for p in cand):
            log("mode constant-time : candidat à latence variable rejeté")
            continue
        # Ω 0.2.0a0 — intégrité TCB du candidat : un IR malformé n'atteint
        # jamais le juge (fail-closed, le candidat est simplement écarté).
        _tcb_cand = tcb_guard.validate_ir(cand, cconsts, n_inputs, width)
        if not _tcb_cand["ok"]:
            log("tcb_guard IR candidat refusé : " + ", ".join(_tcb_cand["codes"]))
            continue
        cur_cexs = list(cexs)
        ok = False
        nfacts = None
        # V23 : preuve rapide 128-bit pour l'étage "logic" (lut3/SWAR).
        # Sur 128 bits, Bitwuzla bit-blasté est très lent alors que Lean 4
        # bv_decide (CaDiCaL) tranche en ~1-2 s. On garde diff_check (272
        # points) comme oracle 1, puis on passe DIRECTEMENT au juge Lean,
        # juge final complet — la chaîne d'oracles n'est pas affaiblie pour
        # autant : tout statut OK reste une preuve Lean intégrale, et les
        # autres étages/largeurs conservent Bitwuzla.
        if width in (128, 256, 512) and stage == "logic":
            cex = diff_check(cand, cconsts, spec_prog, consts,
                             n_inputs, cur_cexs, width)
            if cex is not None:
                if cex not in cur_cexs:
                    log(f"↻ CEX x=0x{cex[0]:016x}")
                continue
            ok = True
        elif stage == "constdiv" \
                or any(p[0] == "mulhu" for p in cand) \
                or any(p[0] in ("udiv", "urem") for p in spec_prog):
            # V25.1 : oracle exact dédié — l'équivalence bit-blastée
            # mulhu-vs-udiv est intractable pour Bitwuzla ET bv_decide dès
            # 32 bits (instances produit 2w bits + diviseur, timeouts
            # mesurés en CI). La chaîne reste fail-closed : diff_check,
            # puis preuve arithmétique EXACTE de chaque réécriture pour
            # tout x < 2^w (condition de Granlund-Montgomery re-checkée +
            # balayage exhaustif ≤ 2^20), puis re-preuve Lean intégrale du
            # théorème (transfert toNat + omega) — Bitwuzla reste un
            # oracle supplémentaire là où il tranche (w ≤ 16). Le chemin
            # s'applique aussi quand une règle mulhu est rejouée par
            # l'e-graph ou quand la spec contient udiv/urem, sinon
            # Bitwuzla bloque au 2e appel.
            cex = diff_check(cand, cconsts, spec_prog, consts,
                             n_inputs, cur_cexs, width)
            if cex is not None:
                if cex not in cur_cexs:
                    log(f"↻ CEX x=0x{cex[0]:016x}")
                continue
            ok = const_div.verify_rewrites_exact(
                spec_prog, consts, cand, cconsts, n_inputs, width)
            if ok:
                nfacts = const_div.lean_nat_facts(
                    spec_prog, consts, n_inputs, width)
            if ok and width <= 16:
                # P0.2 : sur width ≤ 16, verify_rewrites_exact a DÉJÀ prouvé
                # l'équivalence par balayage exhaustif (≤ 2^20 points) — c'est
                # une preuve complète. Bitwuzla est un oracle supplémentaire,
                # pas un juge : un UNKNOWN/TIMEOUT ne doit pas tuer un candidat
                # exhaustivement vérifié (bug constaté : 8/16 bits, candidat
                # coût 9 rejeté avant Lean avec un diagnostic faux). On ne
                # rejette que sur un contre-exemple DÉFINITIF.
                bz_ok, cex2 = symbolic_equiv_ir(
                    cand, spec_prog, cconsts, n_inputs,
                    spec_consts=consts, width=width)
                if not bz_ok and cex2 is not None and cex2 not in cur_cexs:
                    cur_cexs.append(cex2)
                    log(f"↻ CEX Bitwuzla x=0x{cex2[0]:016x}")
                    ok = False
        else:
            for _ in range(MAX_CEX_ITER):
                # Fail-soft oracle (review « marche parfois ») : un crash
                # Bitwuzla pendant la vérification écarte ce CANDIDAT
                # (statuts au pire plus bas — jamais de preuve affaiblie :
                # un candidat non vérifié n'est simplement pas prouvé).
                try:
                    ok, cex = verify_candidate(
                        cand, cconsts, spec_prog, consts, n_inputs, cur_cexs,
                        width, timeout_s=min(smt_time_budget, 20))
                except Exception as exc:
                    ok = False
                    log(f"oracle 1+2 : exception ({type(exc).__name__}) "
                        f"— candidat écarté")
                    break
                if ok:
                    break
                if cex is None or cex in cur_cexs:
                    ok = False
                    break
                cur_cexs.append(cex)
                log(f"↻ CEX x=0x{cex[0]:016x}")
        if not ok or cost >= spec_cost:
            continue
        # Le différentiel (diff_check / verify_candidate SMT) a été réellement
        # exercé sur ce candidat : consigné pour la ligne [TCB] pipeline.
        stage_stats["diff_status"] = "OK"
        cand_lean = prog_to_lean(cand, cconsts, n_inputs, None, width)
        targ_lean = prog_to_lean(spec_prog, consts, n_inputs, None, width)
        if lean == "defer":
            best = {"stage": stage, "prog": cand, "consts": cconsts, "cost": cost,
                    "lean": build_lean(name, targ_lean, cand_lean, n_inputs,
                                       width=width, nat_facts=nfacts),
                    "lean_s": 0.0}
            break
        if stage == "constdiv":
            # P0.3 : un candidat constdiv a atteint le juge Lean — indispensable
            # au diagnostic PROOF_NOT_ATTEMPTED (8/16 bits) qui doit
            # distinguer « candidat absent » de « preuve non tentée ».
            stage_stats["constdiv_found"] = True
        # P0.1 : certify_ex escalade nat → split → bv quand le kernel Lean
        # rejette la preuve nat pour « deep recursion » — le mode retenu est
        # celui qui a RÉELLEMENT convaincu Lean (fail-closed : CEX jamais
        # escaladé, audit #print axioms inchangé).
        status, info, ldt, nat_mode = certify_ex(
            name, targ_lean, cand_lean, n_inputs,
            path=_lean_path(name), width=width, nat_facts=nfacts,
            proof_mode=proof_mode)
        stage_stats["lean_status"] = status
        stage_stats["lean_info"] = info if isinstance(info, str) else None
        stage_stats["proof_mode"] = nat_mode
        if status == "CEX" and isinstance(info, (tuple, list)) and len(info) >= 1:
            # V24 : remontée CEX Lean → banque persistante (côté smt_synth).
            # Fail-soft : la banque est une optimisation, jamais une obligation.
            try:
                from smt_synth import remember_cex
                remember_cex(width, n_inputs, info)
            except Exception:
                pass
        if status == "FAIL":
            cfg = LeanConfig(use_slt=False, use_sshr=False)
            cand_lean = prog_to_lean(cand, cconsts, n_inputs, cfg, width)
            targ_lean = prog_to_lean(spec_prog, consts, n_inputs, cfg, width)
            code = build_lean(name, targ_lean, cand_lean, n_inputs, width=width,
                              nat_facts=nfacts)
            status, info, ldt2 = run_lean(code, _lean_path(name), n_inputs)
            ldt += ldt2
            stage_stats["lean_status"] = status
            stage_stats["lean_info"] = info if isinstance(info, str) else None
            if status == "CEX" and isinstance(info, (tuple, list)) and len(info) >= 1:
                try:
                    from smt_synth import remember_cex
                    remember_cex(width, n_inputs, info)
                except Exception:
                    pass
        if status == "OK":
            proved = {"stage": stage, "prog": cand, "consts": cconsts, "cost": cost,
                      "lean": build_lean(name, targ_lean, cand_lean, n_inputs,
                                         width=width, nat_facts=nfacts,
                                         nat_mode=nat_mode),
                      "lean_s": round(ldt, 1), "proof_mode": nat_mode}
            # Ω it.3 : le classement micro-architectural n'intervient QU'APRÈS
            # validation complète par la chaîne d'oracles. Sans --arch, le
            # comportement est octet pour octet celui de la v25.
            if arch is None:
                best = proved
                stage_stats["proof_mode"] = nat_mode
                break
            proved_candidates.append(proved)
            if len(proved_candidates) >= int(
                    os.environ.get("AEGIS_UARCH_MAX_PROOFS", "3")):
                break
            continue
        log(f"✗ Lean {status} : {str(info)[:200]}")

    if arch is not None and proved_candidates:
        best = uarch_select_proved(proved_candidates, spec_prog, consts,
                                   n_inputs, width, arch)
        stage_stats["proof_mode"] = best.get("proof_mode")

    if best is None:
        return fail()

    if lean == "defer":
        import sys as _sys
        _sys.stderr.write(
            f"[TCB] pipeline {name} | "
            f"diff={stage_stats.get('diff_status') or 'SKIPPED'} "
            f"rust={stage_stats.get('rust_status') or 'SKIPPED'} "
            f"bz={stage_stats.get('smt_status') or 'SKIPPED'} "
            f"lean=DEFERRED | audits=0 | verdict=CANDIDATE "
            f"| t={round(time.time() - t0, 1)}s\n")
        return {"status": "CANDIDATE", "cost": best["cost"],
                "spec_cost": spec_cost, "stage": best["stage"],
                "prog": best["prog"], "consts": best["consts"],
                "lean": best["lean"], "lean_s": 0.0,
                "proof_mode": None,
                "minimality": stage_stats.get("search_plan", {}).get(
                    "optimality", "unknown"),
                "targ_lean": targ_lean, "cand_lean": cand_lean,
                "latency": prog_latency(best["prog"], best["consts"],
                                        n_inputs, width),
                "spec_latency": spec_latency,
                "width": width, "seconds": round(time.time() - t0, 1)}

    # ── Observabilité TCB (verdict pipeline ≠ verdict TCB) ────────────────
    # Résumé honnête des oracles réellement sollicités. SKIPPED signifie
    # « étage non exécuté » — écrit, pas implicite. Un PROVED avec 0 audit
    # TCB depuis t0 est un bypass : refusé en mode strict.
    # Décision --strict-tcb (documentée dans --help et README) : le mode
    # strict REFUSE un PROVED fast-path (recherche Rust/SMT tronquée par
    # --fast) ET un PROVED sans audit TCB. Le différentiel lui-même
    # (diff_check / verify_candidate) est TOUJOURS exercé sur un candidat
    # prouvé — ce qui est tronqué par --fast, c'est la RECHERCHE de
    # candidats, pas l'oracle ; un PROVED fast-path ne démontre donc pas
    # la chaîne complète et est refusé (relancer sans --fast).
    tcb_audits = _tcb_audit_count - tcb_audits0
    stage_stats["tcb_audits"] = tcb_audits
    _strict_reason = _tcb_strict_refusal(stage_stats, tcb_audits)
    if _strict_reason is not None:
        stage_stats["strict_refused"] = True
        return fail("AEGIS_STRICT_TCB : PROVED refusé (" + _strict_reason +
                    ")" + (" — relancer sans --fast"
                           if _strict_reason == "strict_fast_path_refused"
                           else ""))
    import sys as _sys
    _sys.stderr.write(
        f"[TCB] pipeline {name} | "
        f"diff={stage_stats.get('diff_status') or 'SKIPPED'} "
        f"rust={stage_stats.get('rust_status') or 'SKIPPED'} "
        f"bz={stage_stats.get('smt_status') or 'SKIPPED'} "
        f"lean={stage_stats.get('lean_status') or 'OK'} "
        f"| audits={tcb_audits} | verdict=PROVED "
        f"| t={round(time.time() - t0, 1)}s\n")

    if use_cache:
        cache_mod.store(fp, cache_mod.build_entry(
            name, spec_prog, consts, best["prog"], best["consts"], n_inputs,
            best["lean"], cost=best["cost"], width=width,
            search_mode="fast" if fast else "exhaustive"))
    # Apprentissage : UNIQUEMENT après preuve OK — ne casse jamais la preuve.
    try:
        record_rule(name, spec_prog, consts, best["prog"], best["consts"],
                    n_inputs, best["lean"], width=width,
                    widths=rule_widths or [width],
                    proof_scope=proof_scope or "WIDTHS_LEAN_OK")
    except Exception:
        pass
    return {"status": "PROVED", "cost": best["cost"], "spec_cost": spec_cost,
            "stage": best["stage"], "prog": best["prog"],
            "consts": best["consts"], "lean": best["lean"],
            "lean_s": best["lean_s"],
            "proof_mode": stage_stats.get("proof_mode"),
            "latency": prog_latency(best["prog"], best["consts"],
                                    n_inputs, width),
            "spec_latency": spec_latency, "width": width,
            "seconds": round(time.time() - t0, 1),
            "minimality": stage_stats.get("search_plan", {}).get(
                "optimality", "unknown"),
            **({"uarch": uarch_report(spec_prog, consts, best["prog"],
                                      best["consts"], n_inputs, width, arch)}
               if arch else {})}


# ═══════════════════════════════════════════════════════════════════════════
# Ω it.3 — uarch_twin : classement multi-objectif APRÈS preuve uniquement.
# Aucun statut n'est modifié : on ne fait que choisir PARMI des candidats
# déjà PROVED, et exposer des mesures honnêtes (modèle analytique approché).
# ═══════════════════════════════════════════════════════════════════════════

def uarch_select_proved(proved, spec_prog, consts, n_inputs, width, arch,
                        weights=None):
    """Choisit le meilleur candidat PARMI des candidats déjà prouvés."""
    if not proved:
        return None
    items = [(p["prog"], p["consts"], n_inputs, width) for p in proved]
    try:
        rows = uarch_twin.evaluate_bulk(items, arch=arch)
    except Exception:
        return proved[0]
    best, best_key = proved[0], None
    for p, m in zip(proved, rows):
        key = (uarch_twin.score_candidate(m, weights), m.get("asm_sha256") or "")
        if best_key is None or key < best_key:
            best, best_key = p, key
    return best


def uarch_report(spec_prog, consts, cand_prog, cand_consts, n_inputs, width,
                 arch, weights=None):
    """Mesures avant/après + score + front de Pareto (purement informatif)."""
    try:
        rows = uarch_twin.evaluate_bulk(
            [(spec_prog, consts, n_inputs, width),
             (cand_prog, cand_consts, n_inputs, width)], arch=arch)
    except Exception as exc:
        return {"ok": False, "codes": ["uarch_exception:" + type(exc).__name__]}
    before, after = rows
    payload = {"ok": bool(after.get("ok")), "arch": arch,
               "before": before, "after": after,
               "score_before": uarch_twin.score_candidate(before, weights),
               "score_after": uarch_twin.score_candidate(after, weights),
               "pareto": uarch_twin.pareto_front(
                   [{"name": "spec", "metrics": before},
                    {"name": "cand", "metrics": after}]),
               "model": "analytical_approximation"}
    return payload


def optimize_expr(spec_text, consts, n_inputs, name="opt", **kw):
    return optimize(parse_spec_ir(spec_text), consts, n_inputs, name=name, **kw)


# =====================================================================
# Intégration Omega 0.2.0a0 — orchestrateur méta-cognitif (fail-closed).
# La glue d'adaptation vit ici, pas dans le cœur. Le juge reste la seule
# source de verdict ; l'adaptateur copie les champs, il n'invente rien.
# =====================================================================
import omega_brain as _ob

# ── TCB Guard : audit SYSTÉMATIQUE de chaque preuve Lean + pont omega_brain ──
# Aucun statut n'est jamais promu : les enveloppes ne font que DÉGRADER
# (OK -> FAIL) quand l'artefact ou l'audit d'axiomes est refusé.
# ═══════════════════════════════════════════════════════════════════════════

_tcb_orig_run_lean = run_lean
_tcb_orig_certify_ex = certify_ex
_tcb_hooks_installed = False
_OMEGA_PROOF_DIR = None
# Contrat d'observabilité TCB : compteur + dernier audit. Sans trace par
# invocation, trois états produisent le même « PROVED » externe —
# (1) TCB exécuté, oracles OK ; (2) fallback silencieux ; (3) bypass.
# Une garantie non observable n'est pas une garantie : chaque appel
def _tcb_strict_refusal(stage_stats, tcb_audits):
    """Mode strict (AEGIS_STRICT_TCB=1 / --strict-tcb) : renvoie le motif de
    refus d'un PROVED, ou None si le PROVED est acceptable.

    Choix documenté (--help, README) : le strict refuse (1) un PROVED sans
    aucun audit TCB depuis l'entrée (bypass d'enveloppe) et (2) un PROVED
    fast-path — la recherche Rust/SMT tronquée par --fast ne démontre pas la
    chaîne différentielle complète. Le différentiel lui-même (diff_check /
    verify_candidate) est toujours exercé sur un candidat prouvé."""
    if os.environ.get("AEGIS_STRICT_TCB") != "1":
        return None
    if stage_stats.get("fast_skipped"):
        return "strict_fast_path_refused"
    if not tcb_audits:
        return "strict_no_tcb_audit"
    return None


# run_lean/certify_ex écrit UNE ligne [TCB] sur stderr (jamais stdout :
# le protocole CLI et les parseurs de tests y restent seuls).
_tcb_audit_count = 0
_tcb_last_audit = None


def _tcb_record_audit(kind, name, lean_status, audit_ok, codes, dt,
                      pending=None):
    global _tcb_audit_count, _tcb_last_audit
    _tcb_audit_count += 1
    _tcb_last_audit = {"kind": kind, "name": name, "lean_status": lean_status,
                       "audit_ok": audit_ok, "codes": list(codes or []),
                       "pending": pending, "seconds": round(dt, 3)}
    if pending is not None:
        # Audit NON final (artefact absent/non encore écrit, oracle non
        # exécutable) : ce n'est PAS une décision négative — REJECT est
        # réservé aux verdicts définitifs, sinon un REJECT pré-écriture
        # suivi d'un PROVED légitime ressemble à un bypass (review 0.2.0).
        label = f"{pending}({','.join(codes or []) or 'no_detail'})"
    elif audit_ok is True:
        label = "OK"
    elif audit_ok is False:
        label = "REJECT " + ",".join(codes or [])
    else:
        label = f"SKIP(lean={lean_status})"
    import sys as _sys
    _sys.stderr.write(f"[TCB] {kind} {name} | lean={lean_status} "
                      f"| audit={label} | t={dt:.3f}s\n")


def _tcb_ledger():
    """Registre SQLite (WAL) — désactivable par AEGIS_TCB_LEDGER=0."""
    if os.environ.get("AEGIS_TCB_LEDGER") == "0":
        return None
    try:
        return tcb_guard.default_store()
    except Exception:
        return None


def _omega_proof_dir():
    global _OMEGA_PROOF_DIR
    if _OMEGA_PROOF_DIR is None:
        import tempfile as _tf
        _OMEGA_PROOF_DIR = _tf.mkdtemp(prefix="aegis_omega_proofs_")
    return _OMEGA_PROOF_DIR


def _tcb_audit_run_lean(lean_code, path, arity=1, keep=False, timeout=300):
    """Enveloppe auditée de run_lean : hash + axiomes avant toute suppression."""
    keep_eff = bool(keep) or os.environ.get("AEGIS_KEEP_LEAN") == "1"
    status, info, dt = _tcb_orig_run_lean(lean_code, path, arity,
                                          keep=True, timeout=timeout)
    if status == "OK":
        verdict = tcb_guard.audit_lean_proof(
            path, info if isinstance(info, str) else "",
            lean_code=lean_code, store=_tcb_ledger())
        if not verdict["ok"]:
            status = "FAIL"
            info = "tcb_guard proof rejected: " + ",".join(verdict["codes"])
        _tcb_record_audit("run_lean", os.path.basename(path), "OK",
                          verdict["ok"], verdict["codes"], dt)
    else:
        _tcb_record_audit("run_lean", os.path.basename(path), status,
                          None, [], dt)
    if not keep_eff:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
    return status, info, dt


def _tcb_audit_certify_ex(name, target_lean, cand_lean, arity, path=None,
                          timeout=300, width=64, nat_facts=None,
                          proof_mode="auto", cleanup=True):
    """Enveloppe auditée de certify_ex : l'artefact doit être le code exécuté.

    `keep=True` est passé à certify_ex : l'artefact .lean doit SURVIVRE à
    l'exécution pour être hashé par l'audit (sinon `artifact_missing` — un
    rejet pré-écriture sans valeur de décision, cf. review 0.2.0). L'audit
    porte sur l'artefact RÉELLEMENT soumis à Lean. `cleanup` (défaut :
    True) décide de la suppression POST-audit : cleanup=True supprime
    l'artefact après audit (sauf AEGIS_KEEP_LEAN=1) — comportement du
    pipeline ; cleanup=False conserve l'artefact — utilisé par le juge Ω,
    propriétaire de ses preuves dans _omega_proof_dir(), qui ré-audite
    lui-même l'artefact conservé. Si l'artefact manque quand même (cas
    défensif), l'audit est émis `PENDING(artifact_absent)` — non final, il
    ne retourne JAMAIS le statut : REJECT reste une décision négative
    définitive."""
    if path is None:
        path = os.path.join(os.getcwd(), f"aegis_{name}.lean")
    status, info, dt, mode = _tcb_orig_certify_ex(
        name, target_lean, cand_lean, arity, path=path, timeout=timeout,
        width=width, nat_facts=nat_facts, proof_mode=proof_mode, keep=True)
    if status == "OK":
        if os.path.isfile(path):
            variants = [build_lean(name, target_lean, cand_lean, arity,
                                   width=width, nat_facts=nat_facts,
                                   nat_mode=mode)]
            if mode is None:
                variants.append(build_lean(name, target_lean, cand_lean, arity,
                                           width=width, boost=True))
            verdict = tcb_guard.audit_lean_proof(
                path, info if isinstance(info, str) else "", theorem=name,
                lean_code=variants, width=width, store=_tcb_ledger())
            if not verdict["ok"]:
                # Décision finale négative : seul cas légitime d'un REJECT.
                status = "FAIL"
                info = "tcb_guard proof rejected: " + ",".join(verdict["codes"])
            _tcb_record_audit("certify_ex", name, "OK",
                              verdict["ok"], verdict["codes"], dt)
        else:
            _tcb_record_audit("certify_ex", name, status, None,
                              ["artifact_absent"], dt,
                              pending="PENDING")
    if cleanup and not (os.environ.get("AEGIS_KEEP_LEAN") == "1"):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
    return status, info, dt, mode


def _install_tcb_hooks():
    """Rebind les noms de module résolus par optimize() — aucun autre edit."""
    global run_lean, certify_ex, _tcb_hooks_installed
    if _tcb_hooks_installed:
        return True
    run_lean = _tcb_audit_run_lean
    certify_ex = _tcb_audit_certify_ex
    _tcb_hooks_installed = True
    return True


_install_tcb_hooks()


# ── Pont omega_brain : enveloppes IR canoniques (5-tuples SSA) ───────────────
def _omega_envelope(prog, consts, n_inputs, width):
    """Candidat Ω = JSON canonique d'une enveloppe IR (texte opaque pour Ω)."""
    return tcb_guard.canonical_json({
        "prog": [list(p) for p in prog], "consts": [int(c) for c in consts],
        "n_inputs": int(n_inputs), "width": int(width)})


def _omega_decode(text):
    """Décode une enveloppe ; lève ValueError sur toute entrée non conforme."""
    import json as _json
    payload = _json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("envelope_type")
    prog = [tuple(p) for p in payload["prog"]]
    return prog, [int(c) for c in payload["consts"]], \
        int(payload["n_inputs"]), int(payload["width"])


def _omega_diff_176(spec_prog, spec_consts, cand_prog, cand_consts,
                    n_inputs, width):
    """Contrôle différentiel sur EXACTEMENT 176 lanes (16 base + 160 aléatoires)."""
    import random as _random
    base = list(base_tests(n_inputs, width))[:16]
    while len(base) < 16:
        base.append((0,) * n_inputs)
    rng = _random.Random(DIFF_SEED ^ (width * 97) ^ n_inputs)
    lanes = base + [tuple(rng.getrandbits(width) for _ in range(n_inputs))
                    for _ in range(160)]
    got = prog_on_tests(cand_prog, cand_consts, n_inputs, lanes, width)
    exp = prog_on_tests(spec_prog, spec_consts, n_inputs, lanes, width)
    for t, g, e in zip(lanes, got, exp):
        if g != e:
            return False, tuple(t)[:n_inputs]
    return True, None


def _omega_golden_judge(spec_prog, spec_consts, cand_prog, cand_consts,
                        n_inputs, width=64, *, name="omega", timeout_s=120,
                        proof_mode="auto", nat_facts=None):
    """Juge Ω sur IR 5-tuples : diff 176 lanes -> Bitwuzla -> Lean 4 audité.

    Seul ce chemin peut produire un verdict prouvé. Bitwuzla inconclusif
    n'est PAS marqué passed : Ω ne promouvra pas (fail-closed strict).
    """
    source_text = _omega_envelope(spec_prog, spec_consts, n_inputs, width)
    candidate_text = _omega_envelope(cand_prog, cand_consts, n_inputs, width)
    verdict = {
        "status": "REJECTED", "width": width, "lanes": tcb_guard.REQUIRED_LANES,
        "source_sha256": tcb_guard.sha256_text(source_text),
        "candidate_sha256": tcb_guard.sha256_text(candidate_text),
        "diff_check": {"lanes": tcb_guard.REQUIRED_LANES, "passed": False},
        "bitwuzla": {"passed": False, "status": "SKIPPED"},
        "lean": {"passed": False},
    }
    ledger = _tcb_ledger()
    for prog, consts in ((spec_prog, spec_consts), (cand_prog, cand_consts)):
        check = tcb_guard.validate_ir(prog, consts, n_inputs, width)
        if ledger is not None:
            ledger.record_ir(check)
        if not check["ok"]:
            verdict["status"] = "REJECTED"
            verdict["codes"] = check["codes"]
            return verdict

    ok, cex = _omega_diff_176(spec_prog, spec_consts, cand_prog, cand_consts,
                              n_inputs, width)
    verdict["diff_check"]["passed"] = bool(ok)
    if not ok:
        verdict["status"] = "FAILED"
        verdict["counterexample"] = list(cex) if cex is not None else None
        return verdict

    try:
        smt_status, smt_cex = symbolic_equiv_ir_status(
            cand_prog, spec_prog, cand_consts, n_inputs,
            timeout_s=max(1, int(timeout_s)), spec_consts=spec_consts,
            width=width)
    except Exception as exc:
        smt_status, smt_cex = "CRASH", None
        verdict["smt_error"] = type(exc).__name__
    verdict["bitwuzla"] = {"passed": smt_status == "UNSAT", "status": smt_status}
    if smt_status == "SAT":
        verdict["status"] = "FAILED"
        verdict["counterexample"] = list(smt_cex) if smt_cex is not None else None
        return verdict

    targ_lean = prog_to_lean(spec_prog, spec_consts, n_inputs, None, width)
    cand_lean = prog_to_lean(cand_prog, cand_consts, n_inputs, None, width)
    path = os.path.join(_omega_proof_dir(), f"aegis_{name}.lean")
    status, info, dt, mode = certify_ex(
        name, targ_lean, cand_lean, n_inputs, path=path,
        timeout=max(30, int(timeout_s)), width=width, nat_facts=nat_facts,
        proof_mode=proof_mode, cleanup=False)
    if status != "OK":
        verdict["status"] = "FAILED" if status in ("FAIL", "CEX") else "UNKNOWN"
        verdict["lean"] = {"passed": False, "status": status}
        return verdict

    variants = [build_lean(name, targ_lean, cand_lean, n_inputs, width=width,
                           nat_facts=nat_facts, nat_mode=mode)]
    if mode is None:
        variants.append(build_lean(name, targ_lean, cand_lean, n_inputs,
                                   width=width, boost=True))
    audit = tcb_guard.audit_lean_proof(
        path, info if isinstance(info, str) else "", theorem=name,
        lean_code=variants, width=width, store=ledger)
    if not audit["ok"]:
        verdict["status"] = "FAILED"
        verdict["lean"] = {"passed": False, "codes": audit["codes"]}
        return verdict

    verdict["status"] = "PROVED"
    verdict["lean"] = {
        "passed": True, "kind": "toNat_omega" if mode in ("nat", "split") else "bv_decide",
        "sorry_free": True, "axioms": audit["axioms"], "proof_path": path,
        "proof_sha256": audit["sha256"], "proof_mode": mode, "seconds": round(dt, 3),
    }
    return verdict


def _omega_judge_text(source, candidate, width):
    """Adaptateur au contrat omega_brain (texte -> IR -> juge -> verdict)."""
    try:
        spec, sc, n, w = _omega_decode(source)
        cand, cc, cn, cw = _omega_decode(candidate)
    except (ValueError, KeyError, TypeError, IndexError):
        return {"status": "REJECTED", "width": width, "codes": ["envelope_invalid"]}
    if w != width or cw != width or n != cn:
        return {"status": "REJECTED", "width": width, "codes": ["envelope_scope"]}
    return _omega_golden_judge(spec, sc, cand, cc, n, width)


# ── Adaptateurs des générateurs aux VRAIES signatures du dépôt ───────────────
def _omega_gen_egraph(source, width, limit, rng, hints):
    spec, consts, n, w = _omega_decode(source)
    got = optimize_ir(spec, consts, n, width=w)
    if got is None:
        return []
    prog, cconsts, cost = got
    if cost >= prog_cost(spec):
        return []
    return [_omega_envelope(prog, cconsts, n, w)]


def _omega_gen_smt(source, width, limit, rng, hints):
    spec, consts, n, w = _omega_decode(source)
    budget = int((hints or {}).get("smt_budget", 30))
    free = int((hints or {}).get("free_consts", 0))
    try:
        prog, cconsts, cost, status = synthesize_with_consts(
            spec, consts, n, max_instrs=max(1, min(int(limit), 6)),
            time_budget=budget, free_consts=free, width=w, verbose=False)
    except ImportError:
        return []
    if prog is None or cost >= prog_cost(spec):
        return []
    return [_omega_envelope(prog, cconsts, n, w)]


def _omega_gen_sliced(source, width, limit, rng, hints):
    from slicer import slice_prog, reassemble
    spec, consts, n, w = _omega_decode(source)
    slices = slice_prog(spec, consts, n, max_ops=3)
    changed = False
    for s in slices:
        got = optimize_ir(s["prog"], s["consts"], s["n_inputs"], width=w)
        if got is not None and got[2] < prog_cost(s["prog"]):
            s["prog"], s["consts"] = got[0], got[1]
            changed = True
    if not changed:
        return []
    prog, cconsts = reassemble(slices, consts, n)
    if prog_cost(prog) >= prog_cost(spec):
        return []
    return [_omega_envelope(prog, cconsts, n, w)]


def _omega_diagnose(source, width):
    from diagnose import diagnose_failure
    try:
        spec, consts, n, w = _omega_decode(source)
    except (ValueError, KeyError, TypeError, IndexError):
        return {"codes": [], "hints": {}}
    diag = diagnose_failure(spec, consts, n, w, max(1, prog_cost(spec)), 0, {})
    code = diag.get("code")
    return {"codes": [code] if code else [],
            "hints": {"hint_key": diag.get("hint_key"),
                      "suggestion": diag.get("suggestion"),
                      "free_consts": 1 if code == "MISSING_MAGIC_CONST" else 0}}


def _omega_slicer(source, width):
    from slicer import slice_prog
    try:
        spec, consts, n, w = _omega_decode(source)
    except (ValueError, KeyError, TypeError, IndexError):
        return []
    return [_omega_envelope(s["prog"], s["consts"], s["n_inputs"], w)
            for s in slice_prog(spec, consts, n, max_ops=3)]


def run_omega_brain(source_ir, width, *, max_rounds=None, max_candidates=None,
                    max_wall_seconds=None, memory_path=None, seed=0):
    """Contrat CLI : texte source (enveloppe JSON) -> rapport Ω fail-closed.

    La sortie est systématiquement re-vérifiée par tcb_guard : un rapport
    « PROVED » dont l'évidence ne tient pas est DÉGRADÉ en NOT_PROVED
    (jamais l'inverse) et l'audit est historisé dans le registre.
    """
    base = _ob.BrainBudget()
    overrides = {}
    if max_rounds is not None:
        overrides["max_rounds"] = max_rounds
    if max_candidates is not None:
        overrides["max_candidates"] = max_candidates
    if max_wall_seconds is not None:
        overrides["max_wall_seconds"] = max_wall_seconds
    budget, _ = _ob.budget_from_mapping(overrides, base)
    adapters = _ob.AdapterSet(
        judge=_omega_judge_text,
        generators={"egraph": _omega_gen_egraph, "smt": _omega_gen_smt,
                    "sliced": _omega_gen_sliced},
        diagnose=_omega_diagnose, slicer=_omega_slicer, budget_provider=None)
    brain = _ob.OmegaBrain(adapters, budget=budget, memory_path=memory_path,
                           seed=seed)
    report = brain.run(str(source_ir), width)
    check = tcb_guard.verify_report(report)
    report["tcb_guard"] = check
    if report.get("status") in _ob.SUCCESS_STATUSES and not check["ok"]:
        report["status"] = "NOT_PROVED"
        report["outcome"] = "not_proved"
        report["reason"] = "tcb_guard_rejected"
    ledger = _tcb_ledger()
    if ledger is not None:
        ledger.record_report(dict(check, audit_head=report.get("audit_head")))
    return report


def omega_exit_code(report):
    """0 uniquement si évidence validée ET tcb_guard OK ; sinon 1 ou 2."""
    if report.get("outcome") == "verified" and \
            (report.get("tcb_guard") or {}).get("ok"):
        return 0
    return 1 if report.get("outcome") == "not_proved" else 2
