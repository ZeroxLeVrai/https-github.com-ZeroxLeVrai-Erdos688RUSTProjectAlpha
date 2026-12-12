"""V25 — cargo-aegis : optimiseur superopt pour crates Rust, 1 commande.

`cargo aegis` (via l'entry point `cargo-aegis`) compile un crate Rust dans
un CARGO_TARGET_DIR temporaire ISOLÉ (le répertoire target/ de l'utilisateur
n'est jamais sali), avec RUSTFLAGS="--emit=llvm-ir" pour récupérer l'IR LLVM
de chaque fonction, scanne tous les .ll générés, certifie les optimisations
trouvées par Lean 4 (bv_decide + #print axioms via build_suite/run_lean) et
écrit le certificat dans <crate>/proofs/aegis_certified.lean.

--emit-rust FICHIER émet les fonctions Rust optimisées (uniquement celles
dont la preuve Lean 4 est OK — fail-closed, jamais de code sans preuve).

Aucun fichier n'est écrit en dehors de : le CARGO_TARGET_DIR temporaire,
<crate>/proofs/ et le chemin --emit-rust demandé. Fail-soft partout : cargo
ou lean absent → message honnête et code de retour non nul, jamais de
statut inventé.
"""

import argparse
import fnmatch
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from i18n import tr
from ir import prog_cost, prog_latency
from pipeline import optimize

CARGO_TIMEOUT_S = 1800
LEAN_TIMEOUT_S = 900


def _find_ll_files(target_dir):
    out = []
    for base, _dirs, files in os.walk(target_dir):
        for f in files:
            if fnmatch.fnmatch(f, "*.ll"):
                out.append(os.path.join(base, f))
    return sorted(out)


def _cargo_build(crate, timeout=CARGO_TIMEOUT_S):
    """Compile le crate dans un CARGO_TARGET_DIR isolé. Retourne
    (liste_de_.ll, None) ou (None, message_erreur)."""
    tmp = tempfile.mkdtemp(prefix="aegis_cargo_target_")
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = tmp
    env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "")
                        + " --emit=llvm-ir -C debuginfo=0 -C opt-level=0").strip()
    try:
        r = subprocess.run(
            ["cargo", "build"], cwd=crate, env=env,
            capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return None, "cargo introuvable (PATH ?)"
    except subprocess.TimeoutExpired:
        return None, f"cargo build a dépassé {timeout}s"
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "")[-800:]
        return None, f"cargo build a échoué :\n{tail}"
    return _find_ll_files(tmp), None


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="cargo-aegis",
        description="Aegis-bv 0.4.1 : superoptimer un crate Rust avec "
                    "certificats Lean 4 (cargo aegis)")
    ap.add_argument("path", nargs="?", default=".",
                    help="racine du crate Cargo (défaut : répertoire courant)")
    ap.add_argument("--emit-rust", default=None, metavar="FICHIER",
                    help="émettre les fonctions Rust optimisées (prouvées)")
    ap.add_argument("--max-cost", type=int, default=6)
    ap.add_argument("--out", default=None, metavar="FICHIER",
                    help="certificat Lean (défaut : <crate>/proofs/"
                         "aegis_certified.lean)")
    ap.add_argument("--lean-db", action="store_true", default=False,
                    help="activer la mine d'or Lean 4 (désactivée par défaut)")
    args = ap.parse_args(argv)

    crate = os.path.abspath(args.path)
    if not os.path.exists(os.path.join(crate, "Cargo.toml")):
        print(tr("cargo.no_crate", path=crate))
        return 2
    out = args.out or os.path.join(crate, "proofs", "aegis_certified.lean")

    t0 = time.time()
    print(tr("cargo.building", path=crate))
    ll_files, err = _cargo_build(crate)
    if err is not None:
        print(tr("cargo.build_failed", e=err))
        return 2
    print(tr("cargo.ll_found", n=len(ll_files)))
    if not ll_files:
        return 2

    from frontend import scan_file
    import cache as cache_mod
    blocks = []
    for ll in ll_files:
        try:
            got, skipped = scan_file(ll)
            blocks.extend(got)
        except (OSError, ValueError):
            continue
    unique_blocks = {}
    for block in blocks:
        fp = cache_mod.fingerprint(
            block["prog"], block["consts"], block["n_inputs"], 64)
        unique_blocks.setdefault(fp, block)
    blocks = list(unique_blocks.values())
    if not blocks:
        print(tr("cargo.no_blocks"))
        return 0

    entries = []
    sources = {}
    for i, b in enumerate(blocks):
        name = "aegis_" + "".join(
            c if c.isalnum() else "_"
            for c in f"{i}_{b['func']}_{b['index']}")
        res = optimize(b["prog"], b["consts"], b["n_inputs"], name=name,
                       max_cost=args.max_cost, lean="defer", width=64,
                       verbose=False, fast=True,
                       use_lean_db=bool(args.lean_db))
        print(tr("cargo.row", name=name, spec=prog_cost(b["prog"]),
                 status=res["status"], cost=res["cost"]))
        if res["status"] == "CANDIDATE":
            entries.append((name, res["targ_lean"], res["cand_lean"],
                            b["n_inputs"],
                            f"cargo={b['func']} coût={prog_cost(b['prog'])}"
                            f"→{res['cost']}"))
            sources[name] = (b, res)
    if not entries:
        print(tr("cargo.no_candidates"))
        return 0

    from lean_judge import build_suite, run_lean, _is_solver_exhaustion
    out_dir = os.path.dirname(out)
    os.makedirs(out_dir, exist_ok=True)
    code = build_suite(entries, 64)
    st, info, _dt = run_lean(code, out, keep=True, timeout=LEAN_TIMEOUT_S)
    if st != "OK" and _is_solver_exhaustion(info):
        code = build_suite(entries, 64, boost=True)
        st, info, _dt = run_lean(code, out, keep=True,
                                 timeout=LEAN_TIMEOUT_S)
    if st != "OK":
        try:
            if os.path.exists(out):
                os.unlink(out)
        except OSError:
            pass
        print(tr("cargo.certify_failed", status=st, info=str(info)[:300]))
        return 4
    print(tr("cargo.certified", n=len(entries), path=out))

    if args.emit_rust:
        from emitcode import emit_rust, EmitRefused
        from lean_judge import build_lean
        parts = ["// Généré par cargo-aegis (Aegis-bv 0.4.1) — certificat : "
                 "proofs/aegis_certified.lean", ""]
        ok = 0
        for name, (b, res) in sources.items():
            # 0.4.1 : métadonnées réelles (coût avant/après, latences,
            # certificat Lean certifié) — l'en-tête émis ne doit plus
            # afficher « Coût : None -> None » ni le SHA-256 du vide.
            try:
                spec_cost = prog_cost(b["prog"])
                res_meta = {"status": "PROVED", "prog": res["prog"],
                            "consts": res["consts"], "hypotheses": [],
                            "spec_cost": spec_cost, "cost": res["cost"],
                            "spec_latency": prog_latency(
                                b["prog"], b["consts"], b["n_inputs"], 64),
                            "latency": prog_latency(
                                res["prog"], res["consts"], b["n_inputs"], 64),
                            "lean": build_lean(name, res["targ_lean"],
                                               res["cand_lean"],
                                               b["n_inputs"], width=64)}
                src = emit_rust(res_meta, b["n_inputs"], name=name, width=64)
            except (EmitRefused, ValueError, KeyError):
                continue
            parts.append(src)
            ok += 1
        if ok:
            with open(args.emit_rust, "w", encoding="utf-8") as f:
                f.write("\n\n".join(parts) + "\n")
            print(tr("cargo.rust_emitted", n=ok, path=args.emit_rust))
        else:
            print(tr("cargo.rust_none"))
    print(tr("cargo.done", s=f"{time.time() - t0:.1f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
