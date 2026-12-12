"""V21.3 chantier 14 — mining autonome + export InstCombine / ISLE.

Mining : familles de specs engendrées ALGORITHMIQUEMENT (aucune table par
nom), optimisées puis PROUVÉES par le pipeline ; seules les règles
LEAN_OK sont enregistrées (egraph.record_rule).

Export : uniquement des règles dont proof_status == LEAN_OK. Le périmètre
de largeur prouvée devient un GARDE explicite dans le motif émis. Les
fichiers produits sont des TEMPLATES à revue humaine : ils ne sont pas
intégrés automatiquement à un compilateur.
"""
import itertools
import json
import os

BITWISE = ("and", "or", "xor")


def gen_specs(max_ops=3, arity=2):
    """Énumère des arbres bit-à-bit sur x/y et constantes 0/1/masque."""
    consts = [0, 1]
    n_base = arity + len(consts)
    leaves = list(range(n_base))
    for n in range(1, max_ops + 1):
        for ops in itertools.product(BITWISE, repeat=n):
            for picks in itertools.product(leaves, repeat=2 * n):
                prog = []
                avail = list(leaves)
                ok = True
                for i, op in enumerate(ops):
                    r1, r2 = picks[2 * i], picks[2 * i + 1]
                    if r1 not in avail or r2 not in avail:
                        ok = False
                        break
                    prog.append((op, r1, r2, 0, 0))
                    avail.append(n_base + i)
                if ok and prog:
                    yield prog, list(consts), arity


def mine(budget_specs=64, max_ops=2, arity=2, width=64, verbose=False):
    """Découverte + preuve. Retourne la liste des règles réellement prouvées."""
    from pipeline import optimize
    proved = []
    for i, (prog, consts, n) in enumerate(gen_specs(max_ops, arity)):
        if i >= budget_specs:
            break
        res = optimize(prog, consts, n, name=f"mine_{i}", max_cost=3,
                       smt_instrs=3, width=width, use_cache=False,
                       verbose=verbose, lean="inline")
        if res["status"] == "PROVED" and res["cost"] < res["spec_cost"]:
            proved.append({"name": f"mine_{i}", "spec": prog,
                           "consts": consts, "cand": res["prog"],
                           "cand_consts": res["consts"], "width": width,
                           "lean_sha": res.get("lean", "")})
    return proved


# ── 0.4.1 (roadmap 9) — mineur massif « Ruler / babble » ──
# Découverte hors-ligne : petites specs engendrées algorithmiquement,
# candidates extraits de l'E-GRAPH (saturation + extraction DAG exacte,
# < 1 ms par spec, étage 0 du pipeline), dédupliqués par clé canonique
# (même schéma que record_rule) pour ne garder que des identités
# minimales NON redondantes. La preuve reste intégralement déportée :
# une règle non prouvée Lean 4 est marquée UNPROVED dans le pack et
# JAMAIS chargée par load_proved_rules (fail-closed).


def _rule_key(lhs_tree, rhs_tree, widths, scope, n_inputs):
    from egraph import _tree_to_json
    import hashlib
    return hashlib.sha256(json.dumps(
        [_tree_to_json(lhs_tree), _tree_to_json(rhs_tree),
         sorted(set(int(w) for w in widths)), scope, n_inputs],
        sort_keys=True).encode()).hexdigest()


def _existing_rule_keys():
    from egraph import rules_path
    try:
        with open(rules_path(), encoding="utf-8") as f:
            return {r.get("key") for r in json.load(f).get("rules", [])}
    except (OSError, ValueError):
        return set()


def mine_pack(budget_specs=256, max_ops=2, arity=2, width=64, prove=False,
              verbose=False, exclude_keys=None):
    """Mine un pack de règles candidates (0.4.1, roadmap 9).

    budget_specs borne le nombre de specs EXAMINÉES. Chaque spec est
    passée dans optimize_ir (e-graph uniquement, aucun oracle externe) ;
    un candidat strictement moins cher devient une identité candidate,
    dédupliquée contre le magasin de règles existant, contre `exclude_keys`
    (clés d'un pack précédent → mining incrémental) ET contre le pack
    courant (clé canonique lhs/rhs). prove=True relance le pipeline
    COMPLET (diff_check + Bitwuzla + Lean 4) sur chaque candidate retenue
    : seules les preuves réellement OK passent à LEAN_OK (via
    record_rule) ; tout le reste reste UNPROVED. Retourne (rules, stats).
    """
    from egraph import _spec_tree, optimize_ir
    existing = _existing_rule_keys() | set(exclude_keys or ())
    rules = []
    seen = set()
    examined = 0
    for i, (prog, consts, n) in enumerate(gen_specs(max_ops, arity)):
        if examined >= budget_specs or len(rules) >= budget_specs:
            break
        examined += 1
        try:
            found = optimize_ir(prog, consts, n, width=width)
        except (ValueError, RuntimeError):
            continue
        if found is None:
            continue
        cand, cconsts, _cost2 = found
        try:
            lhs_tree = _spec_tree(prog, consts, n, width)
            rhs_tree = _spec_tree(cand, cconsts, n, width)
        except (ValueError, RuntimeError, KeyError):
            continue
        scope = "MINE_CANDIDATE"
        key = _rule_key(lhs_tree, rhs_tree, [width], scope, n)
        if key in existing or key in seen:
            continue
        seen.add(key)
        rule = {"name": f"mine_{i}", "key": key, "width": width,
                "widths": [width], "n_inputs": n,
                "spec": prog, "consts": consts,
                "cand": cand, "cand_consts": cconsts,
                "proof_status": "UNPROVED"}
        if prove:
            from pipeline import optimize
            try:
                res = optimize(prog, consts, n, name=rule["name"],
                               max_cost=3, smt_instrs=3, width=width,
                               use_cache=False, verbose=verbose,
                               lean="inline")
            except Exception:
                res = {"status": "FAILED"}
            if (res.get("status") == "PROVED"
                    and res.get("cost", 10 ** 9) < res.get("spec_cost", 0)):
                try:
                    from egraph import record_rule
                    record_rule(rule["name"], prog, consts, cand, cconsts,
                                n, res.get("lean", ""), width=width,
                                widths=[width],
                                proof_scope="WIDTHS_LEAN_OK")
                except Exception:
                    pass
                rule["proof_status"] = "LEAN_OK"
                rule["lean_sha"] = res.get("lean", "")
        rules.append(rule)
    stats = {"examined": examined, "candidates": len(rules),
             "proved": sum(1 for r in rules
                           if r["proof_status"] == "LEAN_OK")}
    return rules, stats


def export_pack(rules, path):
    """Écrit le pack JSON (écriture atomique). Métadonnées de version
    alignées sur le magasin de règles (rules_version + IR_SEMANTICS)."""
    from egraph import IR_SEMANTICS_VERSION, RULES_VERSION
    doc = {
        "pack_version": "0.4.1",
        "rules_version": RULES_VERSION,
        "ir_semantics_version": IR_SEMANTICS_VERSION,
        "proved": sum(1 for r in rules if r.get("proof_status") == "LEAN_OK"),
        "unproved": sum(1 for r in rules
                        if r.get("proof_status") != "LEAN_OK"),
        "rules": rules,
    }
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return doc


def load_pack(path, proved_only=True):
    """Charge un pack JSON. proved_only (défaut) ne retourne que les
    règles LEAN_OK — une règle UNPROVED n'est jamais applicable."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    rules = doc.get("rules", [])
    if proved_only:
        rules = [r for r in rules if r.get("proof_status") == "LEAN_OK"]
    return rules


def _tree_of(prog, consts, n_inputs):
    from egraph import _spec_tree
    return _spec_tree(prog, consts, n_inputs, 64)


def _cpp_pattern(t, binds):
    if t[0] == "var":
        return binds.setdefault(t[1], f"V{t[1]}")
    if t[0] == "const":
        return f"m_SpecificInt({t[1]})"
    op = {"and": "m_And", "or": "m_Or", "xor": "m_Xor", "add": "m_Add",
          "sub": "m_Sub", "shl": "m_Shl", "lshr": "m_LShr", "mul": "m_Mul"}
    if t[0] not in op:
        raise ValueError(f"op non exportable InstCombine : {t[0]}")
    args = ", ".join(_cpp_pattern(k, binds) for k in t[1:])
    return f"{op[t[0]]}({args})"


def export_instcombine(rules, widths_proved):
    out = ["// Aegis-bv V21.3 — règles PROUVÉES Lean 4 (bv_decide).",
           "// TEMPLATE à revue humaine. Garde de largeur = périmètre prouvé.",
           "// MINIMALITÉ NON ÉTABLIE ; équivalence prouvée uniquement.", ""]
    for r in rules:
        if r.get("proof_status") != "LEAN_OK":
            continue
        ws = sorted(set(r.get("widths") or []))
        if not ws:
            continue
        try:
            lhs = _cpp_pattern(r["lhs_tree"], {})
            rhs = _cpp_pattern(r["rhs_tree"], {})
        except (ValueError, KeyError):
            continue
        guard = " || ".join(f"DL.getTypeSizeInBits(Ty) == {w}" for w in ws)
        out += [f"// {r.get('name')} — proof_scope={r.get('proof_scope')}",
                f"if ({guard}) {{",
                f"  if (match(I, {lhs})) {{",
                f"    // RHS prouvé : {rhs}",
                "    // TODO(revue) : construire Value* depuis le motif RHS.",
                "  }", "}"]
    return "\n".join(out) + "\n"


def export_isle(rules):
    out = [";; Aegis-bv V21.3 — règles PROUVÉES Lean 4. TEMPLATE à revue.",
           ";; Le périmètre de largeur prouvée est un garde explicite.", ""]
    for r in rules:
        if r.get("proof_status") != "LEAN_OK":
            continue
        ws = sorted(set(r.get("widths") or []))
        if not ws:
            continue
        out.append(f"(rule ({r.get('name')})")
        out.append(f"  ;; widths_proved = {ws}")
        out.append("  ;; TODO(revue) : motif ISLE lhs/rhs + garde de type.")
        out.append("  )")
    return "\n".join(out) + "\n"


def load_proved_rules():
    from egraph import load_rules, rules_path
    rules = load_rules()
    try:
        with open(rules_path(), encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return []
    by_key = {r.get("key"): r for r in raw.get("rules", [])}
    out = []
    for r in rules:
        meta = by_key.get(r.get("key"), {})
        if meta.get("proof_status") != "LEAN_OK":
            continue
        out.append(dict(meta, lhs_tree=r["lhs"], rhs_tree=r["rhs"]))
    return out
