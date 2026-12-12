"""Aegis-bv — Juge final Lean 4 (bv_decide) + audit d'axiomes, multi-largeur.

B5 (preuves paramétriques) — RIGUEUR : `bv_decide` est MONO-LARGEUR ; il ne
prouve pas `∀ (w : Nat), … BitVec w`. `build_polymorphic_lean` émet tout de même
la tentative paramétrique ; `certify_polymorphic` la rejoue et ne rapporte OK
que si Lean l'accepte réellement. À défaut, `certify_widths` prouve la règle
sur chaque largeur concrète et rend la LISTE des largeurs prouvées — jamais
une universalité revendiquée sans preuve.

Aucune variable globale mutable — LeanConfig immuable passée localement.
width=64 : signatures et théorèmes identiques à la V13 (lean_sha du cache).
"""

import os
import re
import subprocess
import time

from ir import LeanConfig, input_names  # noqa: F401  (ré-export : source de vérité unique)

LEAN_VERSION = "leanprover/lean4:v4.28.0"
PROOF_WIDTHS = (8, 16, 32, 64, 128)

AXIOMS_ALLOWED = {"propext", "Classical.choice", "Quot.sound",
                  "Lean.ofReduceBool", "Lean.trustCompiler"}

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*\Z")


def _lean_sig(arity, width):
    """Signature Lean d'un théorème — arité quelconque 1..6 (x, y, z, t, u, v).
    Arités 1 et 2 : sortie identique aux versions antérieures (lean_sha cache)."""
    names = input_names(arity)
    return " ".join(f"({n} : BitVec {width})" for n in names)


def _lean_call(name, arity):
    return f"{name}_cand " + " ".join(input_names(arity))


def _validate_name(name):
    if not isinstance(name, str) or _NAME_RE.fullmatch(name) is None:
        raise ValueError(f"nom de théorème Lean invalide : {name!r}")
    return name


def _axiom_report(out, name):
    """Accepte exactement un rapport #print axioms pour le théorème demandé."""
    name = _validate_name(name)
    escaped = re.escape(name)
    no_axioms = re.findall(
        rf"'{escaped}' does not depend on any axioms", out)
    with_axioms = re.findall(
        rf"'{escaped}' depends on axioms:\s*\[([^\]]*)\]", out)
    if len(no_axioms) + len(with_axioms) != 1:
        return False, "rapport d'axiomes absent ou dupliqué"
    if no_axioms:
        return True, []
    axioms = [a.strip() for a in with_axioms[0].split(",") if a.strip()]
    if "sorryAx" in axioms or "sorryAx" in out:
        return False, ["sorryAx"]
    forbidden = [a for a in axioms if a not in AXIOMS_ALLOWED]
    return (not forbidden), forbidden


LEAN_HEADER = """-- ═══════════════════════════════════════════════════════════════════
-- Aegis-bv — Suite certifiée générée automatiquement (outil généraliste)
-- Juge final : Lean 4, `bv_decide` natif, zéro Mathlib, zéro sorry.
-- Audit `#print axioms` : liste blanche stricte.
-- ═══════════════════════════════════════════════════════════════════
import Std.Tactic.BVDecide
-- V24 : 4M heartbeats — les chaînes const_mul à soustractions modulaires
-- (mul105, mul315) dépassaient 1M en mode inline ; aucune preuve affaiblie :
-- bv_decide reste le juge complet, seul le budget de calcul Lean augmente.
set_option maxHeartbeats 4000000
set_option maxRecDepth 4096
set_option linter.unusedVariables false
"""

# V24 : config bv_decide RENFORCÉE (escalade uniquement). Preuve standard
# d'abord (byte-compatible V13) ; en cas d'échec SAT/heartbeats, reprise
# avec timeout SAT étendu + normalisation AC (mul105/mul315). Le juge reste
# bv_decide intégral — on ne fait qu'augmenter ses budgets.
BV_BOOST_CFG = "{ timeout := 120, acNf := true }"

# P1.2 — header du chemin nat : UN SEUL `set_option maxRecDepth` par
# fichier — la valeur nat (1000000) REMPLACE celle du header au lieu de
# s'y ajouter (le kernel ignore cette option : elle ne sert qu'à
# l'élaboration, d'où la valeur haute conservée pour les longues chaînes
# `have … := by omega`).
# P1.3 — REJETÉ après CI : remplacer `import Std.Tactic.BVDecide` par
# `import Std.Tactic.Omega` fait échouer Instantanément toute preuve nat
# sur Lean 4.28.0 (échec CI test_div3_lean_ok en 0,48 s — module non
# résolu) ; `omega` reste disponible via le cœur/le ré-export de
# BVDecide, l'import « inutile » ne coûte qu'un warning inexistant.
LEAN_HEADER_NAT = LEAN_HEADER.replace(
    "set_option maxRecDepth 4096", "set_option maxRecDepth 1000000")

# Suite MIXTE (théorèmes nat ET bv_decide dans le même fichier) : même
# header que nat ici — les deux types de théorèmes partagent LEAN_HEADER.
LEAN_HEADER_MIXED = LEAN_HEADER.replace(
    "set_option maxRecDepth 4096", "set_option maxRecDepth 1000000")


def _tactic(boost):
    return f"bv_decide (config := {BV_BOOST_CFG})" if boost else "bv_decide"


# V25.1 — chemin de preuve « nat » (constdiv) : bv_decide NE PEUT PAS prouver
# mulhu-vs-udiv (le produit 2w bits fait exploser le bit-blasting SAT, même à
# 120 s). Preuve validée par sondes Lean réelles : transfert `toNat` + arithmé-
# tique linéaire `omega` (Presburger), qui traite udiv/urem/mulhu exactement.
# Fail-closed : ce chemin ne se déclenche QUE sur une spec contenant udiv/urem
# (ou un candidat mulhu) ; toute autre spec garde le code bv_decide octet par
# octet (compatibilité lean_sha des caches V13-V24).
_NAT_SIMP = ("BitVec.toNat_udiv, BitVec.toNat_umod, BitVec.toNat_mul, "
             "BitVec.toNat_add, BitVec.toNat_sub, BitVec.toNat_or, "
             "BitVec.toNat_and, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, "
             "Nat.shiftRight_eq_div_pow, Nat.reducePow, Nat.reduceMod, "
             "Nat.or_self")

# 0.4.1 — chemin « ring » (const_mul) : les chaînes de multiplication par
# constante (x*315 → shl/add/sub) sont des identités LINÉAIRES sur Z/2^w.
# Le bit-blasting SAT de bv_decide y passe ~71 s à 64 bits là où le transfert
# toNat + l'arithmétique linéaire `omega` (Presburger, même moteur que le
# chemin nat constdiv) tranchent en ~1 s. Échec omega → escalade bv_decide
# (fail-closed inchangé : seul Lean accepte le statut OK).
_RING_SIMP = _NAT_SIMP + ", BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, " \
    "Nat.shiftLeft_eq_mul_pow"

_LIT_BV_RE = re.compile(r"\((\d+) : BitVec (\d+)\)")
# multiplicateur du mulhu : littéral OU `(BitVec.ofNat w M).toNat` (forme
# émise pour les candidats urem, où le magic est référencé par registre)
_STRIP_RES = (
    re.compile(r"(\w+)\.toNat \* (\d+) / (\d+)"),
    re.compile(r"(\w+)\.toNat \* \(BitVec\.ofNat \d+ (\d+)\)\.toNat / (\d+)"),
)


def _natize(lean):
    """`(LIT : BitVec w)` → `(BitVec.ofNat w LIT)` : le littéral `OfNat`
    (instance) ne se réduit PAS via `BitVec.toNat_ofNat` (sondé sur Lean
    4.28) ; la forme `ofNat` explicite, elle, se réduit par simp."""
    return _LIT_BV_RE.sub(r"(BitVec.ofNat \2 \1)", lean)


_MUL_LIT_RES = (re.compile(r"\*\s*\(?\d"), re.compile(r"\d\)?\s*\*"))


def _is_const_mul_pair(targ, cand):
    """True si (spec, candidat) est une identité de multiplication par
    constante : la spec contient une multiplication LITTÉRALE (x * C), le
    candidat n'en contient aucune (chaîne shl/add/sub) et aucun côté ne
    relève du chemin nat (division, reste, mulhu)."""
    if "/" in targ or "%" in targ or "toNat" in targ:
        return False
    if "/" in cand or "%" in cand or "toNat" in cand:
        return False
    if "*" not in targ or "*" in cand:
        return False
    return any(rx.search(targ) for rx in _MUL_LIT_RES)


def _needs_nat_proof(targ, cand):
    return ("/" in targ or "%" in targ or ".toNat *" in cand
            or _is_const_mul_pair(targ, cand))


def _auto_strip_terms(cand_nat):
    """Termes de strip mulhu `(var.toNat * M / D)` détectés, sans doublon."""
    terms, seen = [], set()
    for rx in _STRIP_RES:
        for m in rx.finditer(cand_nat):
            var, mul, div = m.group(1), m.group(2), m.group(3)
            key = (var, mul, div)
            if key in seen:
                continue
            seen.add(key)
            terms.append(key)
    return terms


def _auto_strips(cand_nat):
    """Strips `% W` des termes mulhu (a.toNat * M / W) — émis en `have` +
    `try rw` : omega n'utilise JAMAIS une égalité de strip restée en
    hypothèse (sondes passe 8), il faut la RÉÉCRIRE sur le but. `try` :
    pattern absent du but (déjà réduit par simp) → sans effet."""
    lines = []
    for i, (var, mul, div) in enumerate(_auto_strip_terms(cand_nat)):
        t = f"({var}.toNat * {mul} / {div})"
        lines.append(f"  have hst{i} : {t} % {div} = {t} := by omega")
        lines.append(f"  try rw [hst{i}]")
    return lines


def _bound_name(k):
    """Nom du `have` de borne : `hlt` pour la 1re entrée (compat octet),
    `hlt2`, `hlt3`, … pour les suivantes."""
    return "hlt" if k == 0 else f"hlt{k + 1}"


def _aux_thms(name, sig, width, arity, cand_nat):
    """P0.1 piste (c) : chaque strip `have hstN := by omega` devient un
    THÉORÈME AUXILIAIRE EXPORTÉ. POURQUOI : « kernel deep recursion
    detected » est un refus du KERNEL Lean (type-check du terme de preuve),
    pas du tacticien — `maxRecDepth` est ignoré par le kernel. Un théorème
    monolithique contenant tous les strips force le kernel à contrôler un
    seul terme géant ; éclaté, chaque auxiliaire est un petit terme
    indépendant (oméga sur une identité de mod), réutilisé ensuite comme
    lemme opaque par le théorème principal — le kernel ne re-vérifie que
    des petits morceaux. Mécaniquement sûr : chaque auxiliaire reste une
    preuve `omega` complète, aucun axiome ajouté."""
    out = []
    names = input_names(arity)
    for i, (var, mul, div) in enumerate(_auto_strip_terms(cand_nat)):
        if var in names:
            bound = f"{var}.toNat < 2 ^ {width}"
        else:
            bound = f"x.toNat < 2 ^ {width}"
        aux_sig = f"{sig} (hlt : {bound})"
        t = f"({var}.toNat * {mul} / {div})"
        out.append(f"theorem {name}_hst{i}_aux {aux_sig} :\n"
                   f"    {t} % {div} = {t} := by omega\n")
    return "\n".join(out)


def _nat_thm(name, sig, call_c, call_t, width, arity, cand_nat, nat_facts,
             mode="nat"):
    names = input_names(arity)
    block = [f"  have {_bound_name(k)} : {n}.toNat < 2 ^ {width} := {n}.isLt"
             for k, n in enumerate(names)]
    if mode == "split":
        # P0.1 (c) : strips prouvés par auxiliaires exportés (cf. _aux_thms).
        for i, (var, _mul, _div) in enumerate(_auto_strip_terms(cand_nat)):
            k = names.index(var) if var in names else 0
            block.append(f"  have hst{i} := {name}_hst{i}_aux "
                         f"{names[k]} {_bound_name(k)}")
            block.append(f"  try rw [hst{i}]")
    else:
        block.extend(_auto_strips(cand_nat))
    block.extend("  " + ln for fact in (nat_facts or [])
                 for ln in fact.splitlines())
    block.append("  try omega")
    simp_set = _RING_SIMP if mode == "ring" else _NAT_SIMP
    lines = [f"theorem {name} {sig} : {call_c} = {call_t} := by",
             "  apply BitVec.eq_of_toNat_eq",
             f"  simp only [{name}_cand, {name}_targ, {simp_set}]",
             # all_goals : simp peut clore le but seul (x/8 → x >>> 3) — un
             # `have` hors but leverait « No goals » (diag passe 11, div8).
             "  all_goals"]
    lines.extend("  " + ln if i == 0 else "  " + ln
                 for i, ln in enumerate(block))
    return "\n".join(lines) + "\n"


def build_lean(name, target_lean, cand_lean, arity, width=64, boost=False,
               nat_facts=None, nat_mode=None):
    """Théorème d'équivalence candidat == spec, prouvé par bv_decide.
    boost=True : config SAT étendue + acNf (escalade V24, mul105/mul315).
    nat_facts : lemmes `have … := by omega` du chemin nat (constdiv) —
    prioritaire dès que la spec/candidat contient udiv/urem/mulhu.
    nat_mode (P0.1) : "nat" (défaut, strips inline), "split" (piste (c) :
    strips en théorèmes auxiliaires exportés — contourne « kernel deep
    recursion »), "bv" (piste (b) : chemin nat ignoré, bv_decide direct
    renforcé — peut exploser sur le produit 2w bits, mais tenté
    honnêtement), "ring" (0.4.1 : transfert toNat + omega pour les
    identités de multiplication par constante — cf. _RING_SIMP). Aucun
    mode n'affaiblit le fail-closed : #print axioms
    est émis dans tous les cas."""
    _validate_name(name)
    sig = _lean_sig(arity, width)
    call_c = _lean_call(name, arity)
    call_t = _lean_call(name, arity).replace("_cand", "_targ")
    if nat_mode != "bv" and (nat_facts or _needs_nat_proof(target_lean,
                                                           cand_lean)):
        mode = nat_mode or ("ring" if _is_const_mul_pair(target_lean,
                                                         cand_lean) else "nat")
        targ_n, cand_n = _natize(target_lean), _natize(cand_lean)
        d_targ = f"def {name}_targ {sig} : BitVec {width} := {targ_n}"
        d_cand = f"def {name}_cand {sig} : BitVec {width} := {cand_n}"
        aux = _aux_thms(name, sig, width, arity, cand_n) if mode == "split" \
            else ""
        thm = _nat_thm(name, sig, call_c, call_t, width, arity, cand_n,
                       nat_facts, mode=mode)
        return (LEAN_HEADER_NAT + "\n" + d_targ + "\n" + d_cand + "\n" + aux
                + thm + f"\n#print axioms {name}\n")
    else:
        d_targ = f"def {name}_targ {sig} : BitVec {width} := {target_lean}"
        d_cand = f"def {name}_cand {sig} : BitVec {width} := {cand_lean}"
        thm = (f"theorem {name} {sig} : {call_c} = {call_t} := by\n"
               f"simp only [{name}_cand, {name}_targ] <;> {_tactic(boost or nat_mode == 'bv')}\n")
    return (LEAN_HEADER + "\n" + d_targ + "\n" + d_cand + "\n" + thm
            + f"\n#print axioms {name}\n")


def build_polymorphic_lean(name, target_lean, cand_lean, arity, mode="bv"):
    """B5 : théorème GÉNÉRIQUE ∀ (w : Nat).

    mode="bv" (défaut) : bv_decide — échoue le plus souvent sur largeur
    symbolique (attendu, rapporté honnêtement par certify_polymorphic).
    mode="ring" (0.4.1) : transfert toNat + tactiques ALGÉBRIQUES (omega /
    simp) pour les identités indépendantes de la largeur (add/sub/shl/mul
    par constante) — là où Minotaur/Alive2-Z3 re-prouvent largeur par
    largeur. omega ne tranche pas `x % 2 ^ w` symbolique : simp peut
    clore seul, sinon le mode échoue honnêtement (jamais converti en OK).
    """
    _validate_name(name)
    sig = " ".join(["(w : Nat)"] + [f"({n} : BitVec w)"
                                    for n in input_names(arity)])
    call_c = f"{name}_cand w " + " ".join(input_names(arity))
    call_t = f"{name}_targ w " + " ".join(input_names(arity))
    d_targ = f"def {name}_targ {sig} : BitVec w := {target_lean}"
    d_cand = f"def {name}_cand {sig} : BitVec w := {cand_lean}"
    if mode == "ring":
        thm = (f"theorem {name} {sig} : {call_c} = {call_t} := by\n"
               f"  apply BitVec.eq_of_toNat_eq\n"
               f"  simp only [{name}_cand, {name}_targ, {_RING_SIMP}] <;> omega\n")
    else:
        thm = (f"theorem {name} {sig} : {call_c} = {call_t} := by\n"
               f"simp only [{name}_cand, {name}_targ] <;> bv_decide\n")
    return (LEAN_HEADER + "\n" + d_targ + "\n" + d_cand + "\n" + thm
            + f"\n#print axioms {name}\n")


def build_suite(entries, width=64, boost=False, nat_mode=None):
    """Suite complète : entries = [(name, target_lean, cand_lean, arity, meta)].

    boost=True : tactique renforcée (config SAT étendue + acNf, cf.
    build_lean) — relance de re-vérification finale quand la preuve
    standard a échoué par épuisement du solveur SAT interne.
    nat_mode (P0.1) : "nat"/"split"/"bv", cf. build_lean — le mode qui a
    réellement prouvé côté pipeline est réutilisé pour la re-vérification
    finale de l'artefact (sinon l'export re-jouerait le mode qui a
    échoué)."""
    names = [entry[0] for entry in entries]
    for name in names:
        _validate_name(name)
    if len(names) != len(set(names)):
        raise ValueError("noms de théorèmes dupliqués dans build_suite")
    # P1.2/P1.3 : header choisi UNE fois — nat pur (Omega), mixte (les deux
    # imports), ou standard (BVDecide seul) ; un seul set_option maxRecDepth.
    is_nat = []
    for name, targ, cand, arity, meta in entries:
        facts = meta.get("nat_facts") if isinstance(meta, dict) else None
        is_nat.append(nat_mode != "bv" and (facts is not None
                                            or _needs_nat_proof(targ, cand)))
    if nat_mode == "bv" or not any(is_nat):
        header = LEAN_HEADER
    elif all(is_nat):
        header = LEAN_HEADER_NAT
    else:
        header = LEAN_HEADER_MIXED
    out = [header]
    tactic = _tactic(boost)
    for i, (name, targ, cand, arity, meta) in enumerate(entries):
        facts = meta.get("nat_facts") if isinstance(meta, dict) else None
        comment = meta if isinstance(meta, str) else \
            str(meta.get("comment", "batch"))
        sig = _lean_sig(arity, width)
        call_c = _lean_call(name, arity)
        call_t = _lean_call(name, arity).replace("_cand", "_targ")
        if is_nat[i]:
            mode = nat_mode or ("ring" if _is_const_mul_pair(targ, cand)
                                else "nat")
            targ_n, cand_n = _natize(targ), _natize(cand)
            aux = _aux_thms(name, sig, width, arity, cand_n) \
                if mode == "split" else ""
            thm = _nat_thm(name, sig, call_c, call_t, width, arity, cand_n,
                           facts, mode=mode)
            out.append(f"\n-- {name}  [{comment}]\n"
                       f"def {name}_targ {sig} : BitVec {width} := {targ_n}\n"
                       f"def {name}_cand {sig} : BitVec {width} := {cand_n}\n"
                       + aux + thm +
                       f"#print axioms {name}\n")
            continue
        out.append(f"\n-- {name}  [{comment}]\n"
                   f"def {name}_targ {sig} : BitVec {width} := {targ}\n"
                   f"def {name}_cand {sig} : BitVec {width} := {cand}\n"
                   f"theorem {name} {sig} : {call_c} = {call_t} := by\n"
                   f"simp only [{name}_cand, {name}_targ] <;> {tactic}\n"
                   f"#print axioms {name}\n")
    return "\n".join(out)


def audit_axioms(out):
    """Liste blanche : rejet de sorryAx et de tout axiome hors liste."""
    if "sorryAx" in out:
        return (False, ["sorryAx"])
    if "does not depend on any axioms" in out:
        return (True, [])
    m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", out)
    if not m:
        return (False, None)
    axs = [a.strip() for a in m.group(1).split(",") if a.strip()]
    bad = [a for a in axs if a not in AXIOMS_ALLOWED]
    return (len(bad) == 0, bad)


def _extract_var(text, var):
    for pat in (rf"{var}\s*=\s*0x([0-9a-fA-F]+)(?:#\d+)?",
                rf"{var}\s*:=\s*0x([0-9a-fA-F]+)"):
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                return int(m.group(1), 16)
            except ValueError:
                pass
    return None


def extract_cex(text, arity):
    """Contre-exemple Lean → n-uplet d'entrées. Les entrées non imprimées
    par Lean sont à 0 (point de test valide — la banque de CEX n'est qu'un
    accélérateur de recherche, jamais un oracle)."""
    names = input_names(arity) if isinstance(arity, int) and 1 <= arity <= 6 \
        else ["x", "y"][:max(1, arity)]
    vals = []
    for n in names:
        v = _extract_var(text, n)
        if v is None:
            break
        vals.append(v)
    if not vals:
        return None
    while len(vals) < arity:
        vals.append(0)
    if arity == 1:
        vals.append(0)
    return tuple(vals)


def run_lean(lean_code, path, arity=1, keep=False, timeout=300):
    """Retourne (status, info, temps). Status ∈ {OK, CEX, TIMEOUT, FAIL, NO_LEAN}."""
    import subprocess
    t0 = time.time()
    try:
        with open(path, "w") as f:
            f.write(lean_code)
        r = subprocess.run(["lean", path], capture_output=True, text=True,
                           timeout=timeout)
    except FileNotFoundError:
        return ("NO_LEAN", "lean introuvable (PATH ?)", 0.0)
    except subprocess.TimeoutExpired:
        return ("TIMEOUT", None, time.time() - t0)
    finally:
        # P2.3 : AEGIS_KEEP_LEAN=1 (ou --keep-lean-files) conserve le .lean
        # généré même en échec — indispensable au diagnostic d'un rejet
        # kernel (le terme fautif ne peut pas être analysé s'il est effacé).
        if not keep and os.environ.get("AEGIS_KEEP_LEAN") == "1":
            keep = True
        if not keep and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
    dt = time.time() - t0
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    low = out.lower()
    if "deterministic timeout" in low or "maxheartbeats" in low or "interrupt" in low:
        return ("TIMEOUT", out[-500:], dt)
    cex = extract_cex(out, arity)
    if cex is not None:
        return ("CEX", cex, dt)
    if r.returncode != 0 or "error" in low:
        return ("FAIL", out[-3500:], dt)
    ok, bad = audit_axioms(out)
    if not ok:
        return ("FAIL", "audit axiomes : " + str(bad)[:300], dt)
    return ("OK", out, dt)


def certify_ex(name, target_lean, cand_lean, arity, path=None, timeout=300,
               width=64, nat_facts=None, proof_mode="auto", keep=False):
    """Un seul théorème : (status, info, dt, mode).

    P0.1 : sur le chemin nat, escalade automatique nat → split → bv.
    Pourquoi : le kernel Lean rejette parfois le terme `apply
    BitVec.eq_of_toNat_eq + simp only + have ... := by omega` pour
    « deep recursion detected » (profondeur du TERME de preuve, pas
    maxRecDepth) — le mode split externalise les strips omega en
    théorèmes auxiliaires peu profonds, et le mode bv retente tout via
    bv_decide. Fail-closed : un CEX définitif n'est JAMAIS escaladé, et
    chaque mode n'est déclaré OK que si Lean l'a réellement accepté.
    `proof_mode` force un mode unique ("nat"/"split"/"bv") ;
    AEGIS_PROOF_MODE (env) fait de même, sans flag CLI.
    Retourne mode=None sur le chemin standard (bitvecteur pur).
    `keep=True` conserve l'artefact .lean du DERNIER run exécuté —
    utilisé par l'enveloppe d'audit TCB, qui doit hasher l'artefact
    réellement soumis à Lean APRÈS l'exécution (sinon l'audit porterait
    sur un fichier déjà supprimé : rejet `artifact_missing` sans valeur
    de décision)."""
    if path is None:
        path = os.path.join(os.getcwd(), f"aegis_{name}.lean")
    nat = _needs_nat_proof(target_lean, cand_lean)

    env = os.environ.get("AEGIS_PROOF_MODE", "").strip().lower()
    if env in ("nat", "split", "bv", "ring"):
        proof_mode = env

    if nat:
        const_mul_pair = _is_const_mul_pair(target_lean, cand_lean)
        if proof_mode in ("nat", "split", "bv", "ring"):
            chain = [proof_mode]
        elif const_mul_pair:
            # 0.4.1 : identité de multiplication par constante — omega/ring
            # d'abord (~1 s), bv_decide en repli (~71 s à 64 bits).
            chain = ["ring", "bv"]
        else:
            chain = ["nat", "split", "bv"]
        last = (None, None, 0.0, None)
        for mode in chain:
            st, info, dt = run_lean(
                build_lean(name, target_lean, cand_lean, arity, width,
                           nat_facts=nat_facts, nat_mode=mode),
                path, arity, timeout=timeout, keep=keep)
            if st == "OK":
                return st, info, dt, mode
            if st == "CEX":
                return st, info, dt, mode
            last = (st, info, dt, mode)
        return last

    st, info, dt = run_lean(
        build_lean(name, target_lean, cand_lean, arity, width),
        path, arity, timeout=timeout, keep=keep)
    if st in ("TIMEOUT", "FAIL") and _is_solver_exhaustion(info):
        st2, info2, dt2 = run_lean(
            build_lean(name, target_lean, cand_lean, arity, width, boost=True),
            path, arity, timeout=max(timeout, 180), keep=keep)
        return st2, info2, dt + dt2, None
    return st, info, dt, None


def certify(name, target_lean, cand_lean, arity, path=None, timeout=300,
            width=64, nat_facts=None, proof_mode="auto"):
    """Wrapper de compatibilité : (status, info, dt).

    V24 : escalade honnête — si la preuve standard échoue par épuisement du
    solveur SAT interne (timeout SAT ou heartbeats), on RETENTE une fois
    avec la config renforcée (timeout 120s + acNf). Jamais de statut OK
    sans preuve bv_decide complète. V25.3 (P0.1) : escalade nat → split →
    bv sur le chemin constdiv/nat, cf. certify_ex."""
    st, info, dt, _mode = certify_ex(
        name, target_lean, cand_lean, arity, path=path, timeout=timeout,
        width=width, nat_facts=nat_facts, proof_mode=proof_mode)
    return st, info, dt


def _is_kernel_deep_recursion(info):
    """True si le KERNEL Lean a rejeté le terme de preuve pour profondeur
    de récursion (« deep recursion detected », message émis par le kernel
    lors de l'élaboration/évaluation du terme — maxRecDepth ne le concerne
    pas). Utilisé comme déclencheur exact d'escalade nat → split → bv."""
    if not isinstance(info, str):
        return False
    low = info.lower()
    return "deep recursion" in low or "(kernel)" in low


def _is_solver_exhaustion(info):
    """True si l'échec provient d'un épuisement du solveur SAT/heartbeats
    (et non d'une erreur de preuve) — condition stricte d'escalade."""
    if not isinstance(info, str):
        return False
    low = info.lower()
    return ("sat solver timed out" in low
            or "maxheartbeats" in low
            or "deterministic timeout" in low)


def certify_polymorphic(name, target_lean, cand_lean, arity, path=None, timeout=180):
    """B5 : tente la preuve GÉNÉRIQUE. OK seulement si Lean l'accepte vraiment."""
    if path is None:
        path = os.path.join(os.getcwd(), f"aegis_poly_{name}.lean")
    return run_lean(build_polymorphic_lean(name, target_lean, cand_lean, arity),
                    path, arity, timeout=timeout)


def certify_polymorphic_ex(name, target_lean, cand_lean, arity, path=None,
                           timeout=180):
    """B5/0.4.1 : preuve paramétrique ∀ (w : Nat) avec escalade honnête —
    d'abord algébrique (transfert toNat + omega, mode "ring"), puis
    bv_decide. Retourne (status, info, mode). Aucun OK sans Lean : un mode
    n'est retenu que si Lean l'a réellement accepté (audit #print axioms
    inclus)."""
    if path is None:
        path = os.path.join(os.getcwd(), f"aegis_poly_{name}.lean")
    last = (None, None, None)
    for mode in ("ring", "bv"):
        st, info, dt = run_lean(
            build_polymorphic_lean(name, target_lean, cand_lean, arity,
                                   mode=mode),
            path, arity, timeout=timeout)
        if st == "OK":
            return st, info, mode
        last = (st, info, mode)
    return last


def certify_widths(name, target_for, cand_for, arity, widths=PROOF_WIDTHS,
                   dirpath=None, timeout=180):
    """B5 : prouve la règle sur chaque largeur ; rend la LISTE prouvée.

    target_for(width) / cand_for(width) émettent les expressions à cette
    largeur. Aucune universalité n'est revendiquée : seules les largeurs
    réellement prouvées sont retournées.
    """
    proved = []
    dirpath = dirpath or os.getcwd()
    for w in widths:
        code = build_lean(f"{name}_w{w}", target_for(w), cand_for(w), arity, width=w)
        path = os.path.join(dirpath, f"aegis_{name}_w{w}.lean")
        st, _info, _dt = run_lean(code, path, arity, timeout=timeout)
        if st == "OK":
            proved.append(w)
    return proved


def certify_suite(entries, path, timeout=600, width=64):
    """entries = [(name, targ, cand, arity, meta)] → (status, info, dt)."""
    return run_lean(build_suite(entries, width), path, arity=1, keep=True,
                    timeout=timeout)


def _run_batch_lean(code, path, timeout, names):
    """Exécute la suite Lean et mappe {name: (status, info, dt)} (fail-closed)."""
    t0 = time.time()
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        import subprocess
        r = subprocess.run(
            ["lean", path], capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        dt = time.time() - t0
        return {n: ("NO_LEAN", "lean introuvable (PATH ?)", dt) for n in names}
    except subprocess.TimeoutExpired:
        dt = time.time() - t0
        return {n: ("TIMEOUT", None, dt) for n in names}
    except OSError as exc:
        dt = time.time() - t0
        return {n: ("FAIL", f"erreur E/S Lean : {exc}", dt) for n in names}

    dt = time.time() - t0
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode != 0 or re.search(
            r"(?im)^\s*(?:error|fatal error):", out):
        reason = f"Lean returncode={r.returncode}: {out[-3500:]}"
        return {n: ("FAIL", reason, dt) for n in names}
    if "sorryAx" in out:
        return {n: ("FAIL", "sorryAx détecté dans la sortie Lean", dt)
                for n in names}
    if "deterministic timeout" in out.lower() or "maxheartbeats" in out.lower():
        return {n: ("TIMEOUT", out[-700:], dt) for n in names}

    results = {}
    for name in names:
        ok, detail = _axiom_report(out, name)
        results[name] = (("OK", name, dt) if ok else
                         ("FAIL", f"audit axiomes : {detail}", dt))
    return results


def certify_batch(entries, path, timeout=600, width=64):
    """N théorèmes en une invocation Lean ; fail-closed sur le code retour.

    P0.1 : escalade nat_mode (split, puis bv) quand le kernel rejette une
    preuve nat pour « deep recursion » — la suite ENTIÈRE est reconstruite
    dans le mode suivant et re-exécutée par Lean. Aucun statut OK n'est
    inventé : un mode n'est retenu que sur une exécution réellement
    acceptée (audit #print axioms inclus)."""
    if not entries:
        return ({}, build_suite([], width), 0.0)

    names = [entry[0] for entry in entries]
    for name in names:
        _validate_name(name)
    if len(names) != len(set(names)):
        raise ValueError("noms de théorèmes dupliqués dans certify_batch")

    built = [(n, t, c, a, "batch") for (n, t, c, a) in entries]
    results, code, total = None, None, 0.0
    for mode in (None, "split", "bv"):
        code = build_suite(built, width, nat_mode=mode)
        results = _run_batch_lean(code, path, timeout, names)
        total += sum(dt for _st, _info, dt in results.values())
        if any(st == "FAIL" and _is_kernel_deep_recursion(info)
               for st, info, _dt in results.values()):
            continue
        break
    return (results, code, total)
