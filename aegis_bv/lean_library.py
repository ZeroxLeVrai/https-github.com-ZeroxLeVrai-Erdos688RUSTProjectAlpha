"""Aegis-bv V24.1 « Solid Gold Edition » — Mine d'or formelle Lean 4 (OPT-IN).

STRICTEMENT désactivée par défaut : `use_lean_db=False` partout ; activation
explicite via `--lean-db` (CLI) ou `AEGIS_LEAN_DB=1`. Aucun autre chemin ne
consulte la base : hors opt-in, le module est totalement inerte.

Sources formalisées (catalogue embarqué, curé à la main) :
  * Init.Data.BitVec.Lemmas — Lean 4 stdlib (De Morgan, mask/shift) ;
  * opencompl/lean-mlir — réécritures LLVM InstCombine formalisées Lean 4 ;
  * Hacker's Delight (2e éd.) — avg_floor/avg_ceil (§2-18), abs (§2-4),
    min/max (§2-20), byte_swap16/32 (§2-19), réductions de
    masques/décalages (§2-12).

Contrat fail-closed absolu :
  * `propose_lean_db` ne retourne JAMAIS un statut PROVED — uniquement un
    candidat (cand_prog, cand_consts, cost) à l'étage "lean_db" du pipeline,
    ensuite intégralement re-vérifié par diff_check + Bitwuzla + Lean 4
    bv_decide + #print axioms (le pipeline conserve ses oracles intacts) ;
  * ignorée si `prog_cost(spec_prog) < 4` (pas de magie sur du trivial) ;
  * indexation sémantique canonique O(1) : alpha-renommage (entrées x/y,
    rangs de constantes, temporaires) + canonicalisation des opérateurs
    COMMUTATIFS, empreinte canonique (jamais par nom, jamais par texte) ;
  * chaque entrée du catalogue (et de tout pack externe) est auto-validée
    sémantiquement au chargement (échantillon déterministe) ; une entrée
    fausse est REJETÉE, jamais servie.

Extension distante/locale optionnelle : `--sync-lean-db` (ou
`AEGIS_LEAN_DB_PATH`) importe un pack JSON externe (`lean_bitvec_db.json`)
dans `~/.cache/aegis-bv/` UNIQUEMENT à la demande de l'utilisateur.
"""

import json
import os
import random
import tempfile

from ir import (COMMUTATIVE, EXT_ARITY, OPS, SELECT, SHIFTS, prog_cost,
                prog_on_tests)

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "aegis-bv")
DB_PATH = os.path.join(CACHE_DIR, "lean_bitvec_db.json")
MIN_SPEC_COST = 4

_M64 = (1 << 64) - 1


def _raw(id_, source, width, n_inputs, consts, spec, cand, notes):
    return {"id": id_, "source": source, "width": width,
            "n_inputs": n_inputs, "consts": consts,
            "spec": [tuple(i) for i in spec],
            "cand": [tuple(i) for i in cand], "notes": notes}


# ── Catalogue embarqué (width=64) ──────────────────────────────────────────
# Convention IR : shifts ⇒ r2 = registre CONSTANT ; select ⇒ (cond,alors,sinon).
# Registres : x=0, y=1 (si arité 2), puis les constantes dans l'ordre.

_BUILTIN_RAW = [
    _raw("avg_floor_redundant_or",
         "Hacker's Delight §2-18 + Init.Data.BitVec.Lemmas",
         64, 2, [0, 1],
         [("xor", 0, 1, 0, 0), ("and", 0, 1, 0, 0), ("lshr", 4, 3, 0, 0),
          ("add", 5, 6, 0, 0), ("or", 7, 2, 0, 0)],
         [("xor", 0, 1, 0, 0), ("and", 0, 1, 0, 0), ("lshr", 4, 3, 0, 0),
          ("add", 5, 6, 0, 0)],
         "avg_floor(x,y) = (x&y) + ((x^y)>>1) — `| 0` redondant éliminé"),
    _raw("avg_ceil_redundant_xor",
         "Hacker's Delight §2-18", 64, 2, [0, 1],
         [("xor", 0, 1, 0, 0), ("or", 0, 1, 0, 0), ("lshr", 4, 3, 0, 0),
          ("sub", 5, 6, 0, 0), ("xor", 7, 2, 0, 0)],
         [("xor", 0, 1, 0, 0), ("or", 0, 1, 0, 0), ("lshr", 4, 3, 0, 0),
          ("sub", 5, 6, 0, 0)],
         "avg_ceil(x,y) = (x|y) - ((x^y)>>1) — `& ~0` redondant éliminé"),
    _raw("demorgan_nand_to_and",
         "Init.Data.BitVec.Lemmas + opencompl/lean-mlir (InstCombine)",
         64, 2, [0, 1, (1 << 64) - 1],
         [("xor", 0, 4, 0, 0), ("xor", 1, 4, 0, 0), ("or", 5, 6, 0, 0),
          ("xor", 7, 4, 0, 0)],
         [("and", 0, 1, 0, 0)],
         "x & y = ~(~x | ~y) — De Morgan étendu"),
    _raw("demorgan_nor_to_or",
         "Init.Data.BitVec.Lemmas + opencompl/lean-mlir (InstCombine)",
         64, 2, [0, 1, (1 << 64) - 1],
         [("xor", 0, 4, 0, 0), ("xor", 1, 4, 0, 0), ("and", 5, 6, 0, 0),
          ("xor", 7, 4, 0, 0)],
         [("or", 0, 1, 0, 0)],
         "x | y = ~(~x & ~y) — De Morgan étendu"),
    _raw("byte_swap16_w16",
         "Hacker's Delight §2-19 + opencompl/lean-mlir (InstCombine bswap)",
         16, 1, [0, 1, 8, 0xFF00, 0x00FF, 0xFFFF],
         [("and", 0, 4, 0, 0), ("lshr", 7, 3, 0, 0), ("and", 0, 5, 0, 0),
          ("shl", 9, 3, 0, 0), ("or", 8, 10, 0, 0)],
         [("shl", 0, 3, 0, 0), ("lshr", 0, 3, 0, 0), ("or", 7, 8, 0, 0),
          ("and", 9, 6, 0, 0)],
         "bswap16(x) : 2 masques + décalages → (x<<8 | x>>8) & 0xFFFF"),
    _raw("byte_swap32_w64",
         "Hacker's Delight §2-19 + opencompl/lean-mlir (InstCombine bswap)",
         64, 1, [0, 1, 8, 16, 24, 0xFF, 0xFF00, 0x00FF00FF, 0xFFFFFFFF],
         [("and", 0, 6, 0, 0), ("shl", 10, 5, 0, 0), ("and", 0, 7, 0, 0),
          ("shl", 12, 3, 0, 0), ("or", 11, 13, 0, 0), ("lshr", 0, 3, 0, 0),
          ("and", 15, 7, 0, 0), ("or", 14, 16, 0, 0), ("lshr", 0, 5, 0, 0),
          ("and", 18, 6, 0, 0), ("or", 17, 19, 0, 0)],
         [("and", 0, 8, 0, 0), ("shl", 10, 3, 0, 0), ("lshr", 0, 3, 0, 0),
          ("and", 12, 8, 0, 0), ("or", 11, 13, 0, 0), ("shl", 14, 4, 0, 0),
          ("lshr", 14, 4, 0, 0), ("or", 15, 16, 0, 0), ("and", 17, 9, 0, 0)],
         "bswap32(x) : décomposition 4 octets (11 ops) → SWAR 2 étapes (9 ops)"),
    _raw("abs_select_to_sshift", "Hacker's Delight §2-4", 64, 1, [0, 1, 63],
         [("icmpslt", 0, 1, 0, 0), ("sub", 1, 0, 0, 0),
          ("select", 4, 5, 0, 0), ("or", 6, 1, 0, 0)],
         [("ashr", 0, 3, 0, 0), ("xor", 0, 4, 0, 0), ("sub", 5, 4, 0, 0)],
         "abs(x) : select (4 ops, `| 0` redondant) → mask/xor/sub (3 ops)"),
    _raw("umin_arith_to_select", "Hacker's Delight §2-20", 64, 2, [0, 1],
         [("icmpult", 0, 1, 0, 0), ("xor", 0, 1, 0, 0), ("sub", 2, 4, 0, 0),
          ("and", 5, 6, 0, 0), ("xor", 1, 7, 0, 0)],
         [("icmpult", 0, 1, 0, 0), ("select", 4, 0, 1, 0)],
         "umin(x,y) : arithmétique brancheless → select"),
    _raw("umax_arith_to_select", "Hacker's Delight §2-20", 64, 2, [0, 1],
         [("icmpult", 0, 1, 0, 0), ("xor", 0, 1, 0, 0), ("sub", 2, 4, 0, 0),
          ("and", 5, 6, 0, 0), ("xor", 0, 7, 0, 0)],
         [("icmpult", 0, 1, 0, 0), ("select", 4, 1, 0, 0)],
         "umax(x,y) : arithmétique brancheless → select"),
    _raw("smin_arith_to_select", "Hacker's Delight §2-20", 64, 2, [0, 1],
         [("icmpslt", 0, 1, 0, 0), ("xor", 0, 1, 0, 0), ("sub", 2, 4, 0, 0),
          ("and", 5, 6, 0, 0), ("xor", 1, 7, 0, 0)],
         [("icmpslt", 0, 1, 0, 0), ("select", 4, 0, 1, 0)],
         "smin(x,y) : arithmétique brancheless → select"),
    _raw("smax_arith_to_select", "Hacker's Delight §2-20", 64, 2, [0, 1],
         [("icmpslt", 0, 1, 0, 0), ("xor", 0, 1, 0, 0), ("sub", 2, 4, 0, 0),
          ("and", 5, 6, 0, 0), ("xor", 0, 7, 0, 0)],
         [("icmpslt", 0, 1, 0, 0), ("select", 4, 1, 0, 0)],
         "smax(x,y) : arithmétique brancheless → select"),
    _raw("smear4_shift_to_mask",
         "Hacker's Delight §2-12 (réductions de masques/décalages)",
         64, 1, [0, 1, 2, 3, ~3 & _M64],
         [("add", 0, 4, 0, 0), ("lshr", 6, 3, 0, 0), ("shl", 7, 3, 0, 0),
          ("or", 8, 1, 0, 0)],
         [("add", 0, 4, 0, 0), ("and", 6, 5, 0, 0)],
         "(x+3) & ~3 == ((x+3)>>2)<<2 — rond supérieur multiple de 4"),
    _raw("smear8_shift_to_mask",
         "Hacker's Delight §2-12 (réductions de masques/décalages)",
         64, 1, [0, 1, 3, 7, ~7 & _M64],
         [("add", 0, 4, 0, 0), ("lshr", 6, 3, 0, 0), ("shl", 7, 3, 0, 0),
          ("or", 8, 1, 0, 0)],
         [("add", 0, 4, 0, 0), ("and", 6, 5, 0, 0)],
         "(x+7) & ~7 == ((x+7)>>3)<<3 — rond supérieur multiple de 8"),
]


def _validate_entry(entry):
    """Structure + sémantique. None si OK, sinon une raison (str).

    Fail-closed : une entrée fausse (pack externe inclus) est rejetée,
    jamais servie — les candidats passent de toute façon par les oracles."""
    for k in ("id", "source", "width", "n_inputs", "consts", "spec", "cand"):
        if k not in entry:
            return f"champ manquant : {k}"
    width, n_inputs = entry["width"], entry["n_inputs"]
    if width not in (8, 16, 32, 64, 128, 256, 512):
        return f"largeur invalide : {width}"
    if not isinstance(n_inputs, int) or isinstance(n_inputs, bool) \
            or not 1 <= n_inputs <= 6:
        return f"arité invalide : {n_inputs}"
    consts = entry["consts"]
    if not isinstance(consts, list) or not consts:
        return "constantes vides"
    mask = (1 << width) - 1
    if any(not isinstance(c, int) or c < 0 or c > mask for c in consts):
        return "constante hors masque"
    n_base = n_inputs + len(consts)
    for side in ("spec", "cand"):
        prog = entry[side]
        if not isinstance(prog, list) or not prog:
            return f"{side} vide"
        for j, inst in enumerate(prog):
            if (not isinstance(inst, (list, tuple)) or len(inst) != 5
                    or inst[0] not in OPS):
                return f"{side}[{j}] : instruction invalide"
            op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
            for r in (r1, r2, r3):
                if not isinstance(r, int) or not (0 <= r < n_base + j):
                    return f"{side}[{j}] : registre {r} hors portée"
            if op in SHIFTS and not (n_inputs <= r2 < n_base):
                return f"{side}[{j}] : shift r2 doit être un registre constant"
    # Sémantique : échantillon déterministe spec vs cand (défense en profondeur).
    rng = random.Random(0xAE51 ^ (len(str(entry["id"])) * 131))
    tests = []
    for _ in range(24):
        tests.append(tuple(rng.getrandbits(width) for _ in range(n_inputs)))
    tests += [(0,) * n_inputs, (mask,) * n_inputs, (1,) + (0,) * (n_inputs - 1),
              (mask,) + (0,) * (n_inputs - 1)]
    try:
        got = prog_on_tests([tuple(i) for i in entry["cand"]], consts,
                            n_inputs, tests, width)
        exp = prog_on_tests([tuple(i) for i in entry["spec"]], consts,
                            n_inputs, tests, width)
    except Exception as exc:
        return f"évaluation impossible : {type(exc).__name__} : {exc}"
    if got != exp:
        return "sémantique spec != cand sur l'échantillon"
    return None


def _canonical(prog, consts, n_inputs, width=64):
    """Forme canonique : alpha-renommage (entrées, rangs de constantes,
    temporaires) + tri des opérandes commutatifs. Retourne
    (fp_tuple, rank_to_reg). Les clés canoniques sont :
      (0, reg) entrée ; (1, rang) constante ; (2, i) temporaire i.
    L'empreinte inclut la largeur : deux programmes de largeurs différentes
    ne partagent jamais d'entrée."""
    n_base = n_inputs + len(consts)
    rank_of_value = {v: r for r, v in enumerate(sorted(set(consts)))}
    rank_to_reg = [None] * len(rank_of_value)
    for j, c in enumerate(consts):
        rank_to_reg[rank_of_value[c]] = n_inputs + j

    def key(reg):
        if reg < n_inputs:
            return (0, reg)
        if reg < n_base:
            return (1, rank_of_value[consts[reg - n_inputs]])
        return (2, reg - n_base)

    out = []
    for inst in prog:
        op = inst[0]
        if op in COMMUTATIVE:
            k1, k2 = key(inst[1]), key(inst[2])
            r1, r2 = (inst[2], inst[1]) if k2 < k1 else (inst[1], inst[2])
            out.append((op, key(r1), key(r2)))
        else:
            deps = [inst[1], inst[2]]
            if op == SELECT or (op in EXT_ARITY and EXT_ARITY[op] == 3):
                deps.append(inst[3])
            out.append((op,) + tuple(key(d) for d in deps))
    fp = (width, n_inputs, tuple(sorted(set(consts))), tuple(out))
    return fp, rank_to_reg


def _fp_to_str(fp):
    width, n_inputs, cvals, prog = fp
    ser = [[i[0]] + [list(k) for k in i[1:]] for i in prog]
    return json.dumps([width, n_inputs, list(cvals), ser],
                      separators=(",", ":"), sort_keys=True)


def _build_db_entry(raw):
    """(fp_str, entry) pour une entrée déjà validée."""
    fp, _r2r = _canonical(raw["spec"], raw["consts"], raw["n_inputs"],
                          raw["width"])
    entry = dict(raw)
    entry["spec"] = [tuple(i) for i in raw["spec"]]
    entry["cand"] = [tuple(i) for i in raw["cand"]]
    entry["fp"] = fp
    return _fp_to_str(fp), entry


def _load_pack(entries, source):
    """Valide une liste d'entrées → (dict fp_str → entry, rejets)."""
    db, rejected = {}, []
    if not isinstance(entries, list):
        return {}, [("pack", f"{source} : 'entries' doit être une liste")]
    for raw in entries:
        eid = raw.get("id") if isinstance(raw, dict) else None
        if not isinstance(raw, dict):
            rejected.append((eid, f"{source} : entrée non-objet"))
            continue
        reason = _validate_entry(raw)
        if reason is not None:
            rejected.append((eid, f"{source} : {reason}"))
            continue
        fp_str, entry = _build_db_entry(raw)
        db[fp_str] = entry
    return db, rejected


_DB_CACHE = None


def get_db():
    """Base complète (catalogue embarqué + pack utilisateur validé), mémoïsée."""
    global _DB_CACHE
    if _DB_CACHE is not None:
        return _DB_CACHE
    db, _rej = _load_pack(_BUILTIN_RAW, "builtin")
    if os.path.isfile(DB_PATH):
        try:
            with open(DB_PATH, "r", encoding="utf-8") as f:
                pack = json.load(f)
            entries = pack.get("entries") if isinstance(pack, dict) else pack
            ext, _rej2 = _load_pack(entries, DB_PATH)
            for k, v in ext.items():
                db.setdefault(k, v)
        except (OSError, ValueError):
            pass  # pack corrompu : ignoré — la base builtin reste serviable
    _DB_CACHE = db
    return db


def reset_db():
    """Invalide le mémo (tests / rechargement après --sync-lean-db)."""
    global _DB_CACHE
    _DB_CACHE = None


def catalog_ids():
    """Identifiants du catalogue embarqué (hors pack utilisateur)."""
    return [e["id"] for e in _BUILTIN_RAW]


def _translate_candidate(entry, consts, n_inputs, rank_to_reg):
    """Réécrit le candidat du gabarit dans l'espace de registres de la spec
    (mêmes valeurs de constantes ⇒ mêmes rangs, cf. fp)."""
    n_base = n_inputs + len(consts)
    t_consts = entry["consts"]
    t_n_base = n_inputs + len(t_consts)
    rank_of_value = {v: r for r, v in enumerate(sorted(set(t_consts)))}
    reg_of_key = {}

    def out_reg(reg):
        if reg in reg_of_key:
            return reg_of_key[reg]
        if reg < n_inputs:
            m = reg
        elif reg < t_n_base:
            m = rank_to_reg[rank_of_value[t_consts[reg - n_inputs]]]
        else:
            m = n_base + (reg - t_n_base)
        reg_of_key[reg] = m
        return m

    cand = []
    for inst in entry["cand"]:
        op = inst[0]
        deps = [inst[1], inst[2]]
        if op == SELECT or (op in EXT_ARITY and EXT_ARITY[op] == 3):
            deps.append(inst[3])
        cand.append((op, out_reg(deps[0]), out_reg(deps[1]),
                     out_reg(deps[2]) if len(deps) > 2 else 0, inst[4]))
    return cand


def propose_lean_db(spec_prog, consts, n_inputs, width=64, use_lean_db=False):
    """Candidate unique de la mine d'or — JAMAIS une preuve.

    Retourne (cand_prog, cand_consts, cost) ou None. Ignoré totalement si
    `use_lean_db` est False (défaut, hors AEGIS_LEAN_DB=1) ou si
    prog_cost(spec_prog) < 4. Le pipeline re-vérifie ensuite le candidat
    par diff_check + Bitwuzla + Lean 4 bv_decide + #print axioms."""
    if not use_lean_db and os.environ.get("AEGIS_LEAN_DB") != "1":
        return None
    spec_prog = [tuple(p) for p in spec_prog]
    if prog_cost(spec_prog) < MIN_SPEC_COST:
        return None
    db = get_db()
    fp, rank_to_reg = _canonical(spec_prog, list(consts), n_inputs, width)
    entry = db.get(_fp_to_str(fp))
    if entry is None:
        return None
    cand = _translate_candidate(entry, list(consts), n_inputs, rank_to_reg)
    cost = prog_cost(cand)
    if cost >= prog_cost(spec_prog):
        return None  # pas de gain strict : le pipeline n'en voudrait rien
    return (cand, list(consts), cost)


def db_stats():
    """(nb_builtin, nb_total, nb_utilisateur) — télémétrie honnête."""
    builtin, _rej = _load_pack(_BUILTIN_RAW, "builtin")
    db = get_db()
    return (len(builtin), len(db), len(db) - len(builtin))


def sync_lean_db(path=None, verbose=False):
    """Import/synchronisation ON-DEMAND d'un pack JSON externe.

    path : fichier `lean_bitvec_db.json` (défaut : AEGIS_LEAN_DB_PATH).
    Écrit la base fusionnée dans ~/.cache/aegis-bv/lean_bitvec_db.json
    (écriture atomique). Retourne (accepted, rejected, out_path) ;
    chaque entrée rejetée est signalée, jamais servie."""
    path = path or os.environ.get("AEGIS_LEAN_DB_PATH")
    if not path:
        raise ValueError("--sync-lean-db exige un chemin de pack "
                         "(--sync-lean-db CHEMIN ou AEGIS_LEAN_DB_PATH)")
    with open(path, "r", encoding="utf-8") as f:
        pack = json.load(f)
    entries = pack.get("entries") if isinstance(pack, dict) else pack
    if not isinstance(entries, list):
        raise ValueError("pack invalide : liste 'entries' attendue")
    builtin, _rej = _load_pack(_BUILTIN_RAW, "builtin")
    accepted, rejected = [], []
    for raw in entries:
        eid = raw.get("id") if isinstance(raw, dict) else None
        reason = _validate_entry(raw) if isinstance(raw, dict) \
            else "entrée non-objet"
        if reason is not None:
            rejected.append((eid, reason))
            continue
        fp_str, _entry = _build_db_entry(raw)
        if fp_str in builtin:
            rejected.append((eid, "doublon du catalogue embarqué (ignoré)"))
            continue
        accepted.append(raw)
    merged, _rej3 = _load_pack(accepted, path)
    os.makedirs(CACHE_DIR, exist_ok=True)
    out = {"version": "24.1.0", "source": os.path.abspath(path),
           "entries": accepted}
    fd, tmp = tempfile.mkstemp(prefix=".lean_bitvec_db_", dir=CACHE_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, DB_PATH)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    reset_db()
    if verbose:
        for eid, why in rejected:
            print(f"    ✗ {eid} : {why}")
    return (len(accepted), len(rejected), DB_PATH)
