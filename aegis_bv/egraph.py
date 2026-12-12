"""Aegis-bv — E-graph + règles auto-apprises certifiées (style egglog).

PARTIE B intégrée :
  B1 SEMANTIC E-GRAPH : empreinte bit-extensionnelle sur 32 vecteurs de base
     par e-classe. Deux classes de même empreinte sont des CANDIDATES de fusion :
     elles ne sont unionnées QU'APRÈS validation par symbolic_equiv_ir (Bitwuzla).
     Jamais d'union sur la seule empreinte (une collision n'est pas une preuve).
  B2 ABSTRACTION DE CONSTANTES (EPSO-like) : schémas paramétriques déduits de
     relations structurelles prouvées — c1 == 1<<c2 (mul puissance de 2 → shl)
     et c1 + c2 == width (shifts complémentaires → rotl). Une seule preuve
     débloque toute la famille ; le candidat reste RE-VÉRIFIÉ par les oracles.
  B5 LARGEURS PROUVÉES : chaque règle porte `widths` (liste des largeurs
     réellement prouvées) ou "any" UNIQUEMENT si la preuve paramétrique Lean a
     réussi. `bv_decide` est mono-largeur : aucune universalité sans preuve.
  + V18 : identités Hacker's Delight SONORES. L'identité « floor ↔
     (x|y)-((x^y)>>1) » du cahier des charges est FAUSSE (c'est le ceil ;
     x=1,y=2 → 1≠2) : elle n'est PAS ajoutée. Forme floor alternative utilisée :
     (x>>1)+(y>>1)+(x&y&1), égale à (x&y)+((x^y)>>1) sur Z/2^w.
"""

import json
import heapq
import os

from ops_ext import EXT_OPS

from ir import (MASK, SHIFTS, SELECT, OPS, SIMD_OPS, COMMUTATIVE_ALL,
                mask_for, op_cost, ir_eval, shift_amt, base_tests, prog_on_tests)

MAX_NODES = 6000
MAX_ROUNDS = 12
RULES_VERSION = "v18-rules-2"
IR_SEMANTICS_VERSION = "v16-conv-sem-1"
MAX_RULES = 512
SEMANTIC_POINTS = 32
SEMANTIC_MAX_PAIRS = 24
SEMANTIC_MAX_NODES = 400


def _fold(op, a, b, width=64):
    if op in SIMD_OPS:
        return ir_eval(op, a, b, 0, 128)
    if op in SHIFTS:
        return ir_eval(op, a, b & (width - 1), 0, width)
    return ir_eval(op, a, b, 0, width)


class EGraph:
    """E-graph : e-nodes hashconsés, e-classes Union-Find."""

    def __init__(self, width=64):
        self.width = width
        self.mask = mask_for(width)
        self.parent = []
        self.enodes = {}
        self.classes = {}
        self.n = 0
        self.n_inputs = 1

    def find(self, c):
        p = self.parent
        while p[c] != c:
            p[c] = p[p[c]]
            c = p[c]
        return c

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if rb < ra:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.classes[ra] = self.classes.get(ra, []) + self.classes.get(rb, [])
        del self.classes[rb]
        return ra

    def add(self, enode):
        if enode[0] in ("var", "const"):
            key = enode
        else:
            op = enode[0]
            kids = tuple(self.find(c) for c in enode[1:])
            if op in COMMUTATIVE_ALL and len(kids) >= 2 and kids[1] < kids[0]:
                kids = (kids[1], kids[0]) + kids[2:]
            key = (op,) + kids
        if key in self.enodes:
            return self.enodes[key]
        cid = self.n
        self.parent.append(cid)
        self.enodes[key] = cid
        self.classes[cid] = [key]
        self.n += 1
        return cid

    def canon_enode(self, enode):
        if enode[0] in ("var", "const"):
            return enode
        return (enode[0],) + tuple(self.find(c) for c in enode[1:])

    def from_ir(self, prog, consts, n_inputs, width=None):
        width = self.width if width is None else width
        self.n_inputs = n_inputs
        # 0.4.1 : arité quelconque (1..6) — un e-node `var i` par entrée.
        regs = [self.add(("var", i)) for i in range(n_inputs)]
        for c in consts:
            regs.append(self.add(("const", c & self.mask)))
        for inst in prog:
            op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
            a = regs[r1]
            if op in SHIFTS or op == "vshl32":
                amt = shift_amt(inst, consts, n_inputs, width)
                e = self.add((op, a, self.add(("const", amt))))
            elif op == "vpshufb":
                if not (n_inputs <= r2 < n_inputs + len(consts)):
                    raise ValueError("vpshufb exige un registre constant (masque)")
                e = self.add((op, a, self.add(("const", consts[r2 - n_inputs]
                                               & mask_for(128)))))
            elif op in EXT_OPS:
                raise ValueError(f"{op} : non modélisé par l'e-graph (étage ignoré)")
            elif op == SELECT:
                e = self.add((op, a, regs[r2], regs[r3]))
            else:
                e = self.add((op, a, regs[r2]))
            regs.append(e)
        return regs[-1]


def _has(g, cid, op, k1=None, k2=None):
    for e in g.classes.get(g.find(cid), []):
        if e[0] != op or len(e) < 2:
            continue
        if k1 is not None and g.find(e[1]) != g.find(k1):
            continue
        if k2 is not None and (len(e) < 3 or g.find(e[2]) != g.find(k2)):
            continue
        return True
    return False


def _hyperion_identities(g):
    """Identités Hacker's Delight SONORES (unions seulement si motif reconnu)."""
    if g.width != 64:
        return
    ZERO = g.add(("const", 0)); ONE = g.add(("const", 1))
    MASKC = g.add(("const", g.mask))
    for key in list(g.enodes.keys()):
        if key[0] in ("var", "const"):
            continue
        op = key[0]; kids = key[1:]
        root = g.enodes[key]
        if len(kids) != 2:
            continue
        a, b = kids
        # isolate-lsb : x ^ (x & (x-1)) → x & (0-x)
        if op == "xor":
            for (inner, other) in ((b, a), (a, b)):
                if _has(g, inner, "and", other) and any(
                        _has(g, t, "sub", other, ONE)
                        for e in g.classes.get(g.find(inner), []) if e[0] == "and"
                        for t in [e[2] if g.find(e[1]) == g.find(other) else e[1]]):
                    g.union(root, g.add(("and", other, g.add(("sub", ZERO, other)))))
        # différence bit-à-bit : x - (x & y) → x & ~y
        if op == "sub" and _has(g, b, "and", a):
            for e in g.classes.get(g.find(b), []):
                if e[0] == "and" and g.find(e[1]) == g.find(a):
                    g.union(root, g.add(("and", a, g.add(("xor", e[2], MASKC)))))
        # factorisation de masque : (x&c)|(y&c) → (x|y)&c
        if op == "or":
            for ea in g.classes.get(g.find(a), []):
                if ea[0] != "and":
                    continue
                for eb in g.classes.get(g.find(b), []):
                    if eb[0] != "and":
                        continue
                    for (x, c1) in ((ea[1], ea[2]), (ea[2], ea[1])):
                        for (y, c2) in ((eb[1], eb[2]), (eb[2], eb[1])):
                            if g.find(c1) == g.find(c2):
                                g.union(root, g.add(("and", g.add(("or", x, y)), c1)))
        # moyenne-floor (forme alternative sonore)
        if op == "add":
            for (p, q) in ((a, b), (b, a)):
                if not _has(g, q, "lshr"):
                    continue
                for eq in g.classes.get(g.find(q), []):
                    if eq[0] != "lshr":
                        continue
                    if 1 not in [k[1] for k in g.classes.get(g.find(eq[2]), [])
                                 if k[0] == "const"]:
                        continue
                    if not _has(g, eq[1], "xor"):
                        continue
                    for ex in g.classes.get(g.find(eq[1]), []):
                        if ex[0] != "xor":
                            continue
                        x, y = ex[1], ex[2]
                        if _has(g, p, "and", x, y):
                            hx = g.add(("lshr", x, ONE)); hy = g.add(("lshr", y, ONE))
                            lsb = g.add(("and", g.add(("and", x, y)), ONE))
                            g.union(root, g.add(("add", g.add(("add", hx, hy)), lsb)))


def _semantic_merge(g, max_pairs=SEMANTIC_MAX_PAIRS):
    """B1 : fusion sémantique par bit-extensionalité + VALIDATION Bitwuzla.

    Une empreinte identique ne suffit JAMAIS à unionner : chaque paire
    candidate est soumise à symbolic_equiv_ir ; seules les paires PROUVÉES
    sont fusionnées. Sans Bitwuzla, aucune fusion (aucun risque).
    """
    if g.n > SEMANTIC_MAX_NODES or g.width not in (8, 16, 32, 64):
        return 0
    try:
        from smt_synth import symbolic_equiv_ir
    except Exception:
        return 0
    tests = base_tests(g.n_inputs, g.width)[:SEMANTIC_POINTS]
    if not tests:
        return 0
    # Perf : extraire TOUTES les classes avec UNE carte de coûts DAG et des
    # mémos d'arbres partagés — extract(g, cid) par classe re-dérivait la
    # carte complète à chaque appel (O(classes²) par passe de saturation).
    dag = _dag_cost_map(g)
    ex_cache = {}
    memos = {"tc": {}, "ts": {}}
    sigs = {}
    trees = {}
    for cid in sorted({g.find(c) for c in g.classes}):
        try:
            t = extract(g, cid, cache=ex_cache, dag_memo=dag, cost_memos=memos)
        except RuntimeError:
            continue
        try:
            p, cs = tree_to_prog(t, g.n_inputs, g.width)
            vals = tuple(prog_on_tests(p, cs, g.n_inputs, tests, g.width))
        except (ValueError, KeyError, IndexError, RuntimeError):
            continue
        trees[cid] = (p, cs)
        sigs.setdefault(vals, []).append(cid)
    merged = 0
    for group in sigs.values():
        if len(group) < 2:
            continue
        base_cid = group[0]
        for cid in group[1:]:
            if merged >= max_pairs:
                return merged
            if g.find(base_cid) == g.find(cid):
                continue
            pa, ca = trees[base_cid]
            pb, cb = trees[cid]
            try:
                ok, _cex = symbolic_equiv_ir(pb, pa, cb, g.n_inputs,
                                             timeout_s=10, spec_consts=ca,
                                             width=g.width)
            except Exception:
                ok = False
            if ok:
                g.union(base_cid, cid)
                merged += 1
    return merged




def _union_const_mul_chain(g, root, c, base):
    """V24 — const_mul récursif : unionne un e-node `mul(base, c)` (c > 1 non
    puissance de 2) avec le sous-arbre add/sub/shl reconstruit depuis la
    chaîne const_mul (cache const_mul_cache.json inclus), appliqué à `base`.

    SONORE par construction : la chaîne est une identité d'anneau Z/2^w
    (chaque étape reconstruit le coefficient exact) Appliquée au multiplicative
    `base` — le coefficient 1 est mappé sur l'e-node de `base`, JAMAIS sur une
    constante. Refus silencieux (fail-soft) si la chaîne est absente, trop
    longue (>= mul), ou incohérente. Largeurs supportées par const_mul
    uniquement (8/16/32/64).
    """
    if g.width not in (8, 16, 32, 64):
        return
    c &= g.mask
    if c <= 1 or (c & (c - 1)) == 0:
        return
    try:
        from const_mul import (_chain_for, OP_COST, cache_lookup,
                               cache_store)
        # V25.1 : cache V23 réellement consulté (la docstring le promettait
        # déjà) — plus aucun subprocess Rust redondant sur constantes déjà
        # vues ; `warmup` pré-remplit le mémo en parallèle.
        chain = cache_lookup(g.width, c)
        if chain is None:
            chain = _chain_for(c, g.width)
            if chain:
                cache_store(g.width, c, chain)
    except Exception:
        return
    if not chain or len(chain) >= OP_COST["mul"]:
        return
    m = g.mask
    coef = {1 & m: base}  # coefficient 1 == le multiplicande (e-node), pas const 1
    cur = coef[1 & m]
    for (kind, vi, vj, a) in chain:
        try:
            if kind == "shl":
                amt = a & (g.width - 1)
                base = coef[vi]
                cur = g.add(("shl", base, g.add(("const", amt))))
                val = (vi << amt) & m
            elif kind == "add":
                cur = g.add(("add", coef[vi], coef[vj]))
                val = (vi + vj) & m
            elif kind == "sub":
                cur = g.add(("sub", coef[vi], coef[vj]))
                val = (vi - vj) & m
            else:
                return
        except KeyError:
            return
        coef[val] = cur
    if coef.get(c) is None or g.find(coef[c]) != g.find(cur):
        return
    g.union(root, coef[c])


def saturate(g, max_nodes=MAX_NODES, max_rounds=MAX_ROUNDS, semantic=True):
    """Saturation : règles sonores appliquées sur les e-classes."""
    commut = COMMUTATIVE_ALL
    for _ in range(max_rounds):
        added = False
        snapshot = list(g.enodes.keys())
        for key in snapshot:
            if g.n >= max_nodes:
                return
            if key[0] in ("var", "const"):
                continue
            op = key[0]; kids = key[1:]
            if op in commut:
                g.add((op, kids[1], kids[0]) + kids[2:])
            c_root = g.enodes[key]
            if op == "select" and len(kids) == 3:
                if kids[1] == kids[2]:
                    g.union(c_root, kids[1])
                continue
            if len(kids) != 2:
                continue
            a, b = kids
            ka = g.classes.get(a, []); kb = g.classes.get(b, [])
            const_a = [e[1] for e in ka if e[0] == "const"]
            const_b = [e[1] for e in kb if e[0] == "const"]
            for v in const_b:
                if op in ("add", "sub", "xor", "or") and v == 0:
                    g.union(c_root, a)
                if op == "and" and v == g.mask:
                    g.union(c_root, a)
                if op == "and" and v == 0:
                    g.union(c_root, g.add(("const", 0)))
                if op == "or" and v == g.mask:
                    g.union(c_root, g.add(("const", g.mask)))
                if op == "mul" and v == 1:
                    g.union(c_root, a)
                if op == "mul" and v == 0:
                    g.union(c_root, g.add(("const", 0)))
                if op == "mul" and v != 0 and (v & (v - 1)) == 0:
                    g.union(c_root, g.add(("shl", a,
                                           g.add(("const", v.bit_length() - 1)))))
                if op == "mul" and v > 1 and (v & (v - 1)) != 0:
                    _union_const_mul_chain(g, c_root, v, a)  # V24 récursif
                if op in SHIFTS and (v & (g.width - 1)) == 0:
                    g.union(c_root, a)
            for v in const_a:
                if op in ("add", "xor", "or") and v == 0:
                    g.union(c_root, b)
                if op == "mul" and v == 1:
                    g.union(c_root, b)
                if op == "mul" and v != 0 and (v & (v - 1)) == 0:
                    g.union(c_root, g.add(("shl", b,
                                           g.add(("const", v.bit_length() - 1)))))
                if op == "mul" and v > 1 and (v & (v - 1)) != 0:
                    _union_const_mul_chain(g, c_root, v, b)  # V24 récursif
            if a == b:
                if op in ("sub", "xor", "vxor128"):
                    g.union(c_root, g.add(("const", 0)))
                if op in ("and", "or"):
                    g.union(c_root, a)
                if op == "icmpeq":
                    g.union(c_root, g.add(("const", 1)))
                if op in ("icmpult", "icmpslt"):
                    g.union(c_root, g.add(("const", 0)))
                if op == "add":
                    g.union(c_root, g.add(("shl", a, g.add(("const", 1)))))
            for (op2, x, y) in [(e[0], e[1], e[2]) for e in ka if len(e) == 3
                                and e[0] in ("xor", "sub", "add", "and", "or")]:
                if op == "xor" and op2 == "xor":
                    if y == a: g.union(c_root, x)
                    if x == a: g.union(c_root, y)
                if op == "sub" and op2 == "add":
                    if y == b: g.union(c_root, x)
                    if x == b: g.union(c_root, y)
                if op == "add" and op2 == "sub" and y == b:
                    g.union(c_root, x)
            for (op2, x, y) in [(e[0], e[1], e[2]) for e in kb if len(e) == 3
                                and e[0] in ("xor", "add", "and", "or")]:
                if op == "xor" and op2 == "xor":
                    if y == a: g.union(c_root, x)
                    if x == a: g.union(c_root, y)
                if op == "sub" and op2 == "add" and x == a:
                    g.union(c_root, y)
                if op == "add" and op2 == "sub" and y == a:
                    g.union(c_root, x)
            if const_a and const_b and op not in SIMD_OPS:
                g.union(c_root, g.add(("const",
                                       _fold(op, const_a[0], const_b[0], g.width))))
            if op == "xor":
                MASKC = g.add(("const", g.mask))
                for and_side, other in ((b, a), (a, b)):
                    for e in list(g.classes.get(and_side, [])):
                        if e[0] == "and" and len(e) == 3 and other in (e[1], e[2]):
                            t = e[2] if e[1] == other else e[1]
                            g.union(c_root, g.add(("and", other,
                                                   g.add(("xor", t, MASKC)))))
                ONE = g.add(("const", 1)); ZERO = g.add(("const", 0))
                TWO = g.add(("const", 2))
                for base in (a, b):
                    if g.mask not in [e[1] for e in g.classes.get(base, [])
                                      if e[0] == "const"]:
                        continue
                    other = b if base == a else a
                    for e in list(g.classes.get(other, [])):
                        if e[0] == "sub" and len(e) == 3:
                            x, y = e[1], e[2]
                            if 1 in [k[1] for k in g.classes.get(y, []) if k[0] == "const"]:
                                g.union(c_root, g.add(("sub", ZERO, x)))
                            if 1 in [k[1] for k in g.classes.get(x, []) if k[0] == "const"]:
                                g.union(c_root, g.add(("sub", y, TWO)))
            if op == "or" and g.width == 64:
                for (e1, e2) in ((a, b), (b, a)):
                    for n1 in g.classes.get(e1, []):
                        if n1[0] not in ("shl", "lshr") or len(n1) != 3:
                            continue
                        c1 = [k[1] for k in g.classes.get(n1[2], []) if k[0] == "const"]
                        if not c1:
                            continue
                        s1 = c1[0] & 63
                        want = "lshr" if n1[0] == "shl" else "shl"
                        for n2 in g.classes.get(e2, []):
                            if n2[0] != want or len(n2) != 3 or n2[1] != n1[1]:
                                continue
                            c2 = [k[1] for k in g.classes.get(n2[2], []) if k[0] == "const"]
                            if c2 and s1 != 0 and (c2[0] & 63) == (64 - s1) & 63:
                                rot = "rotl" if n1[0] == "shl" else "rotr"
                                g.union(c_root, g.add((rot, n1[1],
                                                       g.add(("const", s1)))))
            if op == "rotl" and const_b:
                g.union(c_root, g.add(("rotr", a, g.add(("const",
                    (g.width - (const_b[0] & (g.width - 1))) & (g.width - 1))))))
            if op == "rotr" and const_b:
                g.union(c_root, g.add(("rotl", a, g.add(("const",
                    (g.width - (const_b[0] & (g.width - 1))) & (g.width - 1))))))
        _hyperion_identities(g)
        if semantic:
            if _semantic_merge(g):
                added = True
        old_enodes = dict(g.enodes)
        while True:
            normalized = {}; extra_union = False
            for key, cid in g.enodes.items():
                if key[0] in ("var", "const"):
                    new_key = key
                else:
                    new_key = (key[0],) + tuple(g.find(k) for k in key[1:])
                    if key[0] in commut and len(new_key) >= 3 and new_key[2] < new_key[1]:
                        new_key = (new_key[0], new_key[2], new_key[1]) + new_key[3:]
                root_id = g.find(cid)
                if new_key in normalized:
                    root_id = g.union(normalized[new_key], root_id)
                    extra_union = True
                normalized[new_key] = g.find(root_id)
            g.enodes = {key: g.find(cid) for key, cid in normalized.items()}
            if not extra_union:
                break
        rebuilt = {}
        for key, cid in g.enodes.items():
            rebuilt.setdefault(g.find(cid), []).append(key)
        g.classes = rebuilt
        if os.environ.get("AEGIS_KB") == "1":
            from kb_analysis import fold_known
            if fold_known(g):
                added = True
        if extra_union or g.enodes != old_enodes:
            added = True
        if not added:
            break


def _dag_cost_map(g):
    """Coût DAG par e-classe : chaque classe ENFANT UNIQUE est comptée une
    seule fois par nœud (partage), et chaque classe est mémoïsée une fois
    globalement. Garde anti-cycle : une classe déjà sur la pile d'évaluation
    vaut +inf (le nœud concerné est écarté du choix). Heuristique de
    sélection — jamais une promesse de minimalité."""
    memo = {}
    stack = set()

    def dag_cost(cid):
        if cid in memo:
            return memo[cid]
        if cid in stack:
            return float("inf")
        stack.add(cid)
        try:
            best = float("inf")
            for node in g.classes.get(cid, []):
                if node[0] in ("var", "const"):
                    best = min(best, 0)
                    continue
                subs = {}
                for k in node[1:]:
                    c = g.find(k)
                    if c not in subs:
                        subs[c] = dag_cost(c)
                if any(s == float("inf") for s in subs.values()):
                    continue
                best = min(best, op_cost(node[0]) + sum(subs.values()))
            memo[cid] = best
            return best
        finally:
            stack.discard(cid)

    for cid in list(g.classes):
        dag_cost(cid)
    return memo


def extract(g, root, cache=None, dag_memo=None, cost_memos=None):
    """Extrait le plus petit représentant ACYCLIQUE connu de la classe.

    V19.1 : la sélection minimise (coût DAG, coût arbre, taille) — le coût DAG
    ne compte chaque sous-expression égale qu'une fois, ce qui favorise les
    formes à partage effectif (le partage final est bien réalisé par
    tree_to_prog, qui mémoïse les sous-expressions égales par valeur). Le
    représentant reste un ARBRE acyclique garanti par le point fixe ; le coût
    DAG n'est qu'une heuristique de choix, jamais une promesse de minimalité.
    `cache` (dict) mémoïse les coûts entre appels sur un même graphe ; son
    invalidation reste à la charge de l'appelant si le graphe change.
    `dag_memo` (dict) : carte de coûts DAG précalculée (ex. une fois pour
    TOUTES les classes dans _semantic_merge — la re-dériver par appel rendait
    la passe O(classes²)). `cost_memos` (dict tc/ts) : mémoïsation des coûts
    d'arbre partagée entre appels sur le même graphe (même contrat
    d'invalidation que `cache`).
    """
    roots = sorted({g.find(cid) for cid in g.classes})
    memo = cache if isinstance(cache, dict) else {}
    if isinstance(cost_memos, dict) and isinstance(cost_memos.get("tc"), dict):
        tc_memo = cost_memos["tc"]
    else:
        tc_memo = {}
    if isinstance(cost_memos, dict) and isinstance(cost_memos.get("ts"), dict):
        ts_memo = cost_memos["ts"]
    else:
        ts_memo = {}

    def tree_cost(t):
        # Mémo clé par VALEUR (les arbres sont hachables) : une clé id() serait
        # fausse dès qu'un tuple libéré est recyclé par le GC avec le même id.
        stack = [t]
        while stack:
            cur = stack[-1]
            if cur[0] in ("var", "const"):
                tc_memo[cur] = 0
                stack.pop(); continue
            if cur in tc_memo:
                stack.pop(); continue
            pending = [c for c in cur[1:] if c not in tc_memo]
            if pending:
                stack.extend(pending); continue
            tc_memo[cur] = (op_cost(cur[0])
                            + sum(tc_memo[c] for c in cur[1:]))
            stack.pop()
        return tc_memo[t]

    def tree_size(t):
        stack = [t]
        while stack:
            cur = stack[-1]
            if cur[0] in ("var", "const"):
                ts_memo[cur] = 1
                stack.pop(); continue
            if cur in ts_memo:
                stack.pop(); continue
            pending = [c for c in cur[1:] if c not in ts_memo]
            if pending:
                stack.extend(pending); continue
            ts_memo[cur] = 1 + sum(ts_memo[c] for c in cur[1:])
            stack.pop()
        return ts_memo[t]

    # Coût DAG par e-classe : chaque classe UNIQUE est comptée une fois
    # (partage effectif — un nœud add(x,x) ne paie le coût de x qu'une fois),
    # garde anti-cycle (une classe déjà sur la pile vaut +inf et est écartée).
    if not isinstance(dag_memo, dict):
        dag_memo = _dag_cost_map(g)

    def dag_cost(cid):
        return dag_memo.get(cid, float("inf"))

    best = {}
    for cid in roots:
        if cid in memo:
            best[cid] = memo[cid]
            continue
        for node in g.classes.get(cid, []):
            if node[0] in ("var", "const"):
                key = (0, 0, 0, str(node))
                if cid not in best or key < best[cid][0]:
                    best[cid] = (key, node)
    for _ in range(len(roots) + 1):
        previous = dict(best); updated = dict(best); changed = False
        for cid in roots:
            for node in g.classes.get(cid, []):
                if node[0] in ("var", "const"):
                    continue
                child_ids = [g.find(k) for k in node[1:]]
                if not all(c in previous for c in child_ids):
                    continue
                children = [previous[c][1] for c in child_ids]
                tree = (node[0],) + tuple(children)
                # Perf : str(tree) (sérialisation complète, O(taille)) n'est
                # nécessaire QUE pour départager une égalité exacte de
                # (coût DAG, coût arbre, taille) — le calculer pour chaque
                # candidat de chaque classe à chaque round dominait la passe.
                k3 = (dag_cost(cid), tree_cost(tree), tree_size(tree))
                cur = updated.get(cid)
                if cur is None or k3 < cur[0][:3]:
                    updated[cid] = (k3 + (str(tree),), tree)
                    changed = True
                elif k3 == cur[0][:3]:
                    s = str(tree)
                    if s < cur[0][3]:
                        updated[cid] = (k3 + (s,), tree)
                        changed = True
        best = updated
        if not changed:
            break
    for cid, val in best.items():
        memo[cid] = val
    root = g.find(root)
    if root not in best:
        raise RuntimeError("aucun représentant acyclique extractible")
    return best[root][1]


def extract_dag_exact(g, root, max_states=4096):
    """Extraction DAG-aware bornée (nom conservé pour compatibilité).

    L'exploration part de `root` et évite les classes mortes. La récurrence
    compte une seule fois les références répétées à une même classe enfant;
    des descendants communs à deux classes enfant distinctes peuvent encore
    être surcomptés, donc cette recherche ne garantit pas le minimum global
    du DAG. Si `max_states` est atteint, repli sur `extract`.
    """
    root = g.find(root)

    class _Budget(Exception):
        pass

    # Fermeture descendante des classes atteignables.
    rel = set()
    stack = [root]
    while stack:
        cid = stack.pop()
        if cid in rel:
            continue
        rel.add(cid)
        for node in g.classes.get(cid, ()):
            if node[0] not in ("var", "const"):
                stack.extend(g.find(k) for k in node[1:])
    # Dijkstra sur les dépendances AND : une classe est extractible depuis un
    # nœud lorsque toutes ses classes enfant ont une borne finie. Le max des
    # bornes enfants reste une borne inférieure même si leurs DAG se recoupent.
    lb = {cid: float("inf") for cid in rel}
    pending = {}
    child_max = {}
    parents = {cid: [] for cid in rel}
    for cid in rel:
        for index, node in enumerate(g.classes.get(cid, ())):
            if node[0] in ("var", "const"):
                lb[cid] = 0
                continue
            children = tuple(dict.fromkeys(g.find(k) for k in node[1:]))
            ref = (cid, index)
            pending[ref] = len(children)
            child_max[ref] = 0
            for child in children:
                parents.setdefault(child, []).append(ref)

    ready = [(0, cid) for cid, cost in lb.items() if cost == 0]
    heapq.heapify(ready)
    while ready:
        cost, child = heapq.heappop(ready)
        if cost != lb[child]:
            continue
        for parent, index in parents.get(child, ()):
            ref = (parent, index)
            pending[ref] -= 1
            child_max[ref] = max(child_max[ref], cost)
            if pending[ref] == 0:
                node = g.classes[parent][index]
                candidate = op_cost(node[0]) + child_max[ref]
                if candidate < lb[parent]:
                    lb[parent] = candidate
                    heapq.heappush(ready, (candidate, parent))

    # ── Exploration descendante, mémoïsée ──
    # solve(cid) : coût minimal de la classe cid (jamais explorée si morte).
    # Chaque classe est décidée une fois. Le score additif est exact seulement
    # lorsque les fermetures des enfants ne se recouvrent pas (hors références
    # au même enfant, dédupliquées ci-dessous).
    chosen = {}
    onstack = set()
    states = [0]

    def solve(cid):
        if cid in chosen:
            return chosen[cid][0]
        if cid in onstack:
            return float("inf")
        states[0] += 1
        if states[0] > max_states:
            raise _Budget()
        onstack.add(cid)
        try:
            best = float("inf")
            best_entry = None
            for node in g.classes.get(cid, ()):
                if node[0] in ("var", "const"):
                    best, best_entry = 0, (0, node)
                    break
                child_ids = list(dict.fromkeys(g.find(k) for k in node[1:]))
                if any(lb.get(c, float("inf")) == float("inf")
                       for c in child_ids):
                    continue
                total = op_cost(node[0])
                ok = True
                for c in child_ids:
                    ccost = solve(c)
                    if total + ccost >= best:
                        ok = False
                        break
                    total += ccost
                if ok and total < best:
                    best, best_entry = total, (total, node)
        finally:
            onstack.discard(cid)
        if best_entry is None:
            return float("inf")
        chosen[cid] = best_entry
        return best

    try:
        total = solve(root)
    except _Budget:
        return extract(g, root)
    except (RecursionError, KeyError, RuntimeError, ValueError):
        return extract(g, root)

    if root not in chosen or total == float("inf"):
        return extract(g, root)

    # Reconstruction des arbres (enfants déjà décidés).
    trees = {}

    def tree_of(cid):
        if cid in trees:
            return trees[cid]
        node = chosen[cid][1]
        if node[0] in ("var", "const"):
            trees[cid] = node
            return node
        t = (node[0],) + tuple(tree_of(g.find(k)) for k in node[1:])
        trees[cid] = t
        return t

    return tree_of(root)


def _tree_cost(t):
    return 0 if t[0] in ("var", "const") else op_cost(t[0]) + sum(_tree_cost(x) for x in t[1:])


def _tree_size(t):
    return 1 if t[0] in ("var", "const") else 1 + sum(_tree_size(x) for x in t[1:])


def tree_to_prog(e, n_inputs, width=64):
    """Linéarise l'arbre extrait en IR (constantes collectées d'abord)."""
    mask = mask_for(width)
    consts = []
    const_pos = {}

    def collect(x):
        if x[0] == "const":
            v = x[1] & mask
            if v not in const_pos:
                const_pos[v] = len(consts)
                consts.append(v)
        elif x[0] != "var":
            for k in x[1:]:
                collect(k)

    collect(e)
    memo = {}; prog = []

    def const_reg(v):
        # Perf : dict d'index (O(1)) au lieu de consts.index(v) (O(k) par
        # nœud constant → O(k²) par arbre) ; l'ordre d'insertion est conservé.
        v &= mask
        i = const_pos.get(v)
        if i is None:
            i = len(consts)
            const_pos[v] = i
            consts.append(v)
        return n_inputs + i

    def emit(x):
        if x[0] == "var":
            return x[1]
        if x[0] == "const":
            return const_reg(x[1])
        if x in memo:
            return memo[x]
        if x[0] == SELECT:
            prog.append((SELECT, emit(x[1]), emit(x[2]), emit(x[3]), 0))
        elif x[0] in SHIFTS or x[0] == "vshl32":
            r1 = emit(x[1])
            lim = 31 if x[0] == "vshl32" else (width - 1)
            amt = x[2][1] & lim if x[2][0] == "const" else 0
            prog.append((x[0], r1, const_reg(amt), 0, amt))
        elif x[0] == "vpshufb":
            if x[2][0] != "const":
                raise ValueError("vpshufb exige un masque constant")
            prog.append((x[0], emit(x[1]), const_reg(x[2][1]), 0, 0))
        else:
            prog.append((x[0], emit(x[1]), emit(x[2]), 0, 0))
        r = n_inputs + len(consts) + len(prog) - 1
        memo[x] = r
        return r

    emit(e)
    if not prog:
        if e[0] == "var":
            prog.append(("add", e[1], const_reg(0), 0, 0))
        else:
            prog.append(("xor", const_reg(e[1]), const_reg(0), 0, 0))
    return prog, consts


# ── Base de règles auto-apprises (egglog-like, certifiée Lean) ──

def rules_path():
    return os.environ.get("AEGIS_RULES", os.environ.get("V15_RULES",
                          os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       ".cache", "learned_rules.json")))


_RULES_CACHE = {"path": None, "mtime": None, "rules": []}


def _tree_to_json(t):
    return [t[0]] + ([t[1]] if t[0] in ("var", "const")
                     else [_tree_to_json(k) for k in t[1:]])


def _json_to_tree(j):
    if j[0] in ("var", "const"):
        return (j[0], int(j[1]))
    return (j[0],) + tuple(_json_to_tree(k) for k in j[1:])


def _rule_widths(r):
    """B5 : largeurs applicables — 'any' seulement si preuve paramétrique OK."""
    if r.get("width") == "any" and r.get("proof_scope") == "PARAMETRIC_LEAN_OK":
        return None  # toutes largeurs
    ws = r.get("widths")
    if isinstance(ws, list) and ws:
        return set(int(w) for w in ws)
    w = r.get("width")
    return {int(w)} if isinstance(w, int) else set()


def load_rules():
    path = rules_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        _RULES_CACHE.update(path=path, mtime=None, rules=[])
        return []
    if _RULES_CACHE["path"] == path and _RULES_CACHE["mtime"] == mtime:
        return _RULES_CACHE["rules"]
    rules = []
    schemas = []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for r in data.get("rules", []):
            if (r.get("rules_version") != RULES_VERSION
                    or r.get("ir_semantics_version") != IR_SEMANTICS_VERSION):
                continue
            r = dict(r)
            if r.get("kind") == "schema":
                continue
            r["lhs"] = _json_to_tree(r["lhs"])
            r["rhs"] = _json_to_tree(r["rhs"])
            rules.append(r)
        for sch in data.get("schemas", []):
            if (sch.get("rules_version") != RULES_VERSION
                    or sch.get("ir_semantics_version") != IR_SEMANTICS_VERSION):
                continue
            schemas.append(dict(sch))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        rules = []
        schemas = []
    _RULES_CACHE.update(path=path, mtime=mtime, rules=rules, schemas=schemas)
    return rules


def load_schemas():
    """Schémas paramétriques B2 (clé séparée, largeurs prouvées héritées)."""
    load_rules()
    return _RULES_CACHE.get("schemas", [])


def _spec_tree(prog, consts, n_inputs, width):
    g = EGraph(width)
    root = g.from_ir(prog, consts, n_inputs)
    return extract(g, root)


# ── B2 : abstraction de constantes (schémas paramétriques) ──

def _detect_schemas(lhs, rhs, width):
    """Détecte les relations structurelles généralisables :
       mul(v, 2^k) → shl(v, k)   et   or(shl(v,c1), lshr(v,c2)) → rotl(v,c1)
       avec c1 + c2 == width. Ces schémas sont des identités de Z/2^w pour
       TOUTE largeur ; le candidat produit reste re-vérifié par les oracles.
    """
    out = []
    if (lhs[0] == "mul" and rhs[0] == "shl"
            and lhs[2][0] == "const" and rhs[2][0] == "const"):
        c1, c2 = lhs[2][1], rhs[2][1]
        if c1 > 0 and (c1 & (c1 - 1)) == 0 and c1 == (1 << c2) and lhs[1] == rhs[1]:
            out.append({"kind": "schema", "schema": "mul_pow2"})
    if lhs[0] == "or" and rhs[0] in ("rotl", "rotr"):
        a, b = lhs[1], lhs[2]
        for (s, l) in ((a, b), (b, a)):
            if (s[0] == "shl" and l[0] == "lshr" and s[1] == l[1]
                    and s[2][0] == "const" and l[2][0] == "const"):
                c1, c2 = s[2][1], l[2][1]
                if c1 != 0 and c1 + c2 == width and rhs[1] == s[1]:
                    out.append({"kind": "schema", "schema": "rot_merge"})
    return out


def _apply_schema(r, tree, width):
    """Instancie un schéma paramétrique sur l'arbre courant (ou None)."""
    kind = r.get("schema")
    if kind == "mul_pow2" and tree[0] == "mul" and tree[2][0] == "const":
        c = tree[2][1] & mask_for(width)
        if c > 0 and (c & (c - 1)) == 0:
            k = c.bit_length() - 1
            if k < width:
                return (tree[0].replace("mul", "shl"), tree[1], ("const", k))
        return None
    if kind == "rot_merge" and tree[0] == "or":
        for (s, l) in ((tree[1], tree[2]), (tree[2], tree[1])):
            if (s[0] == "shl" and l[0] == "lshr" and s[1] == l[1]
                    and s[2][0] == "const" and l[2][0] == "const"):
                c1 = s[2][1] & (width - 1)
                c2 = l[2][1] & (width - 1)
                if c1 != 0 and (c1 + c2) % width == 0:
                    return ("rotl", s[1], ("const", c1))
    return None


def record_rule(name, spec_prog, spec_consts, cand_prog, cand_consts,
                n_inputs, lean_code, width=64, widths=None, proof_scope=None):
    """Enregistre une règle — UNIQUEMENT après preuve Lean OK.

    B5 : `widths` = liste des largeurs réellement prouvées ; `proof_scope`
    ne vaut "PARAMETRIC_LEAN_OK" que si la preuve générique ∀w a réussi.
    B2 : les schémas paramétriques détectés sont enregistrés à part.
    """
    lhs = _spec_tree(spec_prog, spec_consts, n_inputs, width)
    rhs = _spec_tree(cand_prog, cand_consts, n_inputs, width)
    ws = sorted(set(int(w) for w in (widths or [width])))
    scope = proof_scope or "WIDTHS_LEAN_OK"
    import hashlib
    key = hashlib.sha256(json.dumps(
        [_tree_to_json(lhs), _tree_to_json(rhs), ws, scope, n_inputs],
        sort_keys=True).encode()).hexdigest()
    path = rules_path()
    data = {"rules_version": RULES_VERSION, "rules": []}
    try:
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        if loaded.get("rules_version") == RULES_VERSION:
            data = loaded
    except (OSError, ValueError):
        pass
    added = False
    if not any(r.get("key") == key for r in data["rules"]):
        data["rules"].append({
            "key": key, "name": name, "width": ws[0] if len(ws) == 1 else "any",
            "widths": ws, "proof_scope": scope, "n_inputs": n_inputs,
            "lhs": _tree_to_json(lhs), "rhs": _tree_to_json(rhs),
            "lean_sha": hashlib.sha256(lean_code.encode()).hexdigest(),
            "rules_version": RULES_VERSION,
            "ir_semantics_version": IR_SEMANTICS_VERSION,
            "proof_status": "LEAN_OK",
        })
        added = True
    # B2 : les schémas vivent dans une clé séparée ("schemas") — ils ne
    # comptent PAS dans les règles (contrat load_rules/dédup V17) et ils
    # héritent des largeurs RÉELLEMENT prouvées de la règle parente (B5 :
    # aucune application hors preuve, cf. test_width_mismatch_not_applied).
    for sch in _detect_schemas(lhs, rhs, width):
        import hashlib
        skey = hashlib.sha256(json.dumps([sch, scope], sort_keys=True).encode()).hexdigest()
        data.setdefault("schemas", [])
        if any(r.get("key") == skey for r in data["schemas"]):
            continue
        data["schemas"].append(dict(sch, key=skey, name=name + "_schema",
                                    widths=ws,
                                    lean_sha=hashlib.sha256(lean_code.encode()).hexdigest(),
                                    rules_version=RULES_VERSION,
                                    ir_semantics_version=IR_SEMANTICS_VERSION,
                                    proof_status="LEAN_OK"))
        added = True
    if not added:
        return False
    data["rules"] = data["rules"][-MAX_RULES:]
    if data.get("schemas"):
        data["schemas"] = data["schemas"][-MAX_RULES:]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    import tempfile
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
    _RULES_CACHE.update(path=None, mtime=None, rules=[], schemas=[])
    return True


def match_tree(pat, tree, binds):
    """Match structurel : ('var',i) lie un sous-arbre (cohérent), ('const',c)
    exige l'égalité exacte, opérateurs commutatifs essayés dans les deux ordres."""
    if pat[0] == "var":
        i = pat[1]
        if i in binds:
            return binds if binds[i] == tree else None
        out = dict(binds); out[i] = tree
        return out
    if pat[0] == "const":
        return binds if tree == pat else None
    if tree[0] != pat[0] or len(tree) != len(pat):
        return None
    orders = [(1, 2)] if len(pat) != 3 or pat[0] not in COMMUTATIVE_ALL \
        else [(1, 2), (2, 1)]
    if len(pat) == 4:
        orders = [(1, 2, 3)]
    for order in orders:
        cur = binds
        for pi, ti in zip(order, range(1, len(pat))):
            cur = match_tree(pat[pi], tree[ti], cur)
            if cur is None:
                break
        if cur is not None:
            return cur
    return None


def instantiate(pat, binds):
    if pat[0] == "var":
        return binds[pat[1]]
    if pat[0] == "const":
        return pat
    return (pat[0],) + tuple(instantiate(k, binds) for k in pat[1:])


def apply_learned(prog, consts, n_inputs, width=64):
    """Étage 0 bis (< 1 ms) : meilleure règle/schéma applicable, moins cher.
    Le candidat est ENSUITE re-vérifié par la chaîne complète — jamais cru."""
    try:
        rules = load_rules()
        if not rules:
            return None
        tree = _spec_tree(prog, consts, n_inputs, width)
        cur_cost = sum(op_cost(p[0]) for p in prog)
        best = None

        def consider(rhs):
            nonlocal best
            if rhs is None or _tree_cost(rhs) >= cur_cost:
                return
            try:
                p2, c2 = tree_to_prog(rhs, n_inputs, width)
            except (ValueError, KeyError, IndexError):
                return
            cost2 = sum(op_cost(p[0]) for p in p2)
            if cost2 < cur_cost and (best is None or cost2 < best[2]):
                best = (p2, c2, cost2)

        for sch in load_schemas():
            sws = sch.get("widths")
            if sws is not None and width not in sws:
                continue
            consider(_apply_schema(sch, tree, width))
        for r in rules:
            ws = _rule_widths(r)
            if ws is not None and width not in ws:
                continue
            binds = match_tree(r["lhs"], tree, {})
            if binds is None:
                continue
            try:
                consider(instantiate(r["rhs"], binds))
            except (ValueError, KeyError, IndexError):
                continue
        return best
    except Exception:
        return None


def optimize_ir(prog, consts, n_inputs, max_rounds=MAX_ROUNDS, width=64,
                semantic=True):
    """Étage 0 : règles apprises (instantané) + e-graph (saturation + B1).
    Retourne (prog2, consts2, cost2) si STRICTEMENT moins cher, sinon None."""
    cur_cost = sum(op_cost(p[0]) for p in prog)
    best = apply_learned(prog, consts, n_inputs, width)
    # Pré-résolution des multiplicateurs constants utiles ici aussi :
    # optimize_ir est appelé directement hors pipeline. warmup ne lance un
    # BFS que pour les constantes réellement utilisées par un nœud mul.
    try:
        from const_mul import warmup as _cm_warmup
        _cm_warmup(prog, consts, n_inputs, width=width)
    except Exception:
        pass
    try:
        g = EGraph(width)
        root = g.from_ir(prog, consts, n_inputs)
        saturate(g, max_rounds=max_rounds, semantic=semantic)
        tree = extract_dag_exact(g, root)
        if _tree_cost(tree) < cur_cost:
            prog2, consts2 = tree_to_prog(tree, n_inputs, width)
            cost2 = sum(op_cost(p[0]) for p in prog2)
            if cost2 < cur_cost and (best is None or cost2 < best[2]):
                best = (prog2, consts2, cost2)
    except (ValueError, RuntimeError):
        pass
    return best
