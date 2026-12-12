"""V23 — découverte algorithmique de lut3 et de motifs SWAR→SIMD.

lut3 : on évalue la spec avec A/B/C = motifs 0xF0/0xCC/0xAA répliqués.
Chaque position de bit j couvre la combinaison (j&7) ; l'octet résultat
EST l'imm8. Aucune table pré-calculée, aucun nom de cible (règle 1).
V23 : les feuilles CONSTANTES gardent leur vraie valeur (ex. MASK128
dans `~x = x ^ MASK128`) au lieu d'être rejetées ; une garde
extensionnelle déterministe filtre les rares combinaisons constantes
pour lesquelles l'encodage par minterms ne se projette pas — générateur
uniquement : les oracles du pipeline re-prouvent tout candidat.

SWAR→SIMD : on teste l'égalité extensionnelle de la spec avec vadd32 /
vsub32 / vxor128 sur les voies, puis on PROPOSE le candidat. Les oracles
du pipeline re-vérifient tout (règle 2).
"""
import random
from itertools import combinations

from ir import ir_eval, prog_cost, SELECT, SHIFTS, shift_amt
from ops_ext import EXT_ARITY


def _operands(inst):
    op = inst[0]
    if op in SHIFTS or op in ("vshl32", "vpshufb"):
        return (inst[1], inst[2])
    if op == SELECT or EXT_ARITY.get(op) == 3:
        return (inst[1], inst[2], inst[3])
    if EXT_ARITY.get(op) == 1:
        return (inst[1],)
    return (inst[1], inst[2])


def _eval_at(prog, consts, n_inputs, vals, width):
    regs = list(vals[:n_inputs]) + [c & ((1 << width) - 1) for c in consts]
    for inst in prog:
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        if op in SHIFTS or op == "vshl32":
            if not n_inputs <= r2 < n_inputs + len(consts):
                raise ValueError("shift amount register must reference a constant")
            amt = shift_amt(inst, consts, n_inputs, width)
            regs.append(ir_eval(op, regs[r1], amt, 0, width))
        else:
            regs.append(ir_eval(op, regs[r1], regs[r2], regs[r3], width,
                                imm=inst[4]))
    return regs[-1]


_BITWISE = ("and", "or", "xor")


def propose_lut3(spec_prog, consts, n_inputs, width=128):
    """Compresse un arbre bit-à-bit en une seule lut3 de coût 1.

    V22.2 : les registres TEMPORAIRES (r ≥ n_base) ne comptent plus comme
    feuilles — un arbre multi-instructions est compressé au lieu d'être
    rejeté.
    V23 : les feuilles CONSTANTES gardent leur vraie valeur (ex. MASK128
    dans `(x&y) | (~x & MASK128)`) au lieu d'être rejetées quand elles ne
    coïncident pas avec un motif. Le trio d'opérandes est CHOISI par
    cohérence de minterms sur toutes les combinaisons de 3 feuilles : une
    constante redondante (absorbée dans l'imm, ex. `& 1`) peut ainsi être
    écartée au profit d'une constante porteuse (ex. le masque). Générateur
    uniquement : une garde extensionnelle déterministe filtre les candidats
    non projetables, et les oracles du pipeline re-prouvent tout.
    """
    if width not in (128, 256, 512) or not spec_prog:
        return None
    if any(p[0] not in _BITWISE for p in spec_prog):
        return None
    n_base = n_inputs + len(consts)
    leaves = sorted({r for p in spec_prog for r in _operands(p) if r < n_base})
    if len(leaves) < 3:
        return None
    m = (1 << width) - 1
    # Choix du trio d'opérandes, combo par combo. La spec est bit-à-bit :
    # le bit k de la sortie ne dépend QUE des bits de position k des regs
    # de base. Pour chaque combinaison (a, b, c) de 3 feuilles et chaque
    # minterm j ∈ [0,8), on sonde directement : les entrées du trio sont
    # placées bit à bit (bit k* = bits de j), les CONSTANTES restent à
    # leur vraie valeur (fix V23 — ex. MASK128), et l'imm[j] est lu sur la
    # sortie. Double sonde (remplissage 0 puis tout-uns) : un écart prouve
    # une dépendance à un registre hors trio → combinaison rejetée. Une
    # combinaison j dont les bits de constante ne sont atteignables à
    # aucune position est non définissable → trio rejeté (couverture).
    for combo in combinations(leaves, 3):
        const_pos = [p for p, r in enumerate(combo) if r >= n_inputs]
        pos_for = {}
        reachable = True
        for j in range(8):
            want = tuple((j >> (2 - p)) & 1 for p in const_pos)
            ks = [k for k in range(8)
                  if tuple((consts[combo[p] - n_inputs] >> k) & 1
                           for p in const_pos) == want]
            if not ks:
                reachable = False
                break
            pos_for[j] = ks[0]
        if not reachable:
            continue
        imm = 0
        coherent = True
        for j in range(8):
            k = pos_for[j]
            outs = []
            for filler in (0, m):
                ivals = [filler] * n_inputs
                for p, r in enumerate(combo):
                    if r < n_inputs:
                        bit = (j >> (2 - p)) & 1
                        ivals[r] = (m ^ (1 << k)) & filler | (bit << k)
                outs.append(_eval_at(spec_prog, consts, n_inputs, ivals,
                                     width) & (1 << k))
            if outs[0] != outs[1]:
                coherent = False
                break
            if outs[0]:
                imm |= 1 << j
        if not coherent:
            continue
        prog = [("lut3", combo[0], combo[1], combo[2], imm)]
        # Garde extensionnelle déterministe (générateur, jamais un juge) :
        # écarte sans coût oracle les rares candidats dont la projection
        # par minterms ne se transporte pas aux entrées réelles.
        rng = random.Random(0x5EED)
        pts = [tuple(rng.getrandbits(width) for _ in range(n_inputs))
               for _ in range(24)]
        edges = (0, 1, m)
        if n_inputs == 1:
            pts.extend((e,) for e in edges)
        elif n_inputs == 2:
            pts.extend((a, b) for a in edges for b in edges)
        if all(_eval_at(prog, consts, n_inputs, v, width)
               == _eval_at(spec_prog, consts, n_inputs, v, width)
               for v in pts):
            return prog, list(consts), prog_cost(prog)
    return None


def propose_swar(spec_prog, consts, n_inputs, width=128):
    """Détecte un SWAR scalaire 4×32 et propose vadd32/vsub32/vxor128.

    Test extensionnel sur des motifs de voie (déterministe), puis le
    pipeline re-prouve. Aucune règle par nom.
    """
    if width != 128 or n_inputs != 2 or not spec_prog:
        return None
    from ir import MASK128, SIMD_L32, SIMD_H32, SIMD_ONES32
    cands = [("vadd32", 0, 1, 0, 0), ("vsub32", 0, 1, 0, 0),
             ("vxor128", 0, 1, 0, 0)]
    pts = [(0, 0), (1, 1), (MASK128, 1), (1, MASK128),
           (SIMD_L32, SIMD_H32), (SIMD_H32, SIMD_L32),
           (0xFFFFFFFF, 0x00000001), (0x80000000, 0x80000000),
           (SIMD_ONES32, SIMD_ONES32)]
    for cand in cands:
        ok = True
        for (x, y) in pts:
            want = _eval_at(spec_prog, consts, n_inputs, [x, y], width)
            got = ir_eval(cand[0], x, y, 0, width)
            if want != got:
                ok = False
                break
        if ok:
            return [cand], [0, 1], 1
    return None


# ── 0.4.1 — synthèse SIMD MULTI-INSTRUCTIONS par voies (roadmap 8) ──
# Séquences par voie 32 bits (vshl32 + vxor/vadd/vsub, vpshufb) tileées
# sur 4/8/16 voies (128/256/512). Générateur uniquement : les oracles du
# pipeline (diff_check puis juge Lean 4 bv_decide en BitVec <width>)
# re-prouvent tout candidat ; aucune identité n'est supposée.

_LANE_VALS = (0x00000000, 0x00000001, 0xFFFFFFFF, 0x80000000,
              0x7FFFFFFF, 0xAAAAAAAA, 0x55555555, 0xDEADBEEF)
_LANE_SHIFTS = (1, 2, 3, 4, 7, 8, 16, 24)
_XOR_AT = {128: "vxor128", 256: "vxor256", 512: "vxor512"}


def _pshufb_rot_mask(rot, lanes128):
    """Masque vpshufb d'une rotation d'octets de `rot` par bloc 128 bits
    (répliqué identiquement dans chaque lane 128, sémantique AVX2+)."""
    lane = sum(((i + rot) & 15) << (8 * i) for i in range(16))
    return sum(lane << (128 * k) for k in range(lanes128))


def _lane_cands(width):
    """Séquences candidates multi-instructions par voie 32 bits.

    Register map (n_inputs=2) : 0=x, 1=y, puis constantes candidates,
    puis temporaires. Chaque séquence porte ses propres constantes.
    """
    x, y = 0, 1
    xor = _XOR_AT[width]
    lanes128 = width // 128
    out = []
    for cand in ([("vadd32", x, y, 0, 0)], [("vsub32", x, y, 0, 0)],
                 [(xor, x, y, 0, 0)]):
        out.append((cand, []))
    for rot in range(1, 16):
        mask = _pshufb_rot_mask(rot, lanes128)
        out.append(([("vpshufb", x, 2, 0, 0)], [mask]))
        out.append(([("vpshufb", y, 2, 0, 0)], [mask]))
        out.append(([("vpshufb", x, 2, 0, 0), (xor, 3, y, 0, 0)], [mask]))
        out.append(([("vpshufb", x, 2, 0, 0), ("vadd32", 3, y, 0, 0)], [mask]))
    for s in _LANE_SHIFTS:
        for op in (xor, "vadd32", "vsub32"):
            out.append(([("vshl32", x, 2, 0, 0), (op, 3, y, 0, 0)], [s]))
            out.append(([("vshl32", y, 2, 0, 0), (op, x, 3, 0, 0)], [s]))
        for op in (xor, "vadd32", "vsub32"):
            out.append(([(op, x, y, 0, 0), ("vshl32", 3, 2, 0, 0)], [s]))
    return out


def _lane_probe_points(width):
    """Points de sonde déterministes : voies uniformes (couvrent les cas
    sans report de retenue) ET voies mêlées (démasquent toute dépendance
    inter-voies : retenu traversante, remaniement global, ...)."""
    n_lanes = width // 32
    pts = []
    for i in range(len(_LANE_VALS)):
        pts.append((_LANE_VALS[i], _LANE_VALS[(i + 3) % len(_LANE_VALS)]))
    xs = sum(_LANE_VALS[i % len(_LANE_VALS)] << (32 * i)
             for i in range(n_lanes))
    ys = sum(_LANE_VALS[(len(_LANE_VALS) - 1 - (i % len(_LANE_VALS)))]
             << (32 * i) for i in range(n_lanes))
    ys2 = sum(_LANE_VALS[(i * 5 + 2) % len(_LANE_VALS)] << (32 * i)
              for i in range(n_lanes))
    pts.append((xs, ys))
    pts.append((xs, ys2))
    pts.append((ys, xs))
    return pts


def propose_lane_seq(spec_prog, consts, n_inputs, width=256):
    """0.4.1 (roadmap 8) : séquences SIMD multi-instructions par voies.

    Énumère de petites séquences par voie 32 bits (1 à 2 instructions :
    vshl32 + vxor/vadd32/vsub32, vpshufb rotation d'octets) tileées sur
    les 4/8/16 voies de la largeur cible, et ne PROPOSE un candidat que
    si l'égalité extensionnelle tient sur des sondes à voies uniformes ET
    mêlées. Les oracles du pipeline re-prouvent le candidat en
    BitVec <width> (étage `logic` : diff_check puis Lean 4 bv_decide) —
    générateur uniquement, jamais un juge.
    """
    if width not in (128, 256, 512) or n_inputs != 2 or not spec_prog:
        return None
    pts = _lane_probe_points(width)
    spec_at = [_eval_at(spec_prog, consts, n_inputs, [x, y], width)
               for (x, y) in pts]
    for prog, cconsts in _lane_cands(width):
        try:
            if all(_eval_at(prog, cconsts, 2, [x, y], width) == want
                   for (x, y), want in zip(pts, spec_at)):
                return prog, list(cconsts), len(prog)
        except (ValueError, KeyError, IndexError):
            continue
    return None
