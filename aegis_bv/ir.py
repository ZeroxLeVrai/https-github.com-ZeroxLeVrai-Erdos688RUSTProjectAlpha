"""V15 — IR commun BitVec multi-largeur (sémantique unique partagée par tous
les étages).

Largeurs : 8 / 16 / 32 / 64 (scalaires, Z/2^w) et 128 (scalaires + SIMD 4×32).
Le chemin 64 bits est STRICTEMENT identique à la V13 (émission Lean
byte-compatible, mêmes vecteurs de base, mêmes masques) : les caches et les
143 tests historiques ne sont pas perturbés.

SIMD (width=128 uniquement, sous-ensemble strict SIMD x86) :
  vadd32 / vsub32 : addition/soustraction par voie 4×32 (SWAR exact, vérifié
                    contre une référence par voie sur 50 000 tirages) ;
  vxor128         : xor plein 128 bits ;
  vshl32          : shift gauche par voie, quantité CONSTANTE (reg. const, &31) ;
  vpshufb         : permutation d'octets style SSSE3, masque CONSTANT
                    (reg. const) : octet i = (idx[i]&0x80) ? 0 : a[idx[i]&15].

Demanded-Bits (google/souper) :
  prog_demanded_masks : propagation arrière des bits demandés (racine = tous
    les bits), transferts sonores vérifiés expérimentalement (shl/lshr/ashr/
    rotl/rotr/add/sub/mul via smear, and/or via known-bits du frère).
  prog_demanded_bits  : masque OBSERVABLE de sortie = complément des zéros
    connus. C'est le plus petit masque D utilisable par `--demanded` sans
    perdre de candidats : le moteur n'accepte une égalité masquée que si
    candidat ET cible ont des zéros prouvés hors de D (garde sonore).

Représentation : liste d'instructions 5-tuples (op, r1, r2, r3, amt).
Coûts : Mul = 5, tout le reste = 1 (modèle ABSTRAIT de recherche).

Références : google/souper (known-bits/demanded-bits), egraphs-good/egg
(canonicalisation), AliveToolkit/alive2 (shifts & signe), regehr/minotaur
(voies SIMD), bytecodealliance/wasmtime (réduction de force).
"""

from functools import lru_cache

WIDTHS = (8, 16, 32, 64, 128, 256, 512)
DEFAULT_WIDTH = 64

MASK = (1 << 64) - 1
SIGN = 1 << 63
SIGN_LIT = f"({SIGN} : BitVec 64)"

BINOPS = ("add", "sub", "mul", "xor", "and", "or")
# V25 : division/modulo non signés par constante + produit haut non signé.
# Convention div-by-zero (alignée sur Std.BitVec.udiv/umod, i.e. division
# Nature) : x / 0 = 0, x % 0 = x — x - (x/0)*d = x reste cohérent.
UDIV_OPS = ("udiv", "urem", "mulhu")
SHIFTS = ("shl", "ashr", "lshr", "rotl", "rotr")
ICMPS = ("icmpeq", "icmpult", "icmpslt")
SELECT = "select"
SIMD_OPS = ("vadd32", "vsub32", "vxor128", "vshl32", "vpshufb",
            "vxor256", "vxor512")
SCALAR_OPS = BINOPS + UDIV_OPS + SHIFTS + ICMPS + (SELECT,)
OPS = SCALAR_OPS + SIMD_OPS
# V21.3 : ops étendues (lut3/pmaddwd/vpmovmskb) — registre autonome ops_ext.
from ops_ext import (EXT_OPS, EXT_ARITY, EXT_COST, ext_eval, ext_lean,  # noqa: E402
                     ext_kb)
SYNTH_OPS = OPS
SIMD_OPS = SIMD_OPS + EXT_OPS
OPS = OPS + EXT_OPS
COMMUTATIVE = ("add", "mul", "xor", "and", "or", "mulhu")
COMMUTATIVE_ALL = COMMUTATIVE + ("vxor128", "vxor256", "vxor512")
# Ordonnancement par probabilité de succès (idiomes bit-à-bit d'abord).
OP_ORDER = ("xor", "add", "sub", "and", "or", "shl", "lshr", "ashr",
            "rotl", "rotr", "icmpeq", "icmpult", "icmpslt", "select", "mul",
            "udiv", "urem", "mulhu",
            "vxor128", "vadd32", "vsub32", "vshl32", "vpshufb",
            "vxor256", "vxor512")
# V25 : udiv/urem coût 20 (division = très chère matériellement), mulhu
# coût 5 (une instruction une latence de mul, mais remplace un udiv entier).
OP_COST = {op: (5 if op in ("mul", "mulhu") else
                (20 if op in ("udiv", "urem") else 1)) for op in OPS}
OP_ARITY = {op: (3 if op == SELECT else 2) for op in OPS}
OP_ARITY.update(EXT_ARITY)

# Constantes SWAR 4×32 (vérifiées contre référence par voie).
SIMD_L32 = 0x7FFFFFFF7FFFFFFF7FFFFFFF7FFFFFFF
SIMD_H32 = 0x80000000800000008000000080000000
SIMD_ONES32 = 0x00000001000000010000000100000001
MASK128 = (1 << 128) - 1
# V24 — voies 32 bits pour les largeurs vectorielles larges (8 et 16 voies).
SIMD_L32_256 = int("7fffffff" * 8, 16)
SIMD_H32_256 = int("80000000" * 8, 16)
SIMD_ONES32_256 = int("00000001" * 8, 16)
MASK256 = (1 << 256) - 1
SIMD_L32_512 = int("7fffffff" * 16, 16)
SIMD_H32_512 = int("80000000" * 16, 16)
SIMD_ONES32_512 = int("00000001" * 16, 16)
MASK512 = (1 << 512) - 1


def _simd_lane_consts(width):
    """(masque voies basses, masque voies hautes, ones32, mask_total) pour la
    largeur vectorielle donnée (128/256/512 — voies 32 bits)."""
    if width == 128:
        return SIMD_L32, SIMD_H32, SIMD_ONES32, MASK128
    if width == 256:
        return SIMD_L32_256, SIMD_H32_256, SIMD_ONES32_256, MASK256
    if width == 512:
        return SIMD_L32_512, SIMD_H32_512, SIMD_ONES32_512, MASK512
    raise ValueError(f"largeur vectorielle non supportée : {width}")


def simd_width_ok(op, width):
    """V24 : validité (op SIMD, largeur) — fail-closed.

    vadd32/vsub32/vshl32 : voies 32 bits, 4/8/16 voies (128/256/512).
    vxor128/256/512 : largeur appariée exactement.
    vpshufb : 0.4.1 — 128/256/512 (remaniement d'octets par bloc 128 bits,
    sémantique AVX2/AVX-512 réelle) ; ops étendues non génériques
    (pmaddwd/vpmovmskb) : 128 SEULEMENT.
    lut3 (ops_ext) : générique par voie → 128/256/512.
    """
    if op in ("vadd32", "vsub32", "vshl32", "lut3"):
        return width in (128, 256, 512)
    if op == "vxor128":
        return width == 128
    if op == "vxor256":
        return width == 256
    if op == "vxor512":
        return width == 512
    if op == "vpshufb":
        return width in (128, 256, 512)
    if op in ("pmaddwd", "vpmovmskb"):
        return width == 128
    return False


@lru_cache(maxsize=None)
def mask_for(width):
    if width not in WIDTHS:
        raise ValueError(f"largeur non supportée : {width} (attendu {WIDTHS})")
    return (1 << width) - 1


@lru_cache(maxsize=None)
def sign_for(width):
    return 1 << (width - 1)


def simd_lane_mask(k, lanes=4):
    """Masque gardant les (32-k) bits bas de chaque voie 32 (`lanes` voies)."""
    k &= 31
    lane = (0xFFFFFFFF << k) & 0xFFFFFFFF
    m = 0
    for i in range(lanes):
        m |= lane << (32 * i)
    return m


def op_cost(op):
    return OP_COST[op]


def prog_cost(prog):
    return sum(OP_COST[p[0]] for p in prog)


# ── Latence critique (second axe de Pareto, complémentaire de prog_cost) ──
# Modèle ABSTRAIT : 1 « cycle » pour ALU/shift, 3 pour mul. Ce ne sont PAS des
# cycles CPU mesurés. Cette métrique ne produit aucun candidat et ne sert qu'à
# départager des programmes de MÊME coût ; elle n'affaiblit aucune preuve.

LATENCY_MUL = 3
LATENCY_DEFAULT = 1


def op_latency(op):
    """Latence abstraite d'une opération (mul = 3, tout le reste = 1)."""
    return LATENCY_MUL if op == "mul" else LATENCY_DEFAULT


def prog_latency(prog, consts, n_inputs, width=64):
    """Chemin critique du DAG SSA jusqu'au dernier registre, en cycles abstraits.

    Registres de base (entrées + constantes) prêts à t = 0 ; le registre produit
    par l'instruction i est prêt à max(t[opérandes]) + op_latency(op). Le montant
    d'un shift provient d'un registre CONSTANT (t = 0) : il n'allonge pas le
    chemin de données. `select` dépend de r1, r2, r3. Programme vide → 0.

    Signature alignée sur prog_cost / prog_on_tests / prog_to_lean.
    """
    n_base = n_inputs + len(consts)
    ready = [0] * (n_base + len(prog))
    for i, inst in enumerate(prog):
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        deps = (r1, r2, r3) if op == SELECT else (r1, r2)
        base = 0
        for d in deps:
            if 0 <= d < len(ready) and ready[d] > base:
                base = ready[d]
        ready[n_base + i] = base + op_latency(op)
    return ready[n_base + len(prog) - 1] if prog else 0


def rotl64(x, s):
    s &= 63
    if s == 0:
        return x
    return ((x << s) | (x >> (64 - s))) & MASK


def rotl(x, s, width=64):
    m = mask_for(width)
    s &= width - 1
    if s == 0:
        return x & m
    return ((x << s) | (x >> (width - s))) & m


def rotr(x, s, width=64):
    m = mask_for(width)
    s &= width - 1
    if s == 0:
        return x & m
    return ((x >> s) | (x << (width - s))) & m


def _swar_add(a, b, lanes=4):
    """Addition SWAR par voies 32 bits (4/8/16 voies : 128/256/512 bits)."""
    L, H, _ones, total = _simd_lane_consts(32 * lanes)
    return (((a & L) + (b & L)) & total) ^ (a & H) ^ (b & H)


def _pshufb(a, idx):
    r = 0
    for i in range(16):
        c = (idx >> (8 * i)) & 0xFF
        v = 0 if (c & 0x80) else (a >> (8 * (c & 15))) & 0xFF
        r |= v << (8 * i)
    return r


def _pshufb_wide(a, idx, width):
    """0.4.1 — vpshufb 256/512 : sémantique AVX2/AVX-512 réelle, un
    remaniement d'octets INDÉPENDANT par bloc 128 bits (lane), jamais un
    remaniement global du vecteur."""
    r = 0
    for k in range(width // 128):
        ai = (a >> (128 * k)) & MASK128
        ii = (idx >> (128 * k)) & MASK128
        r |= _pshufb(ai, ii) << (128 * k)
    return r


def ir_eval(op, a, b, c=0, width=64, imm=0):
    """Sémantique de référence — un seul endroit, utilisé par tous les étages.

    Perf : les scalaires courants sont testés AVANT le bloc SIMD — un
    `add`/`mul`/`lshr` ne paie plus l'appartenance à SIMD_OPS et le
    contrôle de largeur vectorielle à chaque appel (les noms d'opérations
    SIMD/ext sont disjoints des scalaires : ordre de test équivalent)."""
    m = mask_for(width)
    if op == "add":
        return (a + b) & m
    if op == "sub":
        return (a - b) & m
    if op == "mul":
        return (a * b) & m
    if op == "udiv":
        return (a // b) & m if b else 0
    if op == "urem":
        return (a % b) & m if b else a & m
    if op == "mulhu":
        return ((a * b) >> width) & m
    if op == "xor":
        return (a ^ b) & m
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    if op in SIMD_OPS:
        # V24 : largeurs vectorielles larges — fail-closed par (op, largeur).
        if not simd_width_ok(op, width):
            raise ValueError(f"{op} exige une largeur vectorielle valide "
                             f"(reçu width={width})")
        if op in EXT_OPS:
            return ext_eval(op, a, b, c, imm, width)
        if op == "vadd32":
            return _swar_add(a, b, width // 32)
        if op == "vsub32":
            _L, _H, ones, total = _simd_lane_consts(width)
            return _swar_add(_swar_add(a, b ^ total, width // 32),
                             ones, width // 32)
        if op in ("vxor128", "vxor256", "vxor512"):
            return (a ^ b) & mask_for(width)
        if op == "vshl32":
            k = b & 31
            return ((a << k) & mask_for(width)
                    & simd_lane_mask(k, width // 32))
        if op == "vpshufb":
            if width == 128:
                return _pshufb(a, b)
            return _pshufb_wide(a, b, width)
    s = b & (width - 1)
    if op == "shl":
        return (a << s) & m
    if op == "lshr":
        return a >> s
    if op == "ashr":
        return ((a - ((a >> (width - 1)) << width)) >> s) & m
    if op == "rotl":
        return rotl(a, s, width)
    if op == "rotr":
        return rotl(a, (width - s) & (width - 1), width)
    if op == "icmpeq":
        return 1 if a == b else 0
    if op == "icmpult":
        return 1 if a < b else 0
    if op == "icmpslt":
        sg = sign_for(width)
        return 1 if (a ^ sg) < (b ^ sg) else 0
    if op == "select":
        return b if a != 0 else c
    raise ValueError(f"op inconnu: {op}")


def shift_amt(inst, consts, n_inputs, width=64):
    """Quantité effective d'un shift : registre constant r2 (source de vérité).
    vshl32 : par voie 32 → &31 ; scalaires : &(width-1)."""
    idx = inst[2] - n_inputs
    if idx < 0 or idx >= len(consts):
        return 0
    if inst[0] == "vshl32":
        return consts[idx] & 31
    return consts[idx] & (width - 1)


def validate_regs(prog, consts, n_inputs):
    """Vérifie que chaque référence de registre est définie au moment de sa
    lecture : r < n_inputs + len(consts) + position de l'instruction (r3
    n'est validé que pour les opérations qui le lisent, comme select/EXT).

    Les registres pendants donnaient un IndexError brut profond (mille
    lignes sous l'appel utilisateur) au lieu d'une erreur nommée — une
    faute de frappe dans --spec plantait tout le pipeline sans diagnostic.
    """
    n_base = n_inputs + len(consts)
    for i, inst in enumerate(prog):
        lim = n_base + i
        op = inst[0]
        refs = (inst[1], inst[2])
        if op == SELECT or EXT_ARITY.get(op) == 3:
            refs = refs + (inst[3],)
        for r in refs:
            if r >= lim:
                raise ValueError(
                    f"registre {r} hors limites à l'instruction {i} ({op!r}) : "
                    f"seuls {lim} registres sont définis "
                    f"({n_inputs} entrée(s) + {len(consts)} constante(s) + {i} temporaire(s))")


def prog_on_tests_generic(prog, consts, n_inputs, tests, width=64):
    """Sémantique de RÉFÉRENCE de `prog_on_tests` : dispatch `ir_eval` pour
    chaque point, sans fast-path. Utilisée comme oracle différentiel par les
    tests du fast-path (perf) — ne pas optimiser sans re-miroiter."""
    validate_regs(prog, consts, n_inputs)
    n_base = n_inputs + len(consts)
    regs = [[(t[i] if i < n_inputs else consts[i - n_inputs]) for t in tests]
            for i in range(n_base)]
    for inst in prog:
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        if op in SHIFTS or op == "vshl32":
            amt = shift_amt(inst, consts, n_inputs, width)
            out = [ir_eval(op, regs[r1][t], amt, 0, width)
                   for t in range(len(tests))]
        elif op in EXT_OPS:
            out = [ext_eval(op, regs[r1][t], regs[r2][t], regs[r3][t],
                            inst[4], width) for t in range(len(tests))]
        elif op == SELECT:
            out = [ir_eval(op, regs[r1][t], regs[r2][t], regs[r3][t], width)
                   for t in range(len(tests))]
        else:
            out = [ir_eval(op, regs[r1][t], regs[r2][t], 0, width)
                   for t in range(len(tests))]
        regs.append(out)
    return regs[-1]


def prog_on_tests(prog, consts, n_inputs, tests, width=64):
    """Évalue le programme sur une liste de points de test (x, y).

    Perf : les opérations scalaires les plus courantes (BINOPS + udiv/urem/
    mulhu) sont évaluées par des compréhensions DÉDIÉES avec le masque
    hissé hors boucle — `ir_eval` recalculait `mask_for(width)` et repassait
    par toute la chaîne de dispatch SIMD POUR CHAQUE point de test, ce qui
    domine le coût de `diff_check` (oracle 1, appelé sur chaque candidat).
    Sémantique strictement identique (miroir exact de `ir_eval`) ; toute
    autre opération passe par le chemin générique inchangé."""
    validate_regs(prog, consts, n_inputs)
    n_base = n_inputs + len(consts)
    regs = [[(t[i] if i < n_inputs else consts[i - n_inputs]) for t in tests]
            for i in range(n_base)]
    n = len(tests)
    rng = range(n)
    m = mask_for(width)
    for inst in prog:
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        a, b = regs[r1], regs[r2]
        if op == "add":
            out = [(a[t] + b[t]) & m for t in rng]
        elif op == "sub":
            out = [(a[t] - b[t]) & m for t in rng]
        elif op == "mul":
            out = [(a[t] * b[t]) & m for t in rng]
        elif op == "xor":
            out = [(a[t] ^ b[t]) & m for t in rng]
        elif op == "and":
            out = [a[t] & b[t] for t in rng]
        elif op == "or":
            out = [a[t] | b[t] for t in rng]
        elif op == "udiv":
            out = [(a[t] // b[t]) & m if b[t] else 0 for t in rng]
        elif op == "urem":
            out = [(a[t] % b[t]) & m if b[t] else a[t] & m for t in rng]
        elif op == "mulhu":
            out = [((a[t] * b[t]) >> width) & m for t in rng]
        elif op == "shl":
            s = shift_amt(inst, consts, n_inputs, width) & (width - 1)
            out = [(a[t] << s) & m for t in rng]
        elif op == "lshr":
            s = shift_amt(inst, consts, n_inputs, width) & (width - 1)
            out = [a[t] >> s for t in rng]
        elif op == "ashr":
            # Miroir exact de ir_eval : (a - bit_de_signe<<width) >> s, masqué.
            s = shift_amt(inst, consts, n_inputs, width) & (width - 1)
            hw = width - 1
            out = [((a[t] - ((a[t] >> hw) << width)) >> s) & m for t in rng]
        elif op == "rotl":
            s = shift_amt(inst, consts, n_inputs, width) & (width - 1)
            if s == 0:
                out = [a[t] & m for t in rng]
            else:
                inv = width - s
                out = [((a[t] << s) | (a[t] >> inv)) & m for t in rng]
        elif op == "rotr":
            s = shift_amt(inst, consts, n_inputs, width) & (width - 1)
            if s == 0:
                out = [a[t] & m for t in rng]
            else:
                inv = width - s
                out = [((a[t] >> s) | (a[t] << inv)) & m for t in rng]
        elif op == "icmpeq":
            out = [1 if a[t] == b[t] else 0 for t in rng]
        elif op == "icmpult":
            out = [1 if a[t] < b[t] else 0 for t in rng]
        elif op == "icmpslt":
            sg = 1 << (width - 1)
            out = [1 if (a[t] ^ sg) < (b[t] ^ sg) else 0 for t in rng]
        elif op == SELECT:
            c = regs[r3]
            out = [b[t] if a[t] != 0 else c[t] for t in rng]
        elif op in SHIFTS or op == "vshl32":
            amt2 = shift_amt(inst, consts, n_inputs, width)
            out = [ir_eval(op, a[t], amt2, 0, width) for t in rng]
        elif op in EXT_OPS:
            c, imm = regs[r3], inst[4]
            out = [ext_eval(op, a[t], b[t], c[t], imm, width) for t in rng]
        else:
            out = [ir_eval(op, a[t], b[t], 0, width) for t in rng]
        regs.append(out)
    return regs[-1]


def parse_spec_ir(text):
    """Parse une spec IR compacte : "sub:0,2;and:0,3;xor:0,4".
    Champs optionnels : op:r1,r2[,r3] — les shifts utilisent r2 = registre const."""
    prog = []
    for part in text.strip().split(";"):
        part = part.strip()
        if not part:
            continue
        op, _, rest = part.partition(":")
        op = op.strip().lower()
        if op not in OPS:
            raise ValueError(f"opération inconnue dans la spec : {op!r}")
        fields = [int(f) for f in rest.split(",")] if rest.strip() else []
        while len(fields) < 3:
            fields.append(0)
        prog.append((op, fields[0], fields[1], fields[2], 0))
    return prog


def spec_to_lean(spec_prog, consts, n_inputs, cfg=None, width=64):
    """Émet la définition Lean de la spec (miroir exact de prog_to_lean)."""
    return prog_to_lean(spec_prog, consts, n_inputs, cfg, width)


class LeanConfig:
    """Styles d'émission Lean — immuable, passée localement (V13, chantier 4).
    use_sshr=False par défaut : `BitVec.sshiftRight` de Lean 4.28 n'est PAS un
    ashr fiable — la formule portable (lshr | masque si msb) est la référence.
    Classe simple à __slots__ : dataclasses entraînait `inspect` (~10 ms)
    à chaque démarrage du CLI pour deux booléens."""
    __slots__ = ("use_slt", "use_sshr")

    def __init__(self, use_slt=True, use_sshr=False):
        self.use_slt = use_slt
        self.use_sshr = use_sshr


DEFAULT_LEAN_CONFIG = LeanConfig()


def _lean_lanes(a, width_expr, lo, n):
    return f"(BitVec.extractLsb' {lo} {n} ({a}))"


def _lean_concat(parts):
    """parts[0] = voie de POIDS FORT … parts[-1] = voie de poids faible.
    Lean : x ++ y place x dans les bits de poids fort."""
    out = parts[0]
    for p in parts[1:]:
        out = f"({out} ++ {p})"
    return out


def prog_to_lean(prog, consts, n_inputs, cfg=None, width=64):
    """Émission Lean d'un programme IR — chaîne d'expressions nommées.
    width=64 : sortie BYTE-IDENTIQUE à la V13 (compatibilité lean_sha du cache,
    vérifiée sur 9000 programmes aléatoires × 3 configs).
    SIMD 128 : décomposition par tranches `BitVec.extractLsb'` + `++`.

    V24.1 — DAG partagé : dès que len(prog) >= 3 et qu'un registre temporaire
    est lu plus d'une fois, la substitution textuelle récursive duplique
    exponentiellement les sous-expressions (bv_decide > 60 s sur mul_315).
    On émet alors `let t0 := …; let t1 := …; <final>` : bv_decide déplie les
    `let` locaux en linéaire, sans duplication. Les programmes SANS partage
    gardent une sortie inchangée (compatibilité lean_sha des caches/tests).
    """
    cfg = cfg or DEFAULT_LEAN_CONFIG
    mask = mask_for(width)
    sign_lit = f"({sign_for(width)} : BitVec {width})"
    n_base = n_inputs + len(consts)
    reads = [0] * (n_base + len(prog))
    for _i, inst in enumerate(prog):
        op = inst[0]
        deps = [inst[1], inst[2]]
        if op == SELECT or (op in EXT_ARITY and EXT_ARITY[op] == 3):
            deps.append(inst[3])
        for d in deps:
            if d < n_base:
                continue
            if d >= len(reads):
                raise ValueError(
                    f"registre {d} hors limites à l'instruction {_i} ({op!r}) : "
                    f"seuls {len(reads)} registres sont définis "
                    f"({n_base} de base + {len(prog)} temporaire(s))")
            reads[d] += 1
    shared = (len(prog) >= 3
              and any(reads[n_base + i] > 1 for i in range(len(prog))))
    names = input_names(n_inputs)
    for c in consts:
        names.append(f"({c & mask} : BitVec {width})")
    exprs = []
    for inst in prog:
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        a, b = names[r1], names[r2]
        if op in SHIFTS:
            amt = shift_amt(inst, consts, n_inputs, width)
            if op == "shl":
                e = f"({a} <<< {amt})"
            elif op == "lshr":
                e = f"({a} >>> {amt})"
            elif op == "ashr":
                if cfg.use_sshr:
                    e = f"(BitVec.sshiftRight {a} {amt})" if amt else a
                else:
                    hi = ((mask << (width - amt)) & mask) if amt else 0
                    e = (f"((({a}) >>> {amt}) ||| "
                         f"(if ({a} >>> {width - 1}) = (1 : BitVec {width}) then ({hi} : BitVec {width}) "
                         f"else (0 : BitVec {width})))") if amt else a
            elif op == "rotl":
                e = f"((({a}) <<< {amt}) ||| ({a} >>> {width - amt}))" if amt else a
            else:
                e = f"((({a}) >>> {amt}) ||| ({a} <<< {width - amt}))" if amt else a
        elif op in EXT_OPS:
            e = ext_lean(op, a, b, names[r3], inst[4], width)
        elif op == SELECT:
            e = f"(if {a} = (0 : BitVec {width}) then {names[r3]} else {names[r2]})"
        elif op == "icmpeq":
            e = f"(if {a} = {b} then (1 : BitVec {width}) else (0 : BitVec {width}))"
        elif op == "icmpult":
            e = f"(if {a} < {b} then (1 : BitVec {width}) else (0 : BitVec {width}))"
        elif op == "icmpslt":
            if cfg.use_slt:
                e = f"(if BitVec.slt {a} {b} then (1 : BitVec {width}) else (0 : BitVec {width}))"
            else:
                e = (f"(if ({a} ^^^ {sign_lit}) < ({b} ^^^ {sign_lit}) "
                     f"then (1 : BitVec {width}) else (0 : BitVec {width}))")
        elif op == "udiv":
            # V25.1 : notation `/` (= BitVec.udiv via l'instance Div) — le
            # lemme BitVec.toNat_udiv matche directement cette forme pour la
            # preuve nat (transfert toNat + omega) du chemin constdiv.
            e = f"({a} / {b})"
        elif op == "urem":
            e = f"({a} % {b})"
        elif op == "mulhu":
            # V25.1 : forme « nat-friendly » — produit haut = division
            # entière du produit plein (a*b < 2^(2w), aucun wraparound) ;
            # le transfert toNat + omega du juge constdiv la consomme
            # directement, là où extractLsb'/zeroExtend le bloquent.
            e = (f"(BitVec.ofNat {width} "
                 f"({a}.toNat * {b}.toNat / {2 ** width}))")
        elif op in ("vxor128", "vxor256", "vxor512"):
            e = f"({a} ^^^ {b})"
        elif op in ("vadd32", "vsub32"):
            sym = "+" if op == "vadd32" else "-"
            lanes = width // 32
            lanes_a = [_lean_lanes(a, width, 32 * k, 32) for k in range(lanes)]
            lanes_b = [_lean_lanes(b, width, 32 * k, 32) for k in range(lanes)]
            parts = [f"({lanes_a[k]} {sym} {lanes_b[k]})"
                     for k in range(lanes - 1, -1, -1)]
            e = _lean_concat(parts)
        elif op == "vshl32":
            amt = shift_amt(inst, consts, n_inputs, width)
            lanes = width // 32
            parts = [f"({_lean_lanes(a, width, 32 * k, 32)} <<< {amt})"
                     for k in range(lanes - 1, -1, -1)]
            e = _lean_concat(parts)
        elif op == "vpshufb":
            # r2 est un registre CONSTANT (sous-ensemble strict, validé partout)
            # 0.4.1 : remaniement par bloc 128 bits (AVX2/AVX-512) — la lane
            # k lit UNIQUEMENT ses propres octets (128*k + 8*(c & 15)) ; à
            # width=128 la sortie reste byte-identique à la V13.
            idx = consts[r2 - n_inputs] & MASK128
            bytes_hi_to_lo = []
            for k in range(width // 128 - 1, -1, -1):
                for i in range(15, -1, -1):
                    cbyte = (idx >> (8 * i)) & 0xFF
                    if cbyte & 0x80:
                        bytes_hi_to_lo.append("(0 : BitVec 8)")
                    else:
                        bytes_hi_to_lo.append(
                            _lean_lanes(a, width, 128 * k + 8 * (cbyte & 15), 8))
            e = _lean_concat(bytes_hi_to_lo)
        else:
            sym = {"add": "+", "sub": "-", "mul": "*", "xor": "^^^",
                   "and": "&&&", "or": "|||"}[op]
            e = f"({a} {sym} {b})"
        if shared:
            names.append(f"t{len(exprs)}")
        else:
            names.append(e)
        exprs.append(e)
    if not shared:
        return names[-1]
    lets = " ".join(f"let {names[n_base + i]} := {exprs[i]};"
                    for i in range(len(exprs) - 1))
    return f"{lets} {exprs[-1]}" if lets else exprs[-1]


# ── Known-Bits (style souper) : propagation à travers un programme ──

def kb_const(c, width=64):
    m = mask_for(width)
    return (~c) & m, c & m


def kb_shift(op, z1, o1, amt, width=64):
    m = mask_for(width)
    amt &= width - 1
    if op == "shl":
        if amt == 0:
            return z1, o1
        return ((z1 << amt) | ((1 << amt) - 1)) & m, (o1 << amt) & m
    if op == "lshr":
        if amt == 0:
            return z1, o1
        return ((z1 >> amt) | (((1 << amt) - 1) << (width - amt))) & m, o1 >> amt
    if op == "ashr":
        return 0, 0
    return rotl(z1, amt, width), rotl(o1, amt, width)


def kb_op(op, kz, ko, r1, r2, r3, width=64):
    m = mask_for(width)
    z1, o1, z2, o2 = kz[r1], ko[r1], kz[r2], ko[r2]
    if op in EXT_OPS:
        return ext_kb(op, kz, ko, r1, r2, r3, width)
    if op == "and":
        return (z1 | z2) & m, o1 & o2
    if op == "or":
        return z1 & z2, (o1 | o2) & m
    if op in ("xor", "vxor128", "vxor256", "vxor512"):
        return ((z1 & z2) | (o1 & o2)) & m, ((z1 & o2) | (o1 & z2)) & m
    if op in ICMPS:
        return m ^ 1, 0
    if op == SELECT:
        return (z2 & kz[r3]) & m, o2 & ko[r3]
    if op in ("add", "sub"):
        return ((z1 & z2) | (o1 & o2)) & 1, ((z1 & o2) | (o1 & z2)) & 1
    return 0, 0


def known_bits_all(prog, consts, n_inputs, width=64):
    """(kz, ko) par registre — source de vérité des known-bits."""
    n_base = n_inputs + len(consts)
    kz = [0] * n_base
    ko = [0] * n_base
    for i, c in enumerate(consts):
        kz[n_inputs + i], ko[n_inputs + i] = kb_const(c, width)
    for inst in prog:
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        if op in SHIFTS:
            amt = shift_amt(inst, consts, n_inputs, width)
            z, o = kb_shift(op, kz[r1], ko[r1], amt, width)
        else:
            z, o = kb_op(op, kz, ko, r1, r2, r3, width)
        kz.append(z)
        ko.append(o)
    return kz, ko


def prog_known_bits(prog, consts, n_inputs, width=64):
    """Propage les known-bits à travers la spec : (kbz, kbo) du résultat final."""
    kz, ko = known_bits_all(prog, consts, n_inputs, width)
    return kz[-1], ko[-1]


# ── Demanded-Bits (google/souper) : propagation arrière ──

def smear_down(d, width=64):
    """Plus petit masque 'bas' (bits 0..k) couvrant d : transferts add/sub/mul
    (les retenues/emprunts/produits ne dépendent que des bits de poids ≤)."""
    d |= d >> 1
    d |= d >> 2
    d |= d >> 4
    d |= d >> 8
    d |= d >> 16
    d |= d >> 32
    if width > 64:
        d |= d >> 64
    return d & mask_for(width)


def prog_demanded_masks(prog, consts, n_inputs, width=64):
    """Demande arrière par registre (racine = tous les bits). Transferts
    sonores vérifiés expérimentalement : un bit d'opérande non demandé ne
    peut influencer aucun bit demandé de la sortie de l'instruction."""
    m = mask_for(width)
    n_base = n_inputs + len(consts)
    n_regs = n_base + len(prog)
    demand = [0] * n_regs
    if not prog:
        demand[-1] = m
        return demand
    demand[-1] = m
    kz, ko = known_bits_all(prog, consts, n_inputs, width)
    for i in range(len(prog) - 1, -1, -1):
        op, r1, r2, r3 = prog[i][0], prog[i][1], prog[i][2], prog[i][3]
        d = demand[n_base + i]
        if d == 0:
            continue
        if op == "and":
            demand[r1] |= d & ~kz[r2] & m
            demand[r2] |= d & ~kz[r1] & m
        elif op == "or":
            demand[r1] |= d & ~ko[r2] & m
            demand[r2] |= d & ~ko[r1] & m
        elif op == "xor":
            demand[r1] |= d
            demand[r2] |= d
        elif op in ("add", "sub", "mul"):
            s = smear_down(d, width)
            demand[r1] |= s
            demand[r2] |= s
        elif op in SHIFTS:
            k = shift_amt(prog[i], consts, n_inputs, width)
            if op == "shl":
                demand[r1] |= (d >> k) & m
            elif op == "lshr":
                demand[r1] |= (d << k) & m
            elif op == "ashr":
                hi = (d >> (width - k)) if k else 0
                demand[r1] |= ((d << k) & m) | (sign_for(width) if hi else 0)
            elif op == "rotl":
                demand[r1] |= rotr(d, k, width)
            else:
                demand[r1] |= rotl(d, k, width)
        elif op in ICMPS:
            demand[r1] |= m
            demand[r2] |= m
        elif op == SELECT:
            demand[r1] |= m
            demand[r2] |= d
            demand[r3] |= d
        else:  # SIMD : conservatif (tous les bits des opérandes)
            demand[r1] |= m
            demand[r2] |= m
            if op in EXT_ARITY and EXT_ARITY[op] == 3:
                demand[r3] |= m
    return demand


def prog_demanded_bits(prog, consts, n_inputs, width=64):
    """Masque OBSERVABLE de sortie : complément des zéros connus du résultat.
    Ex. spec terminée par `& 0xFF` → 0xFF. C'est le plus petit `--demanded`
    sonore : le moteur exige des zéros prouvés hors masque des DEUX côtés,
    donc égalité masquée + garde ⇒ égalité pleine (jamais de preuve affaiblie)."""
    m = mask_for(width)
    if not prog:
        return m
    kz, _ = known_bits_all(prog, consts, n_inputs, width)
    return (~kz[-1]) & m


# 0.4.1 — entrées multiples : le frontend LLVM accepte jusqu'à 6 paramètres ;
# les noms Lean/C/Rust des entrées suivent cette table (x, y inchangés pour
# les arités 1 et 2 — compatibilité lean_sha des caches et byte-compat V13).
_INPUT_NAMES = ("x", "y", "z", "t", "u", "v")

MAX_INPUTS = len(_INPUT_NAMES)


def input_names(n_inputs):
    """Noms des registres d'entrée (x, y, z, t, u, v) — arité 1..6."""
    if not isinstance(n_inputs, int) or isinstance(n_inputs, bool) \
            or not 1 <= n_inputs <= MAX_INPUTS:
        raise ValueError(f"arité non supportée : {n_inputs} (1..{MAX_INPUTS})")
    return list(_INPUT_NAMES[:n_inputs])


def base_tests(n_inputs, width=64):
    """Vecteurs de base (edge cases) — le chemin 64 bits est IDENTIQUE à V13.
    Arités 1 et 2 : vecteurs historiques inchangés (octet pour octet).
    Arités 3..6 : flux déterministes dérivés des mêmes valeurs de base."""
    b1 = [0, 1, 2, 3, 7, 15, 31, 63, 0x5555555555555555, 0xAAAAAAAAAAAAAAAA,
          0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF,
          0x123456789ABCDEF0, 0xFEDCBA9876543210, 0x00000000FFFFFFFF]
    if width == 64:
        if n_inputs == 1:
            return [(x, 0) for x in b1]
        if n_inputs == 2:
            return [(0, 0), (0, 1), (1, 0), (1, 1), (0, MASK), (MASK, 0),
                    (MASK, MASK), (3, 7), (7, 3),
                    (0x7FFFFFFFFFFFFFFF, 0x8000000000000000),
                    (0x8000000000000000, 0x7FFFFFFFFFFFFFFF),
                    (0x123456789ABCDEF0, 0xFEDCBA9876543210),
                    (0xFEDCBA9876543210, 0x123456789ABCDEF0), (63, 1), (1, 63),
                    (0x5555555555555555, 0xAAAAAAAAAAAAAAAA)]
        vals = list(b1)
        m = MASK
    else:
        m = mask_for(width)
        if width == 128:
            ext = [m, m >> 1, sign_for(width), SIMD_L32, SIMD_H32, SIMD_ONES32,
                   0x00FF00FF00FF00FF00FF00FF00FF00FF,
                   0xFFFFFFFF00000000FFFFFFFF00000000]
            vals = list(dict.fromkeys((b1 + ext) + [v << 64 for v in b1[:8]]))
        else:
            vals = list(dict.fromkeys([v & m for v in b1] + [m, m >> 1,
                                                            sign_for(width)]))
    if n_inputs == 1:
        return [(x, 0) for x in vals]
    if n_inputs == 2:
        out = [(a, b) for a, b in zip(vals, reversed(vals))]
        out += [(0, m), (m, 0), (m, m), (1, m)]
        return list(dict.fromkeys(out))
    streams = [vals,
               list(reversed(vals)),
               vals[1:] + vals[:1],
               [v ^ m for v in vals],
               [(v >> 1) | (v & (m >> (width - 1))) & m for v in vals],
               [(v ^ (m >> 1)) & m for v in vals]][:n_inputs]
    out = list(zip(*streams))
    out += [(0,) * n_inputs, (m,) * n_inputs, (1,) + (0,) * (n_inputs - 1),
            (0,) * (n_inputs - 1) + (1,)]
    for k in range(n_inputs):
        edge = [m] * n_inputs
        edge[k] = 0
        out.append(tuple(edge))
    return list(dict.fromkeys(out))
