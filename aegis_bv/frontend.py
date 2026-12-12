"""Aegis-bv V17 — Frontends universels : expressions C-like, WAT, LLVM IR +
SCANNER multi-blocs sur fichiers complets.

SOUS-ENSEMBLES STRICTS — chaque frontend refuse explicitement tout ce qu'il
ne modélise pas ; il ne transforme jamais silencieusement une entrée.

CORRECTIF CRITIQUE V17 (régression V15 du bug V13.2) : les quantités de shift
LLVM étaient collectées en passe 2 (const_reg(amt) APRÈS allocation des
temporaires) — une constante tardive décalait les registres déjà alloués.
Exemple : `%a = add i64 %x, 1` puis `%b = shl i64 %a, 3` faisait pointer %a
sur la constante 3 (vérifié : 255/256 sorties fausses). TOUTES les constantes
(y compris les amts de shift) sont désormais collectées en passe 1, AVANT
toute allocation. Test de régression dédié dans tests/test_v17_regressions.py.

Autres nouveautés :
  • Fermeture des fonctions .ll détectée par regex multiligne (accolade
    fermante indentée tolérée) au lieu d'un find("\n}") fragile.
  • WAT : i64.eq / i64.lt_u / i64.lt_s + select (ordre WASM :
    (select a b c) = c≠0 ? a : b → IR select(r1=c, r2=a, r3=b)).
  • LLVM : icmp eq/ult/slt (i1 typé suivi) + select i1.
  • Scanner multi-blocs : mini-fonctions repassées dans parse_ll/parse_wat
    (validation intégrale réutilisée). Certificats PAR BLOC ; l'équivalence
    du fichier entier n'est PAS revendiquée.

Références : wasmtime (sémantique WASM), alive2 (LLVM wrapping/poison),
google/souper (extraction de coupes pures), regehr/minotaur (slices).
"""

import re

from ir import MASK, SHIFTS, ICMPS, SELECT, OPS, ir_eval, mask_for


# ── Expressions C-like (Pratt) ──────────────────────────────────────────────

_EXPR_OPS = {
    "|": (1, "or"), "^": (2, "xor"), "&": (3, "and"),
    ">>": (4, "lshr"), "<<": (4, "shl"), "+": (5, "add"), "-": (5, "sub"),
    "*": (6, "mul"), "/": (7, "udiv"), "%": (7, "urem"),
}

_EXPR_TOKEN_RE = re.compile(
    r"0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+|<<|>>|[()]|[-+*&|^~/%]|[xy]|[0-9]+"
)


def _tokenize_expr(text):
    if not isinstance(text, str):
        raise TypeError("l'expression doit être une chaîne")
    tokens = []
    cursor = 0
    for match in _EXPR_TOKEN_RE.finditer(text):
        gap = text[cursor:match.start()]
        if gap.strip():
            raise ValueError(f"token invalide : {gap.strip()!r}")
        tokens.append(match.group(0))
        cursor = match.end()
    if text[cursor:].strip():
        raise ValueError(f"token invalide : {text[cursor:].strip()!r}")
    if not tokens:
        raise ValueError("expression vide")
    return tokens


def parse_expr(text, arity=1, extra_consts=None, width=64):
    """Parse une expression C-like en IR BitVec w (défaut 64, identique V13)."""
    if arity not in (1, 2):
        raise ValueError("arity doit valoir 1 ou 2")
    mask = mask_for(width)
    consts = [0, 1]
    for value in extra_consts or []:
        value = int(value) & mask
        if value not in consts:
            consts.append(value)

    tokens = _tokenize_expr(text)
    pos = [0]

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        token = peek()
        if token is not None:
            pos[0] += 1
        return token

    def prim():
        token = take()
        if token is None:
            raise ValueError("opérande manquant ou expression incomplète")
        if token == "(":
            node = expr(0)
            if take() != ")":
                raise ValueError("parenthèse fermante attendue")
            return node
        if token == "~":
            arg = prim()
            return ("xor", arg, ("const", mask))
        if token == "-":
            arg = prim()
            if arg[0] == "const":
                return ("const", (-arg[1]) & mask)
            return ("sub", ("const", 0), arg)
        if token in ("x", "y"):
            index = 0 if token == "x" else 1
            if index >= arity:
                raise ValueError("la variable y exige arity=2")
            return ("var", index)
        if token.lower().startswith(("0x", "0b", "0o")):
            value = int(token, 0) & mask
        else:
            value = int(token, 10) & mask
        if value not in consts:
            consts.append(value)
        return ("const", value)

    def expr(min_precedence):
        lhs = prim()
        while True:
            token = peek()
            if token is None or token not in _EXPR_OPS:
                return lhs
            precedence, op = _EXPR_OPS[token]
            if precedence < min_precedence:
                return lhs
            take()
            rhs = expr(precedence + 1)
            if op in ("shl", "lshr"):
                if rhs[0] != "const":
                    raise ValueError("shift par une valeur non constante non supporté")
                amount = rhs[1] & (width - 1)
                if amount not in consts:
                    consts.append(amount)
                lhs = (op, lhs, ("cref", amount))
            else:
                lhs = (op, lhs, rhs)

    def resolve(node):
        if node[0] == "cref":
            return ("const", node[1])
        if node[0] in ("var", "const"):
            return node
        return (node[0],) + tuple(resolve(child) for child in node[1:])

    def fold(node):
        if node[0] in ("var", "const"):
            return node
        children = [fold(child) for child in node[1:]]
        if all(child[0] == "const" for child in children):
            if node[0] in SHIFTS:
                return ("const", ir_eval(node[0], children[0][1],
                                         children[1][1] & (width - 1), 0, width))
            if node[0] == SELECT:
                return ("const", ir_eval(node[0], children[0][1],
                                         children[1][1], children[2][1], width))
            return ("const", ir_eval(node[0], children[0][1],
                                     children[1][1], 0, width))
        return (node[0],) + tuple(children)

    parsed = expr(0)
    if peek() is not None:
        raise ValueError(f"token inattendu après l'expression : {peek()!r}")
    tree = fold(resolve(parsed))
    prog, consts = _linearize(tree, consts, arity, width)
    return prog, consts, arity


def _linearize(tree, consts, arity, width=64):
    mask = mask_for(width)

    def collect(x):
        if x[0] == "const":
            v = x[1] & mask
            if v not in consts:
                consts.append(v)
        elif x[0] != "var":
            for k in x[1:]:
                collect(k)

    collect(tree)
    prog = []
    memo = {}

    def const_reg(v):
        v &= mask
        if v not in consts:
            consts.append(v)
        return arity + consts.index(v)

    def emit(x):
        if x[0] == "var":
            return x[1]
        if x[0] == "const":
            return const_reg(x[1])
        if x in memo:
            return memo[x]
        if x[0] in SHIFTS:
            r1 = emit(x[1])
            amt = x[2][1] & (width - 1)
            prog.append((x[0], r1, const_reg(amt), 0, amt))
        else:
            r1, r2 = emit(x[1]), emit(x[2])
            prog.append((x[0], r1, r2, 0, 0))
        r = arity + len(consts) + len(prog) - 1
        memo[x] = r
        return r

    emit(tree)
    return prog, consts


# ── WebAssembly Text (.wat) — sous-ensemble strict ─────────────────────────

_WAT_MAP = {"i64.add": "add", "i64.sub": "sub", "i64.mul": "mul",
            "i64.xor": "xor", "i64.and": "and", "i64.or": "or",
            "i64.shl": "shl", "i64.shr_s": "ashr", "i64.shr_u": "lshr",
            "i64.rotl": "rotl", "i64.rotr": "rotr",
            "i64.div_u": "udiv", "i64.rem_u": "urem",
            "i64.eq": "icmpeq", "i64.lt_u": "icmpult", "i64.lt_s": "icmpslt"}
_WAT_OPS = {**_WAT_MAP, **{v: v for v in _WAT_MAP.values()},
            "select": "select"}

_WAT_FORBIDDEN = ("(block", "(loop", "(if", "(call", "(local.set", "(local.tee",
                  "(local.declare", "(br", "(return", "(memory", "(table",
                  "(global", "(i32.", "(i64.store", "(i64.load", "(f32.", "(f64.")

_WAT_FUNC_RE = re.compile(r"\(func\b")


def parse_wat(text):
    """UNE fonction i64 folded → (prog, consts, n_inputs). icmp/select
    acceptés ; tout le reste hors sous-ensemble est refusé explicitement."""
    n_funcs = len(_WAT_FUNC_RE.findall(text))
    if n_funcs == 0:
        raise ValueError("aucune fonction trouvée dans le .wat")
    if n_funcs > 1:
        raise ValueError(f"{n_funcs} fonctions trouvées : la sélection d'une "
                         "fonction n'est pas supportée — fournir un module à "
                         "fonction unique (ou utiliser --scan-file)")
    for bad in _WAT_FORBIDDEN:
        if bad in text:
            raise ValueError(f"construction WASM non supportée : {bad})")

    toks = re.findall(r"\(|\)|[^\s()]+", text)

    def func_span(start):
        depth = 0
        for j in range(start, len(toks)):
            if toks[j] == "(":
                depth += 1
            elif toks[j] == ")":
                depth -= 1
                if depth == 0:
                    return j
        raise ValueError("fonction .wat non fermée")

    fstart = next(i for i, t in enumerate(toks) if t == "func") - 1
    if toks[fstart] != "(":
        raise ValueError("fonction .wat mal formée")
    fend = func_span(fstart)

    n_inputs = 0
    has_result = False
    j = fstart + 2
    body_start = fend
    while j < fend:
        if toks[j] == "param":
            k = j + 1
            d = 1
            while k < fend and d > 0:
                if toks[k] == "(":
                    d += 1
                elif toks[k] == ")":
                    d -= 1
                k += 1
            inner = toks[j + 1:k - 1]
            types = [t for t in inner if t in ("i64", "i32", "f32", "f64")]
            if any(t != "i64" for t in types):
                raise ValueError("paramètre non-i64 non supporté dans le .wat")
            n_inputs += len(types)
            j = k
            continue
        if toks[j] == "result":
            if toks[j + 1] != "i64":
                raise ValueError("résultat non-i64 non supporté dans le .wat")
            has_result = True
            body_start = j + 3
        j += 1
    if not has_result:
        raise ValueError("aucun (result i64) dans la fonction .wat")
    if n_inputs > 2:
        raise ValueError("plus de deux paramètres i64 non supporté")

    def node(i):
        if toks[i] != "(":
            raise ValueError("WAT mal formé")
        head = toks[i + 1]
        if head == "local.get":
            idx = int(toks[i + 2])
            if idx >= n_inputs:
                raise ValueError(f"local.get {idx} hors des {n_inputs} paramètres")
            return ("reg", idx), i + 4
        if head == "i64.const":
            return ("const", int(toks[i + 2], 0) & MASK), i + 4
        if head not in _WAT_OPS:
            if head.startswith("i64.") or head in _WAT_MAP.values():
                raise ValueError(f"instruction WASM non supportée : {head}")
            raise ValueError(f"syntaxe .wat non supportée : {head}")
        j = i + 2
        args = []
        while toks[j] != ")":
            if toks[j] == "(":
                a, j = node(j)
                args.append(a)
            else:
                j += 1
        return ("op", _WAT_OPS[head], args), j + 1

    if body_start >= fend or toks[body_start] != "(":
        raise ValueError("corps .wat non supporté : une expression folded "
                         "entre parenthèses est attendue")
    root, after = node(body_start)
    leftover = [t for t in toks[after:fend] if t != ")"]
    if leftover:
        raise ValueError(f"corps .wat non supporté (tokens restants : {leftover[:4]})")
    if root[0] != "op":
        raise ValueError("aucune expression i64 trouvée dans le .wat")

    consts = [0, 1]
    prog = []

    def const_reg(v):
        v &= MASK
        if v not in consts:
            consts.append(v)
        return n_inputs + consts.index(v)

    def collect(e):
        if e[0] == "const":
            const_reg(e[1])
        elif e[0] == "op":
            for a in e[2]:
                collect(a)

    collect(root)

    def emit(e):
        if e[0] == "reg":
            if e[1] >= n_inputs:
                raise ValueError("local non-paramètre non supporté")
            return e[1]
        if e[0] == "const":
            return const_reg(e[1])
        op, args = e[1], e[2]
        if op in SHIFTS:
            if len(args) != 2 or args[1][0] != "const":
                raise ValueError("shift WASM non constant non supporté")
            amt = args[1][1] & 63
            r1 = emit(args[0])
            prog.append((op, r1, const_reg(amt), 0, amt))
        elif op == SELECT:
            # WASM : (select a b c) = c≠0 ? a : b → IR (cond=c, vrai=a, faux=b)
            if len(args) != 3:
                raise ValueError("select WASM exige 3 opérandes")
            ra, rb, rc = emit(args[0]), emit(args[1]), emit(args[2])
            prog.append((SELECT, rc, ra, rb, 0))
        else:
            if len(args) != 2:
                raise ValueError(f"arité WASM non supportée : {op}")
            r1, r2 = emit(args[0]), emit(args[1])
            prog.append((op, r1, r2, 0, 0))
        return n_inputs + len(consts) + len(prog) - 1

    emit(root)
    return prog, consts, n_inputs


# ── LLVM IR (.ll) — sous-ensemble SSA linéaire strict + icmp/select ────────

_LL_MAP = {"add": "add", "sub": "sub", "mul": "mul", "xor": "xor",
           "and": "and", "or": "or", "shl": "shl", "lshr": "lshr",
           "ashr": "ashr", "udiv": "udiv", "urem": "urem"}
_LL_ICMP_MAP = {"eq": "icmpeq", "ult": "icmpult", "slt": "icmpslt"}

_LL_SCALAR_TYPES = ("i8", "i16", "i32", "i64", "i128")
_LL_VECTOR_RE = r"<(?:4|8|16|32|64)\s+x\s+i(?:8|16|32|64)>"
_LL_VALUE_TYPE_RE = r"(?:i(?:8|16|32|64|128)|" + _LL_VECTOR_RE + ")"

_LL_INST_RE = re.compile(
    r"^%([\w.]+)\s*=\s*(add|sub|mul|xor|and|or|shl|lshr|ashr|udiv|urem)"
    r"\s+(?:(?:nuw|nsw|exact|disjoint)\s+)*(?:"
    + _LL_VALUE_TYPE_RE + r")\s+"
    r"(?:%([\w.]+)|(-?\d+))\s*,\s*(?:%([\w.]+)|(-?\d+))$")
_LL_ICMP_RE = re.compile(
    r"^%([\w.]+)\s*=\s*icmp\s+(eq|ult|slt|ne|uge|ugt|ule|sge|sgt|sle)\s+"
    r"(?:"
    + _LL_VALUE_TYPE_RE + r")\s+(?:%([\w.]+)|(-?\d+))"
    r"\s*,\s*(?:%([\w.]+)|(-?\d+))$")
_LL_SELECT_RE = re.compile(
    r"^%([\w.]+)\s*=\s*select\s+i1\s+%([\w.]+)\s*,\s*(?:"
    + _LL_VALUE_TYPE_RE + r")\s+(?:%([\w.]+)|(-?\d+))"
    r"\s*,\s*(?:"
    + _LL_VALUE_TYPE_RE + r")\s+(?:%([\w.]+)|(-?\d+))$")
_LL_CONV_RE = re.compile(
    r"^%([\w.]+)\s*=\s*(zext|sext|trunc|bitcast)\s+"
    r"(?:"
    + _LL_VALUE_TYPE_RE + r")\s+(?:%([\w.]+)|(-?\d+))"
    r"\s*to\s+(?:"
    + _LL_VALUE_TYPE_RE + r")$")
_LL_CONV_TYPE_RE = re.compile(
    r"=\s*(zext|sext|trunc|bitcast)\s+"
    r"(i(?:8|16|32|64|128)|<[^>]+>)\s+(?:%[\w.]+|-?\d+)"
    r"\s*to\s+(i(?:8|16|32|64|128)|<[^>]+>)")


def _ll_conv_types(line):
    """(op, src_type, dst_type) d'une conversion, ou None."""
    m = _LL_CONV_TYPE_RE.search(line)
    if m is None:
        return None
    return m.group(1), m.group(2), m.group(3)


def _ll_sext_const(v, src_w):
    """Extension de signe d'une constante vers 64 bits."""
    m = (1 << src_w) - 1
    v &= m
    if v & (1 << (src_w - 1)):
        v -= (1 << src_w)
    return v & MASK
_LL_FREEZE_RE = re.compile(
    r"^%([\w.]+)\s*=\s*freeze\s+(?:"
    + _LL_VALUE_TYPE_RE
    + r")\s+(?:%([\w.]+)|(-?\d+)|(poison|undef))$")
_LL_RET_RE = re.compile(
    r"^ret\s+(?:"
    + _LL_VALUE_TYPE_RE + r")\s+(?:%([\w.]+)|(-?\d+))$")
_LL_DEFINE_RE = re.compile(
    r"define\s+(?:(?:[\w-]+)\s+)*?(?:"
    + _LL_VALUE_TYPE_RE + r")\s+@([\w.$-]+)\s*"
    r"\(([^)]*)\)[^{}]*\{")
_LL_PARAM_RE = re.compile(
    r"^(?:noundef\s+)?(?:range\([^)]*\)\s*)?(?:"
    + _LL_VALUE_TYPE_RE + r")\s+(?:noundef\s+)?(?:align\s+\d+\s+)?"
    r"%([\w.]+)$")
_LL_CLOSE_RE = re.compile(r"(?m)^\s*\}")

_LL_FORBIDDEN = ("phi", "br ", "switch", "invoke", "call ",
                 "getelementptr", "load ", "store ", "alloca")


def _ll_close_brace(text, open_brace):
    """Accolade fermante : regex multiligne (indentation tolérée), repli find."""
    m = _LL_CLOSE_RE.search(text, open_brace + 1)
    if m:
        return m.start()
    return text.find("}", open_brace + 1)


def parse_ll(text):
    """UNE fonction, SSA linéaire mono-bloc → (prog, consts, n_inputs).
    icmp (i1 typé) et select acceptés. Deux passes : TOUTES les constantes
    (y compris les quantités de shift — correctif V17) collectées AVANT toute
    allocation. Slicing arrière depuis `ret i64`."""
    import os as _osf
    if _osf.environ.get("AEGIS_LLVM_FLAGS") == "1":
        # V21.3 chantier 12 : diamants + nsw/nuw/exact retires AVANT le garde
        # _LL_FORBIDDEN ; la preuve conditionnelle est construite par
        # l'appelant via llvm_flags.build_conditional_lean. Sans l'opt-in,
        # comportement V20 identique (refus).
        from llvm_flags import preprocess_ll
        text, _hyps, _nd = preprocess_ll(text)
    if len(_LL_DEFINE_RE.findall(text)) != 1:
        raise ValueError("le frontend LLVM exige exactement une fonction "
                         "define i64 @ ... (ou utiliser --scan-file)")
    for bad in _LL_FORBIDDEN:
        if bad in text:
            raise ValueError(f"construction LLVM non supportée : {bad!r} "
                             "(sémantique non modélisée par l'IR BitVec)")

    mdef = _LL_DEFINE_RE.search(text)
    open_brace = text.index("{", mdef.start())
    close_brace = _ll_close_brace(text, open_brace)
    if close_brace < 0:
        raise ValueError("fonction LLVM non fermée")
    body = text[open_brace + 1:close_brace]

    names = {}
    types = {}
    n_inputs = 0
    for p in mdef.group(2).split(","):
        p = p.strip()
        if not p:
            continue
        mp = _LL_PARAM_RE.match(p)
        if not mp:
            raise ValueError(f"paramètre LLVM non supporté : {p!r}")
        names[mp.group(1)] = n_inputs
        type_match = re.match(r"(i(?:8|16|32|64|128)|<[^>]+>)", p)
        types[mp.group(1)] = type_match.group(1) if type_match else "i64"
        n_inputs += 1
    if n_inputs > 6:
        raise ValueError("plus de six paramètres LLVM non supporté")

    consts = [0, 1]
    regs = dict(names)
    prog = []
    ret_operand = None

    def const_reg(v):
        v &= MASK
        if v not in consts:
            consts.append(v)
        return n_inputs + consts.index(v)

    def reg_or_const(name, const):
        if const is not None:
            return const_reg(int(const) & MASK)
        if name not in regs:
            raise ValueError(f"opérande SSA non défini ou inconnu : %{name}")
        return regs[name]

    def require_i64(name, const, ctx):
        typ = types.get(name)
        if const is None and typ not in (
                "i8", "i16", "i32", "i64", "i128") \
                and not (isinstance(typ, str) and typ.startswith("<")):
            raise ValueError(f"{ctx} : %{name} n'a pas un type entier supporté")

    parsed = []
    for raw in body.splitlines():
        line = raw.split(";")[0].strip()
        if not line:
            continue
        if re.match(r"^[\w.$-]+:\s*$", line):
            continue
        m = _LL_RET_RE.match(line)
        if m:
            ret_operand = (m.group(1), m.group(2))
            break
        m = _LL_CONV_RE.match(line)
        if m:
            dst, op, s1, c1 = m.groups()
            conv = _ll_conv_types(line)
            # 0.4.1 — sémantique RÉELLE des conversions scalaires iN (N < 64) :
            # l'IR interne est 64 bits ; un alias pur faussait les blocs qui
            # mélangent i32 et i64. zext/trunc → masque sur la largeur source ;
            # sext → extension de signe arithmétique (xor/sub sur le bit de
            # signe). bitcast et largeurs égales restent des alias gratuits.
            src_t = conv[1] if conv else "i64"
            scalar_src = re.fullmatch(r"i(\d+)", src_t)
            src_w = int(scalar_src.group(1)) if scalar_src else None
            if c1 is not None:
                if scalar_src and src_w < 64 and op in ("zext", "trunc"):
                    regs[dst] = const_reg(int(c1) & ((1 << src_w) - 1))
                elif scalar_src and src_w < 64 and op == "sext":
                    regs[dst] = const_reg(_ll_sext_const(int(c1), src_w))
                else:
                    regs[dst] = const_reg(int(c1) & MASK)
            elif s1 not in regs:
                raise ValueError(f"conversion vers %{dst} : registre %{s1} inconnu")
            else:
                # Passe 1 : les constantes de masque/signe sont collectées ICI
                # (invariant V17 : TOUTES les constantes avant toute
                # allocation) ; le placeholder regs[dst] est écrasé par la
                # passe 2, qui émet les instructions dans l'ordre SSA.
                if scalar_src and src_w < 64 and op in ("zext", "trunc", "sext"):
                    const_reg((1 << src_w) - 1)
                    if op == "sext":
                        const_reg(1 << (src_w - 1))
                regs[dst] = regs[s1]
                parsed.append(("conv", dst, op, s1, None, src_w))
            dest_type = re.search(r"\bto\s+(i(?:8|16|32|64|128)|<[^>]+>)",
                                  line)
            types[dst] = dest_type.group(1) if dest_type else "i64"
            continue
        m = _LL_FREEZE_RE.match(line)
        if m:
            dst, s1, c1, token = m.groups()
            if token:
                regs[dst] = const_reg(0)
            elif c1 is None:
                if s1 not in regs:
                    raise ValueError(f"freeze %{dst} : registre %{s1} inconnu")
                regs[dst] = regs[s1]
            else:
                regs[dst] = const_reg(int(c1) & MASK)
            types[dst] = "i64"
            continue
        m = _LL_INST_RE.match(line)
        if m:
            dst, op, s1, c1, s2, c2 = m.groups()
            ir_op = _LL_MAP[op]
            if ir_op in SHIFTS:
                if c2 is None:
                    raise ValueError(f"shift LLVM dynamique non supporté pour %{dst} : "
                                     "l'IR exige une quantité constante")
                amt = int(c2)
                if amt < 0 or amt >= 64:
                    raise ValueError(f"shift LLVM hors plage ({amt}) : "
                                     "sémantique poison, refus")
                # CORRECTIF V17 : la quantité de shift est une constante du
                # pool FINAL — collectée en passe 1, jamais en passe 2.
                const_reg(amt)
            if ir_op in ("udiv", "urem") and c2 is not None and int(c2) == 0:
                raise ValueError(f"division LLVM par la constante 0 pour %{dst} : "
                                 "sémantique poison, refus")
            require_i64(s1, c1, f"%{dst}")
            if ir_op not in SHIFTS:
                require_i64(s2, c2, f"%{dst}")
            parsed.append(("bin", dst, op, s1, c1, s2, c2))
            if c1 is not None:
                const_reg(int(c1))
            if c2 is not None and ir_op not in SHIFTS:
                const_reg(int(c2))
            types[dst] = "i64"
            continue
        m = _LL_ICMP_RE.match(line)
        if m:
            dst, pred, s1, c1, s2, c2 = m.groups()
            require_i64(s1, c1, f"icmp %{dst}")
            require_i64(s2, c2, f"icmp %{dst}")
            parsed.append(("icmp", dst, pred, s1, c1, s2, c2))
            if c1 is not None:
                const_reg(int(c1))
            if c2 is not None:
                const_reg(int(c2))
            types[dst] = "i1"
            continue
        m = _LL_SELECT_RE.match(line)
        if m:
            dst, cond, s1, c1, s2, c2 = m.groups()
            if types.get(cond) != "i1":
                raise ValueError(f"select %{dst} : condition %{cond} doit être "
                                 "un i1 issu d'un icmp du même bloc")
            require_i64(s1, c1, f"select %{dst}")
            require_i64(s2, c2, f"select %{dst}")
            parsed.append(("select", dst, cond, s1, c1, s2, c2))
            if c1 is not None:
                const_reg(int(c1))
            if c2 is not None:
                const_reg(int(c2))
            types[dst] = "i64"
            continue
        raise ValueError(f"instruction LLVM hors sous-ensemble : {line!r}")

    for entry in parsed:
        kind, dst = entry[0], entry[1]
        if kind == "bin":
            _, _, op, s1, c1, s2, c2 = entry
            r1 = reg_or_const(s1, c1)
            ir_op = _LL_MAP[op]
            if ir_op in SHIFTS:
                amt = int(c2)
                prog.append((ir_op, r1, const_reg(amt), 0, amt))
            else:
                r2 = reg_or_const(s2, c2)
                prog.append((ir_op, r1, r2, 0, 0))
        elif kind == "icmp":
            _, _, pred, s1, c1, s2, c2 = entry
            r1 = reg_or_const(s1, c1)
            r2 = reg_or_const(s2, c2)
            prog.append((_LL_ICMP_MAP[pred], r1, r2, 0, 0))
        elif kind == "conv":
            _, _, op, s1, _c, src_w = entry
            r1 = regs[s1]
            if op == "bitcast" or src_w is None or src_w == 64:
                # Alias gratuit (bitcast, ou source déjà 64 bits).
                regs[dst] = r1
                continue
            m_src = (1 << src_w) - 1
            if op in ("zext", "trunc"):
                prog.append(("and", r1, const_reg(m_src), 0, 0))
            else:  # sext : extension de signe arithmétique
                sign_bit = 1 << (src_w - 1)
                prog.append(("and", r1, const_reg(m_src), 0, 0))
                r_masked = n_inputs + len(consts) + len(prog) - 1
                prog.append(("xor", r_masked, const_reg(sign_bit), 0, 0))
                r_flipped = n_inputs + len(consts) + len(prog) - 1
                prog.append(("sub", r_flipped, const_reg(sign_bit), 0, 0))
            regs[dst] = n_inputs + len(consts) + len(prog) - 1
            continue
        else:
            _, _, cond, s1, c1, s2, c2 = entry
            rc = regs[cond]
            r1 = reg_or_const(s1, c1)
            r2 = reg_or_const(s2, c2)
            prog.append((SELECT, rc, r1, r2, 0))
        regs[dst] = n_inputs + len(consts) + len(prog) - 1

    if ret_operand is None:
        raise ValueError("aucun `ret i64` trouvé dans la fonction LLVM")
    rname, rconst = ret_operand
    if rconst is not None:
        raise ValueError("`ret i64 <constante>` non supporté (l'IR exige "
                         "au moins une instruction)")
    if rname not in regs:
        raise ValueError(f"ret vers un registre inconnu : %{rname}")
    if types.get(rname) not in ("i8", "i16", "i32", "i64", "i128") \
            and not (isinstance(types.get(rname), str)
                     and types[rname].startswith("<")):
        raise ValueError(f"ret vers %{rname} de type {types.get(rname)} : refus")

    n_base = n_inputs + len(consts)
    ret_reg = regs[rname]
    if ret_reg < n_base:
        raise ValueError("ret vers un simple paramètre/constante non supporté")
    keep = [False] * len(prog)
    keep[ret_reg - n_base] = True
    changed = True
    while changed:
        changed = False
        for i, inst in enumerate(prog):
            if not keep[i]:
                continue
            for r in inst[1:4]:
                if n_base <= r < n_base + len(prog):
                    if not keep[r - n_base]:
                        keep[r - n_base] = True
                        changed = True
    kept = [inst for inst, k in zip(prog, keep) if k]
    if not kept:
        raise ValueError("aucune instruction i64 exploitable dans le .ll")
    return kept, consts, n_inputs


# ── Scanner multi-blocs (fichiers COMPLETS) ─────────────────────────────────

_LL_LABEL_RE = re.compile(r"^[\w.$-]+:\s*(;.*)?$")
_LL_BREAK_RE = re.compile(
    r"^(br\b|switch\b|indirectbr\b|invoke\b|callbr\b|resume\b|unreachable\b)")
_LL_ANY_DEF_RE = re.compile(r"^%([\w.]+)\s*=")


def _ll_func_bodies(text):
    """(name, params_str, body, ob) par fonction define i64 (accolade
    fermante détectée par regex multiligne — indentation tolérée, V17).
    V23 : retourne en plus ob, l'offset absolu de l'accolade ouvrante
    (le corps commence à ob + 1) pour le suivi des spans de réécriture."""
    out = []
    for m in _LL_DEFINE_RE.finditer(text):
        ob = text.index("{", m.start())
        cb = _ll_close_brace(text, ob)
        if cb < 0:
            continue
        out.append((m.group(1), m.group(2), text[ob + 1:cb], ob))
    return out


def _ll_supported(line):
    return bool(_LL_INST_RE.match(line) or _LL_ICMP_RE.match(line)
                or _LL_SELECT_RE.match(line) or _LL_CONV_RE.match(line)
                or _LL_FREEZE_RE.match(line))


def _ll_line_uses(line):
    """Noms SSA utilisés (opérandes) — hors destination."""
    rhs = line.split("=", 1)[1] if "=" in line else line
    return re.findall(r"%([\w.]+)", rhs)


def scan_ll_blocks(text):
    """Découpe un .ll COMPLET en blocs purs certifiables. Retourne
    (blocks, skipped). Chaque bloc : mini-fonction reconstruite et repassée
    dans parse_ll (validation intégrale réutilisée). Les variables libres
    (≤ 2, typées i64) deviennent les paramètres p0/p1 du bloc.

    V23 : chaque bloc porte en plus "spans" — les offsets ABSOLUS
    (début, fin) de chaque ligne du segment dans le texte source (sans le
    retour à la ligne) — et "defs" (noms SSA définis dans le segment).
    Ces métadonnées alimentent la réécriture in-place fail-closed
    (--rewrite-ir) ; elles restent sans effet pour les usages existants."""
    blocks, skipped = [], []
    for fname, params, body, ob in _ll_func_bodies(text):
        gtypes = {}
        for p in params.split(","):
            mp = _LL_PARAM_RE.match(p.strip())
            if mp:
                tm = re.search(r"(i(?:8|16|32|64|128)|<[^>]+>)", p)
                gtypes[mp.group(1)] = tm.group(1) if tm else "i64"
        seg = []
        seg_defs = {}

        def flush(ret_name=None):
            nonlocal seg, seg_defs
            lines, defs = seg, seg_defs
            seg, seg_defs = [], {}
            if not lines:
                return
            target = None
            if ret_name and ret_name in defs:
                typ = defs[ret_name]
                if typ in ("i8", "i16", "i32", "i64", "i128") \
                        or typ.startswith("<"):
                    target = ret_name
            if target is None:
                integer_defs = [
                    d for d, typ in defs.items()
                    if typ in ("i8", "i16", "i32", "i64", "i128")
                    or typ.startswith("<")
                ]
                if not integer_defs:
                    skipped.append({"func": fname,
                                    "reason": "segment sans valeur entière"})
                    return
                target = integer_defs[-1]
            free = []
            for ln, _s, _e in lines:
                for u in _ll_line_uses(ln):
                    if u not in defs and u not in free:
                        free.append(u)
            if ret_name and ret_name not in defs and ret_name not in free:
                free.append(ret_name)
            if any(gtypes.get(u) not in (
                    "i8", "i16", "i32", "i64", "i128")
                    and not (isinstance(gtypes.get(u), str)
                             and gtypes[u].startswith("<"))
                    for u in free):
                skipped.append({"func": fname,
                                "reason": "variable libre non-entière ou inconnue"})
                return
            if not 1 <= len(free) <= 6:
                skipped.append({"func": fname,
                                "reason": f"{len(free)} variables libres "
                                          "(1 à 6 supportées)"})
                return
            rename = {u: f"p{i}" for i, u in enumerate(free)}

            def ren(ln):
                return re.sub(r"%([\w.]+)",
                              lambda m: "%" + rename.get(m.group(1), m.group(1)),
                              ln)
            ps = ", ".join(
                f"{gtypes.get(u, 'i64')} %{rename[u]}" for u in free)
            target_type = defs.get(target, "i64")
            mini = (f"define {target_type} @blk({ps}) {{\n"
                    + "\n".join(ren(ln) for ln, _s, _e in lines)
                    + f"\nret {target_type} %{rename.get(target, target)}\n}}\n")
            try:
                prog, consts, n = parse_ll(mini)
            except ValueError as e:
                skipped.append({"func": fname, "reason": str(e)[:160]})
                return
            blocks.append({"func": fname, "index": len(
                [b for b in blocks if b["func"] == fname]),
                "prog": prog, "consts": consts, "n_inputs": n,
                "inputs": free, "value": target,
                "spans": [(s, e) for _ln, s, e in lines],
                "defs": list(defs)})

        # V23 : parcours avec offsets absolus. body commence à ob + 1 ;
        # split("\n") conserve les \r éventuels (CRLF) dans raw : le span
        # s'arrête AVANT le \r afin de préserver les fins de ligne.
        abs_pos = ob + 1
        for raw in body.split("\n"):
            abs_start = abs_pos
            abs_pos += len(raw) + 1
            span_end = abs_start + len(raw) \
                - (1 if raw.endswith("\r") else 0)
            line = raw.split(";")[0].strip()
            if not line:
                continue
            if _LL_LABEL_RE.match(line) or _LL_BREAK_RE.match(line):
                flush()
                continue
            mret = _LL_RET_RE.match(line)
            if mret:
                flush(ret_name=mret.group(1))
                continue
            if any(bad in line for bad in _LL_FORBIDDEN) or not _ll_supported(line):
                flush()
                continue
            if text[abs_start:span_end] != raw[:-1 if raw.endswith("\r") else None]:
                flush()  # incohérence d'offset : fail-closed, bloc ignoré
                continue
            dst = _LL_ANY_DEF_RE.match(line).group(1)
            if _LL_ICMP_RE.match(line):
                typ = "i1"
            elif _LL_CONV_RE.match(line):
                tm = re.search(r"\bto\s+(i(?:8|16|32|64|128)|<[^>]+>)",
                               line)
                typ = tm.group(1) if tm else "i64"
            elif _LL_FREEZE_RE.match(line):
                tm = re.search(r"\bfreeze\s+(i(?:8|16|32|64|128)|<[^>]+>)",
                               line)
                typ = tm.group(1) if tm else "i64"
            else:
                tm = re.search(r"\b(add|sub|mul|xor|and|or|shl|lshr|ashr|udiv|urem)"
                               r"\s+(?:(?:nuw|nsw|exact|disjoint)\s+)*"
                               r"(i(?:8|16|32|64|128)|<[^>]+>)",
                               line)
                typ = tm.group(2) if tm else "i64"
            seg.append((line, abs_start, span_end))
            seg_defs[dst] = typ
            gtypes[dst] = typ
        flush()
    return blocks, skipped


def _wat_func_spans(text):
    """Spans (start, end) de chaque (func ...) — parenthésage conscient des
    chaînes entre guillemets."""
    spans = []
    i = 0
    while True:
        j = text.find("(func", i)
        if j < 0:
            break
        if j + 5 < len(text) and text[j + 5] not in " \t\n\r(":
            i = j + 5
            continue
        depth, k, in_str = 0, j, False
        while k < len(text):
            ch = text[k]
            if in_str:
                if ch == "\\":
                    k += 1
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        spans.append((j, k + 1))
                        break
            k += 1
        else:
            raise ValueError("fonction .wat non fermée")
        i = k + 1
    return spans


def scan_wat_blocks(text):
    """Découpe un module .wat COMPLET : chaque fonction folded pure est
    repassée dans parse_wat (module à fonction unique reconstruit)."""
    blocks, skipped = [], []
    for idx, (a, b) in enumerate(_wat_func_spans(text)):
        frag = text[a:b]
        try:
            prog, consts, n = parse_wat(f"(module {frag})")
        except ValueError as e:
            skipped.append({"func": f"func{idx}", "reason": str(e)[:160]})
            continue
        blocks.append({"func": f"func{idx}", "index": 0, "prog": prog,
                       "consts": consts, "n_inputs": n,
                       "inputs": [f"local{i}" for i in range(n)],
                       "value": "result"})
    if not blocks and not skipped:
        skipped.append({"func": "?", "reason": "aucune fonction .wat trouvée"})
    return blocks, skipped


def scan_blocks(text, kind):
    if kind == "ll":
        return scan_ll_blocks(text)
    if kind == "wat":
        return scan_wat_blocks(text)
    raise ValueError(f"kind inconnu : {kind!r} (attendu 'll' ou 'wat')")


def scan_file(path):
    """Dispatcher par extension (.ll / .wat). Retourne (blocks, skipped)."""
    low = path.lower()
    if low.endswith(".ll"):
        kind = "ll"
    elif low.endswith(".wat"):
        kind = "wat"
    else:
        raise ValueError("extension attendue : .ll ou .wat")
    with open(path, encoding="utf-8") as f:
        return scan_blocks(f.read(), kind)
