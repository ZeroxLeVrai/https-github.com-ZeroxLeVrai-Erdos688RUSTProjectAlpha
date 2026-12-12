"""Aegis-bv — export C99 et Rust d'un programme IR prouvé.

CONTRAT FAIL-CLOSED : aucune ligne de code n'est produite si le statut n'est
pas exactement "PROVED". Un candidat non prouvé ("CANDIDATE"), une entrée de
cache non rejouée ("CACHED") ou un échec ("FAILED") lèvent EmitRefused ; aucun
fichier n'est créé ni tronqué.

Sémantique : miroir exact de ir.ir_eval / ir.shift_amt.
  - décalages : montant = consts[r2 - n_inputs] & (width - 1), garde r2 constant ;
  - ashr : formule portable (lshr | masque de signe), comme LeanConfig(use_sshr=False) ;
  - rotations : garde explicite du montant nul (évite x >> width, indéfini en C) ;
  - largeur 8/16 : casts explicites pour annuler la promotion entière de C ;
  - SIMD (vadd32/vsub32/vxor128/vshl32/vpshufb) : REFUSÉ.

NOTE C99 : `unsigned __int128` n'est PAS du C99 standard (extension GCC/Clang).
L'émission en largeur 128 est gardée par __SIZEOF_INT128__ ; 8/16/32/64 = C99 strict.

Ce module ne prouve rien : il traduit un programme DÉJÀ prouvé par Lean.
"""

import hashlib
import os
import tempfile

SCALAR_WIDTHS = (8, 16, 32, 64, 128)
SIMD_OPS = ("vadd32", "vsub32", "vxor128", "vshl32", "vpshufb")
SHIFTS = ("shl", "ashr", "lshr", "rotl", "rotr")
BINOPS = ("add", "sub", "mul", "xor", "and", "or")
ICMPS = ("icmpeq", "icmpult", "icmpslt")
SELECT = "select"
UDIV_OPS = ("udiv", "urem", "mulhu")
ALLOWED = BINOPS + UDIV_OPS + SHIFTS + ICMPS + ("select",)

_CTYPE = {8: "uint8_t", 16: "uint16_t", 32: "uint32_t", 64: "uint64_t"}
_RTYPE = {8: "u8", 16: "u16", 32: "u32", 64: "u64", 128: "u128"}
_RSIGN = {8: "i8", 16: "i16", 32: "i32", 64: "i64", 128: "i128"}


class EmitRefused(Exception):
    """Refus fail-closed : programme non prouvé, ou hors sous-ensemble scalaire."""


def _check(res, width, n_inputs):
    if not isinstance(res, dict):
        raise EmitRefused("résultat invalide (dict attendu)")
    status = res.get("status")
    if status != "PROVED":
        raise EmitRefused(
            f"export refusé : statut {status!r} != 'PROVED' "
            "(aucun code ne peut être émis sans preuve Lean)")
    if res.get("hypotheses"):
        raise EmitRefused("preuve conditionnelle (nsw/nuw/exact) : "
                          "export inconditionnel refusé")
    prog = res.get("prog")
    consts = res.get("consts")
    if not prog or consts is None:
        raise EmitRefused("export refusé : programme ou constantes absents")
    if width not in SCALAR_WIDTHS:
        raise EmitRefused(f"largeur non supportée : {width}")
    from ir import input_names
    try:
        input_names(n_inputs)
    except ValueError:
        raise EmitRefused(f"arité non supportée : {n_inputs} (1..6)")
    n_base = n_inputs + len(consts)
    for k, inst in enumerate(prog):
        op = inst[0]
        if op in SIMD_OPS:
            raise EmitRefused(f"export refusé : opération SIMD {op!r}")
        if op not in ALLOWED:
            raise EmitRefused(f"export refusé : opération inconnue {op!r}")
        dest = n_base + k
        for r in (inst[1], inst[2], inst[3]):
            if not (0 <= r < dest):
                raise EmitRefused(
                    f"export refusé : registre {r} non SSA à l'instruction {k}")
        if op in SHIFTS:
            idx = inst[2] - n_inputs
            if not (0 <= idx < len(consts)):
                raise EmitRefused(
                    f"export refusé : montant de shift non constant (r2={inst[2]})")
    return n_base


def _amount(inst, consts, n_inputs, width):
    return consts[inst[2] - n_inputs] & (width - 1)


def _const_uses(prog, consts, n_inputs):
    """Indices de constantes référencées comme VALEURS (pas comme montant de
    shift : celui-ci est inliné littéral). Seules ces constantes sont émises,
    sinon le code généré contient des variables inutilisées."""
    used = set()
    n_base = n_inputs + len(consts)
    for inst in prog:
        op = inst[0]
        if op in SHIFTS:
            operands = (inst[1],)
        elif op == SELECT:
            operands = (inst[1], inst[2], inst[3])
        else:
            operands = (inst[1], inst[2])
        for r in operands:
            if n_inputs <= r < n_base:
                used.add(r - n_inputs)
    return used


def _header(res, width, lang):
    lean = res.get("lean") or ""
    sha = hashlib.sha256(lean.encode("utf-8")).hexdigest()
    lines = [
        "Aegis-bv 0.4.1 — code généré depuis un programme IR prouvé Lean 4.",
        "STATUT : PROVED (bv_decide + audit d'axiomes en liste blanche).",
        f"Coût : {res.get('spec_cost')} -> {res.get('cost')}    "
        f"Latence abstraite : {res.get('spec_latency')} -> {res.get('latency')}",
        f"Largeur : {width} bits    SHA-256 du certificat : {sha}",
        "La preuve porte sur l'IR ; cette traduction en est un miroir sémantique.",
        "MINIMALITÉ NON ÉTABLIE : recherche bornée par budgets et timeouts.",
    ]
    if lang == "c":
        return "\n".join("/* " + s + " */" for s in lines)
    return "\n".join("// " + s for s in lines)


def emit_c(res, n_inputs, name="aegis_opt", width=64):
    """Source C d'une fonction autonome. Lève EmitRefused si non PROVED."""
    _check(res, width, n_inputs)
    prog, consts = res["prog"], res["consts"]
    mask = (1 << width) - 1
    sign = 1 << (width - 1)
    if width == 128:
        T = "unsigned __int128"
        pre = ("#include <stdint.h>\n\n"
               "#ifndef __SIZEOF_INT128__\n"
               "#error \"largeur 128 : extension GCC/Clang requise (pas C99 strict)\"\n"
               "#endif\n")
        lit = lambda v: f"({T}){v}"
    else:
        T = _CTYPE[width]
        pre = "#include <stdint.h>\n"
        lit = lambda v: f"({T}){v}ULL"
    if width == 64 and any(i[0] == "mulhu" for i in prog):
        # Produit haut 64×64 → 64 portable C99 (produit 128 décomposé en
        # produits 32×32 ; extension __int128 NON requise).
        pre += (
            "\nstatic uint64_t aegis_mulhu64(uint64_t a, uint64_t b) {\n"
            "    uint64_t alo = (uint32_t)a, ahi = a >> 32;\n"
            "    uint64_t blo = (uint32_t)b, bhi = b >> 32;\n"
            "    uint64_t p00 = alo * blo, p01 = alo * bhi;\n"
            "    uint64_t p10 = ahi * blo, p11 = ahi * bhi;\n"
            "    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL)\n"
            "                 + (p10 & 0xFFFFFFFFULL);\n"
            "    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);\n"
            "}\n")
    from ir import input_names
    inames = input_names(n_inputs)
    args = ", ".join(f"{T} {n}" for n in inames)
    used = _const_uses(prog, consts, n_inputs)
    body = [f"    const {T} c{k} = {lit(consts[k] & mask)};" for k in sorted(used)]
    names = list(inames)
    names += [f"c{k}" for k in range(len(consts))]
    for k, inst in enumerate(prog):
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        a, b = names[r1], names[r2]
        v = f"t{k}"
        if op in SHIFTS:
            s = _amount(inst, consts, n_inputs, width)
            if s == 0:
                e = a
            elif op == "shl":
                e = f"({T})({a} << {s})"
            elif op == "lshr":
                e = f"({T})({a} >> {s})"
            elif op == "ashr":
                hi = (mask << (width - s)) & mask
                e = (f"({T})(({a} >> {s}) | "
                     f"(({a} >> {width - 1}) ? {lit(hi)} : {lit(0)}))")
            elif op == "rotl":
                e = f"({T})(({a} << {s}) | ({a} >> {width - s}))"
            else:
                e = f"({T})(({a} >> {s}) | ({a} << {width - s}))"
        elif op == "select":
            e = f"({a} != {lit(0)} ? {b} : {names[r3]})"
        elif op == "icmpeq":
            e = f"({T})({a} == {b} ? 1 : 0)"
        elif op == "icmpult":
            e = f"({T})({a} < {b} ? 1 : 0)"
        elif op == "icmpslt":
            e = (f"({T})(({T})({a} ^ {lit(sign)}) < "
                 f"({T})({b} ^ {lit(sign)}) ? 1 : 0)")
        elif op == "udiv":
            e = f"({T})({a} / {b})"
        elif op == "urem":
            e = f"({T})({a} % {b})"
        elif op == "mulhu":
            if width == 8:
                e = f"({T})(((uint16_t){a} * (uint16_t){b}) >> 8)"
            elif width == 16:
                e = f"({T})(((uint32_t){a} * (uint32_t){b}) >> 16)"
            elif width == 32:
                e = f"({T})(((uint64_t){a} * (uint64_t){b}) >> 32)"
            elif width == 64:
                e = f"({T})aegis_mulhu64({a}, {b})"
            else:
                raise EmitRefused(
                    f"mulhu non émissible en largeur {width} (pas de type "
                    "entier 2·width en C99 strict)")
        else:
            sym = {"add": "+", "sub": "-", "mul": "*",
                   "xor": "^", "and": "&", "or": "|"}[op]
            e = f"({T})({a} {sym} {b})"
        body.append(f"    {T} {v} = {e};")
        names.append(v)
    body.append(f"    return {names[-1]};")
    fn = f"static {T} {name}({args})\n{{\n" + "\n".join(body) + "\n}\n"
    return _header(res, width, "c") + "\n\n" + pre + "\n" + fn


def emit_rust(res, n_inputs, name="aegis_opt", width=64):
    """Source Rust d'une fonction autonome. Lève EmitRefused si non PROVED."""
    _check(res, width, n_inputs)
    prog, consts = res["prog"], res["consts"]
    mask = (1 << width) - 1
    sign = 1 << (width - 1)
    T, S = _RTYPE[width], _RSIGN[width]
    from ir import input_names
    inames = input_names(n_inputs)
    args = ", ".join(f"{n}: {T}" for n in inames)
    used = _const_uses(prog, consts, n_inputs)
    body = ["    #![allow(unused_variables, clippy::all)]"]
    body += [f"    let c{k}: {T} = {consts[k] & mask}{T};" for k in sorted(used)]
    names = list(inames)
    names += [f"c{k}" for k in range(len(consts))]
    for k, inst in enumerate(prog):
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        a, b = names[r1], names[r2]
        v = f"t{k}"
        if op in SHIFTS:
            s = _amount(inst, consts, n_inputs, width)
            if s == 0:
                e = a
            elif op == "shl":
                e = f"{a}.wrapping_shl({s})"
            elif op == "lshr":
                e = f"{a}.wrapping_shr({s})"
            elif op == "ashr":
                e = f"(({a} as {S}).wrapping_shr({s})) as {T}"
            elif op == "rotl":
                e = f"{a}.rotate_left({s})"
            else:
                e = f"{a}.rotate_right({s})"
        elif op == "select":
            e = f"if {a} != 0{T} {{ {b} }} else {{ {names[r3]} }}"
        elif op == "icmpeq":
            e = f"if {a} == {b} {{ 1{T} }} else {{ 0{T} }}"
        elif op == "icmpult":
            e = f"if {a} < {b} {{ 1{T} }} else {{ 0{T} }}"
        elif op == "icmpslt":
            e = (f"if ({a} ^ {sign}{T}) < ({b} ^ {sign}{T}) "
                 f"{{ 1{T} }} else {{ 0{T} }}")
        elif op == "udiv":
            e = f"({a} / {b})"
        elif op == "urem":
            e = f"({a} % {b})"
        elif op == "mulhu":
            if width > 64:
                raise EmitRefused(
                    f"mulhu non émissible en largeur {width} (pas de type "
                    "entier 2·width en Rust stable)")
            e = f"{a}.widening_mul({b}).1"
        else:
            meth = {"add": "wrapping_add", "sub": "wrapping_sub",
                    "mul": "wrapping_mul"}
            if op in meth:
                e = f"{a}.{meth[op]}({b})"
            else:
                sym = {"xor": "^", "and": "&", "or": "|"}[op]
                e = f"{a} {sym} {b}"
        body.append(f"    let {v}: {T} = {e};")
        names.append(v)
    body.append(f"    {names[-1]}")
    fn = (f"#[allow(dead_code)]\npub fn {name}({args}) -> {T} {{\n"
          + "\n".join(body) + "\n}\n")
    return _header(res, width, "rust") + "\n\n" + fn


def write_emitted(res, path, lang, n_inputs, name="aegis_opt", width=64):
    """Écriture atomique fail-closed : génère TOUT en mémoire avant d'écrire.

    Lève EmitRefused sans jamais créer ni tronquer `path` si non PROVED.
    """
    src = (emit_c(res, n_inputs, name, width) if lang == "c"
           else emit_rust(res, n_inputs, name, width))
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".aegis_emit_", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(src)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path
