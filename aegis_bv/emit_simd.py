# Aegis-bv — export C <immintrin.h> / Rust
# std::arch pour les largeurs vectorielles 128 (SSE), 256 (AVX2) et 512
# (AVX-512).
#
# FAIL-CLOSED : statut != PROVED → refus. Preuve CONDITIONNELLE (nsw/nuw,
# chantier 12) → refus : du code inconditionnel ne peut pas porter une
# hypothèse non déchargée. Largeur non vectorielle ou (op, largeur) invalide
# → refus (simd_width_ok). Le code émis n'est JAMAIS produit sans preuve
# Lean 4 BitVec <width> intégrale en amont.
import hashlib
import os
import tempfile

SIMD_ALLOWED = ("vadd32", "vsub32", "vxor128", "vshl32", "vpshufb",
                "vxor256", "vxor512",
                "lut3", "pmaddwd", "vpmovmskb")
SIMD_WIDTHS = (128, 256, 512)


class SimdEmitRefused(Exception):
    pass


def _guard(res, n_inputs):
    if not isinstance(res, dict):
        raise SimdEmitRefused("résultat invalide")
    if res.get("status") != "PROVED":
        raise SimdEmitRefused(f"statut {res.get('status')!r} != 'PROVED'")
    if res.get("hypotheses"):
        raise SimdEmitRefused("preuve conditionnelle (nsw/nuw/exact) : "
                              "export inconditionnel refusé")
    width = res.get("width", 128)
    if width not in SIMD_WIDTHS:
        raise SimdEmitRefused(f"export SIMD réservé aux largeurs "
                              f"{SIMD_WIDTHS} (reçu {width})")
    from ir import simd_width_ok
    prog = res.get("prog")
    if not prog:
        raise SimdEmitRefused("programme absent")
    n_base = n_inputs + len(res["consts"])
    for k, inst in enumerate(prog):
        if inst[0] not in SIMD_ALLOWED:
            raise SimdEmitRefused(f"op non exportable : {inst[0]!r}")
        if not simd_width_ok(inst[0], width):
            raise SimdEmitRefused(f"op {inst[0]!r} invalide à width={width}")
        for r in inst[1:4]:
            if not 0 <= r < n_base + k:
                raise SimdEmitRefused(f"registre {r} non SSA")
    return n_base


def _intrinsics(width):
    """Table d'intrinsics (mêmes noms en C <immintrin.h> et Rust std::arch).

    lut3 : _mm*_ternarylogic_epi32 (AVX512VL) ; le C garde un repli #if sur
    formule and/or/not réelle. Rust émet la cible feature correspondante.
    """
    if width == 128:
        return {"ty": "__m128i", "n64": 2, "feature": "sse2",
                "add": "_mm_add_epi32", "sub": "_mm_sub_epi32",
                "xor": "_mm_xor_si128", "and": "_mm_and_si128",
                "or": "_mm_or_si128", "slli": "_mm_slli_epi32",
                "ternlog": "_mm_ternarylogic_epi32",
                "set_epi64x": "_mm_set_epi64x",
                "shuf": "_mm_shuffle_epi8",
                "zero": "_mm_setzero_si128", "set1": "_mm_set1_epi32"}
    if width == 256:
        return {"ty": "__m256i", "n64": 4, "feature": "avx2",
                "add": "_mm256_add_epi32", "sub": "_mm256_sub_epi32",
                "xor": "_mm256_xor_si256", "and": "_mm256_and_si256",
                "or": "_mm256_or_si256", "slli": "_mm256_slli_epi32",
                "ternlog": "_mm256_ternarylogic_epi32",
                "set_epi64x": "_mm256_set_epi64x",
                "shuf": "_mm256_shuffle_epi8",
                "zero": "_mm256_setzero_si256", "set1": "_mm256_set1_epi32"}
    if width == 512:
        return {"ty": "__m512i", "n64": 8, "feature": "avx512f,avx512vl",
                "add": "_mm512_add_epi32", "sub": "_mm512_sub_epi32",
                "xor": "_mm512_xor_si512", "and": "_mm512_and_si512",
                "or": "_mm512_or_si512", "slli": "_mm512_slli_epi32",
                "ternlog": "_mm512_ternarylogic_epi32",
                "set_epi64x": "_mm512_set_epi64",
                "shuf": "_mm512_shuffle_epi8",
                "zero": "_mm512_setzero_si512", "set1": "_mm512_set1_epi32"}
    raise SimdEmitRefused(f"largeur non supportée : {width}")


def _const_decl(width, k, c, I, lang):
    """Déclaration d'une constante vectorielle (n64×64 bits, hi→lo)."""
    n64 = I["n64"]
    words = [(c >> (64 * j)) & ((1 << 64) - 1) for j in range(n64)]
    if lang == "c":
        parts = [f"(int64_t)0x{w:016x}ULL" for w in reversed(words)]
        return (f"    const {I['ty']} c{k} = "
                f"{I['set_epi64x']}({', '.join(parts)});")
    parts = [f"0x{w:016x}i64" for w in reversed(words)]
    return f"    let c{k} = {I['set_epi64x']}({', '.join(parts)});"


def _ternlog_formula(a, b, c, imm, I):
    """Formule and/or/not réelle (repli sans AVX512VL), intrinsics width."""
    ones, zero = "allones", "zero"

    def or_(p, q):
        return f"{I['or']}({p}, {q})"

    def and_(p, q):
        return f"{I['and']}({p}, {q})"

    def not_(p):
        return f"{I['xor']}({p}, {ones})"

    terms = []
    for k in range(8):
        if not (imm >> k) & 1:
            continue
        parts = []
        for expr, bit in ((a, (k >> 2) & 1), (b, (k >> 1) & 1), (c, k & 1)):
            parts.append(expr if bit else not_(expr))
        t = parts[0]
        for p in parts[1:]:
            t = and_(t, p)
        terms.append(t)
    if not terms:
        return zero
    out = terms[0]
    for t in terms[1:]:
        out = or_(out, t)
    return out


def emit_simd_c(res, n_inputs, name="aegis_simd"):
    n_base = _guard(res, n_inputs)
    width = res.get("width", 128)
    prog, consts = res["prog"], res["consts"]
    I = _intrinsics(width)
    sha = hashlib.sha256((res.get("lean") or "").encode()).hexdigest()
    arch = {128: "SSE", 256: "AVX2", 512: "AVX-512"}[width]
    lines = [f"/* Aegis-bv V24 — SIMD prouvé Lean 4 (bv_decide), "
             f"width={width} ({arch}).",
             f" * SHA-256 certificat : {sha}",
             " * MINIMALITÉ NON ÉTABLIE. */",
             "#include <immintrin.h>",
             "#include <stdint.h>", ""]
    from ir import input_names
    inames = input_names(n_inputs)
    args = ", ".join(f"{I['ty']} {n}" for n in inames)
    body = []
    names = list(inames)
    for k, c in enumerate(consts):
        body.append(_const_decl(width, k, c, I, "c"))
        names.append(f"c{k}")
    for k, inst in enumerate(prog):
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        a, b = names[r1], names[r2]
        v = f"t{k}"
        if op == "lut3":
            imm = inst[4] & 0xFF
            body.append(f"    const {I['ty']} allones = {I['set1']}(-1);")
            body.append(f"    const {I['ty']} zero = {I['zero']}();")
            body.append(f"#if defined(__AVX512VL__)")
            body.append(f"    {I['ty']} {v} = "
                        f"{I['ternlog']}({a}, {b}, {names[r3]}, {imm});")
            body.append(f"#else")
            body.append(f"    {I['ty']} {v} = "
                        f"{_ternlog_formula(a, b, names[r3], imm, I)};")
            body.append(f"#endif")
        elif op == "vpmovmskb":
            body.append(f"    {I['ty']} {v} = "
                        f"_mm_cvtsi32_si128(_mm_movemask_epi8({a}));")
        elif op == "vpshufb":
            body.append(f"    {I['ty']} {v} = {I['shuf']}({a}, {names[r2]});")
        else:
            fn = (I["add"] if op == "vadd32" else I["sub"] if op == "vsub32"
                  else I["xor"] if op.startswith("vxor") else I["slli"])
            if op == "vshl32":
                s = consts[r2 - n_inputs] & 31
                body.append(f"    {I['ty']} {v} = {fn}({a}, {s});")
            else:
                body.append(f"    {I['ty']} {v} = {fn}({a}, {b});")
        names.append(v)
    body.append(f"    return {names[-1]};")
    lines.append(f"static inline {I['ty']} {name}({args}) {{")
    lines += body
    lines.append("}")
    return "\n".join(lines) + "\n"


def emit_simd_rust(res, n_inputs, name="aegis_simd"):
    n_base = _guard(res, n_inputs)
    width = res.get("width", 128)
    prog, consts = res["prog"], res["consts"]
    I = _intrinsics(width)
    sha = hashlib.sha256((res.get("lean") or "").encode()).hexdigest()
    lines = ["// Aegis-bv V24 — SIMD prouvé Lean 4 (bv_decide), "
             f"width={width}.",
             "// MINIMALITÉ NON ÉTABLIE.",
             "#[cfg(target_arch = \"x86_64\")]",
             "use std::arch::x86_64::*;", ""]
    from ir import input_names
    inames = input_names(n_inputs)
    args = ", ".join(f"{n}: {I['ty']}" for n in inames)
    body = ["    #![allow(unused_variables)]"]
    names = list(inames)
    for k, c in enumerate(consts):
        body.append(_const_decl(width, k, c, I, "rust"))
        names.append(f"c{k}")
    for k, inst in enumerate(prog):
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        a, b = names[r1], names[r2]
        v = f"t{k}"
        if op == "lut3":
            imm = inst[4] & 0xFF
            body.append(f"    let allones = {I['set1']}(-1);")
            body.append(f"    let zero = {I['zero']}();")
            body.append(f"    let {v} = "
                        f"{I['ternlog']}({a}, {b}, {names[r3]}, {imm});")
        elif op == "vpmovmskb":
            body.append(f"    let {v} = "
                        f"_mm_cvtsi32_si128(_mm_movemask_epi8({a}));")
        elif op == "vpshufb":
            body.append(f"    let {v} = {I['shuf']}({a}, {names[r2]});")
        else:
            fn = (I["add"] if op == "vadd32" else I["sub"] if op == "vsub32"
                  else I["xor"] if op.startswith("vxor") else I["slli"])
            if op == "vshl32":
                s = consts[r2 - n_inputs] & 31
                body.append(f"    let {v} = {fn}({a}, {s});")
            else:
                body.append(f"    let {v} = {fn}({a}, {b});")
        names.append(v)
    body.append(f"    {names[-1]}")
    feats = ",".join(I["feature"].split(","))
    if any(p[0] == "vpshufb" for p in prog) and "ssse3" not in feats:
        feats = f"{feats},ssse3" if feats else "ssse3"
    lines.append(f"#[target_feature(enable = \"{feats}\")]")
    lines.append(f"pub unsafe fn {name}({args}) -> {I['ty']} {{")
    lines += body
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_simd(res, path, lang, n_inputs, name="aegis_simd"):
    src = (emit_simd_c(res, n_inputs, name) if lang == "c"
           else emit_simd_rust(res, n_inputs, name))
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".aegis_simd_", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(src); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path
