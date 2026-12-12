"""0.4.1 (roadmap 10) — banc d'essai public « Aegis-bv vs Clang -O3 ».

50 benchmarks réels engendrés DÉTERMINISTEMENT en 6 familles :
hachage (fmix/multiply-xorrounds), crypto constant-time (select/swap par
masques), division entière par constante, UTF-8 / Base64 (tranches de
bits), noyaux SIMD (voies 32 bits, 128 bits).

Chaque benchmark est un programme IR Aegis (prog, consts, n_inputs,
width) évaluable par prog_on_tests et émissible en LLVM IR
(uarch_twin.emit_llvm) et en C (c_source) pour clang -O3 -S -emit-llvm.

Aucune métrique n'est inventée : les mesures viennent de llvm-mca
(fail-soft — None partout si l'outil est absent), et l'équivalence du
candidat Aegis reste soumise aux oracles du pipeline (diff_check +
Bitwuzla + Lean 4) en amont de toute mesure.
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "aegis_bv"))

BENCH_TIMEOUT_S = 15


def _i(op, r1, r2, imm=0):
    return (op, r1, r2, 0, imm)


def _fmix64(k):
    """murmur3 fmix64 sur 1 entrée — shifts via registres constants."""
    consts = [33, 0xFF51AFD7ED558CCD, 33, 0xC4CEB9FE1A85EC53, 33]
    prog = [
        _i("lshr", 0, 1), _i("xor", 0, 6), _i("mul", 7, 2),
        _i("lshr", 8, 3), _i("xor", 8, 9), _i("mul", 10, 4),
        _i("lshr", 11, 5), _i("xor", 11, 12),
    ]
    return prog, consts, 1, 64


def _mulxor(rounds, c):
    """multiply-xorrounds : x = (x ^ y) * C, r fois (2 entrées, 64 bits)."""
    consts = [c]
    prog = [_i("xor", 0, 1), _i("mul", 2, 3)]
    for _ in range(rounds - 1):
        prog += [_i("xor", len(prog) + 2, 1), _i("mul", len(prog) + 3, 3)]
    return prog, consts, 2, 64


def _hash_family():
    out = []
    for k in range(8):
        if k < 4:
            prog, consts, n, w = _mulxor(k + 1,
                                         0x9E3779B97F4A7C15 << k | 1)
        else:
            prog, consts, n, w = _fmix64(k)
        out.append({"name": f"hash_{k}", "family": "hash", "prog": prog,
                    "consts": consts, "n_inputs": n, "width": w})
    return out


def _ct_select(mask, width):
    """select constant-time : r = y ^ ((x ^ y) & m)."""
    prog = [_i("xor", 0, 1), _i("and", 2, 3), _i("xor", 1, 4)]
    return prog, [mask], 2, width


def _ct_butterfly(mask, width):
    """swap constant-time : t = (x ^ y) & m ; x' = x ^ t ; y' = y ^ t."""
    prog = [_i("xor", 0, 1), _i("and", 2, 3), _i("xor", 0, 4), _i("xor", 1, 4)]
    return prog, [mask], 2, width


def _ct_family():
    masks = [0xFF, 0xFFFF, 0xFFFFFFFF, 0xAAAAAAAA, 0x55555555]
    out = []
    for k in range(8):
        m = masks[k % len(masks)]
        w = 64 if k < 4 else 32
        if k % 2 == 0:
            prog, consts, n, width = _ct_select(m, w)
        else:
            prog, consts, n, width = _ct_butterfly(m, w)
        out.append({"name": f"ct_{k}", "family": "crypto_ct",
                    "prog": prog, "consts": consts, "n_inputs": n,
                    "width": width})
    return out


def _div_family():
    divisors = [3, 5, 7, 9, 10, 11, 13, 17]
    out = []
    for k, d in enumerate(divisors):
        w = 64 if k < 4 else 32
        op = "udiv" if k % 2 == 0 else "urem"
        out.append({"name": f"div_{k}", "family": "div",
                    "prog": [_i(op, 0, 1)], "consts": [d], "n_inputs": 1,
                    "width": w})
    return out


def _utf8_family():
    out = []
    for k in range(8):
        if k < 4:
            # continuation byte : 0x80 | ((cp >> 6) & 0x3F)
            consts = [6, 0x3F, 0x80]
            prog = [_i("lshr", 0, 1), _i("and", 4, 2), _i("or", 5, 3)]
        else:
            # chiffre hexadécimal : '0' + ((cp >> 4) & 0xF)
            consts = [4, 0xF, 0x30]
            prog = [_i("lshr", 0, 1), _i("and", 4, 2), _i("add", 5, 3)]
        out.append({"name": f"utf8_{k}", "family": "utf8", "prog": prog,
                    "consts": consts, "n_inputs": 1, "width": 32})
    return out


def _b64_family():
    out = []
    for k in range(8):
        # base64 : tranches 6 bits d'un mot 24 bits + base '+/' (0x2F)
        consts = [18 if k < 4 else 12, 0x3F, 0x2F]
        prog = [_i("lshr", 0, 1), _i("and", 4, 2), _i("add", 5, 3)]
        out.append({"name": f"b64_{k}", "family": "base64", "prog": prog,
                    "consts": consts, "n_inputs": 1, "width": 32})
    return out


def _simd_family():
    out = []
    for k in range(10):
        if k < 5:
            prog = [_i("vadd32", 0, 1), _i("vxor128", 2, 1)]
            consts = []
        else:
            consts = [k & 31]
            prog = [_i("vshl32", 0, 2), _i("vsub32", 3, 1)]
        out.append({"name": f"simd_{k}", "family": "simd", "prog": prog,
                    "consts": consts, "n_inputs": 2, "width": 128})
    return out


def benches():
    """Les 50 benchmarks — liste déterministe (aucune aléatoire)."""
    return (_hash_family() + _ct_family() + _div_family()
            + _utf8_family() + _b64_family() + _simd_family())


# ── émission C (pour clang -O3 -S -emit-llvm) ──

_C_TYPE = {8: "uint8_t", 16: "uint16_t", 32: "uint32_t", 64: "uint64_t"}


_C_SYMBOL = {"add": "+", "sub": "-", "mul": "*", "and": "&", "or": "|",
             "xor": "^"}


def _c_binop(op, a, b, width):
    if op in _C_SYMBOL:
        return f"({a} {_C_SYMBOL[op]} {b})"
    if op in ("shl", "lshr"):
        return f"({a} {'<<' if op == 'shl' else '>>'} {b})"
    if op == "udiv":
        return f"({a} / {b})"
    if op == "urem":
        return f"({a} % {b})"
    return None


def c_source(bench, name=None):
    """Émet la fonction C équivalente à la spec IR (None si op non mappé).

    Fail-soft : la famille simd (voies) n'a pas de portage C trivial →
    None, et la comparaison clang est simplement sautée pour ces blocs.
    """
    width = bench["width"]
    if width not in _C_TYPE:
        return None
    ty = _C_TYPE[width]
    n = bench["n_inputs"]
    consts = bench["consts"]
    names = [f"x{i}" for i in range(n)]
    for c in consts:
        names.append(f"({c}ULL)")
    lines = []
    for k, inst in enumerate(bench["prog"]):
        op, r1, r2 = inst[0], inst[1], inst[2]
        a, b = names[r1], names[r2]
        if op == "mulhu":
            if width != 64:
                return None
            e = f"((unsigned __int128){a} * {b} >> 64)"
        elif op in ("rotl", "rotr"):
            amt = consts[r2 - n] if r2 >= n else None
            if not amt:
                return None
            sh = "<<" if op == "rotl" else ">>"
            sh2 = ">>" if op == "rotl" else "<<"
            e = f"(({a} {sh} {amt}) | ({a} {sh2} {width - amt}))"
        else:
            e = _c_binop(op, a, b, width)
            if e is None:
                return None
        v = f"t{k}"
        lines.append(f"    const {ty} {v} = {e};")
        names.append(v)
    if not lines:
        return None
    args = ", ".join(f"{ty} x{i}" for i in range(n))
    fname = name or f"aegis_{bench['name']}"
    return (f"{ty} {fname}({args}) {{\n"
            + "\n".join(lines)
            + f"\n    return {names[-1]};\n}}\n")


def clang_metrics(bench, clang="clang", cpu=None, timeout=BENCH_TIMEOUT_S):
    """clang -O3 → LLVM IR → llvm-mca. (rtp, cycles, uops) ou None
    (fail-soft : clang/llvm-mca absent, émission C impossible, erreur)."""
    import shutil
    from uarch_twin import parse_mca_output
    if shutil.which(clang) is None or shutil.which("llvm-mca") is None:
        return None
    src = c_source(bench)
    if src is None:
        return None
    with tempfile.TemporaryDirectory(prefix="aegis_bench_") as d:
        cpath = os.path.join(d, "bench.c")
        with open(cpath, "w", encoding="utf-8") as f:
            f.write(src)
        try:
            r = subprocess.run(
                [clang, "-O3", "-S", "-emit-llvm", "-o", "-", cpath],
                capture_output=True, text=True, timeout=timeout)
        except Exception:
            return None
        if r.returncode != 0:
            return None
        try:
            m = subprocess.run(
                ["llvm-mca"] + ([f"-mcpu={cpu}"] if cpu else [])
                + ["-iterations=3"],
                input=r.stdout, capture_output=True, text=True,
                timeout=timeout)
        except Exception:
            return None
        if m.returncode != 0:
            return None
        return parse_mca_output(m.stdout)


def run_suite(clang="clang", cpu=None, limit=None, optimize_fn=None):
    """Mesure llvm-mca : clang -O3 vs Aegis (avant → après optimisation).

    optimize_fn(bench) → dict pipeline (status/prog/consts/cost/spec_cost)
    ; fourni par le runner CLI (jamais par défaut ici : ce module reste
    sans dépendance au pipeline). Fail-soft : chaque mesure manquante est
    None et le résumé le compte honnêtement.
    """
    rows = []
    for bench in (benches()[:limit] if limit else benches()):
        row = {"name": bench["name"], "family": bench["family"]}
        row["clang"] = clang_metrics(bench, clang=clang, cpu=cpu)
        if optimize_fn is not None:
            try:
                res = optimize_fn(bench)
            except Exception:
                res = None
            if res and res.get("status") == "PROVED":
                from uarch_twin import mca_metrics
                row["aegis_cost"] = res.get("cost")
                row["spec_cost"] = res.get("spec_cost")
                row["aegis_before"] = mca_metrics(
                    bench["prog"], bench["consts"], bench["n_inputs"],
                    bench["width"], cpu)
                row["aegis_after"] = mca_metrics(
                    res["prog"], res["consts"], bench["n_inputs"],
                    bench["width"], cpu)
            else:
                row["aegis_status"] = (res or {}).get("status", "SKIPPED")
        rows.append(row)
    return rows
