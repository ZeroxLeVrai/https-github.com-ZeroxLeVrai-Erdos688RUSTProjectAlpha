"""Aegis-bv — Étage 2 : synthèse SMT Bitwuzla QF_BV multi-largeur.

PARTIE B intégrée :
  B3 SKETCH-GUIDED : `sketch_prefix` verrouille les k premières instructions
     (issues de l'e-graph ou d'une esquisse) ; Bitwuzla ne synthétise que les
     m-k trous. RESTREINT la recherche → statut NO_CANDIDATE ne prétend jamais
     à l'exhaustivité ; tout candidat reste re-vérifié par la chaîne complète.
  B4 BACKWARD DEMAND : `demanded=` contraint (cand & D) == (targ & D) avec la
     GARDE (cand & ~D) == 0. Les valeurs cibles ont des zéros prouvés hors D
     (vérifié côté Python) ⇒ égalité PLEINE sur les points. La vérification
     finale reste l'équivalence symbolique COMPLÈTE, jamais affaiblie.
  B6 CEX BANK : contre-exemples persistants (AEGIS_CACHE/cex_bank.json) par
     (largeur, arité) → démarrage CEGIS déjà durci. Déterministe et borné.
  + V18 : ordre strict des constantes libres (symétrie K!), CEGIS tiède,
    brisure commutative + garde code-mort, SIMD SWAR sans extracteurs indexés.
"""

import json
import os
import queue
import random
import subprocess
import sys
import threading
import time

from ir import (_simd_lane_consts,
                MASK, SHIFTS, ICMPS, SELECT, OPS, SCALAR_OPS, SIMD_OPS,
                SYNTH_OPS,
                COMMUTATIVE_ALL, MASK128, SIMD_L32, SIMD_H32, SIMD_ONES32,
                mask_for, simd_lane_mask, base_tests, prog_on_tests,
                shift_amt, op_cost, prog_demanded_bits, input_names)
from ops_ext import EXT_OPS, ext_bz_equiv

MAX_CEX_ITER = 24
WARM_START_SEED = 0xA3615
CEX_BANK_MAX = 64


def _warm_tests(tests, n_inputs, width, max_points):
    """Points aléatoires DÉTERMINISTES + marge pour les CEX (reproductible)."""
    warm = min(6, max(0, max_points - len(tests) - 4))
    if warm <= 0:
        return tests
    rng = random.Random(WARM_START_SEED ^ width ^ (n_inputs * 97))
    out = list(tests)
    seen = set(out)
    for _ in range(warm):
        t = tuple(rng.getrandbits(width) for _ in range(n_inputs))
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# ── B6 : mémoire persistante des contre-exemples ──

def cex_bank_path():
    base = os.environ.get("AEGIS_CACHE", os.environ.get("V13_CACHE"))
    d = os.path.dirname(base) if base else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), ".cache")
    return os.path.join(d or ".", "cex_bank.json")


def load_cex_bank():
    try:
        with open(cex_bank_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def bank_cexs(width, n_inputs, limit=8):
    """CEX déjà découverts pour (largeur, arité) — warm-start intelligent."""
    entry = load_cex_bank().get(f"{width}:{n_inputs}")
    if not isinstance(entry, list):
        return []
    out = []
    for t in entry[:limit]:
        if isinstance(t, (list, tuple)) and len(t) == 2:
            try:
                out.append((int(t[0]) & mask_for(width),
                            int(t[1]) & mask_for(width)))
            except (TypeError, ValueError):
                continue
    return out


def remember_cex(width, n_inputs, cex):
    """Enregistre un CEX discriminant (écriture atomique, cap FIFO)."""
    try:
        path = cex_bank_path()
        data = load_cex_bank()
        key = f"{width}:{n_inputs}"
        lst = [list(t) for t in data.get(key, []) if isinstance(t, (list, tuple))]
        vals = [int(v) & mask_for(width) for v in cex[:2]]
        while len(vals) < 2:
            vals.append(0)
        pair = vals
        if pair in lst:
            return False
        lst.append(pair)
        data[key] = lst[-CEX_BANK_MAX:]
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        import tempfile
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
        return True
    except (OSError, ValueError, TypeError):
        return False


class Bz:
    """Contexte Bitwuzla minimal (TermManager + options + helpers), width w."""

    def __init__(self, timeout_s=600, width=64):
        import bitwuzla
        self.mod = bitwuzla
        self.width = width
        self.mask = mask_for(width)
        self.tm = bitwuzla.TermManager()
        opts = bitwuzla.Options()
        try:
            opts.set(bitwuzla.Option.PRODUCE_MODELS, True)
        except Exception:
            pass
        ms = max(1000, int(timeout_s * 1000))
        self.timeout_active = False
        for opt_name in ("TIMEOUT", "TIME_LIMIT_PER"):
            try:
                opts.set(getattr(bitwuzla.Option, opt_name), ms)
                self.timeout_active = True
                break
            except AttributeError:
                continue
        if not self.timeout_active:
            import sys
            print("avertissement : bitwuzla sans option de timeout — "
                  "les budgets temps ne sont pas garanties", file=sys.stderr)
        self.bz = bitwuzla.Bitwuzla(self.tm, opts)
        self.sort = self.tm.mk_bv_sort(width)
        self.bsort = self.tm.mk_bv_sort(1)
        self.K = bitwuzla.Kind

    def val(self, v): return self.tm.mk_bv_value(self.sort, str(v & self.mask), 10)
    def zero(self): return self.val(0)
    def one(self): return self.val(1)
    def mk(self, kind, args): return self.tm.mk_term(kind, args)
    def const(self, name): return self.tm.mk_const(self.sort, name)
    def bool_const(self, name): return self.tm.mk_const(self.tm.mk_bool_sort(), name)
    def add(self, a, b): return self.mk(self.K.BV_ADD, [a, b])
    def sub(self, a, b): return self.mk(self.K.BV_SUB, [a, b])
    def mul(self, a, b): return self.mk(self.K.BV_MUL, [a, b])
    def udiv(self, a, b): return self.mk(self.K.BV_UDIV, [a, b])
    def urem(self, a, b): return self.mk(self.K.BV_UREM, [a, b])

    def mulhu(self, a, b):
        """Produit haut non signé : zéro-extension des deux opérandes sur
        2·width bits, produit, extraction des bits de poids fort."""
        w = self.mask.bit_length()
        zeros = self.tm.mk_bv_value(self.tm.mk_bv_sort(w), "0", 10)
        prod = self.mk(self.K.BV_MUL,
                       [self.mk(self.K.BV_CONCAT, [zeros, a]),
                        self.mk(self.K.BV_CONCAT, [zeros, b])])
        return self.tm.mk_term(self.K.BV_EXTRACT, [prod], [2 * w - 1, w])
    def xor(self, a, b): return self.mk(self.K.BV_XOR, [a, b])
    def and_(self, a, b): return self.mk(self.K.BV_AND, [a, b])
    def or_(self, a, b): return self.mk(self.K.BV_OR, [a, b])
    def shl(self, a, n): return self.mk(self.K.BV_SHL, [a, n])
    def ashr(self, a, n): return self.mk(self.K.BV_ASHR, [a, n])
    def shr(self, a, n): return self.mk(self.K.BV_SHR, [a, n])

    def rotl(self, a, n):
        return self.or_(self.shl(a, n), self.shr(a, self.sub(self.val(self.width), n)))

    def rotr(self, a, n):
        return self.or_(self.shr(a, n), self.shl(a, self.sub(self.val(self.width), n)))

    def eq(self, a, b): return self.mk(self.K.EQUAL, [a, b])
    def ult(self, a, b): return self.mk(self.K.BV_ULT, [a, b])
    def slt(self, a, b): return self.mk(self.K.BV_SLT, [a, b])
    def ite(self, c, t, e): return self.mk(self.K.ITE, [c, t, e])
    def neg(self, a): return self.mk(self.K.BV_NEG, [a])
    def not_(self, a): return self.mk(self.K.NOT, [a])
    def and_b(self, a, b): return self.mk(self.K.AND, [a, b])
    def or_b(self, a, b): return self.mk(self.K.OR, [a, b])
    def xor_b(self, a, b): return self.mk(self.K.XOR, [a, b])
    def imply(self, a, b): return self.or_b(self.not_(a), b)
    def assert_(self, f): self.bz.assert_formula(f)

    def check(self):
        from bitwuzla import Result
        r = self.bz.check_sat()
        if r == Result.UNSAT:
            return "UNSAT"
        if r == Result.SAT:
            return "SAT"
        return "UNKNOWN"

    def value_of(self, t):
        v = self.bz.get_value(t)
        s = (v.str() if hasattr(v, "str") else str(v)).strip()
        neg = s.startswith("-")
        if neg:
            s = s[1:]
        try:
            if s.startswith("#b"): r = int(s[2:], 2)
            elif s.startswith("#x"): r = int(s[2:], 16)
            elif s.startswith("#o"): r = int(s[2:], 8)
            elif s.startswith(("0x", "0X")): r = int(s[2:], 16)
            else: r = int(s, 10)
        except ValueError:
            r = 0
        return (-r if neg else r) & self.mask

    def bool_value(self, t):
        v = self.bz.get_value(t)
        return (v.str() if hasattr(v, "str") else str(v)).strip() == "true"


def _bz_simd(ctx, op, a, b, width=128):
    """Encodage SIMD sans extracteurs indexés : SWAR + shifts constants.

    V24 : paramétré par largeur — voies 32 bits sur 128/256/512.
    """
    if op in ("vxor128", "vxor256", "vxor512"):
        return ctx.xor(a, b)
    if op in ("vadd32", "vsub32"):
        L, H, ones, total = _simd_lane_consts(width)
        low = ctx.and_(ctx.add(ctx.and_(a, ctx.val(L)),
                               ctx.and_(b, ctx.val(L))), ctx.val(total))
        if op == "vadd32":
            return ctx.xor(ctx.xor(low, ctx.and_(a, ctx.val(H))),
                           ctx.and_(b, ctx.val(H)))
        nb = ctx.xor(b, ctx.val(total))
        return _bz_simd(ctx, "vadd32", _bz_simd(ctx, "vadd32", a, nb, width),
                        ctx.val(ones), width)
    raise ValueError(f"op SIMD non binaire : {op}")


def _bz_vshl32_const(ctx, a, amt, width=128):
    k = amt & 31
    return ctx.and_(ctx.shl(a, ctx.val(k)),
                    ctx.val(simd_lane_mask(k, width // 32)))


def _bz_vpshufb_const(ctx, a, idx):
    terms = []
    for i in range(16):
        c = (idx >> (8 * i)) & 0xFF
        if c & 0x80:
            continue
        terms.append(ctx.shl(ctx.and_(ctx.shr(a, ctx.val(8 * (c & 15))),
                                      ctx.val(0xFF)), ctx.val(8 * i)))
    if not terms:
        return ctx.zero()
    out = terms[0]
    for t in terms[1:]:
        out = ctx.or_(out, t)
    return out


def prog_to_bz(ctx, prog, consts, n_inputs, X, Y, width=64):
    """Évalue un programme IR dans Bitwuzla sur des entrées SYMBOLIQUES.

    0.4.1 — arité quelconque 1..6 : `X` est le terme de la 1re entrée ; les
    entrées supplémentaires sont prises dans `Y` (liste ou terme unique —
    compatibilité d'appel historique à 2 entrées)."""
    n_base = n_inputs + len(consts)
    if isinstance(Y, (list, tuple)):
        inputs = [X] + list(Y)
    else:
        inputs = [X] + ([Y] if n_inputs >= 2 else [])
    if len(inputs) < n_inputs:
        raise ValueError(f"prog_to_bz : {len(inputs)} termes pour {n_inputs} entrées")
    regs = list(inputs[:n_inputs])
    for c in consts:
        regs.append(ctx.val(c))
    for inst in prog:
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        a, b = regs[r1], regs[r2]
        if op in SHIFTS:
            amt = shift_amt(inst, consts, n_inputs, width)
            if op == "shl": e = ctx.shl(a, ctx.val(amt))
            elif op == "lshr": e = ctx.shr(a, ctx.val(amt))
            elif op == "ashr": e = ctx.ashr(a, ctx.val(amt))
            elif op == "rotl": e = ctx.rotl(a, ctx.val(amt)) if amt else a
            else: e = ctx.rotr(a, ctx.val(amt)) if amt else a
        elif op == "vshl32":
            e = _bz_vshl32_const(ctx, a, shift_amt(inst, consts, n_inputs, width),
                                 width)
        elif op == "vpshufb":
            if not (n_inputs <= r2 < n_base):
                raise ValueError("vpshufb exige un registre constant (masque)")
            e = _bz_vpshufb_const(ctx, a, consts[r2 - n_inputs] & MASK128)
        elif op in ("vadd32", "vsub32", "vxor128", "vxor256", "vxor512"):
            e = _bz_simd(ctx, op, a, b, width)
        elif op in EXT_OPS:
            e = ext_bz_equiv(ctx, op, a, b, regs[r3], inst[4], width)
        elif op == SELECT:
            e = ctx.ite(ctx.not_(ctx.eq(a, ctx.zero())), b, regs[r3])
        elif op == "icmpeq":
            e = ctx.ite(ctx.eq(a, b), ctx.one(), ctx.zero())
        elif op == "icmpult":
            e = ctx.ite(ctx.ult(a, b), ctx.one(), ctx.zero())
        elif op == "icmpslt":
            e = ctx.ite(ctx.slt(a, b), ctx.one(), ctx.zero())
        elif op == "udiv":
            e = ctx.udiv(a, b)
        elif op == "urem":
            e = ctx.urem(a, b)
        elif op == "mulhu":
            e = ctx.mulhu(a, b)
        else:
            e = {"add": ctx.add, "sub": ctx.sub, "mul": ctx.mul, "xor": ctx.xor,
                 "and": ctx.and_, "or": ctx.or_}[op](a, b)
        regs.append(e)
    return regs[-1]


def _equiv_core(cand_prog, spec_prog, consts, n_inputs, spec_consts, width,
                timeout_s):
    """Équivalence COMPLÈTE in-process : (status, cex), status ∈
    {SAT, UNSAT, UNKNOWN, CRASH}. TermManager FRAIS par requête."""
    try:
        spec_consts = consts if spec_consts is None else spec_consts
        ctx = Bz(timeout_s, width)
        inputs = [ctx.const(n) for n in input_names(n_inputs)]
        X = inputs[0]
        Y = inputs[1:]
        cand = prog_to_bz(ctx, cand_prog, consts, n_inputs, X, Y, width)
        targ = prog_to_bz(ctx, spec_prog, spec_consts, n_inputs, X, Y, width)
        ctx.assert_(ctx.not_(ctx.eq(cand, targ)))
        res = ctx.check()
        if res == "UNSAT":
            return ("UNSAT", None)
        if res == "SAT":
            vals = tuple(ctx.value_of(t) for t in inputs)
            if n_inputs == 1:
                vals = (vals[0], 0)
            return ("SAT", vals)
        return ("UNKNOWN", None)
    except Exception:
        return ("CRASH", None)


def _worker_main():
    """Boucle du processus isolé : requêtes ligne-JSON sur stdin, réponses
    ligne-JSON sur stdout. Import bitwuzla impossible ⇒ exit 3 (le parent
    bascule alors définitivement sur le chemin in-process)."""
    try:
        import bitwuzla  # noqa: F401
    except Exception:
        sys.exit(3)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        try:
            status, cex = _equiv_core(req["cand"], req["spec"], req["consts"],
                                      req["n_inputs"], req.get("spec_consts"),
                                      req["width"], req["timeout_s"])
            resp = {"id": req["id"], "status": status,
                    "cex": list(cex) if cex is not None else None}
        except Exception as e:
            resp = {"id": req.get("id"), "status": "CRASH",
                    "error": str(e)[:200]}
        print(json.dumps(resp), flush=True)


class SmtWatchdog:
    """Processus Bitwuzla ISOLÉ : protocole ligne-JSON sur pipes, kill au
    deadline puis respawn au besoin, statuts distincts
    SAT / UNSAT / UNKNOWN / TIMEOUT / CRASH.

    Un solveur bloqué ou planté ne peut plus figer le pipeline : le parent
    tue le fils au deadline (TIMEOUT) et un CRASH bascule sur le chemin
    in-process. Opt-out : AEGIS_SMT_INPROC=1."""

    READY_TIMEOUT_S = 60

    def __init__(self):
        self.proc = None
        self.q = None
        self.reader = None
        self.disabled = False
        self._id = 0
        self._lock = threading.Lock()

    def _kill(self):
        proc, self.proc, self.q, reader = (
            self.proc, None, None, self.reader)
        self.reader = None
        if proc is None:
            return
        # V24.1.1 : fermer stdin PROPREMENT avant le kill — le fils sort de
        # sa boucle de lecture au lieu de mourir en plein write, ce qui
        # supprime les warnings BrokenPipeError à la terminaison.
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        if reader is not None:
            reader.join(timeout=1)
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe is not None:
                    pipe.close()
            except (OSError, ValueError):
                pass
        if reader is not None:
            reader.join(timeout=1)

    def _worker_cmd(self):
        d = os.path.dirname(os.path.abspath(__file__))
        code = ("import sys; sys.path.insert(0, %r); "
                "from smt_synth import _worker_main; _worker_main()" % (d,))
        return [sys.executable, "-c", code]

    def _spawn(self):
        self._kill()
        try:
            self.proc = subprocess.Popen(
                self._worker_cmd(),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, bufsize=1)
        except OSError:
            self.proc = None
            self.disabled = True
            return False
        self.q = queue.Queue()
        self.reader = threading.Thread(
            target=self._read_loop, args=(self.proc, self.q), daemon=True)
        self.reader.start()
        if self._recv(self.READY_TIMEOUT_S) is None or \
                not self.proc or self.proc.poll() is not None:
            # exit 3 : bitwuzla indisponible côté fils → repli in-process.
            self._kill()
            self.disabled = True
            return False
        return True

    def _read_loop(self, proc, response_queue):
        try:
            for line in proc.stdout:
                response_queue.put(line)
        except Exception:
            pass
        response_queue.put(None)

    def _recv(self, timeout):
        try:
            return self.q.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return None

    def equivalence(self, cand_prog, spec_prog, consts, n_inputs,
                    spec_consts, width, timeout_s):
        """(status, cex) ; respawn automatique après TIMEOUT."""
        with self._lock:
            if self.disabled:
                return ("CRASH", None)
            if self.proc is None and not self._spawn():
                return ("CRASH", None)
            self._id += 1
            req = {"id": self._id, "method": "equiv", "cand": cand_prog,
                   "spec": spec_prog, "consts": consts,
                   "spec_consts": spec_consts, "n_inputs": n_inputs,
                   "width": width, "timeout_s": timeout_s}
            try:
                self.proc.stdin.write(json.dumps(req) + "\n")
                self.proc.stdin.flush()
            except (OSError, ValueError):
                self._kill()
                return ("CRASH", None)
            line = self._recv(timeout_s + 30)
            if line is None:
                self._kill()
                return ("TIMEOUT", None)
            try:
                resp = json.loads(line)
            except ValueError:
                self._kill()
                self.disabled = True
                return ("CRASH", None)
            if resp.get("id") != self._id or resp.get("status") not in (
                    "SAT", "UNSAT", "UNKNOWN"):
                self._kill()
                self.disabled = True
                return ("CRASH", None)
            cex = resp.get("cex")
            if isinstance(cex, list):
                cex = tuple(cex)
            return (resp["status"], cex)


_WATCHDOG = None
_WATCHDOG_LOCK = threading.Lock()


def _get_watchdog():
    global _WATCHDOG
    with _WATCHDOG_LOCK:
        if _WATCHDOG is None:
            _WATCHDOG = SmtWatchdog()
        return None if _WATCHDOG.disabled else _WATCHDOG


def symbolic_equiv_ir_status(cand_prog, spec_prog, consts, n_inputs,
                             timeout_s=300, spec_consts=None, width=64):
    """Équivalence COMPLÈTE avec taxonomie complète :
    SAT / UNSAT / UNKNOWN / TIMEOUT / CRASH.

    Chemin privilégié : processus Bitwuzla isolé (watchdog, kill au
    deadline) ; repli in-process sur CRASH ou AEGIS_SMT_INPROC=1."""
    if os.environ.get("AEGIS_SMT_INPROC") != "1":
        wd = _get_watchdog()
        if wd is not None:
            status, cex = wd.equivalence(cand_prog, spec_prog, consts,
                                         n_inputs, spec_consts, width,
                                         timeout_s)
            if status != "CRASH":
                return (status, cex)
    return _equiv_core(cand_prog, spec_prog, consts, n_inputs, spec_consts,
                       width, timeout_s)


def symbolic_equiv_ir(cand_prog, spec_prog, consts, n_inputs, timeout_s=300,
                      spec_consts=None, width=64):
    """(True, None) si équivalence prouvée (UNSAT) ; sinon (False, cex|None).
    Signature inchangée (contrat V13–V19 : pipeline, e-graph, tests)."""
    status, cex = symbolic_equiv_ir_status(
        cand_prog, spec_prog, consts, n_inputs, timeout_s=timeout_s,
        spec_consts=spec_consts, width=width)
    return (status == "UNSAT", cex)


def _ite_chain(ctx, pairs, default):
    cur = default
    for sel, val in reversed(pairs):
        cur = ctx.ite(sel, val, cur)
    return cur


def _onehot(ctx, name, n):
    return [ctx.bool_const(f"{name}_{j}") for j in range(n)]


def _exactly_one(ctx, sels):
    acc = sels[0]
    for s in sels[1:]:
        acc = ctx.or_b(acc, s)
    for i in range(len(sels)):
        for j in range(i + 1, len(sels)):
            ctx.assert_(ctx.or_b(ctx.not_(sels[i]), ctx.not_(sels[j])))
    ctx.assert_(acc)


def _solve_length(ctx, m, n_base, n_inputs, consts, reg_vals, target_vals,
                  n_points, cost_cap=None, free_consts=0, width=64,
                  sketch_prefix=None, demanded=None):
    """Encode et résout la synthèse de m instructions sur n_points points.

    B3 sketch_prefix : liste d'instructions IR verrouillées (les k premières).
    B4 demanded      : masque D ; égalité masquée + garde (cand & ~D)==0.
    Layout : [entrées][constantes fixes][C_0..C_{K-1} libres][temporaires].
    """
    # V25.1 : mulhu/udiv/urem EXCLUS du domaine de synthèse SMT — le
    # bit-blasting d'un produit 2·width bits ou d'un diviseur explose le
    # solveur (l'ite-chain force le blasting même si l'op n'est pas choisi,
    # cf. régression CI v25.0.0-alpha.1 : free_consts 90s TIMEOUT au lieu
    # de 6s). Ces ops restent encodables pour l'équivalence/cex (prog_to_bz)
    # et proviennent de l'étage const_div (générateur, jamais juge).
    base_ops = SYNTH_OPS if width == 128 else SCALAR_OPS
    ops = [o for o in base_ops if o not in ("mulhu", "udiv", "urem")]
    n_ops = len(ops)
    ops_by_name = {op: k for k, op in enumerate(ops)}
    K = free_consts
    free_terms = [ctx.const(f"C_{j}") for j in range(K)]
    # V18 : ordre strict des constantes libres (symétrie K! éliminée).
    for j in range(K - 1):
        ctx.assert_(ctx.ult(free_terms[j], free_terms[j + 1]))

    sketch = list(sketch_prefix or [])[:m]
    k_locked = len(sketch)

    op_sels, r1_sels, r2_sels, r3_sels = [], [], [], []
    for i in range(m):
        cur = n_base + K + i
        op_sels.append(_onehot(ctx, f"op{i}", n_ops))
        r1_sels.append(_onehot(ctx, f"a{i}", cur))
        r2_sels.append(_onehot(ctx, f"b{i}", cur))
        r3_sels.append(_onehot(ctx, f"c{i}", cur))
        _exactly_one(ctx, op_sels[i])
        _exactly_one(ctx, r1_sels[i])
        _exactly_one(ctx, r2_sels[i])

    # B3 : verrouillage des k premières instructions (esquisse structurelle).
    for i, inst in enumerate(sketch):
        op, r1, r2, r3 = inst[0], inst[1], inst[2], inst[3]
        if op not in ops_by_name:
            raise ValueError(f"esquisse : opération hors domaine {op!r}")
        cur = n_base + K + i
        if not (0 <= r1 < cur and 0 <= r2 < cur and 0 <= r3 < cur):
            raise ValueError("esquisse : indice de registre hors domaine")
        ctx.assert_(op_sels[i][ops_by_name[op]])
        ctx.assert_(r1_sels[i][r1])
        ctx.assert_(r2_sels[i][r2])
        if op == SELECT:
            ctx.assert_(r3_sels[i][r3])

    # (a) Symétrie commutative EXACTE : r1 ≤ r2 pour les op commutatifs.
    comm_ks = [ops_by_name[o] for o in COMMUTATIVE_ALL if o in ops_by_name]
    for i in range(m):
        cur = n_base + K + i
        for k in comm_ks:
            for j in range(cur):
                for l in range(j):
                    ctx.assert_(ctx.or_b(
                        ctx.not_(op_sels[i][k]),
                        ctx.or_b(ctx.not_(r1_sels[i][j]), ctx.not_(r2_sels[i][l]))))

    # (b) Ordre canonique GARDE (sonore) : seulement si reg(i) mort en aval.
    def reads(k, reg):
        acc = ctx.or_b(r1_sels[k][reg], r2_sels[k][reg])
        if reg < len(r3_sels[k]):
            acc = ctx.or_b(acc, r3_sels[k][reg])
        return acc

    for i in range(m - 1):
        t_i = n_base + K + i
        guard = ctx.not_(reads(i + 1, t_i))
        for k in range(i + 2, m):
            guard = ctx.and_b(guard, ctx.not_(reads(k, t_i)))
        cur = n_base + K + i
        for j in range(1, cur):
            for l in range(j):
                ctx.assert_(ctx.or_b(
                    ctx.not_(guard),
                    ctx.or_b(ctx.not_(r1_sels[i][j]),
                             ctx.not_(r1_sels[i + 1][l]))))

    if os.environ.get("AEGIS_SMT_LOC") == "1":
        from smt_loc import add_location_constraints
        add_location_constraints(ctx, m, n_base, K, op_sels, r1_sels,
                                 r2_sels, r3_sels, ops)

    if cost_cap is not None:
        cost_terms = []
        for i in range(m):
            for k, op in enumerate(ops):
                if op_cost(op):
                    cost_terms.append(ctx.ite(op_sels[i][k],
                                              ctx.val(op_cost(op)), ctx.zero()))
        if cost_terms:
            total = cost_terms[0]
            for t in cost_terms[1:]:
                total = ctx.add(total, t)
            ctx.assert_(ctx.ult(total, ctx.val(cost_cap)))

    shift_names = [ops_by_name[s] for s in SHIFTS]
    const_shift_names = [ops_by_name[s] for s in ("vshl32", "vpshufb")
                         if s in ops_by_name]
    icmp_names = [ops_by_name[s] for s in ICMPS]
    noshar = ("xor", "sub", "and", "or") + (("vxor128",) if width == 128 else ())
    noshar_names = [ops_by_name[s] for s in noshar]
    select_k = ops_by_name[SELECT]
    const_regs = list(range(n_inputs, n_base))

    for i in range(m):
        cur = n_base + K + i
        shift_any = None
        for k in shift_names + const_shift_names:
            shift_any = op_sels[i][k] if shift_any is None \
                else ctx.or_b(shift_any, op_sels[i][k])
        r2_is_const = None
        for j in const_regs:
            r2_is_const = r2_sels[i][j] if r2_is_const is None \
                else ctx.or_b(r2_is_const, r2_sels[i][j])
        if shift_any is not None and r2_is_const is not None:
            ctx.assert_(ctx.imply(shift_any, r2_is_const))
        icmp_any = None
        for k in icmp_names:
            icmp_any = op_sels[i][k] if icmp_any is None \
                else ctx.or_b(icmp_any, op_sels[i][k])
        if icmp_any is not None:
            for j in range(cur):
                ctx.assert_(ctx.imply(icmp_any, ctx.or_b(
                    ctx.not_(r1_sels[i][j]), ctx.not_(r2_sels[i][j]))))
        noshar_any = None
        for k in noshar_names:
            noshar_any = op_sels[i][k] if noshar_any is None \
                else ctx.or_b(noshar_any, op_sels[i][k])
        if noshar_any is not None:
            for j in range(cur):
                ctx.assert_(ctx.imply(noshar_any, ctx.or_b(
                    ctx.not_(r1_sels[i][j]), ctx.not_(r2_sels[i][j]))))
        r3_any = None
        for j in range(cur):
            r3_any = r3_sels[i][j] if r3_any is None \
                else ctx.or_b(r3_any, r3_sels[i][j])
        ctx.assert_(ctx.imply(op_sels[i][select_k], r3_any))
        for j in range(cur):
            ctx.assert_(ctx.imply(op_sels[i][select_k], ctx.or_b(
                ctx.not_(r2_sels[i][j]), ctx.not_(r3_sels[i][j]))))

    msk = mask_for(width)
    dmask = None if demanded is None else (demanded & msk)
    for t in range(n_points):
        rvals = list(reg_vals[t]) + free_terms
        for i in range(m):
            cur = n_base + K + i
            r1v = _ite_chain(ctx, [(r1_sels[i][j], rvals[j]) for j in range(cur)], ctx.zero())
            r2v = _ite_chain(ctx, [(r2_sels[i][j], rvals[j]) for j in range(cur)], ctx.zero())
            r3v = _ite_chain(ctx, [(r3_sels[i][j], rvals[j]) for j in range(cur)], ctx.zero())
            amt = _ite_chain(ctx, [(r2_sels[i][j],
                                    ctx.val(consts[j - n_inputs] & (width - 1)))
                                   for j in const_regs], ctx.zero())
            terms = []
            for k, op in enumerate(ops):
                if op in SHIFTS:
                    f = {"shl": ctx.shl, "ashr": ctx.ashr, "lshr": ctx.shr,
                         "rotl": ctx.rotl, "rotr": ctx.rotr}[op]
                    terms.append((op_sels[i][k], f(r1v, amt)))
                elif op == "vshl32":
                    tv = _ite_chain(ctx, [
                        (r2_sels[i][j],
                         _bz_vshl32_const(ctx, r1v, consts[j - n_inputs] & 31))
                        for j in const_regs], ctx.zero())
                    terms.append((op_sels[i][k], tv))
                elif op == "vpshufb":
                    tv = _ite_chain(ctx, [
                        (r2_sels[i][j],
                         _bz_vpshufb_const(ctx, r1v, consts[j - n_inputs] & MASK128))
                        for j in const_regs], ctx.zero())
                    terms.append((op_sels[i][k], tv))
                elif op in ("vadd32", "vsub32", "vxor128"):
                    terms.append((op_sels[i][k], _bz_simd(ctx, op, r1v, r2v)))
                elif op in ICMPS:
                    c = ctx.eq(r1v, r2v) if op == "icmpeq" else (
                        ctx.ult(r1v, r2v) if op == "icmpult" else ctx.slt(r1v, r2v))
                    terms.append((op_sels[i][k], ctx.ite(c, ctx.one(), ctx.zero())))
                elif op == SELECT:
                    terms.append((op_sels[i][k], ctx.ite(
                        ctx.not_(ctx.eq(r1v, ctx.zero())), r2v, r3v)))
                else:
                    f = {"add": ctx.add, "sub": ctx.sub, "mul": ctx.mul,
                         "xor": ctx.xor, "and": ctx.and_, "or": ctx.or_,
                         "udiv": ctx.udiv, "urem": ctx.urem}[op]
                    terms.append((op_sels[i][k], f(r1v, r2v)))
            rvals.append(_ite_chain(ctx, terms, ctx.zero()))
        out = rvals[-1]
        if dmask is None or dmask == msk:
            ctx.assert_(ctx.eq(out, target_vals[t]))
        else:
            # B4 : égalité masquée + GARDE zéros hors masque (côté candidat).
            d = ctx.val(dmask)
            ctx.assert_(ctx.eq(ctx.and_(out, d), ctx.and_(target_vals[t], d)))
            ctx.assert_(ctx.eq(ctx.and_(out, ctx.val((~dmask) & msk)), ctx.zero()))

    status = ctx.check()
    if status != "SAT":
        return (None, [], status)

    def sel_index(sels):
        for j, s in enumerate(sels):
            if ctx.bool_value(s):
                return j
        return 0

    free_vals = [ctx.value_of(c) for c in free_terms]
    cand_consts = list(consts) + free_vals
    prog = []
    for i in range(m):
        op = ops[sel_index(op_sels[i])]
        r1 = sel_index(r1_sels[i]); r2 = sel_index(r2_sels[i]); r3 = sel_index(r3_sels[i])
        amt = shift_amt((op, r1, r2, r3, 0), cand_consts, n_inputs, width) \
            if op in SHIFTS or op == "vshl32" else 0
        prog.append((op, r1, r2, r3, amt))
    return (prog, free_vals, "SAT")


def synthesize_with_consts(spec_prog, consts, n_inputs, max_instrs=6, max_points=32,
                           time_budget=600, cost_cap=None, verbose=True,
                           free_consts=0, width=64, sketch_prefix=None,
                           demanded=None, use_cex_bank=True):
    """Synthèse CEGIS complète. Retourne (prog | None, cand_consts, cost, status).

    B3 sketch_prefix restreint la recherche (générateur de candidats, jamais
    une preuve d'absence). B4 demanded masque l'égalité AVEC garde. La
    vérification finale est l'équivalence symbolique COMPLÈTE.
    """
    t_start = time.time()
    msk = mask_for(width)
    tests = _warm_tests(base_tests(n_inputs, width), n_inputs, width, max_points)
    if use_cex_bank:
        seen0 = set(tests)
        for t in bank_cexs(width, n_inputs):
            full = tuple(t) + (0,) * max(0, n_inputs - len(t))
            full = full[:n_inputs]
            if full not in seen0 and len(tests) < max_points:
                seen0.add(full)
                tests.append(full)

    dmask = None
    if demanded is not None:
        d = demanded & msk
        if d != msk:
            # Garde côté cible : les valeurs cibles doivent être nulles hors D.
            tv = prog_on_tests(spec_prog, consts, n_inputs, tests, width)
            if all((v & ~d & msk) == 0 for v in tv):
                dmask = d
            elif verbose:
                print("      ⚠ demanded ignoré : la cible a des bits non prouvés "
                      "nuls hors masque (garde refusée)")

    sketch = list(sketch_prefix or [])
    cex_seen = set()
    for m in range(1, max_instrs + 1):
        if cost_cap is not None and m >= cost_cap:
            break
        if m < len(sketch):
            continue
        while True:
            remaining = time_budget - (time.time() - t_start)
            if remaining < 2:
                return (None, list(consts), 0, "TIMEOUT")
            target_vals = prog_on_tests(spec_prog, consts, n_inputs, tests, width)
            ctx = Bz(max(1.0, remaining), width)
            reg_vals = []
            for t in tests:
                row = [ctx.val(v) for v in tuple(t)[:n_inputs]]
                row += [ctx.val(c) for c in consts]
                reg_vals.append(row)
            tvals = [ctx.val(v) for v in target_vals]
            try:
                prog, free_vals, status = _solve_length(
                    ctx, m, n_inputs + len(consts), n_inputs, consts,
                    reg_vals, tvals, len(tests), cost_cap=cost_cap,
                    free_consts=free_consts, width=width,
                    sketch_prefix=sketch, demanded=dmask)
            except ValueError as e:
                if verbose:
                    print(f"      esquisse refusée : {e}")
                return (None, list(consts), 0, "NO_CANDIDATE")
            if status == "UNKNOWN":
                if verbose:
                    print("      ⏱ SMT UNKNOWN (budget/indéterminé) — "
                          "recherche SMT incomplète, aucun candidat cru")
                return (None, list(consts), 0, "UNKNOWN")
            if status == "UNSAT":
                break
            cand_consts = list(consts) + free_vals
            ok, cex = symbolic_equiv_ir(
                prog, spec_prog, cand_consts, n_inputs,
                timeout_s=max(1.0, time_budget - (time.time() - t_start)),
                spec_consts=consts, width=width)
            cost = sum(op_cost(p[0]) for p in prog)
            if ok and cost_cap is not None and cost >= cost_cap:
                continue
            if ok:
                if verbose:
                    msg = (f"      ★ SMT : programme de {m} instr. (coût {cost}) "
                           f"prouvé équivalent en {time.time() - t_start:.1f}s")
                    if free_vals:
                        msg += "  constantes libres : " + ", ".join(
                            f"0x{v:x}" for v in free_vals)
                    if sketch:
                        msg += f"  esquisse : {len(sketch)} instr. verrouillées"
                    print(msg)
                return (prog, cand_consts, cost, "FOUND")
            if cex is None or cex in cex_seen or len(tests) >= max_points:
                break
            cex_seen.add(cex)
            tests.append(cex)
            remember_cex(width, n_inputs, cex)
            if verbose:
                msg = f"      ↻ CEX SMT x=0x{cex[0]:016x}"
                if n_inputs >= 2:
                    msg += f" y=0x{cex[1]:016x}"
                print(msg)
    return (None, list(consts), 0, "NO_CANDIDATE")


def smt_synthesize(spec_prog, consts, n_inputs, max_instrs=6, max_points=32,
                   time_budget=600, cost_cap=None, verbose=True):
    """API historique V13 (3-tuple) — inchangée, width=64, sans constantes libres."""
    prog, _c, cost, status = synthesize_with_consts(
        spec_prog, consts, n_inputs, max_instrs=max_instrs, max_points=max_points,
        time_budget=time_budget, cost_cap=cost_cap, verbose=verbose,
        free_consts=0, width=64)
    return (prog, cost, status)
