"""Aegis-bv — Cache persistant content-addressed, multi-largeur, thread-safe.

AEGIS_CACHE (repli V13_CACHE pour compatibilité). `_invalidate` recharge frais
sous verrou. Preuve liée à (prog, consts, width), rejeu Lean à chaque hit.
"""

import json
import os
import sqlite3
import threading

from ir import (ICMPS, MASK, OPS, SHIFTS, SELECT, SIMD_OPS, mask_for,
                shift_amt, op_cost, prog_cost, prog_to_lean)

IR_SEMANTICS_VERSION = "v16-conv-sem-1"
COST_MODEL_VERSION = "v13-unit-mul5-v1"
_IO_LOCK = threading.RLock()


def _cache_path():
    return os.environ.get("AEGIS_CACHE", os.environ.get("V13_CACHE",
                          os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       ".cache", "verified_cache.json")))


def _sqlite_enabled():
    path = _cache_path().lower()
    return path.endswith(".sqlite") or path.endswith(".sqlite3") or path.endswith(".db")


def _sqlite_connect():
    import sqlite3
    path = _cache_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS verified_cache "
        "(fingerprint TEXT PRIMARY KEY, entry TEXT NOT NULL)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS verified_cache_cost "
        "ON verified_cache(json_extract(entry, '$.cost'))")
    return conn


def canon_ir(prog, consts, n_inputs, width=64):
    m = mask_for(width)
    parts = [f"arity={n_inputs}", "consts=" + ",".join(str(c & m) for c in consts)]
    for p in prog:
        op, r1, r2, r3 = p[0], p[1], p[2], p[3]
        amt = shift_amt(p, consts, n_inputs, width) if op in SHIFTS or op == "vshl32" else 0
        parts.append(f"{op}:{r1},{r2},{r3},{amt}")
    text = ";".join(parts)
    if width != 64:
        text += f"|width={width}"
    return text


def fingerprint(prog, consts, n_inputs, width=64):
    import hashlib
    return hashlib.sha256(canon_ir(prog, consts, n_inputs, width).encode()).hexdigest()


def _validate_prog(prog, consts, n_inputs, width=64):
    if not isinstance(prog, list) or not prog:
        return False
    if not isinstance(n_inputs, int) or isinstance(n_inputs, bool) or n_inputs < 1:
        return False
    if not isinstance(consts, list):
        return False
    n_base = n_inputs + len(consts)
    for i, p in enumerate(prog):
        if not isinstance(p, (list, tuple)) or len(p) < 4:
            return False
        op, r1, r2, r3 = p[0], p[1], p[2], p[3]
        if op not in OPS:
            return False
        # À l'instruction i : registres de base + sorties 0..i-1 uniquement.
        reg_limit = n_base + i
        for r in (r1, r2, r3):
            if (not isinstance(r, int) or isinstance(r, bool)
                    or not 0 <= r < reg_limit):
                return False
        if op in SIMD_OPS and width != 128:
            return False
        if op in SHIFTS and not (n_inputs <= r2 < n_base):
            return False
        if op in ("vshl32", "vpshufb") and not (n_inputs <= r2 < n_base):
            return False
        if op in ICMPS and r1 == r2:
            return False
        if op == SELECT and r2 == r3:
            return False
        if op == "vxor128" and r1 == r2:
            return False
    return True


def _load():
    if _sqlite_enabled():
        try:
            with _sqlite_connect() as conn:
                rows = conn.execute(
                    "SELECT fingerprint, entry FROM verified_cache").fetchall()
                return {fp: json.loads(entry) for fp, entry in rows}
        except (OSError, ValueError, sqlite3.Error):
            return {}
    try:
        with open(_cache_path()) as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {}


def _store(data):
    if _sqlite_enabled():
        try:
            with _sqlite_connect() as conn:
                conn.execute("DELETE FROM verified_cache")
                conn.executemany(
                    "INSERT INTO verified_cache(fingerprint, entry) VALUES (?, ?)",
                    [(fp, json.dumps(entry, sort_keys=True))
                     for fp, entry in data.items()])
            return
        except (OSError, sqlite3.Error):
            return
    path = _cache_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    import tempfile
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _invalidate(fp):
    with _IO_LOCK:
        data = _load(); data.pop(fp, None); _store(data)


def build_entry(name, spec_prog, spec_consts, cand_prog, cand_consts, n_inputs,
                lean_code, cost=None, width=64, search_mode=None):
    import hashlib
    return {"name": name, "prog": [list(p) for p in cand_prog], "consts": list(cand_consts),
            "cost": cost if cost is not None else prog_cost(cand_prog), "lean": lean_code,
            "lean_sha": hashlib.sha256(lean_code.encode()).hexdigest(),
            "cert_sha": cert_sha(lean_code, cand_prog, cand_consts,
                                 cost if cost is not None else prog_cost(cand_prog)),
            "ir_semantics_version": IR_SEMANTICS_VERSION, "cost_model_version": COST_MODEL_VERSION,
            "proof_status": "LEAN_OK", "n_inputs": n_inputs, "width": width,
            # Mode de RECHERCHE du run producteur ("fast"/"exhaustive") —
            # None pour les entrées antérieures à ce champ. Un cache hit sans
            # cette information est un angle mort en mode strict (review :
            # un PROVED fast-path servi du cache passerait sans audit).
            "search_mode": search_mode,
            "spec_prog": [list(p) for p in spec_prog], "spec_consts": list(spec_consts)}


def cert_sha(lean_code, prog, consts, cost):
    """Signature d'intégrité du certificat stocké (mode --trust-cache) :
    SHA-256 sur (preuve Lean, programme, constantes, coût). Une entrée sans
    signature — ou dont la signature ne colle plus — est toujours re-jouée
    par Lean (comportement par défaut inchangé)."""
    import hashlib
    payload = json.dumps({
        "lean": lean_code or "",
        "prog": [list(p) for p in prog],
        "consts": list(consts),
        "cost": cost,
        "ir_semantics_version": IR_SEMANTICS_VERSION,
        "cost_model_version": COST_MODEL_VERSION,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def lookup(fp, name, spec_prog, spec_consts, n_inputs, verify_fn, width=64,
           trust=False):
    try:
        expected_fp = fingerprint(spec_prog, spec_consts, n_inputs, width)
    except Exception:
        return None
    if not isinstance(fp, str) or fp != expected_fp:
        return None
    with _IO_LOCK:
        data = _load()
    entry = data.get(fp)
    if not entry:
        return None

    def reject():
        _invalidate(fp); return None

    if (entry.get("ir_semantics_version") != IR_SEMANTICS_VERSION
            or entry.get("cost_model_version") != COST_MODEL_VERSION):
        return reject()
    if entry.get("width", 64) != width:
        return reject()
    stored_spec = entry.get("spec_prog")
    stored_consts = entry.get("spec_consts")
    stored_n_inputs = entry.get("n_inputs")
    if not isinstance(stored_spec, list) or not isinstance(stored_consts, list):
        return reject()
    if stored_n_inputs != n_inputs:
        return reject()
    try:
        stored_fp = fingerprint(
            [tuple(p) for p in stored_spec], stored_consts,
            stored_n_inputs, width)
    except Exception:
        return reject()
    if stored_fp != fp:
        return reject()
    prog = entry.get("prog"); consts = entry.get("consts")
    if not isinstance(prog, list) or not isinstance(consts, list):
        return reject()
    if width not in (8, 16, 32, 64, 128):
        return reject()
    m = mask_for(width)
    if not all(isinstance(c, int) and 0 <= c <= m for c in consts):
        return reject()
    if not _validate_prog([tuple(p) for p in prog], consts, entry.get("n_inputs", n_inputs), width):
        return reject()
    if entry.get("cost") != prog_cost([tuple(p) for p in prog]):
        return reject()
    cand_prog = [tuple(p) for p in prog]; cand_consts = list(consts)
    try:
        from lean_judge import build_lean
        targ = prog_to_lean([tuple(p) for p in entry["spec_prog"]], entry["spec_consts"], n_inputs, None, width) \
            if entry.get("spec_prog") else prog_to_lean(cand_prog, cand_consts, n_inputs, None, width)
        cand = prog_to_lean(cand_prog, cand_consts, n_inputs, None, width)
        rebuilt = build_lean(entry.get("name", "aegis"), targ, cand, n_inputs, width=width)
    except Exception:
        return reject()
    import hashlib
    if hashlib.sha256(rebuilt.encode()).hexdigest() != entry.get("lean_sha"):
        return reject()
    # 0.4.1 — mode « confiance disque optionnelle » (--trust-cache) : une
    # entrée PORTANT une signature cert_sha valide est servie SANS re-jouer
    # Lean (< 5 ms au lieu de ~0,9 s par bloc). La re-vérification Lean
    # reste le DÉFAUT ; le trust exige une signature sur (preuve, prog,
    # consts, coût, versions) et est ignoré en mode strict TCB. Sans
    # signature ou en cas de divergence : re-joue Lean, comme avant.
    if trust and entry.get("cert_sha") is not None:
        expected = cert_sha(rebuilt, [tuple(p) for p in prog], consts,
                            entry.get("cost"))
        if expected == entry["cert_sha"]:
            entry["lean"] = rebuilt
            entry["replay_s"] = 0.0
            entry["trusted"] = True
            return entry
    import tempfile
    path = os.path.join(tempfile.gettempdir(), f"aegis_cache_{fp[:12]}.lean")
    status, _info, dt = verify_fn(rebuilt, path, n_inputs)
    if status != "OK":
        return reject()
    entry["lean"] = rebuilt; entry["replay_s"] = round(dt, 2)
    return entry


def store(fp, entry):
    import hashlib
    with _IO_LOCK:
        data = _load()
        if "ir_semantics_version" not in entry:
            entry = dict(entry, ir_semantics_version=IR_SEMANTICS_VERSION,
                         cost_model_version=COST_MODEL_VERSION,
                         lean_sha=hashlib.sha256(entry.get("lean", "").encode()).hexdigest(),
                         proof_status=entry.get("proof_status", "LEAN_OK"), width=entry.get("width", 64))
        data[fp] = entry; _store(data)


def clear():
    with _IO_LOCK:
        if _sqlite_enabled():
            try:
                os.remove(_cache_path())
            except OSError:
                pass
            return
        try:
            os.remove(_cache_path())
        except OSError:
            pass


def stats():
    return {"entries": len(_load()), "path": _cache_path()}
