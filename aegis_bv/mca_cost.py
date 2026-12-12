# Aegis-bv 0.4.1 — shim de compatibilité.
#
# L'implémentation du modèle de coût matériel llvm-mca est CONSOLIDÉE dans
# `uarch_twin.py` (un seul module pour le coût matériel : llvm-mca + jumeau
# micro-architectural). Ce module reste importable pour le pipeline, le CLI,
# les tests et les intégrations existantes : tous les noms publics sont
# ré-exportés à l'identique (fail-soft inchangé).
#
# SONORITÉ (inchangée) : ces fonctions ne sont qu'une CLÉ DE CLASSEMENT des
# candidats déjà valides — les oracles Bitwuzla + Lean 4 restent les juges
# finaux. Elles ne produisent jamais de candidat et ne modifient aucune preuve.

import os  # noqa: F401  (ré-export : contracte des tests mockant mca_cost.os)
import shutil  # noqa: F401  (ré-export : mock.patch.object(mca_cost.shutil, …))
import subprocess  # noqa: F401  (ré-export : mock.patch.object(mca_cost.subprocess, …))

try:  # convention d'import à plat du dépôt, avec repli paquet
    import uarch_twin as _impl
except ImportError:  # pragma: no cover - contexte paquet pur
    from aegis_bv import uarch_twin as _impl

MCA_TIMEOUT_S = _impl.MCA_TIMEOUT_S
_UNAME_CPU = _impl._UNAME_CPU
_memo = _impl._memo

_resolve_cpu = _impl._resolve_cpu
_ty = _impl._ty
emit_llvm = _impl.emit_llvm
parse_mca_output = _impl.parse_mca_output
mca_metrics = _impl.mca_metrics
bench_before_after = _impl.bench_before_after
rank_key_fn = _impl.rank_key_fn
