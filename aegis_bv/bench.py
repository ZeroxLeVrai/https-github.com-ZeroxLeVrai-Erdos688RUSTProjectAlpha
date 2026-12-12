#!/usr/bin/env python3
"""Aegis-bv — Benchmark & télémétrie (shim de compatibilité 0.4.1).

L'implémentation est CONSOLIDÉE dans `bench_compare.py` (un seul module pour
les benchmarks : panel reproducible + télémétrie Rust/SMT/Lean). Ce fichier
reste exécutable avec la CLI historique — le CI (`python aegis_bv/bench.py
--quick …`) est inchangé.

    python3 aegis_bv/bench.py
    python3 aegis_bv/bench.py --quick --threads 1
    python3 aegis_bv/bench.py --json bench.json
    python3 aegis_bv/bench.py --compare /chemin/aegis_engine_reference
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:  # convention d'import à plat du dépôt, avec repli paquet
    import bench_compare as _impl
except ImportError:  # pragma: no cover - contexte paquet pur
    from aegis_bv import bench_compare as _impl

TARGETS = _impl.TARGETS
PANEL = _impl.PANEL
full_tests = _impl.full_tests
telemetry_one = _impl.telemetry_one
telemetry_main = _impl.telemetry_main
main = _impl.main


if __name__ == "__main__":
    sys.exit(telemetry_main())
