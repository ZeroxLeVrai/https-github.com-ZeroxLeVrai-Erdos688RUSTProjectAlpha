"""Tests 0.4.1 (roadmap 9) — mineur massif « Ruler/babble » (rulepack).

Le mineur est HORS-LIGNE : e-graph uniquement (aucun oracle externe).
Sans Lean les candidates restent UNPROVED — et une règle UNPROVED n'est
jamais applicable (load_pack proved_only, load_proved_rules inchangé).
"""

import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AEGIS = os.path.join(ROOT, "aegis_bv")
for _p in (AEGIS, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class TestMinePack(unittest.TestCase):
    def test_mine_pack_finds_candidates_without_lean(self):
        from rulepack import mine_pack
        rules, stats = mine_pack(budget_specs=128, max_ops=2, arity=2,
                                 width=64)
        self.assertEqual(stats["examined"], 128)
        self.assertEqual(stats["candidates"], len(rules))
        self.assertEqual(stats["proved"],
                         sum(1 for r in rules
                             if r["proof_status"] == "LEAN_OK"))
        for r in rules:
            self.assertEqual(r["proof_status"], "UNPROVED")

    def test_keys_unique_and_dedup_incremental(self):
        from rulepack import export_pack, load_pack, mine_pack
        rules, _ = mine_pack(budget_specs=128, max_ops=2, arity=2, width=64)
        self.assertEqual(len({r["key"] for r in rules}), len(rules))
        tmp = os.path.join(tempfile.mkdtemp(), "pack.json")
        export_pack(rules, tmp)
        keys = {r["key"] for r in load_pack(tmp, proved_only=False)}
        rules2, stats2 = mine_pack(budget_specs=128, max_ops=2, arity=2,
                                   width=64, exclude_keys=keys)
        self.assertEqual(stats2["candidates"], 0)

    def test_pack_roundtrip_and_proved_only(self):
        from rulepack import export_pack, load_pack, mine_pack
        rules, _ = mine_pack(budget_specs=64, max_ops=2, arity=2, width=64)
        tmp = os.path.join(tempfile.mkdtemp(), "pack.json")
        doc = export_pack(rules, tmp)
        self.assertEqual(doc["pack_version"], "0.4.1")
        self.assertEqual(doc["proved"], 0)
        self.assertEqual(doc["unproved"], len(rules))
        self.assertEqual(load_pack(tmp), [])
        self.assertEqual(len(load_pack(tmp, proved_only=False)), len(rules))
        with open(tmp, encoding="utf-8") as f:
            raw = json.load(f)
        self.assertIn("rules_version", raw)
        self.assertIn("ir_semantics_version", raw)

    def test_pack_unproved_never_loads_as_proved(self):
        """Fail-closed : aucune règle UNPROVED ne peut atteindre le
        magasin de règles LEAN_OK (record_rule reste la seule porte)."""
        from rulepack import load_proved_rules, mine_pack
        before = len(load_proved_rules())
        mine_pack(budget_specs=64, max_ops=2, arity=2, width=64)
        self.assertEqual(len(load_proved_rules()), before)


if __name__ == "__main__":
    unittest.main()
