# Copyright 2026 Raúl Rodolfo Flores Mena
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
[active_learning] initial_design = "maximin": cycle 0 generates
initial_pool_factor times as many structures and keeps a spread-out subset,
space group by space group.
"""

import json
import logging
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from ase import Atoms

from cryal import structure_gen as G
from cryal.config import Config, load_config
from tests.test_genetic import BENZENE, run_config


def toy(a, sg, b=10.0):
    """One H atom in an orthorhombic a x b x 10 cell: its GP features differ only in a, b and density."""
    return {"atoms": Atoms("H", cell=[a, b, 10.0], pbc=True), "space_group": sg, "source": f"random_sg{sg}"}


def toy_cfg():
    return Config(Z=1, mol_weight=1.008, gp_anisotropy=False)


class TestConfig(unittest.TestCase):

    def _load(self, text):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        p = os.path.join(d, "cryal.toml")
        with open(p, "w") as f:
            f.write(f'[general]\nmolecule = "{BENZENE}"\nZ = 2\n' + text)
        return load_config(p)

    def test_defaults(self):
        c = Config()
        self.assertEqual((c.initial_design, c.initial_pool_factor), ("random", 3.0))

    def test_toml(self):
        c = self._load('[active_learning]\ninitial_design = "maximin"\ninitial_pool_factor = 5\n')
        self.assertEqual((c.initial_design, c.initial_pool_factor), ("maximin", 5.0))

    def test_bad_values(self):
        with self.assertRaises(ValueError) as ctx:
            self._load('[active_learning]\ninitial_design = "lhs"\n')
        self.assertIn("active_learning.initial_design", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            self._load('[active_learning]\ninitial_pool_factor = 0.5\n')
        self.assertIn("active_learning.initial_pool_factor", str(ctx.exception))


class TestSelection(unittest.TestCase):

    def test_quotas_follow_the_draws(self):
        self.assertEqual(G._quotas({14: 6, 2: 3, 4: 3}, 4), {14: 2, 2: 1, 4: 1})
        # 5:4:3 of 4 = 1.67, 1.33, 1.00: the largest remainder goes to 14
        self.assertEqual(G._quotas({14: 5, 2: 4, 4: 3}, 4), {14: 2, 2: 1, 4: 1})
        self.assertEqual(sum(G._quotas({1: 7, 2: 11, 3: 2}, 9).values()), 9)
        self.assertEqual(G._quotas({14: 2, 2: 1}, 10), {14: 2, 2: 1})       # cannot keep more than exist

    def test_greedy_maximin_spreads(self):
        X = np.arange(10.0)[:, None]                 # points 0..9 on a line
        pick = sorted(G._greedy_maximin(X, 3))
        self.assertEqual(pick[0], 0); self.assertEqual(pick[-1], 9)
        self.assertGreaterEqual(min(np.diff(X[pick, 0])), 4.0)
        self.assertEqual(sorted(G._greedy_maximin(X, 20)), list(range(10)))

    def test_near_duplicates_are_not_both_kept(self):
        # a clump of five nearly equal cells and three distinct ones; keep 4 of 8
        pool = [toy(10.0 + 0.001 * i, 1) for i in range(5)] + [toy(14.0, 1), toy(18.0, 1), toy(12.0, 1, b=16.0)]
        keep = G.select_maximin(pool, 4, toy_cfg())
        self.assertEqual(len(keep), 4)
        self.assertEqual(sum(1 for i in keep if i < 5), 1)

    def test_features_are_standardised(self):
        """Distances in z-scores, as the GP sees them: unscaled, the 0-10 feature would decide alone (picks 0, 1, 3)."""
        X = np.array([[0.0, 0.0], [10.0, 0.0], [9.0, 0.2], [5.0, 0.05]])
        pool = [toy(10.0, 1) for _ in range(4)]
        cfg = Config(Z=1, mol_weight=1.008, gp_anisotropy=True)
        with mock.patch("cryal.gp_model.features_from_atoms", side_effect=list(X)) as f:
            keep = G.select_maximin(pool, 3, cfg)
        self.assertEqual(keep, [0, 1, 2])
        self.assertTrue(all(c.kwargs.get("use_anisotropy") is True for c in f.call_args_list))

    def test_space_groups_keep_their_share(self):
        pool = [toy(10.0 + i, 14) for i in range(6)] + [toy(10.0 + i, 2) for i in range(3)] + \
               [toy(10.0 + i, 4) for i in range(3)]
        keep = G.select_maximin(pool, 4, toy_cfg())
        groups = [pool[i]["space_group"] for i in keep]
        self.assertEqual((groups.count(14), groups.count(2), groups.count(4)), (2, 1, 1))
        self.assertEqual(keep, sorted(keep))


class TestGenerateInitial(unittest.TestCase):

    def _log(self):
        log = logging.getLogger("cryal.test.initial")
        log.propagate = False
        return log

    def test_random_is_the_plain_generator(self):
        cfg = run_config("unused")
        with mock.patch.object(G, "generate_structures", return_value=["x"] * 6) as gen, \
             mock.patch.object(G, "select_maximin") as sel:
            out = G.generate_initial(BENZENE, cfg, 6, logger=self._log())
        gen.assert_called_once()
        self.assertEqual(gen.call_args.args[2], 6)
        sel.assert_not_called()
        self.assertEqual(out, ["x"] * 6)

    def test_maximin_generates_the_pool_and_keeps_n(self):
        cfg = run_config("unused", initial_design="maximin", initial_pool_factor=2.5)
        real = G.generate_structures
        with mock.patch.object(G, "generate_structures", side_effect=real) as gen:
            out = G.generate_initial(BENZENE, cfg, 6, logger=self._log())
        self.assertEqual(gen.call_args.args[2], 15)
        self.assertEqual(len(out), 6)
        self.assertTrue(all(s["source"].startswith("random_sg") for s in out))


class TestWiring(unittest.TestCase):
    """Both cycle-0 paths (BACH and the other searches) go through generate_initial."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_initial_")
        lg = logging.getLogger("cryal")
        for h in list(lg.handlers):
            lg.removeHandler(h); h.close()

    def tearDown(self):
        lg = logging.getLogger("cryal")
        for h in list(lg.handlers):
            lg.removeHandler(h); h.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _cycle0(self, out):
        with open(os.path.join(out, "database.json")) as f:
            return [r for r in json.load(f) if r["cycle"] == 0]

    def test_bach_cycle0(self):
        from cryal.active_learning import run as bach
        out = os.path.join(self.tmp, "bach")
        with mock.patch("cryal.active_learning.generate_initial", side_effect=G.generate_initial) as gi:
            bach(run_config(out, log_level="WARNING", num_cycles=1, initial_design="maximin"))
        gi.assert_called_once()
        self.assertEqual(len(self._cycle0(out)), 6)

    def test_random_search_cycle0(self):
        from cryal import search as S
        out = os.path.join(self.tmp, "random")
        with mock.patch("cryal.search.generate_initial", side_effect=G.generate_initial) as gi:
            S.run_random(run_config(out, log_level="WARNING", num_cycles=1, initial_design="maximin"))
        gi.assert_called_once()
        self.assertEqual(len(self._cycle0(out)), 6)


if __name__ == "__main__":
    unittest.main()
