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

"""ga.selection = "niches": GAtor's fitness sharing in the GA's tournament."""

import unittest

import numpy as np

from cryal.config import Config
from cryal.genetic import niche_labels, shared_fitness, tournament


def rec(i, e, g=None):
    return {"id": i, "energy": e, "space_group_relaxed": {"0.1": g} if g else None}


class TestNiches(unittest.TestCase):

    def test_by_space_group_unknown_groups_are_niches_of_their_own(self):
        pop = [rec(1, -3, 14), rec(2, -2, 14), rec(3, -1, 2), rec(4, 0)]
        cfg = Config(ga_selection="niches", ga_niche_by="space_group")
        self.assertEqual(niche_labels(pop, cfg, None), [0, 0, 1, 2])

    def test_a_crowded_niche_shares_its_fitness(self):
        pop = [rec(1, -3.0), rec(2, -2.9), rec(3, -2.8), rec(4, -2.0), rec(5, -1.0)]
        s = shared_fitness(pop, [0, 0, 0, 1, 2])
        # Alone, the best (id 1) has 1.0; shared by three it falls below id 4.
        self.assertGreater(s[4], s[1])
        self.assertAlmostEqual(max(s.values()), 1.0)
        self.assertEqual(s[5], 0.0)                       # the worst energy

    def test_the_tournament_follows_the_score_when_given(self):
        pop = [rec(1, -3.0), rec(2, -1.0)]
        rng = np.random.default_rng(0)
        self.assertEqual(tournament(pop, 2, rng)["id"], 1)
        self.assertEqual(tournament(pop, 2, rng, score={1: 0.2, 2: 0.9})["id"], 2)

    def test_niches_need_a_run_that_breeds(self):
        import os, tempfile
        from cryal.config import load_config
        d = tempfile.mkdtemp()
        p = os.path.join(d, "c.toml")
        with open(p, "w") as f:
            f.write('[general]\nmolecule = "examples/benzene.xyz"\n'
                    '[backend]\nengine = "ase"\n[backend.ase]\n'
                    'calculator = "tests.stub_calculator.StubCalculator"\n'
                    '[ga]\nselection = "niches"\n')
        with self.assertRaisesRegex(ValueError, "breeds none"):
            load_config(p)


class TestAGaRunWithFingerprintNiches(unittest.TestCase):
    """The fingerprint path end to end: affinity propagation on real structures."""

    def test_each_generation_reports_its_niches(self):
        import logging, os, shutil, tempfile
        from ase.io import write
        from cryal.genetic import GeneticSearch
        from cryal.search import run_search
        from tests.test_genetic import BENZENE, CENTRES, SKEWED, crystal, run_config
        tmp = tempfile.mkdtemp(prefix="cryal_niches_")
        try:
            lg = logging.getLogger("cryal")
            for h in list(lg.handlers):
                lg.removeHandler(h); h.close()
            ref = os.path.join(tmp, "ref.cif")
            write(ref, crystal(BENZENE, SKEWED, CENTRES, np.random.default_rng(1)))
            cfg = run_config(os.path.join(tmp, "run"), algorithm="ga", Z=4,
                             energy_backend="oracle", oracle_reference=ref,
                             check_molecular_integrity=False, ga_selection="niches",
                             num_cycles=2, initial_structures=8, structures_per_cycle=6,
                             _volume_min_computed=4 * 78.11 / 0.602214076 / 1.6,
                             _volume_max_computed=4 * 78.11 / 0.602214076 / 0.8)
            run_search(cfg, GeneticSearch())
            with open(os.path.join(cfg.output_dir, "cryal.log")) as f:
                lines = [ln for ln in f if "GA niches (fingerprint)" in ln]
            self.assertEqual(len(lines), 2, lines)          # one per generation
            self.assertNotIn("did not converge", "".join(lines))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
