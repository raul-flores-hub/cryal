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

"""Stopping by completeness: how much of the low-energy landscape a run has seen.

What has to hold: both estimators give their textbook values on known
counts; only structures in the energy window count, grouped by the
[duplicates] rule; the rule never stops before cycle 1 has finished nor with
fewer than 20 observations, and uses the estimator chosen; and a run whose
structures keep coming back stops on it, with the estimate in its report.
"""

import json
import logging
import os
import shutil
import tempfile
import unittest

import numpy as np

from cryal.backends import EnergyBackend, register
from cryal.completeness import KJ_PER_EV, estimates, should_stop, species
from cryal.config import Config


class TestEstimators(unittest.TestCase):

    def test_known_counts(self):
        # Four structures seen 3, 1, 1 and 2 times: n = 7, f1 = 2, f2 = 1.
        e = estimates([3, 1, 1, 2])
        self.assertEqual((e['observations'], e['distinct'], e['singletons'], e['doubletons']),
                         (7, 4, 2, 1))
        self.assertAlmostEqual(e['chao1_richness'], 4 + 2 * 1 / (2 * 2))
        self.assertAlmostEqual(e['chao1'], 4 / 4.5)
        self.assertAlmostEqual(e['good_turing'], 1 - 2 / 7)

    def test_nothing_seen_once_is_complete(self):
        e = estimates([2, 3, 2])
        self.assertEqual((e['chao1'], e['good_turing']), (1.0, 1.0))

    def test_only_the_window_counts_grouped_by_duplicates(self):
        cfg = Config(Z=2, completeness_window=10.0)
        top = 10.0 * 2 / KJ_PER_EV                   # the window, in eV per cell
        rec = lambda i, e, rho: {'id': i, 'energy': e, 'density': rho}
        records = [rec(1, -5.0, 1.0), rec(2, -5.0, 1.0), rec(3, -4.9, 1.2),
                   rec(4, -5.0 + 1.01 * top, 1.4)]   # just outside
        self.assertEqual(sorted(species(records, cfg)), [1, 2])


class TestTheRule(unittest.TestCase):

    def est(self, chao1, gt, n=30):
        return {'observations': n, 'chao1': chao1, 'good_turing': gt}

    def test_off_by_default(self):
        self.assertIsNone(should_stop(self.est(1.0, 1.0), Config(), 5))

    def test_not_before_cycle_one_has_finished_nor_with_few_observations(self):
        cfg = Config(stop_completeness=0.9)
        self.assertIsNone(should_stop(self.est(1.0, 1.0), cfg, 1))
        self.assertIsNone(should_stop(self.est(1.0, 1.0, n=19), cfg, 3))
        self.assertIn("chao1", should_stop(self.est(1.0, 1.0), cfg, 2))

    def test_the_chosen_estimator_decides(self):
        cfg = Config(stop_completeness=0.9, completeness_estimator="good_turing")
        self.assertIsNone(should_stop(self.est(0.95, 0.5), cfg, 3))
        self.assertIn("good_turing", should_stop(self.est(0.5, 0.95), cfg, 3))


@register
class TwoMinimaBackend(EnergyBackend):
    """Every candidate relaxes to one of two fixed benzene crystals, in turn."""
    name = "test_two_minima"
    thread_safe = True
    calls = 0

    def relax(self, atoms, step_dir, logger=None):
        from tests.test_genetic import BENZENE, CENTRES, SKEWED, crystal
        TwoMinimaBackend.calls += 1
        seed = 1 + TwoMinimaBackend.calls % 2
        # 0.1 eV apart per cell: both inside the 10 kJ/mol-per-molecule window.
        return crystal(BENZENE, SKEWED, CENTRES, np.random.default_rng(seed)), -100.0 - 0.1 * seed


class TestARun(unittest.TestCase):

    def test_a_run_that_keeps_finding_the_same_structures_stops(self):
        from cryal.search import RandomSearch, run_search
        from tests.test_genetic import run_config
        tmp = tempfile.mkdtemp(prefix="cryal_complete_")
        try:
            lg = logging.getLogger("cryal")
            for h in list(lg.handlers):
                lg.removeHandler(h); h.close()
            cfg = run_config(os.path.join(tmp, "run"), algorithm="random", Z=4,
                             energy_backend="test_two_minima", energy_sanity_max=None,
                             check_molecular_integrity=False, num_cycles=6,
                             initial_structures=12, structures_per_cycle=12,
                             max_no_improve_cycles=50, stop_completeness=0.99,
                             _volume_min_computed=4 * 78.11 / 0.602214076 / 1.6,
                             _volume_max_computed=4 * 78.11 / 0.602214076 / 0.8)
            run_search(cfg, RandomSearch())
            with open(os.path.join(cfg.output_dir, "cryal.log")) as f:
                log = f.read()
            self.assertIn("Completeness criterion met", log)
            with open(os.path.join(cfg.output_dir, "database.json")) as f:
                self.assertEqual(max(r['cycle'] for r in json.load(f)), 1)   # stopped before cycle 2
            with open(os.path.join(cfg.output_dir, "final_report.json")) as f:
                est = json.load(f)['completeness']
            self.assertEqual((est['distinct'], est['chao1']), (2, 1.0))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
