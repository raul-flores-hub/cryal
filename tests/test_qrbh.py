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

"""Basin hopping's QR-BH options: keep_symmetry, prune and trajectory_length.

What has to hold: a walker's history splits into trajectories at its
restarts; a trajectory is cut when it accepts a minimum an older trajectory
of another walker visited, never for its own history and never for a younger
one; trajectory_length cuts after that many cycles; and in a run, cut walkers
restart from fresh structures, symmetric moves keep their group, and all of
it is in the database.
"""

import json
import logging
import os
import shutil
import tempfile
import unittest

from ase.io import write

from cryal.basin_hopping import cut_reason, history, positions
from cryal.config import Config


def rec(i, cycle, e, rho, **kw):
    return dict(id=i, cycle=cycle, energy=e, density=rho, source=kw.pop("source", "random_sg2"), **kw)


class TestTrajectories(unittest.TestCase):

    def setUp(self):
        # Two walkers from cycle 0's two lowest. Same structure = same energy
        # and density here (no molecule given, so no fingerprints).
        self.cfg = Config(Z=2, bh_walkers=2, bh_prune=True)
        self.records = [
            rec(1, 0, -10.0, 1.00), rec(2, 0, -9.0, 1.10),
            rec(3, 1, -10.5, 1.20, walker=0, accepted=True, source="hop_rotation"),
            rec(4, 1, -9.5, 1.30, walker=1, accepted=True, source="hop_restart"),
        ]

    def test_a_restart_starts_a_new_trajectory(self):
        h = history(self.records, self.cfg)
        self.assertEqual([[r['id'] for r in t['visited']] for t in h[0]], [[1, 3]])
        self.assertEqual([[r['id'] for r in t['visited']] for t in h[1]], [[2], [4]])
        self.assertEqual({w: r['id'] for w, r in positions(self.records, self.cfg).items()},
                         {0: 3, 1: 4})

    def test_meeting_an_older_trajectory_cuts_the_younger(self):
        # Walker 1's new trajectory (started at record 4) accepts the minimum
        # walker 0 visited at record 3.
        self.records.append(rec(5, 2, -10.5, 1.20, walker=1, accepted=True, source="hop_strain"))
        h = history(self.records, self.cfg)
        self.assertIn("walker 0's older trajectory", cut_reason(1, h, 2, self.cfg))

    def test_meeting_a_younger_one_does_not_cut_the_older(self):
        # Walker 0 (the older) accepts the minimum of walker 1's younger trajectory.
        self.records.append(rec(5, 2, -9.5, 1.30, walker=0, accepted=True, source="hop_strain"))
        h = history(self.records, self.cfg)
        self.assertIsNone(cut_reason(0, h, 2, self.cfg))

    def test_returning_to_its_own_history_does_not_cut(self):
        self.records.append(rec(5, 2, -10.0, 1.00, walker=0, accepted=True, source="hop_strain"))
        h = history(self.records, self.cfg)
        self.assertIsNone(cut_reason(0, h, 2, self.cfg))

    def test_returning_to_its_own_earlier_trajectory_does_not_cut(self):
        # Walker 1 restarted at record 4; it now accepts the minimum where its
        # earlier trajectory started (record 2). Its own history, not another's.
        self.records.append(rec(5, 2, -9.0, 1.10, walker=1, accepted=True, source="hop_strain"))
        h = history(self.records, self.cfg)
        self.assertIsNone(cut_reason(1, h, 2, self.cfg))

    def test_a_trajectory_of_the_set_length_ends(self):
        cfg = Config(Z=2, bh_walkers=2, bh_trajectory_length=2)
        h = history(self.records, cfg)
        self.assertIsNone(cut_reason(0, h, 1, cfg))
        self.assertIn("ran 2 cycle(s)", cut_reason(0, h, 2, cfg))
        self.assertIsNone(cut_reason(1, h, 2, cfg))          # restarted in cycle 1


class TestARun(unittest.TestCase):
    """The three options together, scored by the oracle (cheap, no relaxation)."""

    def test_cut_walkers_restart_and_symmetric_moves_keep_their_group(self):
        from cryal.basin_hopping import BasinHopping
        from cryal.search import run_search
        from tests.test_ga_symmetry import generated
        from tests.test_genetic import run_config
        tmp = tempfile.mkdtemp(prefix="cryal_qrbh_")
        try:
            lg = logging.getLogger("cryal")
            for h in list(lg.handlers):
                lg.removeHandler(h); h.close()
            ref = os.path.join(tmp, "ref.cif")
            write(ref, generated(14, 4, 1)[0])
            cfg = run_config(os.path.join(tmp, "run"), algorithm="basin_hopping", Z=4,
                             space_groups=[14], sg_weights=[1.0], min_cell_axis=3.5,
                             energy_backend="oracle", oracle_reference=ref,
                             check_molecular_integrity=False, log_level="WARNING",
                             bh_walkers=2, bh_keep_symmetry=True, bh_prune=True,
                             bh_trajectory_length=1, num_cycles=4,
                             initial_structures=6, structures_per_cycle=4,
                             max_no_improve_cycles=10,
                             _volume_min_computed=4 * 78.11 / 0.602214076 / 1.6,
                             _volume_max_computed=4 * 78.11 / 0.602214076 / 0.8)
            run_search(cfg, BasinHopping())
            with open(os.path.join(cfg.output_dir, "database.json")) as f:
                records = json.load(f)
            sources = [r["source"] for r in records]
            self.assertTrue(any(r.get("cut") for r in records), sources)
            restarts = [r for r in records if r["source"] == "hop_restart"]
            self.assertTrue(restarts, sources)
            # The best of a walker's restarts is taken without Metropolis.
            for cycle in {r["cycle"] for r in restarts}:
                for w in {r["walker"] for r in restarts if r["cycle"] == cycle}:
                    group = [r for r in restarts if r["cycle"] == cycle and r["walker"] == w]
                    best = min(group, key=lambda r: r["energy"])
                    self.assertTrue(best["accepted"])
            self.assertTrue(any(s.endswith("_sym") for s in sources), sources)
            for r in records:
                if r["source"].endswith("_sym"):
                    self.assertEqual(r["space_group"], 14)
                    self.assertEqual(r["space_group_relaxed"]["0.1"], 14)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
