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

"""[[level]]: every candidate relaxed by several backends in turn.

What has to hold: the levels run in the order written, each from the geometry
the last one left; the energy that counts is the last level's, and all of them
are kept; each level is checked on its own and a failure names the level; no
level inherits another's settings; a batched level gets its structures
together; a worker receives every level's files without two of them
colliding; and a run resumed with other levels is refused.
"""

import json
import logging
import os
import shutil
import tempfile
import unittest

import numpy as np
from ase import Atoms

from cryal.active_learning import CrystalDatabase, _evaluate_batch, check_levels
from cryal.backends import EnergyBackend, get_backend, is_batched, register
from cryal.backends.base import split_level_dir
from cryal.config import Config, level_config, load_config
from cryal.parallel import atoms_from_dict, atoms_to_dict, point_config_at, remote_job_paths


# --- two toy engines ------------------------------------------------------

CALLS = []


@register
class ShiftBackend(EnergyBackend):
    """Moves every atom 1 Å along x and answers a fixed energy.

    Two levels of it leave a structure 2 Å away from where it started, which
    is how the tests see that a level starts from the previous one's result.
    """
    name = "test_shift"
    thread_safe = True

    def relax(self, atoms, step_dir, logger=None):
        CALLS.append((self.name, os.path.basename(step_dir)))
        out = atoms.copy()
        out.positions[:, 0] += 1.0
        return out, float(self.cfg.ase_calculator_kwargs.get("energy", -1000.0))


@register
class BatchShiftBackend(ShiftBackend):
    """The same, but batched: records how many structures each call got."""
    name = "test_batch_shift"
    batched = True

    def batch_size(self):
        return 2

    def relax_batch(self, atoms_list, step_dirs, logger=None):
        CALLS.append((self.name, len(atoms_list)))
        return [(*self.relax(a, d), None) for a, d in zip(atoms_list, step_dirs)]


def crystal(shift=0.0):
    atoms = Atoms("C4", positions=[[2.0, 2.0, 2.0], [3.5, 2.0, 2.0],
                                   [2.0, 8.0, 2.0], [3.5, 8.0, 2.0]],
                  cell=np.eye(3) * 15.0, pbc=True)
    atoms.positions[2][1] += shift
    return atoms


TWO_LEVELS = """
[general]
molecule = "examples/benzene.xyz"
Z = 2
output_dir = "{out}"
[integrity]
enabled = false

[[level]]
name = "cheap"
engine = "{e1}"
{extra1}
[level.ase]
calculator = "tests.stub_calculator.StubCalculator"
calculator_kwargs = {{ energy = -1000.0 }}
[level.relaxation]
max_steps = 8

[[level]]
name = "dear"
engine = "{e2}"
[level.ase]
calculator = "tests.stub_calculator.StubCalculator"
calculator_kwargs = {{ energy = -2000.0 }}
"""


class Base(unittest.TestCase):

    def setUp(self):
        CALLS.clear()
        self.tmp = tempfile.mkdtemp(prefix="cryal_levels_")
        self.logger = logging.getLogger("cryal.test.levels")
        self.logger.propagate = False

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def load(self, body=None, e1="ase", e2="ase", extra1="", **fmt):
        body = body or TWO_LEVELS
        path = os.path.join(self.tmp, "cryal.toml")
        with open(path, "w") as f:
            f.write(body.format(out=os.path.join(self.tmp, "out"), e1=e1, e2=e2,
                                extra1=extra1, **fmt))
        return load_config(path)


class TestReading(Base):

    def test_the_levels_keep_the_order_they_are_written_in(self):
        cfg = self.load()
        self.assertEqual([lv["name"] for lv in cfg.levels], ["cheap", "dear"])
        self.assertEqual(cfg.energy_backend, "levels")

    def test_no_level_inherits_from_another(self):
        cfg = self.load()
        first, second = level_config(cfg, 0), level_config(cfg, 1)
        self.assertEqual(first.ase_max_steps, 8)
        self.assertEqual(second.ase_max_steps, Config().ase_max_steps)
        self.assertEqual(second.ase_calculator_kwargs, {"energy": -2000.0})
        self.assertEqual(second.levels, [])
        # Changing one level's configuration does not touch the run's.
        second.ase_calculator_kwargs["energy"] = 0.0
        self.assertEqual(cfg.levels[1]["set"]["ase_calculator_kwargs"], {"energy": -2000.0})

    def test_backend_and_levels_cannot_both_be_given(self):
        with self.assertRaisesRegex(ValueError, r"\[\[level\]\] and \[backend\]"):
            self.load(TWO_LEVELS + '\n[backend]\nengine = "ase"\n')

    def test_a_single_bracket_level_is_refused(self):
        body = ('[general]\nmolecule = "examples/benzene.xyz"\n'
                '[level]\nengine = "ase"\n')
        with self.assertRaisesRegex(ValueError, "double"):
            self.load(body)

    def test_an_unknown_key_names_the_level(self):
        with self.assertRaisesRegex(ValueError, r"level\[1\]\.ase\.calculatr.*calculator"):
            self.load(TWO_LEVELS.replace('calculator = "tests', 'calculatr = "tests', 1))

    def test_two_unnamed_levels_of_one_engine_must_be_named(self):
        body = TWO_LEVELS.replace('name = "cheap"\n', "").replace('name = "dear"\n', "")
        with self.assertRaisesRegex(ValueError, "two levels are named 'ase'"):
            self.load(body)

    def test_a_level_cannot_be_a_chain(self):
        with self.assertRaisesRegex(ValueError, "level 2"):
            self.load(e2="levels")

    def test_levels_cannot_be_chosen_as_an_engine(self):
        body = ('[general]\nmolecule = "examples/benzene.xyz"\n'
                '[backend]\nengine = "levels"\n')
        with self.assertRaisesRegex(ValueError, r"\[\[level\]\]"):
            self.load(body)

    def test_a_batched_level_makes_the_chain_batched(self):
        self.assertFalse(is_batched(self.load(e1="test_shift", e2="test_shift")))
        self.assertTrue(is_batched(self.load(e1="test_shift", e2="test_batch_shift")))


class TestOneCandidate(Base):

    def evaluate(self, cfg, atoms=None):
        backend = get_backend(cfg, self.logger)
        step = os.path.join(self.tmp, "steps", "cycle000_struct00001")
        return backend, step, backend.evaluate(atoms or crystal(), step, [], 4,
                                               logger=self.logger)

    def test_each_level_starts_where_the_last_one_ended(self):
        cfg = self.load(e1="test_shift", e2="test_shift")
        _, step, (relaxed, energy) = self.evaluate(cfg)
        np.testing.assert_allclose(relaxed.positions[:, 0] - crystal().positions[:, 0], 2.0)
        self.assertEqual(energy, -2000.0)                       # the last level's
        self.assertEqual(relaxed.info["level_energies"], [-1000.0, -2000.0])
        self.assertEqual(CALLS, [("test_shift", "level1_cheap"),
                                 ("test_shift", "level2_dear")])
        self.assertTrue(os.path.isdir(os.path.join(step, "level2_dear")))

    def test_a_failed_level_stops_the_chain_and_says_which(self):
        cfg = self.load(e1="test_shift", e2="test_shift",
                        extra1="energy_sanity_max = -5000.0")
        backend, step, (relaxed, energy) = self.evaluate(cfg)
        self.assertIsNone(relaxed)
        self.assertTrue(backend.last_rejection.startswith("level 1 (cheap): unrealistic"),
                        backend.last_rejection)
        self.assertEqual(len(CALLS), 1)                          # level 2 never ran
        self.assertFalse(os.path.exists(os.path.join(step, "level2_dear")))

    def test_the_overlap_gate_runs_once_before_any_level(self):
        cfg = self.load(e1="test_shift", e2="test_shift")
        bad = crystal()
        bad.positions[1] = bad.positions[0] + [0.3, 0, 0]
        backend, _, (relaxed, _) = self.evaluate(cfg, bad)
        self.assertIsNone(relaxed)
        self.assertEqual(CALLS, [])

    def test_with_real_relaxations(self):
        # The ase backend and its stub calculator, end to end.
        _, _, (relaxed, energy) = self.evaluate(self.load())
        self.assertEqual(energy, -2000.0)
        self.assertEqual(relaxed.info["level_energies"], [-1000.0, -2000.0])


class TestABatch(Base):

    def test_a_batched_level_gets_the_survivors_together(self):
        cfg = self.load(e1="test_batch_shift", e2="test_shift")
        backend = get_backend(cfg, self.logger)
        self.assertEqual(backend.batch_size(), 2)
        bad = crystal()
        bad.positions[1] = bad.positions[0] + [0.3, 0, 0]
        dirs = [os.path.join(self.tmp, "steps", f"s{i}") for i in range(3)]
        out = backend.evaluate_batch([crystal(), bad, crystal(0.5)], dirs, [], 4,
                                     logger=self.logger)
        self.assertEqual(CALLS[0], ("test_batch_shift", 2))      # the gate kept two
        self.assertIsNone(out[1][0])
        for i in (0, 2):
            self.assertEqual(out[i][1], -2000.0)
            self.assertEqual(out[i][0].info["level_energies"], [-1000.0, -2000.0])

    def test_a_batched_engine_names_each_structure_after_its_candidate(self):
        d = os.path.join("out", "steps", "cycle000_struct00007", "level2_medium")
        self.assertEqual(split_level_dir(d), (os.path.join("out", "steps",
                                                           "cycle000_struct00007"),
                                              "level2_medium"))
        plain = os.path.join("out", "steps", "cycle000_struct00007")
        self.assertEqual(split_level_dir(plain), (plain, None))


class TestNvalchemiLevels(Base):
    """Two batched nvalchemi levels, against tests/fake_nvalchemi_worker.py.

    Under levels, every candidate's directory for one level ends the same way
    (level1_a), and nvalchemi names a batch's structures after their
    directories. They must still come out one name per candidate.
    """

    def test_each_structure_keeps_its_own_name_level_after_level(self):
        import sys
        from unittest import mock
        from cryal.backends import nvalchemi as NVA
        here = os.path.dirname(os.path.abspath(__file__))
        model = os.path.join(self.tmp, "fake.model")
        open(model, "w").close()
        calls = os.path.join(self.tmp, "calls.txt")
        level = ('[[level]]\nname = "{n}"\nengine = "nvalchemi"\n'
                 '[level.nvalchemi]\npython = "{py}"\nmodel = "{m}"\nbatch_size = 4\n')
        body = ('[general]\nmolecule = "examples/benzene.xyz"\nZ = 2\n'
                '[integrity]\nenabled = false\n'
                + level.format(n="a", py=sys.executable, m=model)
                + level.format(n="b", py=sys.executable, m=model))
        fake = mock.patch.object(NVA, "WORKER", os.path.join(here, "fake_nvalchemi_worker.py"))
        with fake:                      # reading the input asks the worker about the model
            cfg = self.load(body)
        steps = os.path.join(self.tmp, "steps")
        dirs = [os.path.join(steps, f"cycle000_struct0000{i}") for i in range(3)]
        with fake, \
             mock.patch.dict(os.environ, {"FAKE_NVA_LOG": calls,
                                          "FAKE_NVA_FAIL": "cycle000_struct00001_level1_a"}):
            out = get_backend(cfg, self.logger).evaluate_batch(
                [crystal(), crystal(0.5), crystal(1.0)], dirs, [], 4, logger=self.logger)
        with open(calls) as f:
            batches = [line.strip().split(",") for line in f]
        self.assertEqual(batches, [
            ["cycle000_struct00000_level1_a", "cycle000_struct00001_level1_a",
             "cycle000_struct00002_level1_a"],
            ["cycle000_struct00000_level2_b", "cycle000_struct00002_level2_b"]])
        self.assertTrue(out[1][2].startswith("level 1 (a): exploded"), out[1][2])
        self.assertEqual(len(out[0][0].info["level_energies"]), 2)
        # The batches work beside the candidates, as they do without levels.
        self.assertTrue(os.path.isdir(os.path.join(
            steps, "batch_cycle000_struct00000_level1_a")))


class TestTheRecord(Base):

    def test_the_database_keeps_every_level_and_ranks_by_the_last(self):
        cfg = self.load()
        db = CrystalDatabase(os.path.join(self.tmp, "database.json"),
                             os.path.join(self.tmp, "structures"))
        with self.assertLogs(self.logger, level=logging.DEBUG):
            kept = _evaluate_batch([{"atoms": crystal(), "source": "test",
                                     "space_group": 2}],
                                   cfg, get_backend(cfg), 0, 0, [], 4, db, self.logger)
        self.assertEqual(kept, 1)
        with open(db.db_path) as f:
            rec = json.load(f)[0]
        self.assertEqual(rec["energy"], -2000.0)
        self.assertEqual(rec["level_energies"], [-1000.0, -2000.0])

    def test_the_energies_survive_the_trip_through_a_worker_or_the_plan(self):
        atoms = crystal()
        atoms.info["level_energies"] = [-1.0, -2.0]
        back = atoms_from_dict(json.loads(json.dumps(atoms_to_dict(atoms))))
        self.assertEqual(back.info["level_energies"], [-1.0, -2.0])
        self.assertNotIn("level_energies", atoms_to_dict(crystal()))


class TestWorkers(Base):

    def test_every_level_ships_its_own_file_under_its_own_name(self):
        a, b = os.path.join(self.tmp, "a"), os.path.join(self.tmp, "b")
        os.makedirs(a), os.makedirs(b)
        for d in (a, b):
            open(os.path.join(d, "in.lammps"), "w").close()
        body = ('[general]\nmolecule = "examples/benzene.xyz"\n'
                '[[level]]\nname = "small"\nengine = "lammps_mace"\n'
                f'[level.lammps]\ninput = "{a}/in.lammps"\n'
                '[[level]]\nname = "medium"\nengine = "lammps_mace"\n'
                f'[level.lammps]\ninput = "{b}/in.lammps"\n')
        cfg = self.load(body)
        files = get_backend(cfg).job_files(cfg)
        self.assertEqual(files, {"level1:lammps_input": f"{a}/in.lammps",
                                 "level2:lammps_input": f"{b}/in.lammps"})
        remote = remote_job_paths(files, "/job")
        self.assertEqual(sorted(remote.values()), ["/job/files/level1_in.lammps",
                                                   "/job/files/level2_in.lammps"])
        sent = point_config_at({"levels": cfg.levels}, remote)
        self.assertEqual(sent["levels"][1]["set"]["lammps_input"],
                         "/job/files/level2_in.lammps")
        # The server's own configuration still points at the server's files.
        self.assertEqual(cfg.levels[1]["set"]["lammps_input"], f"{b}/in.lammps")

    def test_a_worker_runs_the_whole_chain(self):
        # cryal._remote_worker in process: what bpw91 or ibeth would run, from
        # the configuration the server sends.
        import contextlib, io
        from cryal import _remote_worker
        from cryal.parallel import Worker, WorkerPool
        cfg = self.load()
        task = os.path.join(self.tmp, "task")
        os.makedirs(task)
        pool = WorkerPool(cfg, get_backend(cfg), self.logger)
        config = pool._remote_config(Worker(label="n1", slots=1, host="n1",
                                            job_dir=task))
        with open(os.path.join(task, "config.json"), "w") as f:
            json.dump(config, f)
        with open(os.path.join(task, "task.json"), "w") as f:
            json.dump({"cryal_version": "test", "task_id": "cycle000_struct00000",
                       "config": config, "atoms": atoms_to_dict(crystal()),
                       "ref_bonds": [], "mol_size": 4}, f)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(_remote_worker.main(["--check", task]), 0)
            self.assertEqual(_remote_worker.main([task]), 0)
        with open(os.path.join(task, "result.json")) as f:
            result = json.load(f)
        self.assertEqual(result["energy"], -2000.0)
        self.assertEqual(atoms_from_dict(result["atoms"]).info["level_energies"],
                         [-1000.0, -2000.0])
        self.assertEqual(len(result["relax"]["levels"]), 2)    # both budgets come back
        self.assertTrue(os.path.isdir(os.path.join(task, "level2_dear")))

    def test_a_plain_backend_ships_as_before(self):
        self.assertEqual(remote_job_paths({"lammps_input": "/x/in_v3.lammps"}, "/job"),
                         {"lammps_input": "/job/files/in_v3.lammps"})

    def test_the_budget_is_reported_level_by_level(self):
        backend = get_backend(self.load(), self.logger)
        budget = backend.relaxation_budget()
        budget.merge({"levels": [{"converged": 0, "exhausted": 3, "max_steps_used": 0},
                                 None]})
        level, message = budget.report()
        self.assertEqual(level, logging.WARNING)
        self.assertTrue(message.lstrip().startswith("level 1 (cheap):"), message)
        self.assertNotIn("level 2", message)


class TestResume(Base):

    def db_with_one_record(self, cfg):
        os.makedirs(cfg.output_dir, exist_ok=True)
        db = CrystalDatabase(os.path.join(cfg.output_dir, "database.json"),
                             os.path.join(cfg.output_dir, "structures"))
        db.add({"id": 1, "energy": -1.0})
        return db

    def test_other_levels_are_refused(self):
        cfg = self.load()
        db = self.db_with_one_record(cfg)
        check_levels(cfg, db, self.logger)                    # writes levels.json
        other = self.load(e2="test_shift")
        other.resume = True
        with self.assertRaisesRegex(ValueError, "not be comparable"):
            check_levels(other, db, self.logger)

    def test_a_changed_setting_is_allowed_with_a_warning(self):
        cfg = self.load()
        db = self.db_with_one_record(cfg)
        check_levels(cfg, db, self.logger)
        again = self.load(TWO_LEVELS.replace("max_steps = 8", "max_steps = 9"))
        again.resume = True
        with self.assertLogs(self.logger, level=logging.WARNING) as caught:
            check_levels(again, db, self.logger)
        self.assertIn("cheap.ase_max_steps", caught.output[0])

    def test_levels_cannot_be_added_to_a_single_backend_run(self):
        single = Config(output_dir=os.path.join(self.tmp, "out"), resume=True)
        db = self.db_with_one_record(single)
        check_levels(single, db, self.logger)
        cfg = self.load()
        cfg.resume = True
        with self.assertRaisesRegex(ValueError, "single backend"):
            check_levels(cfg, db, self.logger)


class TestAWholeRun(Base):
    """BACH from start to finish with two levels (benzene, stub energies)."""

    def setUp(self):
        super().setUp()
        lg = logging.getLogger("cryal")
        for h in list(lg.handlers):
            lg.removeHandler(h)
            h.close()

    def config(self, second="tests.stub_calculator.VolumeStub"):
        from cryal.config import _parse_levels
        from tests.test_genetic import run_config
        cfg = run_config(os.path.join(self.tmp, "run"), num_cycles=1,
                         initial_structures=4, structures_per_cycle=3,
                         log_level="WARNING")
        v0 = cfg.ase_calculator_kwargs["v0"]
        cfg.levels = _parse_levels([
            {"name": "cheap", "engine": "ase", "energy_sanity_max": False,
             "ase": {"calculator": "tests.stub_calculator.VolumeStub",
                     "calculator_kwargs": {"v0": v0, "energy": -1000.0}},
             "relaxation": {"max_steps": 5}},
            {"name": "dear", "engine": "ase", "energy_sanity_max": False,
             "ase": {"calculator": second,
                     "calculator_kwargs": {"v0": v0, "energy": -2000.0}
                     if "Volume" in second else {"energy": -2000.0}},
             "relaxation": {"max_steps": 5}}])
        cfg.energy_backend, cfg.energy_sanity_max = "levels", None
        return cfg

    def test_every_record_has_both_levels_and_the_last_counts(self):
        from cryal.active_learning import run
        cfg = self.config()
        run(cfg)
        with open(os.path.join(cfg.output_dir, "database.json")) as f:
            records = json.load(f)
        self.assertGreater(len(records), 0)
        for r in records:
            self.assertEqual(len(r["level_energies"]), 2)
            self.assertEqual(r["energy"], r["level_energies"][-1])
            self.assertLess(r["energy"], -1500.0)               # the second level's scale
        with open(os.path.join(cfg.output_dir, "levels.json")) as f:
            self.assertEqual([lv["name"] for lv in json.load(f)], ["cheap", "dear"])

        # Resumed with another engine in level 2: refused before any work.
        other = self.config(second="tests.stub_calculator.StubCalculator")
        other.levels[1]["set"]["energy_backend"] = "test_shift"
        other.resume = True
        with self.assertRaisesRegex(ValueError, "not be comparable"):
            run(other)


if __name__ == "__main__":
    unittest.main()
