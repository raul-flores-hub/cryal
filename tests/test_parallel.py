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

"""Distributing evaluation must not change what a run finds.

The contract guarded here is not "it goes faster". It is that a cycle
evaluated on five machines produces the database a cycle evaluated on one
would have produced:

  * every candidate is evaluated exactly once -- not broadcast to several
    machines and reduced, which is not parallelism and is not the same
    experiment;
  * results are recorded in candidate order, so ids and the CIF a record
    points at do not depend on which machine happened to finish first;
  * a machine that goes away costs one candidate at most, never the run;
  * a backend that cannot run twice at once in one process is not asked to.

The transport is faked throughout. These tests must pass on a laptop with no
network, so what they exercise is the scheduler, the bookkeeping and the
serialisation -- everything except ssh itself.
"""

import contextlib
import io
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import unittest

import numpy as np
from ase import Atoms

from cryal.backends import get_backend
from cryal.backends.base import EnergyBackend
from cryal.config import Config, load_config
from cryal.parallel import (Worker, WorkerError, WorkerPool, atoms_from_dict,
                            atoms_to_dict, build_pool, parse_workers,
                            runs_entirely_on_workers)


def quiet_logger(name="cryal.test.parallel"):
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return logger


def structure(seed: int = 0) -> Atoms:
    return Atoms("C4",
                 positions=[[2.0, 2.0, 2.0], [3.5, 2.0, 2.0],
                            [2.0, 8.0, 2.0], [3.5, 8.0, 2.0]],
                 cell=np.eye(3) * (15.0 + seed), pbc=True)


class RecordingBackend(EnergyBackend):
    """Stands in for an energy backend, and remembers what it was asked.

    A real subclass rather than a look-alike: the pool reads a backend for
    more than its energies -- the rejection channel among them -- and a double
    that carried its own copy of that would keep passing after the contract
    moved on.
    """

    name = "recording"
    thread_safe = True
    timeout = 10

    def __init__(self, energy_of=None, fail_on=(), thread_safe=True):
        super().__init__(cfg=None, logger=None)
        self.energy_of = energy_of or (lambda atoms: -100.0)
        self.fail_on = set(fail_on)
        self.thread_safe = thread_safe
        self.seen = []
        self.concurrent = 0
        self.max_concurrent = 0
        self._lock = threading.Lock()

    def job_files(self, cfg):
        return {}

    def required_commands(self, cfg):
        return []

    def describe(self):
        return self.name

    def relax(self, atoms, step_dir, logger=None):
        raise NotImplementedError("evaluate() is overridden; relax is not used")

    def evaluate(self, atoms, step_dir, ref_bonds, mol_size, logger=None):
        with self._lock:
            self.seen.append(os.path.basename(step_dir))
            self.concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.concurrent)
        try:
            time.sleep(0.01)
            if os.path.basename(step_dir) in self.fail_on:
                return None, None
            return atoms.copy(), self.energy_of(atoms)
        finally:
            with self._lock:
                self.concurrent -= 1


class TestWorkerSpec(unittest.TestCase):
    """`parallel.workers` is the whole user interface to this feature."""

    def test_user_host_slots(self):
        w = Worker.parse("raul@192.168.1.11:4")
        self.assertEqual((w.user, w.host, w.slots), ("raul", "192.168.1.11", 4))
        self.assertEqual(w.target, "raul@192.168.1.11")
        self.assertFalse(w.is_local)

    def test_slots_default_to_one(self):
        self.assertEqual(Worker.parse("raul@node1").slots, 1)

    def test_host_without_user(self):
        w = Worker.parse("node1:2")
        self.assertIsNone(w.user)
        self.assertEqual(w.target, "node1")

    def test_interpreter_override(self):
        w = Worker.parse("raul@node1:4:/home/raul/mace-env/bin/python")
        self.assertEqual(w.python, "/home/raul/mace-env/bin/python")
        self.assertEqual(w.slots, 4)

    def test_local_is_recognised(self):
        for spec in ("local", "local:3"):
            self.assertTrue(Worker.parse(spec).is_local, spec)

    def test_bad_slot_count_names_the_entry(self):
        with self.assertRaises(ValueError) as cm:
            Worker.parse("raul@node1:many")
        self.assertIn("raul@node1:many", str(cm.exception))

    def test_zero_slots_rejected(self):
        with self.assertRaises(ValueError):
            Worker.parse("raul@node1:0")

    def test_duplicate_machines_are_merged(self):
        workers = parse_workers(["raul@node1:2", "raul@node1:3", "raul@node2:1"])
        self.assertEqual(len(workers), 2)
        self.assertEqual(workers[0].slots, 5)


class TestPoolScheduling(unittest.TestCase):
    """The properties a distributed cycle must keep."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_par_")
        self.logger = quiet_logger()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _pool(self, backend, slots=4):
        cfg = Config(use_parallel=True, parallel_local_slots=slots)
        pool = WorkerPool(cfg, backend, self.logger).start()
        return pool

    def _tasks(self, n):
        return [(i, os.path.join(self.tmp, f"cycle000_struct{i:05d}"), structure(i))
                for i in range(n)]

    def test_every_candidate_is_evaluated_exactly_once(self):
        # The failure this guards against: sending one structure to every
        # machine and keeping the best answer. That is n times the work, no
        # speedup, and a different experiment.
        backend = RecordingBackend()
        pool = self._pool(backend, slots=4)
        tasks = self._tasks(12)
        pool.evaluate_all(tasks, ref_bonds=[], mol_size=4)
        self.assertEqual(len(backend.seen), 12)
        self.assertEqual(len(set(backend.seen)), 12)

    def test_each_result_is_handed_over_as_it_finishes(self):
        # What a run checkpoints (CyclePlan), so an interrupted batch keeps
        # the relaxations that finished.
        backend = RecordingBackend()
        pool = self._pool(backend, slots=3)
        seen = []
        results = pool.evaluate_all(self._tasks(7), ref_bonds=[], mol_size=4,
                                    on_result=lambda i, r, e, msg: seen.append((i, e)))
        self.assertEqual(sorted(seen), sorted((i, e) for i, _, e in results))

    def test_results_come_back_in_candidate_order(self):
        # Ids and CIF names must not depend on which slot finished first.
        backend = RecordingBackend(energy_of=lambda a: -float(len(a)) * a.cell[0, 0])
        pool = self._pool(backend, slots=4)
        tasks = self._tasks(10)
        results = pool.evaluate_all(tasks, ref_bonds=[], mol_size=4)
        self.assertEqual([r[0] for r in results], [t[0] for t in tasks])

    def test_slots_actually_run_at_the_same_time(self):
        backend = RecordingBackend()
        pool = self._pool(backend, slots=4)
        pool.evaluate_all(self._tasks(16), ref_bonds=[], mol_size=4)
        self.assertGreater(backend.max_concurrent, 1)
        self.assertLessEqual(backend.max_concurrent, 4)

    def test_a_rejected_candidate_is_a_result_not_a_failure(self):
        backend = RecordingBackend(fail_on={"cycle000_struct00003"})
        pool = self._pool(backend, slots=3)
        results = pool.evaluate_all(self._tasks(6), ref_bonds=[], mol_size=4)
        by_index = {i: (a, e) for i, a, e in results}
        self.assertIsNone(by_index[3][0])
        self.assertEqual(sum(1 for a, _ in by_index.values() if a is not None), 5)
        # Evaluated once: a rejection must not be retried somewhere else.
        self.assertEqual(backend.seen.count("cycle000_struct00003"), 1)

    def test_local_slots_clamped_on_an_unsafe_backend(self):
        # The corruption this prevents is silent: one shared ASE calculator
        # handing two threads each other's energies.
        backend = RecordingBackend(thread_safe=False)
        pool = self._pool(backend, slots=8)
        self.assertEqual(pool.n_slots, 1)

    def test_an_exception_in_the_backend_costs_one_candidate(self):
        class Exploding(RecordingBackend):
            def evaluate(self, atoms, step_dir, ref_bonds, mol_size, logger=None):
                if os.path.basename(step_dir).endswith("00002"):
                    raise RuntimeError("engine blew up")
                return super().evaluate(atoms, step_dir, ref_bonds, mol_size, logger)

        pool = self._pool(Exploding(), slots=2)
        results = pool.evaluate_all(self._tasks(5), ref_bonds=[], mol_size=4)
        by_index = {i: a for i, a, _ in results}
        self.assertIsNone(by_index[2])
        self.assertEqual(sum(1 for a in by_index.values() if a is not None), 4)


class TestWorkerFailure(unittest.TestCase):
    """A machine that goes away costs candidates, not the run."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_par_")
        self.logger = quiet_logger()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _remote_pool(self, n_remote_slots, evaluate_remote):
        cfg = Config(use_parallel=True, parallel_local_slots=1,
                     parallel_max_failures=2)
        pool = WorkerPool(cfg, RecordingBackend(), self.logger)
        pool.workers = [Worker(label="local", slots=1),
                        Worker(label="raul@node1", slots=n_remote_slots,
                               host="node1", user="raul",
                               job_dir="/tmp/job", config_dict={})]
        for w in pool.workers:
            for k in range(1, w.slots + 1):
                from cryal.parallel import _Slot
                pool._slots.put(_Slot(worker=w, number=k))
                pool._live_slots += 1
        pool._started = True
        pool._evaluate_remote = evaluate_remote
        return pool

    def test_a_transport_failure_retries_elsewhere(self):
        attempts = []

        def flaky(worker, atoms, step_dir, ref_bonds, mol_size):
            attempts.append(os.path.basename(step_dir))
            raise WorkerError("network went away")

        pool = self._remote_pool(1, flaky)
        tasks = [(0, os.path.join(self.tmp, "cycle000_struct00000"), structure())]
        results = pool.evaluate_all(tasks, ref_bonds=[], mol_size=4)
        # It came back with a verdict for the candidate, and the local slot
        # did the work the remote one could not.
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], 0)
        self.assertIsNotNone(results[0][1])

    def test_a_repeatedly_failing_worker_is_retired(self):
        def always_fails(worker, atoms, step_dir, ref_bonds, mol_size):
            raise WorkerError("host is down")

        pool = self._remote_pool(2, always_fails)
        before = pool.n_slots
        tasks = [(i, os.path.join(self.tmp, f"cycle000_struct{i:05d}"), structure(i))
                 for i in range(8)]
        results = pool.evaluate_all(tasks, ref_bonds=[], mol_size=4)
        self.assertEqual(len(results), 8)
        # Every candidate still got an answer, from the local slot.
        self.assertTrue(all(r[1] is not None for r in results))
        # ...and the dead machine is no longer being offered work.
        self.assertLess(pool.n_slots, before)
        self.assertFalse(
            next(w for w in pool.workers if w.label == "raul@node1").enabled)


class TestSerialisation(unittest.TestCase):
    """What crosses the network must come back unchanged."""

    def test_cell_survives_the_round_trip(self):
        # An .xyz would silently drop it, and every quantity the surrogate
        # learns from -- density, beta, volume -- is the cell.
        atoms = Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]],
                      cell=[[10.0, 0, 0], [1.5, 9.0, 0], [0.3, 0.7, 11.0]],
                      pbc=True)
        back = atoms_from_dict(json.loads(json.dumps(atoms_to_dict(atoms))))
        np.testing.assert_allclose(back.cell.array, atoms.cell.array)
        np.testing.assert_allclose(back.get_positions(), atoms.get_positions())
        self.assertEqual(back.get_chemical_symbols(), atoms.get_chemical_symbols())
        self.assertTrue(all(back.pbc))

    def test_the_worker_config_is_the_servers(self):
        # A worker that invents its own energy bound or species order returns
        # numbers that are not comparable, and nothing in the database shows it.
        cfg = Config(use_parallel=True, energy_sanity_max=-42.0,
                     spec_order=["N", "C"], check_molecular_integrity=True)
        pool = WorkerPool(cfg, RecordingBackend(), quiet_logger())
        worker = Worker(label="raul@node1", slots=1, host="node1", user="raul",
                        job_dir="/remote/job")
        d = pool._remote_config(worker)
        self.assertEqual(d["energy_sanity_max"], -42.0)
        self.assertEqual(d["spec_order"], ["N", "C"])
        self.assertTrue(d["check_molecular_integrity"])
        json.dumps(d)          # must survive the trip as JSON

    def test_job_files_are_rewritten_to_the_remote_copy(self):
        class NeedsAScript(RecordingBackend):
            def job_files(self, cfg):
                return {"lammps_input": cfg.lammps_input}

        cfg = Config(use_parallel=True, lammps_input="/home/me/in_v3.lammps")
        pool = WorkerPool(cfg, NeedsAScript(), quiet_logger())
        worker = Worker(label="n1", slots=1, host="n1", job_dir="/remote/job")
        d = pool._remote_config(worker)
        self.assertEqual(d["lammps_input"], "/remote/job/files/in_v3.lammps")


class TestRemoteWorker(unittest.TestCase):
    """The far end of the wire, exercised without a wire.

    `python -m cryal._remote_worker <task_dir>` is what runs on every other
    machine. It is tested here in process, on a real backend with a stub
    calculator, because the thing worth proving is not that ssh works: it is
    that the worker rebuilds the server's configuration and puts the candidate
    through the same evaluate() -- gate, energy bound, integrity check -- that
    the serial path uses.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_worker_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _task(self, atoms, **cfg_kwargs):
        kwargs = cfg_kwargs.pop("ase_calculator_kwargs",
                                {"energy": -1000.0, "force": 0.0})
        optimizer = cfg_kwargs.pop("ase_optimizer", "BFGS")
        cfg = Config(energy_backend="ase",
                     ase_calculator="tests.stub_calculator.StubCalculator",
                     ase_calculator_kwargs=kwargs,
                     ase_optimizer=optimizer, ase_relax_cell=False,
                     **cfg_kwargs)
        pool = WorkerPool(cfg, RecordingBackend(), quiet_logger())
        worker = Worker(label="n1", slots=1, host="n1", job_dir="/remote/job")
        payload = {
            "cryal_version": "test",
            "task_id": "cycle000_struct00000",
            "config": pool._remote_config(worker),
            "atoms": atoms_to_dict(atoms),
            "ref_bonds": [],
            "mol_size": len(atoms),
        }
        with open(os.path.join(self.tmp, "task.json"), "w") as f:
            json.dump(payload, f)
        return os.path.join(self.tmp, "result.json")

    def _run(self):
        from cryal import _remote_worker
        # The worker prints its traceback to stderr for the ssh transcript;
        # the test reads the verdict from result.json, not from the console.
        with contextlib.redirect_stderr(io.StringIO()):
            return _remote_worker.main([self.tmp])

    def test_a_good_candidate_comes_back_with_an_energy(self):
        result_path = self._task(structure())
        rc = self._run()
        self.assertEqual(rc, 0)
        with open(result_path) as f:
            result = json.load(f)
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["energy"], -1000.0)
        back = atoms_from_dict(result["atoms"])
        self.assertEqual(len(back), 4)
        np.testing.assert_allclose(back.cell.array, structure().cell.array)

    def test_the_pre_relaxation_gate_still_applies_remotely(self):
        # Two atoms on top of each other. The gate that saves five minutes of
        # a doomed relaxation must not be lost by moving the work elsewhere.
        overlapping = Atoms("C2", positions=[[2.0, 2.0, 2.0], [2.3, 2.0, 2.0]],
                            cell=np.eye(3) * 15.0, pbc=True)
        result_path = self._task(overlapping)
        rc = self._run()
        # A verdict, not a crash: 3 means "evaluated and rejected".
        self.assertEqual(rc, 3)
        with open(result_path) as f:
            result = json.load(f)
        self.assertFalse(result["ok"])
        self.assertIn("reason", result)

    def test_the_servers_energy_bound_is_the_one_applied(self):
        # -1000 eV is a fine energy; under a bound of -2000 it is not. The
        # worker must use the server's number, not a plausible local default.
        result_path = self._task(structure(), energy_sanity_max=-2000.0)
        self.assertEqual(self._run(), 3)
        with open(result_path) as f:
            self.assertFalse(json.load(f)["ok"])

    def test_the_reason_that_comes_back_is_the_backends_own(self):
        # "rejected" alone reads the same for a structure that fell apart and
        # for a step budget that was too small, and only one of those is the
        # server's to fix. A candidate that cannot converge must say which.
        result_path = self._task(
            structure(), ase_max_steps=3, ase_optimizer="FIRE",
            ase_calculator_kwargs={"energy": -1000.0, "force": 1.0})
        self.assertEqual(self._run(), 3)
        with open(result_path) as f:
            result = json.load(f)
        self.assertIn("relaxation.max_steps", result["reason"])

    def test_the_workers_step_count_travels_with_its_verdict(self):
        # The relaxation happened over there, but it spent this run's budget,
        # so the server's cycle report has to be able to count it.
        result_path = self._task(
            structure(), ase_max_steps=3, ase_optimizer="FIRE",
            ase_calculator_kwargs={"energy": -1000.0, "force": 1.0})
        self._run()
        with open(result_path) as f:
            result = json.load(f)
        self.assertEqual(result["relax"]["exhausted"], 1)

    def test_a_broken_task_still_writes_a_verdict(self):
        # Silence is what makes the server retry elsewhere, so a worker that
        # failed for its own reasons must say so rather than say nothing.
        with open(os.path.join(self.tmp, "task.json"), "w") as f:
            f.write("{ this is not json")
        rc = self._run()
        self.assertEqual(rc, 1)
        with open(os.path.join(self.tmp, "result.json")) as f:
            result = json.load(f)
        self.assertFalse(result["ok"])
        self.assertIn("error", result)


class _HandbackSsh:
    """An ssh that never leaves this machine.

    Every step succeeds and `pull` hands over the verdict the test wants the
    worker to have written. That is enough to drive the real _evaluate_remote,
    which is where a worker's answer becomes the server's own state.
    """

    def __init__(self, result):
        self.result = result

    def run(self, worker, command, timeout=None):
        return 0, "", ""

    def push(self, worker, local_path, remote_path, timeout=None):
        return 0, "", ""

    def pull(self, worker, remote_path, local_path, timeout=None,
             recursive=False):
        with open(local_path, "w") as f:
            json.dump(self.result, f)
        return 0, "", ""


class TestRemoteVerdictsReachTheServer(unittest.TestCase):
    """A rejection decided elsewhere has to land where a local one would.

    Otherwise the two halves of a distributed run report different things: the
    machines doing the relaxing know their step budget ran out, and the server
    writing the log and the database does not.
    """

    REJECTED = {
        "ok": False,
        "reason": ("not converged: spent the relaxation.max_steps budget of 10 with "
                   "fmax 1.000 eV/Å still above the 0.05 target"),
        "relax": {"converged": 0, "exhausted": 1, "max_steps_used": 0},
    }

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_verdict_")
        self.cfg = Config(use_parallel=True, energy_backend="ase",
                          ase_calculator="tests.stub_calculator.StubCalculator",
                          ase_calculator_kwargs={"energy": -1000.0},
                          ase_max_steps=10)
        self.backend = get_backend(self.cfg)
        self.worker = Worker(label="raul@node1", slots=1, host="node1",
                             user="raul", job_dir="/tmp/job", config_dict={})

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _evaluate(self, result):
        pool = WorkerPool(self.cfg, self.backend, quiet_logger())
        pool.ssh = _HandbackSsh(result)
        return pool._evaluate_remote(
            self.worker, structure(),
            os.path.join(self.tmp, "cycle000_struct00000"), [], 4)

    def test_a_workers_step_counts_join_the_servers_tally(self):
        self.assertEqual(self._evaluate(self.REJECTED), (None, None))
        self.assertEqual(self.backend.relaxation_budget().as_dict(),
                         {"converged": 0, "exhausted": 1, "max_steps_used": 0})

    def test_a_relaxation_that_converged_elsewhere_counts_too(self):
        # Not only the losses: the tally warns before the budget starts biting,
        # and it can only do that if it sees how long the successes took.
        self._evaluate({"ok": True, "energy": -1000.0,
                        "atoms": atoms_to_dict(structure()),
                        "relax": {"converged": 1, "exhausted": 0,
                                  "max_steps_used": 9}})
        self.assertEqual(
            self.backend.relaxation_budget().as_dict()["max_steps_used"], 9)

    def test_a_workers_reason_reads_like_a_local_one(self):
        self._evaluate(self.REJECTED)
        self.assertIn("relaxation.max_steps", self.backend.last_rejection)

    def test_a_worker_one_version_behind_is_not_a_crash(self):
        # It answers without the fields this version added; that costs the
        # cycle report one relaxation, not the run.
        self._evaluate({"ok": False, "reason": "rejected by the backend"})
        self.assertEqual(
            self.backend.relaxation_budget().as_dict()["exhausted"], 0)


class TestRemoteJobCheck(unittest.TestCase):
    """A machine that cannot do the work must be found before it is given any.

    The hole this closes: a worker missing the potential returns `ok: false`
    for every candidate, which is indistinguishable from a structure that was
    evaluated and rejected. The server therefore never retires it, and it eats
    its share of every cycle in silence. The check is the backend's own
    validate_config(), run over there.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_check_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, cfg: Config):
        pool = WorkerPool(cfg, RecordingBackend(), quiet_logger())
        worker = Worker(label="n1", slots=1, host="n1", job_dir=self.tmp)
        with open(os.path.join(self.tmp, "config.json"), "w") as f:
            json.dump(pool._remote_config(worker), f)

    def _check(self):
        from cryal import _remote_worker
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = _remote_worker.main(["--check", self.tmp])
        return rc, json.loads(out.getvalue().strip().splitlines()[-1])

    def test_a_workable_configuration_passes(self):
        self._write(Config(energy_backend="ase",
                           ase_calculator="tests.stub_calculator.StubCalculator",
                           ase_optimizer="BFGS"))
        rc, result = self._check()
        self.assertEqual(rc, 0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["backend"], "ase")

    def test_a_missing_calculator_is_caught_here(self):
        # The real case: fairchem or mace-torch is not installed on that box.
        self._write(Config(energy_backend="ase",
                           ase_calculator="not_installed_anywhere.Calculator"))
        rc, result = self._check()
        self.assertEqual(rc, 1)
        self.assertFalse(result["ok"])
        self.assertIn("not_installed_anywhere", result["error"])

    def test_a_missing_lammps_script_is_caught_here(self):
        self._write(Config(energy_backend="lammps_mace",
                           lammps_input="/nowhere/in_v3.lammps"))
        rc, result = self._check()
        self.assertEqual(rc, 1)
        self.assertIn("in_v3.lammps", result["error"])

    def test_an_unknown_backend_is_caught_here(self):
        self._write(Config(energy_backend="does_not_exist"))
        rc, result = self._check()
        self.assertEqual(rc, 1)
        self.assertFalse(result["ok"])

    def test_the_check_uses_the_servers_paths_not_the_workers(self):
        # job_files rewrites lammps_input to the copy shipped to the worker,
        # and the check must validate that path, not the server's.
        class NeedsAScript(RecordingBackend):
            name = "lammps_mace"

            def job_files(self, cfg):
                return {"lammps_input": cfg.lammps_input}

        script = os.path.join(self.tmp, "files", "in_v3.lammps")
        os.makedirs(os.path.dirname(script), exist_ok=True)
        with open(script, "w") as f:
            f.write("# a lammps script\n")

        cfg = Config(energy_backend="lammps_mace",
                     lammps_input="/on/the/server/in_v3.lammps")
        pool = WorkerPool(cfg, NeedsAScript(), quiet_logger())
        worker = Worker(label="n1", slots=1, host="n1", job_dir=self.tmp)
        with open(os.path.join(self.tmp, "config.json"), "w") as f:
            json.dump(pool._remote_config(worker), f)

        rc, result = self._check()
        self.assertEqual(rc, 0, result)
        self.assertTrue(result["ok"])


class TestBackendHooks(unittest.TestCase):
    """What a backend must tell the pool before its work can be sent away."""

    def test_lammps_ships_its_input_script(self):
        from cryal.backends.lammps_mace import LammpsMaceBackend
        cfg = Config(lammps_input="in_v3.lammps")
        self.assertEqual(LammpsMaceBackend.job_files(cfg),
                         {"lammps_input": "in_v3.lammps"})

    def test_lammps_names_the_executable_not_its_flags(self):
        # backend.lammps.command carries the Kokkos flags MACE needs; `command -v` must
        # be given the executable alone.
        from cryal.backends.lammps_mace import LammpsMaceBackend
        cfg = Config(lammps_command="lmp -k on g 1 -sf kk -pk kokkos newton on")
        self.assertEqual(LammpsMaceBackend.required_commands(cfg), ["lmp"])

    def test_lammps_can_run_concurrently_and_ase_cannot(self):
        from cryal.backends.ase_calculator import AseCalculatorBackend
        from cryal.backends.lammps_mace import LammpsMaceBackend
        self.assertTrue(LammpsMaceBackend.thread_safe)
        self.assertFalse(AseCalculatorBackend.thread_safe)

    def test_a_backend_ships_nothing_by_default(self):
        from cryal.backends.base import EnergyBackend
        self.assertEqual(EnergyBackend.job_files(Config()), {})
        self.assertEqual(EnergyBackend.required_commands(Config()), [])


class TestConfiguration(unittest.TestCase):

    MINIMAL = """
[general]
molecule = "examples/benzene.xyz"
Z = 4
"""

    def _load(self, extra=""):
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write(self.MINIMAL + extra)
            path = f.name
        try:
            return load_config(path)
        finally:
            os.unlink(path)

    def test_off_by_default(self):
        cfg = self._load()
        self.assertFalse(cfg.use_parallel)
        self.assertEqual(cfg.parallel_workers, [])

    def test_workers_are_read_as_a_list(self):
        cfg = self._load("[parallel]\nenabled = true\n"
                         'workers = ["raul@node1:4", "raul@node2:2"]\n')
        self.assertTrue(cfg.use_parallel)
        self.assertEqual(cfg.parallel_workers, ["raul@node1:4", "raul@node2:2"])

    def test_a_malformed_worker_fails_at_load_time(self):
        # Not at candidate 40, three hours in.
        with self.assertRaises(ValueError):
            self._load('[parallel]\nenabled = true\nworkers = ["raul@node1:four"]\n')

    def test_build_pool_returns_none_when_off(self):
        cfg = self._load()
        self.assertIsNone(build_pool(cfg, RecordingBackend(), quiet_logger()))

    def test_build_pool_declines_a_single_slot(self):
        # One slot through the pool is the serial path with machinery in the way.
        cfg = self._load("[parallel]\nenabled = true\nlocal_slots = 1\n")
        self.assertIsNone(build_pool(cfg, RecordingBackend(), quiet_logger()))


class TestCoordinatorWithoutTheBackend(unittest.TestCase):
    """A machine that only dispatches need not be able to relax.

    Requiring it to would mean installing a second potential beside the one
    the machine already has, purely to satisfy a check -- and on a network
    where the server runs MACE and the workers run UMA, that install is
    the thing most likely to break the server.

    Nothing is given up: `parallel.py` runs the same `validate_config()` on
    every worker at preflight, so a wrong task or a missing model is still
    caught in the first seconds, by the machines it actually concerns.
    """

    # An import that cannot succeed anywhere, so the backend check fails
    # without depending on what is installed on the machine running the tests.
    BROKEN = ('[backend]\nengine = "ase"\n'
              '[backend.ase]\ncalculator = "no.such.module.at.all"\n')
    REMOTE = ("[parallel]\nenabled = true\n"
              'workers = ["raul@node1:4"]\n'
              "local_slots = 0\n")

    def _load(self, extra):
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write(TestConfiguration.MINIMAL + extra)
            path = f.name
        try:
            return load_config(path)
        finally:
            os.unlink(path)

    def test_a_fully_remote_run_loads_without_the_backend_here(self):
        cfg = self._load(self.REMOTE + self.BROKEN)
        self.assertTrue(runs_entirely_on_workers(cfg))
        # Deferred, not discarded -- the reason is kept for build_pool.
        self.assertIn("no.such.module", cfg._local_backend_error)

    def test_the_check_still_bites_when_this_machine_relaxes(self):
        with self.assertRaises(Exception):
            self._load(self.REMOTE.replace("local_slots = 0",
                                           "local_slots = 2") + self.BROKEN)

    def test_naming_local_in_the_list_counts_as_relaxing_here(self):
        # `local` in parallel.workers is the more specific statement and wins
        # over parallel.local_slots, so this server does relax after all.
        with self.assertRaises(Exception):
            self._load("[parallel]\nenabled = true\n"
                       'workers = ["local:2", "raul@node1:4"]\n'
                       "local_slots = 0\n" + self.BROKEN)

    def test_a_serial_run_is_unaffected(self):
        with self.assertRaises(Exception):
            self._load(self.BROKEN)

    def test_build_pool_refuses_to_bring_the_work_home(self):
        # Every worker fails its check, so build_pool would fall back to serial
        # evaluation here -- on a backend nothing has validated. It must not.
        cfg = self._load(self.REMOTE + self.BROKEN)

        def disable(pool_self, worker):
            worker.enabled = False

        original = WorkerPool._preflight
        WorkerPool._preflight = disable
        try:
            with self.assertRaises(WorkerError) as caught:
                build_pool(cfg, RecordingBackend(), quiet_logger())
        finally:
            WorkerPool._preflight = original
        self.assertIn("no.such.module", str(caught.exception))

    def test_the_fallback_is_still_allowed_when_this_machine_can_relax(self):
        # The guard is about the deferred check, not about falling back. A
        # server that can run the backend keeps the old behaviour: losing
        # every worker costs the parallelism, not the run.
        cfg = self._load(self.REMOTE)
        self.assertEqual(cfg._local_backend_error, "")

        def disable(pool_self, worker):
            worker.enabled = False

        original = WorkerPool._preflight
        WorkerPool._preflight = disable
        try:
            self.assertIsNone(build_pool(cfg, RecordingBackend(), quiet_logger()))
        finally:
            WorkerPool._preflight = original


class TestInputKeysAreRead(unittest.TestCase):
    """Every key in cryal.toml must reach the Config, and every setting must
    be reachable from cryal.toml.

    A key the loader maps to a misspelt field would be stored on the Config
    and never read, and a setting the schema forgets can only ever be its
    default. Neither failure has a symptom, so they get a test. (A key that
    is not in the schema at all is refused at load time.)
    """

    # Computed after load, not set by the user.
    DERIVED = {"mol_weight"}
    # Filled from input, but not through _SCHEMA: [[level]] tables are read by
    # config._parse_levels, each level with the schema of the backend sections.
    SET_ELSEWHERE = {"levels"}

    def _schema_fields(self):
        from cryal.config import _SCHEMA
        for section, keys in _SCHEMA.items():
            for key, (fields, _) in keys.items():
                for f in (fields if isinstance(fields, tuple) else (fields,)):
                    yield f"{section}.{key}", f

    def test_every_key_fills_a_real_field(self):
        import dataclasses
        real = {f.name for f in dataclasses.fields(Config)}
        bad = sorted(p for p, f in self._schema_fields() if f not in real)
        self.assertEqual(bad, [], f"keys that fill no Config field: {bad}")

    def test_every_setting_has_a_key(self):
        import dataclasses
        settable = {f.name for f in dataclasses.fields(Config)
                    if not f.name.startswith("_")} - self.DERIVED - self.SET_ELSEWHERE
        missing = sorted(settable - {f for _, f in self._schema_fields()})
        self.assertEqual(missing, [], f"settings cryal.toml cannot set: {missing}")

    def test_every_old_key_converts_to_a_real_key(self):
        from cryal.config import _SCHEMA
        from cryal.legacy import _KEYS
        bad = sorted(old for old, (section, key, _) in _KEYS.items()
                     if key not in _SCHEMA.get(section, {}))
        self.assertEqual(bad, [], f"old keys converted to nothing: {bad}")

    def test_the_shipped_input_loads(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cwd = os.getcwd()
        os.chdir(here)
        try:
            load_config("cryal.toml")
        finally:
            os.chdir(cwd)


class TestAParallelRejectionKeepsItsReason(unittest.TestCase):
    """Found in a real parallel run (2026-12-17): a candidate rejected on a slot was
    logged as "FAILED (relaxation or integrity)", though the slot had said why.
    The serial and batched paths pass the reason on; the parallel one did not."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_par_reason_")
        self.logger = quiet_logger()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_the_slots_reason_reaches_the_candidates_line(self):
        from cryal.active_learning import CrystalDatabase, _evaluate_batch
        backend = RecordingBackend(fail_on={"cycle000_struct00001"})
        original = backend.evaluate

        def evaluate(atoms, step_dir, ref_bonds, mol_size, logger=None):
            out = original(atoms, step_dir, ref_bonds, mol_size, logger)
            if out[0] is None:
                backend.note_rejection("lmp exited 1 (tilted box)")
            return out
        backend.evaluate = evaluate
        cfg = Config(use_parallel=True, parallel_local_slots=2, output_dir=self.tmp,
                     Z=2, mol_weight=24.0)
        pool = WorkerPool(cfg, backend, self.logger).start()
        db = CrystalDatabase(os.path.join(self.tmp, "database.json"),
                             os.path.join(self.tmp, "structures"))
        logger = logging.getLogger("cryal.test.gpus.reason")
        logger.propagate = False
        structs = [{"atoms": structure(i), "source": "test", "space_group": 2}
                   for i in range(2)]
        with self.assertLogs(logger, level=logging.INFO) as caught:
            kept = _evaluate_batch(structs, cfg, backend, 0, 0, [], 4, db, logger,
                                   pool=pool)
        self.assertEqual(kept, 1)
        failed = [o for o in caught.output if "FAILED" in o]
        self.assertEqual(len(failed), 1, caught.output)
        self.assertIn("rejected on local#", failed[0])
        self.assertIn("lmp exited 1 (tilted box)", failed[0])


if __name__ == "__main__":
    unittest.main()
