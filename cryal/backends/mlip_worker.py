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
mlip_worker.py — machine-learned potentials that live in environments of their own.

Every family of potentials pins its own torch: UMA (fairchem), the MACE
foundation models, SevenNet, DeePMD. None can share an environment with the
others, nor with the one CrYAL and LAMMPS run in. This backend runs them the
way the nvalchemi backend runs nvalchemi: as a separate process, started with
the interpreter of the potential's environment,

    <backend.mlip_worker.python> -I _mlip_worker.py task.json result.json

The worker imports nothing from CrYAL. A *preset* in the worker builds the ASE
calculator of one family (see _mlip_worker.py for the list); the relaxation is
the same for all of them: optional NPT stages, then a minimization with the
cell, by default the minimization alone.

How candidates reach the worker:
  * a serial run hands it a cycle's candidates in batches of batch_size, one
    process per batch, so the model is loaded once per batch;
  * a run with [parallel] gives each slot one candidate, in a process of its
    own, like LAMMPS: so [parallel] local_gpus can put each slot on its GPU,
    and remote workers run the potential in their own environment. The model
    is then loaded once per candidate.

What keeps energies from different models apart (the run refuses to mix them):
  * a multi-head model needs its head named, and the worker checks the name
    against the model's own heads;
  * the dispersion correction has no default: "none" or "d3bj" with the
    functional the model was trained on;
  * the worker reports what ran — package versions, the sha256 of the weights
    file — and every record carries it, under the label of its level. The
    first record of a run fixes it in mlip_identity.json in output_dir; a
    record (or a resumed run) with a different model, head, dispersion, dtype
    or package version stops the run.

Configuration (cryal.toml):
    [backend]
    engine = "mlip_worker"

    [backend.mlip_worker]
    python     = "~/mace-foundations/bin/python"
    preset     = "mace"
    model      = "/models/mace-mh-1.model"
    head       = "omol"
    dispersion = "none"

    # or UMA, from its own environment:
    # python = "~/fairchem/bin/python"; preset = "uma"; model = "uma-s-1p2p1"
    # head = "omc"; dispersion = "none"

    [relaxation]          # the minimization, as for the ase engine
    fmax      = 0.01
    max_steps = 2000
"""

import hashlib
import json
import os
import subprocess

from . import register
from .ase_calculator import (RelaxationBudget, _OPTIMIZERS, describe_relaxation,
                             relaxation_settings)
from .base import EnergyBackend, gpu_env, split_level_dir

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_mlip_worker.py")
PROTOCOL_VERSION = 2
#: -I: the worker sees only its own environment (no PYTHONPATH, no user site,
#: not its own directory), so nothing of CrYAL's leaks into it.
PYTHON_FLAGS = ("-I",)

#: Presets the worker of this version builds: the five families of the
#: design (cryal multi-MLIP design v2, G1) and "ase" for anything else.
PRESETS = ("ase", "mace", "mace_polar", "deepmd", "sevennet", "uma")
DISPERSION = ("none", "d3bj")
IDENTITY_FILE = "mlip_identity.json"
_WARNED = set()   # (identity file, label) already warned about package versions

#: Fields of the identity that make two runs' energies incomparable.
STRICT = ("preset", "model", "model_sha256", "settings", "calculator", "head",
          "dispersion", "dispersion_xc", "dtype", "family_version")

#: (preset, head) pairs whose training labels already include dispersion:
#: adding D3 to them counts it twice. A preset alone covers all its heads.
DISPERSION_INCLUDED = {("uma", "omc"), ("uma", "omol"), "mace_polar",
                       ("sevennet", "omol25_low"), ("sevennet", "omol25_high"),
                       ("sevennet", "spice")}

#: (preset, head) pairs trained on PBE without dispersion: a molecular crystal
#: relaxed with them and no D3 is held together by almost nothing.
PBE_NO_DISPERSION = {("sevennet", "mpa"), ("sevennet", "omat24"), ("sevennet", "matpes_pbe"),
                     ("uma", "omat")}

#: Registered names a preset resolves itself (anything else must be a file).
POLAR_NAMES = ("polar-1-s", "polar-1-m", "polar-1-l")


def is_named(preset: str, model: str) -> bool:
    if preset == "uma":
        return os.sep not in model and not model.endswith(".pt")
    if preset == "mace_polar":
        return model in POLAR_NAMES
    if preset == "sevennet":
        return os.sep not in model and model.lower().startswith(("7net-", "sevennet-"))
    return False

#: (preset, head) pairs trained without stress labels: relaxing a cell with
#: them uses a stress the model never learned.
NO_STRESS_HEADS = {("uma", "omol"), ("uma", "odac"), ("uma", "oc20"), ("uma", "oc25"),
                   ("mace", "omol")}

#: Presets whose models compute in a precision of their own: dtype does not apply.
OWN_PRECISION = ("deepmd", "sevennet")


def _atoms_to_dict(a):
    return {"symbols": list(a.get_chemical_symbols()),
            "positions": a.get_positions().tolist(),
            "cell": a.cell.array.tolist(),
            "pbc": [bool(x) for x in a.pbc]}


def _atoms_from_dict(d):
    from ase import Atoms
    return Atoms(symbols=d["symbols"], positions=d["positions"], cell=d["cell"],
                 pbc=d.get("pbc", True))


def python_path(cfg) -> str:
    """The worker's interpreter, with ~ expanded on the machine that runs it."""
    return os.path.expanduser(cfg.mlw_python)


def model_path(cfg) -> str:
    return os.path.expanduser(cfg.mlw_model) if cfg.mlw_model else ""


def short_id(ident: dict) -> str:
    """A short name for the strict part of an identity, for each record."""
    blob = json.dumps({k: ident.get(k) for k in STRICT}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def validate_stages(stages):
    """The stage list: npt stages first if any, and a minimization last."""
    if not stages:
        raise ValueError("backend.mlip_worker.stages: needs at least one stage")
    for i, st in enumerate(stages):
        kind = st.get("type")
        if kind not in ("minimize", "npt"):
            raise ValueError(f"backend.mlip_worker.stages[{i}]: type must be "
                             f"\"minimize\" or \"npt\", got {kind!r}")
        if kind == "npt":
            missing = [k for k in ("temperature", "pressure", "steps") if k not in st]
            if missing:
                raise ValueError(f"backend.mlip_worker.stages[{i}]: an npt stage needs "
                                 + ", ".join(missing))
    if stages[-1]["type"] != "minimize":
        raise ValueError("backend.mlip_worker.stages: the last stage must be "
                         "{ type = \"minimize\" }, so the energy is that of a minimum")


@register
class MlipWorkerBackend(EnergyBackend):
    """Structures relaxed by a worker process in the potential's own environment."""

    name = "mlip_worker"
    aliases = ("mlip",)
    #: Every relaxation is a process of its own, whose world is its directory.
    thread_safe = True
    honours_local_gpus = True

    def __init__(self, cfg, logger=None):
        super().__init__(cfg, logger)
        # Batches in a serial run; one candidate per process on [parallel] slots.
        self.batched = self.is_batched(cfg)
        self._budget = RelaxationBudget(cfg.ase_max_steps)
        #: Which part of the run this is: "backend", or the level's name
        #: (set by the [[level]] chain). Identities are kept per label.
        self.label = "backend"
        self.timeout = cfg.mlw_timeout or 1800

    @classmethod
    def is_batched(cls, cfg) -> bool:
        return not getattr(cfg, "use_parallel", False)

    # -- configuration ------------------------------------------------------

    @classmethod
    def validate_config(cls, cfg):
        c = cfg
        if not c.mlw_python:
            raise ValueError("backend.mlip_worker.python: required — the interpreter of "
                             "the environment where the potential is installed")
        py = python_path(c)
        if not (os.path.isfile(py) and os.access(py, os.X_OK)):
            raise FileNotFoundError(f"backend.mlip_worker.python is not an executable "
                                    f"file: {py}")
        if c.mlw_preset not in PRESETS:
            raise ValueError(f"backend.mlip_worker.preset: {c.mlw_preset!r} — this version "
                             f"has: {', '.join(PRESETS)}")
        if c.mlw_preset == "ase":
            if not (c.mlw_kwargs or {}).get("calculator"):
                raise ValueError('backend.mlip_worker: preset "ase" needs kwargs = '
                                 '{ calculator = "package.module.Name" }')
        else:
            if not c.mlw_model:
                raise ValueError(f"backend.mlip_worker.model: required for preset "
                                 f"\"{c.mlw_preset}\" — the weights file"
                                 + {"uma": " or a registered name such as \"uma-s-1p2p1\"",
                                    "mace_polar": " or \"polar-1-s\", \"polar-1-m\", "
                                                  "\"polar-1-l\"",
                                    "sevennet": " or a sevenn keyword such as \"7net-omni\""
                                    }.get(c.mlw_preset, ""))
            # UMA and MACE-POLAR also take a registered name, resolved (and
            # downloaded) in the worker; anything else must be a file.
            if not is_named(c.mlw_preset, c.mlw_model) and not os.path.isfile(model_path(c)):
                raise FileNotFoundError(f"backend.mlip_worker.model not found: "
                                        f"{model_path(c)}")
        if c.mlw_preset == "uma" and not c.mlw_head:
            raise ValueError("backend.mlip_worker.head: required for UMA, with no default "
                             "— its task: \"omc\" for organic molecular crystals (each "
                             "task has its own zero of energy)")
        if c.mlw_dispersion == "d3bj" and ((c.mlw_preset, c.mlw_head) in DISPERSION_INCLUDED
                                           or c.mlw_preset in DISPERSION_INCLUDED):
            what = (f"{c.mlw_preset} task {c.mlw_head!r}" if c.mlw_head else c.mlw_preset)
            raise ValueError(f"backend.mlip_worker.dispersion: {what} was trained on data "
                             "that include dispersion; d3bj would count it twice — use "
                             "\"none\"")
        if c.mlw_dispersion not in DISPERSION:
            raise ValueError("backend.mlip_worker.dispersion: required, with no default — "
                             "\"none\" if the model's training data already include "
                             "dispersion or you want none, \"d3bj\" to add D3(BJ)")
        if c.mlw_dispersion == "d3bj" and not c.mlw_dispersion_xc:
            raise ValueError("backend.mlip_worker.dispersion_xc: required with d3bj — "
                             "the functional the model was trained on (e.g. \"pbe\")")
        if c.mlw_dispersion == "none" and c.mlw_dispersion_xc:
            raise ValueError("backend.mlip_worker.dispersion_xc: given with dispersion = "
                             "\"none\"; remove it or use d3bj")
        if c.mlw_dtype not in ("float64", "float32"):
            raise ValueError("backend.mlip_worker.dtype: \"float64\" or \"float32\"")
        if c.ase_optimizer not in _OPTIMIZERS:
            raise ValueError(f"relaxation.optimizer '{c.ase_optimizer}' not recognised — "
                             f"choose one of: {', '.join(_OPTIMIZERS)}")
        validate_stages(c.mlw_stages)
        if c.mlw_frames_every and getattr(c, "use_parallel", False) and \
                getattr(c, "parallel_workers", None) and \
                not getattr(c, "parallel_fetch_step", False):
            raise ValueError("backend.mlip_worker.frames_every: the frames of a remote "
                             "worker stay on that machine unless parallel.fetch_step = "
                             "true; set it, or frames_every = 0")

    @classmethod
    def job_files(cls, cfg) -> dict:
        """A weights file is shipped to remote workers, like a LAMMPS input."""
        path = model_path(cfg)
        return {"mlw_model": path} if path and os.path.isfile(path) else {}

    def warnings(self):
        """What is legal but worth a line in the log."""
        out = []
        c = self.cfg
        # By name, as the file does not say. A MACE model with several heads
        # (MACE-MH-1) is judged by the head asked for, below.
        omol = (c.mlw_preset == "deepmd" or (c.mlw_preset == "mace" and not c.mlw_head)) \
            and "omol" in os.path.basename(c.mlw_model).lower()
        if omol and c.ase_relax_cell:
            out.append(f"{os.path.basename(c.mlw_model)} looks trained on OMol25 (isolated "
                       "molecules, no stress labels), and relaxation.relax_cell = true "
                       "relaxes the cell with its stress")
        if omol and c.mlw_dispersion == "d3bj":
            out.append(f"{os.path.basename(c.mlw_model)} looks trained on OMol25, whose "
                       "ωB97M-V labels already include dispersion: d3bj may count it twice")
        if c.mlw_preset in OWN_PRECISION and c.mlw_dtype == "float32":
            out.append(f"dtype does not apply to {c.mlw_preset}: the model computes in "
                       "its own precision")
        if c.mlw_dispersion == "none" and (c.mlw_preset, c.mlw_head) in PBE_NO_DISPERSION:
            out.append(f"{c.mlw_preset} {c.mlw_head!r} was trained on PBE without "
                       "dispersion, and dispersion = \"none\" leaves the crystal without "
                       "it; d3bj with dispersion_xc = \"pbe\" is the usual choice")
        if c.ase_relax_cell and (c.mlw_preset, c.mlw_head) in NO_STRESS_HEADS:
            out.append(f"{c.mlw_preset} head {c.mlw_head!r} was trained without stress "
                       "labels, and relaxation.relax_cell = true relaxes the cell with "
                       "its stress")
        if any(st["type"] == "npt" for st in c.mlw_stages):
            out.append("the npt stages of backend.mlip_worker are not validated against "
                       "the LAMMPS protocol of the article")
        if c.mlw_dtype == "float32" and c.mlw_preset not in OWN_PRECISION:
            out.append("dtype float32: total energies of a few hundred atoms are past "
                       "float32 resolution, and rankings may suffer")
        return out

    def describe(self) -> str:
        c = self.cfg
        model = os.path.basename(c.mlw_model) if c.mlw_model else \
            (c.mlw_kwargs or {}).get("calculator", "?")
        head = f", head {c.mlw_head}" if c.mlw_head else ""
        disp = c.mlw_dispersion + (f" ({c.mlw_dispersion_xc})" if c.mlw_dispersion_xc else "")
        stages = " → ".join(st["type"] for st in c.mlw_stages)
        dtype = "the model's own precision" if c.mlw_preset in OWN_PRECISION else c.mlw_dtype
        how = (f"batches of {c.mlw_batch_size}" if self.batched
               else "one candidate per process")
        return (f"{self.name} — preset {c.mlw_preset}, {model}{head}, dispersion {disp}, "
                f"{dtype}; {stages}, {describe_relaxation(c)}; {how}")

    def relaxation_budget(self):
        return self._budget

    def batch_size(self) -> int:
        return self.cfg.mlw_batch_size if self.batched else 1

    # -- relaxation ----------------------------------------------------------

    def task(self, atoms_list, names, frames_paths) -> dict:
        c = self.cfg
        return {"version": PROTOCOL_VERSION, "preset": c.mlw_preset,
                "model": model_path(c), "head": c.mlw_head or None,
                "dispersion": c.mlw_dispersion, "dispersion_xc": c.mlw_dispersion_xc or None,
                "device": c.mlw_device, "dtype": c.mlw_dtype, "kwargs": c.mlw_kwargs or {},
                "stages": c.mlw_stages,
                "minimize": relaxation_settings(c),
                "frames": {"every": c.mlw_frames_every},
                "structures": [{"name": n, "atoms": _atoms_to_dict(a), "frames_path": fp}
                               for n, a, fp in zip(names, atoms_list, frames_paths)]}

    def relax(self, atoms, step_dir: str, logger=None):
        """One structure: a process of its own, working in step_dir."""
        relaxed, energy, reason = self._run([atoms], [step_dir],
                                            os.path.abspath(step_dir), logger)[0]
        if relaxed is None:
            return self._reject(logger or self.logger, reason)
        return relaxed, energy

    def relax_batch(self, atoms_list, step_dirs, logger=None):
        if len(atoms_list) == 1:
            return self._run(atoms_list, step_dirs, os.path.abspath(step_dirs[0]), logger)
        parts = [split_level_dir(d) for d in step_dirs]
        first = os.path.basename(parts[0][0]) + (f"_{parts[0][1]}" if parts[0][1] else "")
        batch_dir = os.path.abspath(os.path.join(os.path.dirname(parts[0][0]),
                                                 f"batch_{first}"))
        return self._run(atoms_list, step_dirs, batch_dir, logger)

    def _run(self, atoms_list, step_dirs, work_dir, logger=None):
        logger = logger or self.logger
        os.makedirs(work_dir, exist_ok=True)
        parts = [split_level_dir(d) for d in step_dirs]
        names = [os.path.basename(cand) + (f"_{tag}" if tag else "") for cand, tag in parts]
        frames = [os.path.join(os.path.abspath(d), "frames.extxyz")
                  if self.cfg.mlw_frames_every else None for d in step_dirs]
        task_path = os.path.join(work_dir, "mlip_task.json")
        result_path = os.path.join(work_dir, "mlip_result.json")
        log_path = os.path.join(work_dir, "mlip_worker.log")
        if os.path.exists(result_path):
            os.remove(result_path)
        with open(task_path, "w") as f:
            json.dump(self.task(atoms_list, names, frames), f)
        for d in step_dirs:
            os.makedirs(d, exist_ok=True)
            if os.path.abspath(d) != work_dir:
                with open(os.path.join(d, "batch.txt"), "w") as f:
                    f.write(f"relaxed together in {work_dir}\n")

        fail = lambda why: [(None, None, why)] * len(atoms_list)
        cmd = [python_path(self.cfg), *PYTHON_FLAGS, WORKER, task_path, result_path]
        env = gpu_env(os.environ.copy())
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        try:
            with open(log_path, "w") as out:
                proc = subprocess.run(cmd, cwd=work_dir, stdout=out,
                                      stderr=subprocess.STDOUT, env=env,
                                      timeout=self.cfg.mlw_timeout or None)
        except subprocess.TimeoutExpired:
            return fail(f"the mlip worker timed out after {self.cfg.mlw_timeout} s "
                        f"(see {log_path})")
        except Exception as e:
            return fail(f"could not run the mlip worker — {e}")
        if proc.returncode != 0 or not os.path.exists(result_path):
            return fail(f"the mlip worker exited {proc.returncode} — "
                        f"{_last_line(log_path)} (see {log_path})")
        try:
            with open(result_path) as f:
                payload = json.load(f)
            results = payload["results"]
            ident = payload["identity"]
            if len(results) != len(atoms_list):
                raise ValueError(f"{len(results)} results for {len(atoms_list)} structures")
        except Exception as e:
            return fail(f"could not read the mlip worker's result — {e}")

        out = []
        for r in results:
            if "steps" in r:
                self._budget.record(r["steps"], bool(r.get("converged")))
            if r["status"] != "ok":
                out.append((None, None, r.get("reason") or "the relaxation failed"))
                continue
            relaxed = _atoms_from_dict(r["atoms"])
            relaxed.info["mlip_identity"] = {self.label: ident}
            out.append((relaxed, float(r["energy"]), None))
        if logger and len(atoms_list) > 1:
            logger.info(f"  mlip_worker: {sum(o[0] is not None for o in out)}/{len(out)} "
                        f"relaxed in {payload.get('total_s', 0) / 60:.1f} min "
                        f"(model loaded in {payload.get('load_s', 0):.1f} s)")
        return out


def _last_line(path: str) -> str:
    try:
        lines = [l.strip() for l in open(path) if l.strip()]
        return lines[-1][:300] if lines else "no output"
    except Exception:
        return "no output"


# ---------------------------------------------------------------------------
# One model per run: what the records say ran, checked against the first
# ---------------------------------------------------------------------------

def note_identity(cfg, info: dict, logger=None) -> dict:
    """Check a record's model identities against the run's, and return their ids.

    `info` maps a label ("backend" or a level's name) to the identity the
    worker reported. The first identity of a label is written to
    mlip_identity.json in output_dir; a later one that differs in a STRICT
    field raises (energies from two models would be mixed in one database),
    one that differs only in torch/ASE/python versions is logged once.
    """
    if not info:
        return {}
    path = os.path.join(cfg.output_dir, IDENTITY_FILE)
    saved = {}
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
    changed = False
    for label, ident in info.items():
        old = saved.get(label)
        if old is None:
            saved[label] = ident
            changed = True
            continue
        diff = [k for k in STRICT if old.get(k) != ident.get(k)]
        if diff:
            raise ValueError(
                f"mlip_worker ({label}): this structure was relaxed by a different "
                f"model than the run's first ({', '.join(f'{k}: {old.get(k)!r} → {ident.get(k)!r}' for k in diff)}). "
                f"Energies from the two are not comparable; {path} holds the run's. "
                "Use the same model, head, dispersion, dtype and package version on "
                "every machine, or start a new output_dir")
        soft = [k for k in (old.get("packages") or {})
                if (old.get("packages") or {}).get(k) != (ident.get("packages") or {}).get(k)]
        if soft and logger and (path, label) not in _WARNED:
            logger.warning(f"mlip_worker ({label}): {', '.join(soft)} differ from the "
                           f"version that relaxed the run's first structure")
            _WARNED.add((path, label))
    if changed:
        with open(path, "w") as f:
            json.dump(saved, f, indent=2)
    return {label: short_id(ident) for label, ident in info.items()}
