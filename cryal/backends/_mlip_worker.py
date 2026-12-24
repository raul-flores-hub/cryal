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
_mlip_worker.py — relax crystals with a machine-learned potential from another environment.

Run by cryal/backends/mlip_worker.py with the interpreter of the environment
where the potential is installed, never imported by CrYAL:

    <backend.mlip_worker.python> -I _mlip_worker.py task.json result.json

It imports nothing from CrYAL, so that environment needs only the potential's
own package, torch and ASE. Each family of potentials pins its own torch, and
they cannot share one environment with each other or with CrYAL's LAMMPS.

task.json names a *preset* — how to build the ASE calculator of one family —
the model, its head, the dispersion correction and the relaxation; then the
structures. result.json gets the identity of what actually ran (package
versions, the sha256 of the weights file) and, for each structure in order, its
status, relaxed geometry, energy, steps and residual force.

Presets:
  ase   any ASE calculator by dotted path: kwargs.calculator = "pkg.module.Name",
        kwargs.calculator_kwargs = {...}. For calculators no preset covers.
  mace  a MACE .model file (MACE-OFF, MACE-OMol, MACE-MH-1, a fine-tuned model).
        The head is checked here against the model's own heads: MACECalculator
        falls back to the last head, with only a logged warning, when the one
        asked for does not exist — a different model, silently.
  mace_polar
        MACE-POLAR-1 (mace-torch >= 0.3.16 + graph_electrostatics): model =
        "polar-1-s" | "polar-1-m" | "polar-1-l" (downloaded to the MACE cache) or
        a file. Long-range electrostatics with Ewald sums: pbc_handling "pbc" by
        default for crystals (kwargs.pbc_handling overrides it). Charge 0 and spin
        multiplicity 1 are set on every structure (kwargs.charge / kwargs.spin),
        and recorded, rather than left to the package's defaults.
  deepmd
        a DeePMD-kit model file (.pt checkpoint or frozen .pt2): DPA-4, DPA-3...
        A head is required by a multi-task model and refused by a single-task
        one, which DP() would otherwise ignore silently. Charge 0 and spin
        multiplicity 1 go to atoms.info["charge_spin"] when the model has a
        charge/spin embedding (kwargs.charge / kwargs.spin), and giving them to a
        model without one is an error. kwargs.freeze = true exports the
        checkpoint to .pt2 first (much faster on a GPU). The network computes in
        the model's own precision (float32 for DPA-4); the energy comes back in
        float64, and dtype does not apply.
  sevennet
        a SevenNet checkpoint: a keyword the installed sevenn knows ("7net-omni",
        "7net-0", "7net-mf-ompa", ...; downloaded on first use) or a file. head is
        the modal (fidelity) of a multi-modal model, required by it and refused
        by a single-modal one, which SevenNetCalculator would otherwise ignore
        with only a warning. The model computes in float32 (the energy too).
  uma   Meta's UMA (fairchem-core): model = a registered name ("uma-s-1p2p1") or a
        checkpoint file; head = the task ("omc" for molecular crystals), which
        fairchem checks against the model's tasks. fairchem has no default
        inference mode: dtype float64 selects "single_point_fp64", float32
        "single_point"; kwargs.inference_settings overrides it. The sha256 is that
        of the checkpoint file the name resolves to.

Dispersion is never implied: "none", or "d3bj" with the functional the model was
trained on (dispersion_xc), added with torch-dftd as mace_mp does.

The relaxation is a list of stages, run in order, each from where the previous
one ended:
  {"type": "minimize"}  optimizer + FrechetCellFilter (or positions only) to fmax
                        and, when the cell relaxes, to max_stress
  {"type": "npt", "temperature": K, "pressure": bar, "steps": n, "timestep": fs,
   "taut": fs, "taup": fs, "compressibility": 1/bar}
                        Berendsen NPT with an anisotropic cell (ASE); not validated
                        against the LAMMPS protocol of the article.
The last stage is a minimization (checked by CrYAL), so the energy is that of a
minimum, and a structure that does not get there in max_steps is reported as not
converged rather than kept.

Frames (training data for fine-tuning): with frames.every = n > 0, every n-th
step of every stage, and the final structure, are appended to the structure's
frames_path as extended XYZ with energy, forces and stress.
"""

import hashlib
import importlib
import json
import os
import platform
import sys
import time
import traceback

PROTOCOL_VERSION = 2

#: The distribution behind each preset, whose version is part of the identity.
FAMILY_PACKAGE = {"ase": None, "mace": "mace-torch", "mace_polar": "mace-torch",
                  "deepmd": "deepmd-kit", "sevennet": "sevenn", "uma": "fairchem-core"}
OPTIMIZERS = ("FIRE", "BFGS", "LBFGS", "BFGSLineSearch", "GPMin")


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------

def _version(dist):
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return None


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def identity(task, head_used, resolved=None):
    """What ran: enough to tell two energy models apart, and to reproduce one."""
    resolved = resolved or {}
    model = task.get("model") or ""
    weights = resolved.get("checkpoint") or model
    family = FAMILY_PACKAGE.get(task["preset"])
    kw = task.get("kwargs") or {}
    return {
        "preset": task["preset"],
        "model": model,
        "model_sha256": sha256_of(weights) if weights and os.path.isfile(weights) else None,
        "settings": resolved.get("settings"),
        "calculator": kw.get("calculator") if task["preset"] == "ase" else None,
        "head": head_used,
        "dispersion": task["dispersion"],
        "dispersion_xc": task.get("dispersion_xc") or None,
        "dtype": resolved.get("dtype", task.get("dtype")),
        "family_version": _version(family) if family else None,
        "packages": {d: _version(d) for d in ("torch", "ase", "torch-dftd")},
        "python": platform.python_version(),
    }


# ---------------------------------------------------------------------------
# Presets: task -> (calculator, head actually used)
# ---------------------------------------------------------------------------

def _import_dotted(path):
    module, _, attr = path.rpartition(".")
    if not module:
        raise ValueError(f"kwargs.calculator must be a dotted path, got {path!r}")
    return getattr(importlib.import_module(module), attr)


def build_ase(task):
    kw = task.get("kwargs") or {}
    if not kw.get("calculator"):
        raise ValueError('preset "ase" needs kwargs.calculator = "package.module.Name"')
    factory = _import_dotted(kw["calculator"])
    return factory(**(kw.get("calculator_kwargs") or {})), task.get("head") or None, {}


def mace_head(path, head):
    """The head to use, checked against the model's own (MACECalculator is not:
    it falls back to the last head when the one asked for does not exist)."""
    import torch
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    heads = list(getattr(loaded, "heads", None) or ["Default"])
    del loaded
    if head is None:
        if len(heads) > 1:
            raise ValueError(f"this MACE model has {len(heads)} heads ({', '.join(heads)}); "
                             "name one with head = \"...\"")
        return heads[0]
    if head not in heads:
        raise ValueError(f"head {head!r} is not one of this model's heads: "
                         f"{', '.join(heads)}")
    return head


def build_mace(task):
    from mace.calculators import MACECalculator
    model = task["model"]
    if not os.path.isfile(model):
        raise FileNotFoundError(f"MACE model file not found: {model}")
    head = mace_head(model, task.get("head") or None)
    kw = dict(task.get("kwargs") or {})
    calc = MACECalculator(model_paths=model, device=task["device"],
                          default_dtype=task["dtype"], head=head, **kw)
    return calc, head, {}


def build_mace_polar(task):
    from mace.calculators import mace_polar
    from mace.calculators.foundations_models import download_mace_polar_checkpoint
    path = download_mace_polar_checkpoint(task["model"])
    head = mace_head(path, task.get("head") or None)
    kw = dict(task.get("kwargs") or {})
    pbc = kw.pop("pbc_handling", "pbc")
    charge, spin = kw.pop("charge", 0), kw.pop("spin", 1)
    calc = mace_polar(path, device=task["device"], default_dtype=task["dtype"],
                      pbc_handling=pbc, head=head, **kw)
    return calc, head, {"checkpoint": path,
                        "settings": {"pbc_handling": pbc, "charge": charge, "spin": spin},
                        "atoms_info": {"charge": charge, "spin": spin}}


def build_deepmd(task):
    import numpy as np
    from deepmd.calculator import DP
    model = task["model"]
    if not os.path.isfile(model):
        raise FileNotFoundError(f"DeePMD model file not found: {model}")
    head = task.get("head") or None
    kw = dict(task.get("kwargs") or {})
    given = {k: kw.pop(k) for k in ("charge", "spin") if k in kw}
    freeze = bool(kw.pop("freeze", False))
    calc = DP(model, head=head, freeze=freeze, **kw)
    if head is not None and not getattr(calc.dp.deep_eval, "multi_task", False):
        raise ValueError(f"head {head!r} given, but this DeePMD model has a single task "
                         "and DP() would ignore it; remove head")
    settings = {"freeze": freeze}
    info = {}
    if calc.dp.has_chg_spin_ebd():
        charge, spin = given.get("charge", 0), given.get("spin", 1)
        settings.update(charge=charge, spin=spin)
        info["charge_spin"] = np.array([charge, spin])
    elif given:
        raise ValueError(f"kwargs {', '.join(given)}: this DeePMD model has no charge/spin "
                         "embedding and would ignore them")
    return calc, head, {"checkpoint": model, "settings": settings, "atoms_info": info,
                        "dtype": "model"}


def build_sevennet(task):
    from sevenn.calculator import SevenNetCalculator
    from sevenn.util import pretrained_name_to_path
    model = task["model"]
    path = model if os.path.isfile(model) else pretrained_name_to_path(model)
    head = task.get("head") or None
    kw = dict(task.get("kwargs") or {})
    calc = SevenNetCalculator(path, device=task["device"], modal=head, **kw)
    if head is not None and not calc.model.modal_map:
        raise ValueError(f"modal {head!r} given, but this SevenNet model has a single "
                         "modality and would ignore it; remove head")
    return calc, head, {"checkpoint": path, "dtype": "model"}


def build_uma(task):
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    head = task.get("head") or None
    if head is None:
        raise ValueError("UMA needs its task: head = \"omc\" for molecular crystals")
    kw = dict(task.get("kwargs") or {})
    settings = kw.pop("inference_settings", None) or \
        ("single_point_fp64" if task["dtype"] == "float64" else "single_point")
    checkpoint = pretrained_mlip.resolve_checkpoint(task["model"]).path
    predictor = pretrained_mlip.get_predict_unit(task["model"], inference_settings=settings,
                                                 device=task["device"], **kw)
    calc = FAIRChemCalculator(predictor, task_name=head)
    return calc, head, {"checkpoint": checkpoint, "settings": settings}


PRESETS = {"ase": build_ase, "mace": build_mace, "mace_polar": build_mace_polar,
           "deepmd": build_deepmd, "sevennet": build_sevennet, "uma": build_uma}


def with_dispersion(calc, task):
    if task["dispersion"] == "none":
        return calc
    if task["dispersion"] != "d3bj":
        raise ValueError(f"dispersion must be \"none\" or \"d3bj\", got {task['dispersion']!r}")
    from ase import units
    from ase.calculators.mixing import SumCalculator
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
    d3 = TorchDFTD3Calculator(device=task["device"], damping="bj",
                              xc=task["dispersion_xc"], cutoff=40.0 * units.Bohr)
    return SumCalculator([calc, d3])


# ---------------------------------------------------------------------------
# Relaxation
# ---------------------------------------------------------------------------

def atoms_from_dict(d):
    from ase import Atoms
    return Atoms(symbols=d["symbols"], positions=d["positions"], cell=d["cell"],
                 pbc=d.get("pbc", True))


def atoms_to_dict(a):
    return {"symbols": list(a.get_chemical_symbols()),
            "positions": a.get_positions().tolist(),
            "cell": a.cell.array.tolist(),
            "pbc": [bool(x) for x in a.pbc]}


class Frames:
    """Every n-th configuration, with energy, forces and stress, as extended XYZ."""

    def __init__(self, path, every):
        self.path, self.every, self.count = path, int(every or 0), 0
        if self.path and self.every > 0 and os.path.exists(self.path):
            os.remove(self.path)

    @property
    def on(self):
        return bool(self.path) and self.every > 0

    def write(self, atoms, stage):
        if not self.on:
            return
        from ase.calculators.singlepoint import SinglePointCalculator
        from ase.io import write
        snap = atoms.copy()
        results = {"energy": atoms.get_potential_energy(), "forces": atoms.get_forces()}
        try:
            results["stress"] = atoms.get_stress()
        except Exception:
            pass
        snap.calc = SinglePointCalculator(snap, **results)
        snap.info["stage"] = stage
        write(self.path, snap, format="extxyz", append=True)
        self.count += 1


def max_force(target):
    import numpy as np
    f = target.get_forces()
    return float(np.sqrt((f ** 2).sum(axis=1).max()))


def residual_stress(atoms):
    """The largest component of the stress left on the cell, in GPa."""
    import numpy as np
    from ase import units
    return float(np.abs(atoms.get_stress()).max() / units.GPa)


def minimize(work, mini, log_path, on_step=None):
    """Relax `work` in place; (converged, steps, fmax, residual stress in GPa).

    Shared by this worker and by CrYAL's in-process `ase` and `uma` engines.

    fmax alone does not say that a cell is relaxed. FrechetCellFilter turns the
    stress into a force, stress * volume / cell_factor, and ASE's default factor
    is the number of atoms: a molecular crystal has about 10 Å³ per atom, so
    fmax = 0.05 eV/Å accepts up to ~0.8 GPa, whatever the size of the cell. So
    max_stress is a condition of its own, and cell_factor a constant that gives
    the cell enough weight for the optimizer to move it.
    """
    from ase import optimize
    from ase.filters import FrechetCellFilter
    relax_cell = bool(mini.get("relax_cell", True))
    factor = float(mini.get("cell_factor") or 0) or None    # None: the number of atoms
    limit = float(mini.get("max_stress") or 0) if relax_cell else 0.0
    target = FrechetCellFilter(work, exp_cell_factor=factor) if relax_cell else work
    opt = getattr(optimize, mini["optimizer"])(target, logfile=log_path, trajectory=None)
    if limit > 0:
        # The optimizer's own test, by the name each ASE version calls.
        def also_the_stress(own):
            return lambda *a, **k: bool(own(*a, **k)) and residual_stress(work) <= limit
        for name in ("converged", "gradient_converged"):
            if hasattr(opt, name):
                setattr(opt, name, also_the_stress(getattr(opt, name)))
    if on_step is not None:
        opt.attach(on_step[0], interval=on_step[1])
    converged = bool(opt.run(fmax=float(mini["fmax"]), steps=int(mini["max_steps"])))
    return (converged, opt.get_number_of_steps(), max_force(target),
            residual_stress(work) if relax_cell else None)


def not_converged(mini, fmax, stress):
    """Why a relaxation that ran out of steps was not kept, with what was left."""
    left = []
    if fmax is None or not fmax <= float(mini["fmax"]):
        left.append(f"fmax {f'{fmax:.3f}' if fmax is not None else 'unknown'} eV/Å still "
                    f"above the {mini['fmax']} target")
    limit = float(mini.get("max_stress") or 0)
    if limit > 0 and stress is not None and not stress <= limit:
        left.append(f"a residual stress of {stress:.3f} GPa still above the {limit:g} target")
    return (f"not converged: spent the relaxation.max_steps budget of {mini['max_steps']} "
            f"with {' and '.join(left) or 'the optimizer still moving'}")


def run_npt(work, st, frames, stage_name):
    from ase import units
    from ase.md.nptberendsen import Inhomogeneous_NPTBerendsen
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    MaxwellBoltzmannDistribution(work, temperature_K=float(st["temperature"]))
    dyn = Inhomogeneous_NPTBerendsen(
        work, timestep=float(st.get("timestep", 0.5)) * units.fs,
        temperature_K=float(st["temperature"]),
        pressure_au=float(st["pressure"]) * units.bar,
        taut=float(st.get("taut", 100.0)) * units.fs,
        taup=float(st.get("taup", 1000.0)) * units.fs,
        compressibility_au=float(st.get("compressibility", 1e-4)) / units.bar)
    if frames.on:
        dyn.attach(lambda: frames.write(work, stage_name), interval=frames.every)
    dyn.run(int(st["steps"]))


def relax_one(atoms, calc, task, frames_path, log_path, atoms_info=None):
    import numpy as np
    work = atoms.copy()
    work.info.update(atoms_info or {})
    work.calc = calc
    mini = task["minimize"]
    frames = Frames(frames_path, (task.get("frames") or {}).get("every", 0))
    converged, steps, fmax, stress = False, 0, None, None
    for k, st in enumerate(task["stages"], 1):
        name = f"{k}:{st['type']}"
        if st["type"] == "minimize":
            write = (lambda: frames.write(work, name), frames.every) if frames.on else None
            converged, n, fmax, stress = minimize(work, mini, log_path, write)
            steps += n
        elif st["type"] == "npt":
            run_npt(work, st, frames, name)
            steps += int(st["steps"])
            if not np.all(np.isfinite(work.get_positions())):
                return {"status": "failed", "reason": f"stage {name}: non-finite coordinates"}
        else:
            raise ValueError(f"unknown stage type {st['type']!r}")
    energy = float(work.get_potential_energy())
    if frames.on:
        frames.write(work, "final")
    out = {"steps": steps, "fmax": fmax, "stress_GPa": stress, "frames": frames.count, "converged": converged}
    if not np.isfinite(energy):
        return dict(out, status="failed", reason="non-finite energy")
    if not converged:
        return dict(out, status="failed", reason=not_converged(mini, fmax, stress))
    return dict(out, status="ok", energy=energy, atoms=atoms_to_dict(work))


# ---------------------------------------------------------------------------

def main(argv):
    if len(argv) != 2:
        print("usage: _mlip_worker.py task.json result.json", file=sys.stderr)
        return 2
    task_path, result_path = argv
    t0 = time.time()
    with open(task_path) as f:
        task = json.load(f)
    if task.get("version") != PROTOCOL_VERSION:
        raise ValueError(f"task protocol {task.get('version')} != worker {PROTOCOL_VERSION}")
    if task["preset"] not in PRESETS:
        raise ValueError(f"preset {task['preset']!r} is not available in this worker; "
                         f"it knows: {', '.join(PRESETS)}")

    calc, head, resolved = PRESETS[task["preset"]](task)
    calc = with_dispersion(calc, task)
    ident = identity(task, head, resolved)
    t_load = time.time() - t0
    print(f"preset {task['preset']}, head {head}, dispersion {task['dispersion']}; "
          f"loaded in {t_load:.1f} s; CUDA_VISIBLE_DEVICES="
          f"{os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}", flush=True)

    here = os.path.dirname(os.path.abspath(result_path))
    results = []
    for s in task["structures"]:
        ts = time.time()
        log_path = os.path.join(here, f"relax_{s['name']}.log")
        try:
            r = relax_one(atoms_from_dict(s["atoms"]), calc, task,
                          s.get("frames_path"), log_path, resolved.get("atoms_info"))
        except Exception as e:
            r = {"status": "failed", "reason": f"relaxation failed — {type(e).__name__}: {e}"}
        r["name"] = s["name"]
        r["seconds"] = time.time() - ts
        results.append(r)
        print(f"{s['name']}: {r['status']} in {r['seconds']:.1f} s"
              + (f", E = {r['energy']:.6f} eV" if r.get("energy") is not None else "")
              + (f" ({r['reason']})" if r.get("reason") else ""), flush=True)

    payload = {"version": PROTOCOL_VERSION, "identity": ident, "results": results,
               "load_s": t_load, "total_s": time.time() - t0}
    tmp = result_path + ".part"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, result_path)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
