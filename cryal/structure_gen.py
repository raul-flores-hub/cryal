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
structure_gen.py — Crystal structure generation using PyXtal with USPEX-like
volume targeting.

Key design (blind search):
  - Volume range estimated from molecular weight + physical density bounds.
    No experimental structure knowledge is used.
  - Beta angle for monoclinic SGs: uniform in monoclinic_beta.range by default.
    The GP will discover which beta values are energetically favorable.
  - If PyXtal cannot place molecules at the target volume, the cell is expanded
    in small steps (VOLUME_EXPANSION_FACTORS) until placement succeeds.
    This mirrors USPEX's approach: start dense, expand minimally.

Molecular orientation ([orientation] sampling):
  - "pyxtal" (default) leaves it to PyXtal. PyXtal 1.1.4 draws the rotation of
    a molecule in a general position from an axis in a cube and a uniform
    angle, plus discrete flips: not uniform over orientations, and centred on
    the orientation the molecule has in the input file (PyXtal keeps it).
  - "uniform" hands PyXtal the molecule turned by a fresh uniformly random
    rotation at every call. PyXtal's own rotation then acts on a uniformly
    random orientation, so the result is uniform and the input orientation no
    longer matters. Orientations fixed by a special position stay as PyXtal
    sets them; their free angle about the site axis is already uniform.

Biased generation (used in AL cycles > 0):
  - The GP suggests target regions as (beta, volume) pairs.
  - Structures are generated with beta and volume distributions centered on
    those suggestions, allowing the search to focus on promising regions.
"""

import os
import random
import warnings
import numpy as np
from typing import List, Optional, Tuple, Dict

from ase.io import read
from pymatgen.core import Molecule
from pyxtal import pyxtal
from pyxtal.lattice import Lattice
from scipy.spatial.transform import Rotation

from .utils import (check_cell_axes, check_bond_integrity,
                    check_close_contacts, push_apart_overlaps,
                    get_molecules_robust, inter_min_distance,
                    compute_density, cell_params_dict, _translate_molecule)
from .config import Config

warnings.filterwarnings('ignore')

# Crystal system classification, by space-group number. These used to list
# only the eight default groups, so any other group (Cmce, 64, for one) fell
# through to the triclinic branch of random_lattice_for_sg, got random angles,
# and PyXtal rejected every attempt without a word in the log.
_TRICLINIC    = frozenset(range(1, 3))
_MONOCLINIC   = frozenset(range(3, 16))
_ORTHORHOMBIC = frozenset(range(16, 75))
_TETRAGONAL   = frozenset(range(75, 143))
# Trigonal and hexagonal share the a = b, gamma = 120 cell. The rhombohedral
# groups (R3, R-3, R32, R3m, R3c, R-3m, R-3c) take it too: PyXtal is called
# with conventional=True, which places them in the hexagonal setting.
_HEXAGONAL    = frozenset(range(143, 195))
_CUBIC        = frozenset(range(195, 231))


# ---------------------------------------------------------------------------
# Lattice generation
# ---------------------------------------------------------------------------

def _axis_ratios(sigma: float, anisotropy_target: Optional[float]) -> Tuple[float, float]:
    """
    Ratios b/a and c/a. Without a target, log-normal (the default sampler).
    With one, the longest/shortest ratio is drawn within +-10 % of the target,
    the middle axis log-uniform between them, and the three are shuffled so no
    axis is favoured.
    """
    if anisotropy_target is None:
        return np.exp(random.gauss(0.0, sigma)), np.exp(random.gauss(0.0, sigma))
    t = random.uniform(max(1.0, 0.9 * anisotropy_target), max(1.0, 1.1 * anisotropy_target))
    m = np.exp(random.uniform(0.0, np.log(t)))
    p = [1.0, m, t]
    random.shuffle(p)
    return p[1] / p[0], p[2] / p[0]


def _unique_axis_ratio(sigma: float, anisotropy_target: Optional[float]) -> float:
    """
    Ratio c/a for cells with a = b (tetragonal, trigonal, hexagonal). Without a
    target, log-normal like _axis_ratios. With one, the longest/shortest ratio
    is c/a or a/c, so it is drawn within +-10 % of the target and inverted
    half the time, leaving the long axis as likely to be c as to be a = b.
    """
    if anisotropy_target is None:
        return np.exp(random.gauss(0.0, sigma))
    t = random.uniform(max(1.0, 0.9 * anisotropy_target), max(1.0, 1.1 * anisotropy_target))
    return t if random.random() < 0.5 else 1.0 / t


def random_lattice_for_sg(sg: int, volume: float, cfg: Config,
                          beta_override: Optional[float] = None,
                          anisotropy_target: Optional[float] = None
                          ) -> Tuple[float, float, float, float, float, float]:
    """
    Generate random cell parameters (a, b, c, alpha, beta, gamma) for a
    given space group and target volume.

    Axial ratios are sampled from a log-normal distribution (sigma=0.5),
    favoring moderately anisotropic cells while allowing a wide range.
    All axes are guaranteed >= cfg.min_cell_axis.

    anisotropy_target (gp.anisotropy): longest/shortest axis ratio to
    reproduce, within +-10 %, instead of the log-normal ratios. A cubic cell
    has no free ratio and ignores it.

    Beta angle behavior:
      - If beta_override is provided: beta = beta_override
      - Otherwise: sample from the distribution specified in cfg
        (uniform or triangular, blind by default)
    """
    for _ in range(300):
        if sg in _MONOCLINIC:
            alpha = gamma = 90.0
            if beta_override is not None:
                beta = float(beta_override)
            elif cfg.beta_distribution == "triangular" and cfg.beta_mode is not None:
                beta = random.triangular(cfg.beta_min, cfg.beta_max, cfg.beta_mode)
            else:
                beta = random.uniform(cfg.beta_min, cfg.beta_max)
            sin_b = np.sin(np.radians(beta))
            r1, r2 = _axis_ratios(0.5, anisotropy_target)
            a = (volume / (r1 * r2 * sin_b)) ** (1.0 / 3.0)
            b, c = a * r1, a * r2

        elif sg in _ORTHORHOMBIC:
            alpha = beta = gamma = 90.0
            r1, r2 = _axis_ratios(0.5, anisotropy_target)
            a = (volume / (r1 * r2)) ** (1.0 / 3.0)
            b, c = a * r1, a * r2

        elif sg in _TETRAGONAL:
            alpha = beta = gamma = 90.0
            r = _unique_axis_ratio(0.5, anisotropy_target)
            a = b = (volume / r) ** (1.0 / 3.0)
            c = a * r

        elif sg in _HEXAGONAL:
            alpha = beta = 90.0
            gamma = 120.0
            r = _unique_axis_ratio(0.5, anisotropy_target)
            a = b = (volume / (r * np.sqrt(3.0) / 2.0)) ** (1.0 / 3.0)
            c = a * r

        elif sg in _CUBIC:
            alpha = beta = gamma = 90.0
            a = b = c = volume ** (1.0 / 3.0)

        else:  # triclinic (SG 1-2)
            alpha = random.uniform(70.0, 110.0)
            beta  = random.uniform(70.0, 110.0)
            gamma = random.uniform(70.0, 110.0)
            ca = np.cos(np.radians(alpha))
            cb = np.cos(np.radians(beta))
            cg = np.cos(np.radians(gamma))
            det = 1 - ca**2 - cb**2 - cg**2 + 2*ca*cb*cg
            if det < 0.01:
                continue
            vol_factor = np.sqrt(det)
            r1, r2 = _axis_ratios(0.4, anisotropy_target)
            a = (volume / (r1 * r2 * vol_factor)) ** (1.0 / 3.0)
            b, c = a * r1, a * r2

        if min(a, b, c) >= cfg.min_cell_axis:
            return a, b, c, alpha, beta, gamma

    # Fallback: equal axes. A cubic cell is a special case of every system
    # but the hexagonal one, which needs gamma = 120 to keep its symmetry.
    if sg in _HEXAGONAL:
        a = (volume / (np.sqrt(3.0) / 2.0)) ** (1.0 / 3.0)
        return a, a, a, 90.0, 90.0, 120.0
    a = volume ** (1.0 / 3.0)
    return a, a, a, 90.0, 90.0, 90.0


def _uniform_rotation() -> np.ndarray:
    """
    A uniformly random (Haar) rotation matrix. A 4-D Gaussian vector,
    normalised, is a uniform unit quaternion. It draws from NumPy's global
    generator, which the run seeds from general.random_seed.
    """
    q = np.random.normal(size=4)
    return Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()


def _molecule_for_pyxtal(mol_file: str, base: Optional[Tuple[List[str], np.ndarray]],
                         sampling: str):
    """
    What to hand PyXtal as the molecule. "pyxtal": the file path, exactly as
    before the option existed. "uniform": the molecule (base = symbols and
    centred positions) turned by a fresh uniform rotation, same atom order.
    """
    if sampling != "uniform":
        return mol_file
    symbols, centred = base
    return Molecule(symbols, centred @ _uniform_rotation().T)


def _try_pyxtal(mol_file, sg: int, Z: int, a, b, c, alpha, beta, gamma,
                expected: int, failures: Optional[Dict[str, int]] = None) -> Optional:
    """
    Attempt to generate one PyXtal structure with the given lattice.
    mol_file is the molecule file or a pymatgen Molecule (_molecule_for_pyxtal).
    Returns ASE Atoms or None on failure; with `failures`, counts the reason.

    The reasons differ in kind. Comp_CompatibilityError and
    Symm_CompatibilityError mean Z, or the molecule's own symmetry, does not
    fit any combination of Wyckoff positions of the group: every attempt at
    that group will fail, whatever the cell. Anything else (no placement
    without overlaps at this volume) can succeed on the next cell.
    """
    def _fail(reason):
        if failures is not None:
            failures[reason] = failures.get(reason, 0) + 1
        return None

    try:
        lat  = Lattice.from_para(a, b, c, alpha, beta, gamma)
        xtal = pyxtal(molecular=True)
        xtal.from_random(3, sg, [mol_file], [Z], lattice=lat, conventional=True)
        if not xtal.valid:
            return _fail('no_placement')
        atoms = xtal.to_ase(resort=False)
        if len(atoms) != expected:
            return _fail('atom_count')
        return atoms
    except Exception as e:
        return _fail(type(e).__name__)


def _incompatible(failures: Dict[str, int]) -> bool:
    """True once PyXtal has said Z or the molecule cannot fit the group."""
    return any(k.endswith('CompatibilityError') for k in failures)


# ---------------------------------------------------------------------------
# Main generation function
# ---------------------------------------------------------------------------

def generate_structures(mol_file: str, cfg: Config, n: int,
                        suggestions: Optional[List[Dict]] = None,
                        logger=None, n_random: Optional[int] = None) -> List[Dict]:
    """
    Generate n crystal structures.

    In cycle 0 (suggestions=None):
      - SG sampled from cfg.space_groups / cfg.sg_weights (CSD statistics)
      - Volume sampled uniformly from [volume_min, volume_max]
      - Beta sampled according to cfg.beta_distribution (uniform by default)

    In cycles > 0 (suggestions provided):
      - Half the batch is biased toward GP suggestions (beta, volume targets)
      - Half is sampled randomly for exploration

    n_random, when given, replaces the size of the random part and leaves the
    biased part as it is: n - n_random slots then go unfilled here, for the
    caller to fill otherwise (active_learning.ga_fraction breeds them with the
    genetic operators). Left out, the split is exactly the one above.

    Returns list of dicts: {'atoms': ASE Atoms, 'space_group': int, 'source': str}
    """
    mol_abs     = os.path.abspath(mol_file)
    mol_atoms   = read(mol_abs)
    n_atoms_mol = len(mol_atoms)
    sampling    = getattr(cfg, "orientation_sampling", "pyxtal")
    base        = (mol_atoms.get_chemical_symbols(),
                   mol_atoms.positions - mol_atoms.positions.mean(axis=0))
    expected    = n_atoms_mol * cfg.Z
    vol_min     = cfg.volume_min()
    vol_max     = cfg.volume_max()

    structures = []
    attempts   = 0
    errors: Dict[str, int] = {}
    # Per space group: how often drawn, how often it gave a structure, and
    # why PyXtal failed. A group that never succeeds is named in the log
    # instead of disappearing into the attempt count.
    drawn:    Dict[int, int] = {}
    made:     Dict[int, int] = {}
    sg_fails: Dict[int, Dict[str, int]] = {}

    # Split into biased and unbiased if suggestions are available
    n_biased   = (n // 2) if suggestions else 0
    n_unbiased = n - n_biased if n_random is None else n_random

    def _attempt(sg, volume, beta_override=None, anisotropy_target=None):
        """One generation attempt with USPEX-like expansion loop."""
        drawn[sg] = drawn.get(sg, 0) + 1
        fails = sg_fails.setdefault(sg, {})
        # Z or the molecule's symmetry fits no Wyckoff combination of this
        # group. That does not depend on the cell, so no draw of it can work.
        if _incompatible(fails):
            return None, sg, None
        base_vol = volume
        for expansion in cfg.volume_expansion_factors:
            vol = base_vol * expansion
            a, b, c, alpha, beta, gamma = random_lattice_for_sg(
                sg, vol, cfg, beta_override=beta_override,
                anisotropy_target=anisotropy_target)
            atoms = _try_pyxtal(_molecule_for_pyxtal(mol_abs, base, sampling),
                                sg, cfg.Z, a, b, c, alpha, beta, gamma,
                                expected, fails)
            if atoms is None:
                if _incompatible(fails):
                    break
                continue
            if not check_cell_axes(atoms, cfg.min_cell_axis):
                errors['axis_short'] = errors.get('axis_short', 0) + 1
                continue
            if not check_bond_integrity(atoms):
                errors['bond_integrity'] = errors.get('bond_integrity', 0) + 1
                continue
            made[sg] = made.get(sg, 0) + 1
            return atoms, sg, expansion
        return None, sg, None

    # --- Unbiased generation ---
    count_unbiased = 0
    while count_unbiased < n_unbiased and attempts < n * 60:
        attempts += 1
        sg = random.choices(cfg.space_groups, weights=cfg.sg_weights, k=1)[0]
        volume = random.uniform(vol_min, vol_max)
        atoms, sg, exp = _attempt(sg, volume)
        if atoms is None:
            errors['all_exp_failed'] = errors.get('all_exp_failed', 0) + 1
            continue
        structures.append({'atoms': atoms, 'space_group': sg,
                           'source': f'random_sg{sg}',
                           'expansion': exp})
        count_unbiased += 1

    # --- Biased generation (from GP suggestions) ---
    if suggestions:
        count_biased = 0
        for suggestion in (suggestions * (n_biased // len(suggestions) + 2)):
            if count_biased >= n_biased:
                break
            attempts += 1
            beta_t   = suggestion.get('beta', None)
            vol_t    = suggestion.get('volume', random.uniform(vol_min, vol_max))
            # Prefer monoclinic SG when suggestion has an informative beta
            if beta_t is not None and beta_t > 92.0:
                mono_sgs = [sg for sg in cfg.space_groups if sg in _MONOCLINIC]
                mono_w   = [cfg.sg_weights[i] for i, sg in enumerate(cfg.space_groups)
                            if sg in _MONOCLINIC]
                sg = random.choices(mono_sgs, weights=mono_w, k=1)[0] if mono_sgs else \
                     random.choices(cfg.space_groups, weights=cfg.sg_weights, k=1)[0]
                beta_override = random.triangular(
                    max(90.0, beta_t - 10), min(150.0, beta_t + 10), beta_t)
            else:
                sg = random.choices(cfg.space_groups, weights=cfg.sg_weights, k=1)[0]
                beta_override = None
            # Volume close to suggestion
            vol = random.uniform(vol_t * 0.9, vol_t * 1.1)
            vol = np.clip(vol, vol_min * 0.85, vol_max * 1.2)
            an_t = suggestion.get('anisotropy') if cfg.gp_anisotropy else None
            atoms, sg, exp = _attempt(sg, vol, beta_override, an_t)
            if atoms is None:
                continue
            source = f'biased_sg{sg}_b{beta_t:.0f}' if beta_t else f'biased_sg{sg}'
            if an_t is not None:
                source += f'_an{an_t:.1f}'
            structures.append({'atoms': atoms, 'space_group': sg,
                               'source': source,
                               'expansion': exp})
            count_biased += 1

    if logger:
        logger.info(f"  Generated {len(structures)}/{n_biased + n_unbiased} structures "
                    f"({attempts} attempts, {n_biased} biased)")
        if errors:
            top_errors = sorted(errors.items(), key=lambda x: -x[1])[:3]
            for k, v in top_errors:
                logger.debug(f"    [{v}x] {k}")
        for sg in sorted(drawn):
            fails = sg_fails.get(sg, {})
            why = ", ".join(f"{k} x{v}" for k, v in
                            sorted(fails.items(), key=lambda x: -x[1])[:2])
            line = (f"    SG {sg}: {made.get(sg, 0)}/{drawn[sg]} draws gave a "
                    f"structure" + (f" (PyXtal: {why})" if why else ""))
            if made.get(sg, 0) == 0:
                logger.warning(line + f" -- nothing sampled from SG {sg} "
                               f"with Z = {cfg.Z}")
            else:
                logger.debug(line)
        if structures:
            betas = [s['atoms'].cell.cellpar()[4] for s in structures]
            rhos  = [compute_density(s['atoms'], cfg.Z,
                                     cfg.mol_weight) for s in structures]
            logger.info(f"  Volume: [{min(s['atoms'].get_volume() for s in structures):.0f}, "
                        f"{max(s['atoms'].get_volume() for s in structures):.0f}] Å³")
            logger.info(f"  Density: [{min(rhos):.3f}, {max(rhos):.3f}] g/cm³")
            logger.info(f"  Beta: [{min(betas):.1f}°, {max(betas):.1f}°]")

    return structures


# ---------------------------------------------------------------------------
# Cycle 0: random or maximin design
# ---------------------------------------------------------------------------

def _quotas(counts: Dict[int, int], n: int) -> Dict[int, int]:
    """
    Split n among the space groups in proportion to how often each was drawn
    (largest remainder; ties go to the group drawn first). Never more than a
    group has.
    """
    total = sum(counts.values())
    n = min(n, total)
    exact = {g: c * n / total for g, c in counts.items()}
    q = {g: int(np.floor(x)) for g, x in exact.items()}
    order = sorted(counts, key=lambda g: -(exact[g] - q[g]))
    for g in order[:n - sum(q.values())]:
        q[g] += 1
    return q


def _greedy_maximin(X: np.ndarray, k: int) -> List[int]:
    """
    k rows of X chosen greedily to maximise the smallest distance between
    them: start from the row farthest from their centroid, then keep adding
    the row farthest from those already chosen.
    """
    if k >= len(X):
        return list(range(len(X)))
    if k <= 0:
        return []
    chosen = [int(np.argmax(np.linalg.norm(X - X.mean(axis=0), axis=1)))]
    dmin = np.linalg.norm(X - X[chosen[0]], axis=1)
    while len(chosen) < k:
        dmin[chosen] = -1.0
        nxt = int(np.argmax(dmin))
        chosen.append(nxt)
        dmin = np.minimum(dmin, np.linalg.norm(X - X[nxt], axis=1))
    return chosen


def select_maximin(structs: List[Dict], n: int, cfg: Config) -> List[int]:
    """
    Indices of n structures of `structs`: each space group keeps its share of
    the draws (_quotas), and within a group the members are a greedy maximin
    subset in the GP's features (gp_model.features_from_atoms, with the
    anisotropy feature when the GP uses it), standardised over the whole pool
    as the GP standardises them. Returned in the pool's order.
    """
    from .gp_model import features_from_atoms
    X = np.array([features_from_atoms(s['atoms'], cfg.Z, cfg.mol_weight,
                                      use_anisotropy=cfg.gp_anisotropy) for s in structs])
    sd = X.std(axis=0)
    X = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    members: Dict[int, List[int]] = {}
    for i, s in enumerate(structs):
        members.setdefault(s['space_group'], []).append(i)
    keep = []
    for g, k in _quotas({g: len(m) for g, m in members.items()}, n).items():
        idx = members[g]
        keep += [idx[j] for j in _greedy_maximin(X[idx], k)]
    return sorted(keep)


def generate_initial(mol_file: str, cfg: Config, n: int, logger=None) -> List[Dict]:
    """
    Cycle 0's generated structures. [active_learning] initial_design =
    "random": exactly generate_structures(n). "maximin": generate
    round(initial_pool_factor * n) and keep n of them with select_maximin.
    """
    if getattr(cfg, "initial_design", "random") != "maximin":
        return generate_structures(mol_file, cfg, n, suggestions=None, logger=logger)
    n_pool = int(round(cfg.initial_pool_factor * n))
    pool = generate_structures(mol_file, cfg, n_pool, suggestions=None, logger=logger)
    if not pool:
        return pool
    keep = select_maximin(pool, n, cfg)
    if logger:
        kept: Dict[int, int] = {}
        for i in keep:
            kept[pool[i]['space_group']] = kept.get(pool[i]['space_group'], 0) + 1
        logger.info(f"  Maximin design: kept {len(keep)} of {len(pool)} generated "
                    f"(per space group: " + ", ".join(f"{g}: {c}" for g, c in sorted(kept.items())) + ")")
    return [pool[i] for i in keep]


# ---------------------------------------------------------------------------
# Seed loading and perturbation
# ---------------------------------------------------------------------------

def _rotation_matrix(axis: np.ndarray, theta_deg: float) -> np.ndarray:
    """Rodrigues rotation matrix."""
    theta = np.radians(theta_deg)
    axis  = axis / np.linalg.norm(axis)
    a = np.cos(theta / 2.0)
    b, c, d = -axis * np.sin(theta / 2.0)
    aa,bb,cc,dd = a*a,b*b,c*c,d*d
    bc,ad,ac,ab,bd,cd = b*c,a*d,a*c,a*b,b*d,c*d
    return np.array([[aa+bb-cc-dd, 2*(bc+ad), 2*(bd-ac)],
                     [2*(bc-ad), aa+cc-bb-dd, 2*(cd+ab)],
                     [2*(bd+ac), 2*(cd-ab), aa+dd-bb-cc]])


def _perturb_one(seed_atoms, molecules, cfg) -> Tuple:
    """Apply random rotation + translation to a fraction of molecules."""
    atoms_p   = seed_atoms.copy()
    n_perturb = max(1, int(round(len(molecules) * cfg.frac_mols_perturb)))
    for mol_id in random.sample(range(len(molecules)), n_perturb):
        pos = atoms_p.positions[molecules[mol_id]]
        com = pos.mean(axis=0)
        axis = np.random.rand(3) - 0.5
        axis /= np.linalg.norm(axis)
        R = _rotation_matrix(axis, random.uniform(-cfg.max_rot_perturb, cfg.max_rot_perturb))
        atoms_p.positions[molecules[mol_id]] = (pos - com) @ R.T + com
        atoms_p.positions[molecules[mol_id]] += np.random.uniform(
            -cfg.max_trans_perturb, cfg.max_trans_perturb, 3)
    ok = check_close_contacts(atoms_p, molecules, cfg)
    return atoms_p, ok


def load_seeds(cfg: Config, mol_size: int, logger=None) -> List[Dict]:
    """
    Load CIF files from cfg.seeds_folder and generate perturbations.
    If the folder is missing or empty, return an empty list silently.
    """
    if not cfg.use_seeds_folder:
        return []

    folder = cfg.seeds_folder
    if not os.path.isdir(folder):
        if logger:
            logger.info(f"  Seeds folder '{folder}' not found — starting without seeds")
        return []

    import glob
    cif_files = sorted(glob.glob(os.path.join(folder, "*.cif")) +
                       glob.glob(os.path.join(folder, "*.POSCAR")) +
                       glob.glob(os.path.join(folder, "POSCAR*")))

    if not cif_files:
        if logger:
            logger.info(f"  Seeds folder '{folder}' is empty — starting without seeds")
        return []

    all_structs = []
    for cif in cif_files:
        try:
            seed_atoms = read(cif)
        except Exception as e:
            if logger:
                logger.warning(f"  Could not load seed {cif}: {e}")
            continue

        molecules, method = get_molecules_robust(seed_atoms, mol_size)
        rho  = compute_density(seed_atoms, cfg.Z, cfg.mol_weight)
        beta = seed_atoms.cell.cellpar()[4]
        if logger:
            logger.info(f"  Seed {os.path.basename(cif)}: "
                        f"rho={rho:.3f} g/cm³  beta={beta:.1f}°  [{method}]")

        # Add original seed
        all_structs.append({'atoms': seed_atoms, 'space_group': None,
                            'source': f'seed_{os.path.basename(cif)}'})

        # Generate perturbations
        generated = 0
        max_att   = cfg.num_perturbations_per_seed * 10
        for _ in range(max_att):
            if generated >= cfg.num_perturbations_per_seed:
                break
            atoms_p, ok = _perturb_one(seed_atoms, molecules, cfg)
            if ok:
                all_structs.append({'atoms': atoms_p, 'space_group': None,
                                    'source': f'perturb_{os.path.basename(cif)}'})
                generated += 1

        if logger:
            logger.info(f"    Perturbations: {generated}/{cfg.num_perturbations_per_seed}")

    return all_structs
