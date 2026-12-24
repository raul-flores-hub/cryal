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
completeness.py — how much of the low-energy landscape has a search seen?

A search stopped by "no better energy for a few cycles" knows nothing about
what it has not found. Neumann and van de Streek (Faraday Discuss. 2018, doi
10.1039/C8FD00069G) stop instead by counting how many times each distinct
structure has been generated, and searching until 99 % of them are estimated
to be found. They do not give the estimator; this module offers the two
standard ones from species sampling, which treat each evaluated structure as
an observation and each distinct structure as a species:

  chao1        completeness = S_obs / S_chao1, the share of the distinct
               structures already seen, with the bias-corrected Chao1
               richness S_chao1 = S_obs + f1 (f1 - 1) / (2 (f2 + 1))
               (Chao's lower-bound estimator, in its bias-corrected form)
  good_turing  coverage = 1 - f1 / n, the chance that the next structure is
               one already seen (Good, Biometrika 1953)

where n is the number of observations, S_obs the distinct structures among
them, and f1, f2 the structures seen exactly once and twice. The two answer
different questions: Good-Turing weighs structures by how often they come up,
and reaches a high value sooner.

Only the structures within `window` kJ/mol per molecule of the best one
count. Above it there are many structures that hardly ever recur, and with
them no estimate would approach 1; what a CSP search must have complete is the
low-energy region. With a small model, whose ranking is less reliable, the
experimental structure can lie further up, and a wider window is safer.

Distinct means distinct by the [duplicates] rule (energy and fingerprint),
the one the GA's population and tools/distinct_minima.py use.

Both estimators assume the observations are drawn at random from a fixed
distribution. Random search comes close. BACH, the GA and basin hopping go
back near what they have found on purpose, so they repeat structures more
often than chance would, and their completeness comes out high: for them the
number is indicative.
"""

from typing import Dict, List, Optional

#: kJ/mol in one eV.
KJ_PER_EV = 96.48533212

#: Fewest observations in the window before the estimate may stop a run.
MIN_OBSERVATIONS = 20

ESTIMATORS = ("chao1", "good_turing")


def species(records: List[Dict], cfg, mol=None) -> List[int]:
    """
    How many observations each distinct structure in the window has: the
    records within cfg.completeness_window kJ/mol per molecule of the best,
    grouped greedily from the lowest by the [duplicates] rule.
    """
    from .genetic import same_structure
    if not records:
        return []
    best = min(r['energy'] for r in records)
    limit = cfg.completeness_window * cfg.Z / KJ_PER_EV          # eV per cell
    inside = sorted((r for r in records if r['energy'] - best <= limit),
                    key=lambda r: r['energy'])
    reps: List[Dict] = []
    counts: List[int] = []
    for r in inside:
        for k, rep in enumerate(reps):
            if same_structure(r, rep, cfg, mol):
                counts[k] += 1
                break
        else:
            reps.append(r)
            counts.append(1)
    return counts


def estimates(counts: List[int]) -> Dict:
    """Both estimators, and the counts they come from."""
    n = sum(counts)
    s_obs = len(counts)
    f1 = sum(c == 1 for c in counts)
    f2 = sum(c == 2 for c in counts)
    chao1 = s_obs + f1 * (f1 - 1) / (2 * (f2 + 1))
    return {
        'observations': n, 'distinct': s_obs, 'singletons': f1, 'doubletons': f2,
        'chao1_richness': chao1,
        'chao1': s_obs / chao1 if chao1 > 0 else 0.0,
        'good_turing': 1.0 - f1 / n if n > 0 else 0.0,
    }


def assess(records: List[Dict], cfg, mol=None) -> Dict:
    """estimates() for the run's records, with the window it used."""
    out = estimates(species(records, cfg, mol))
    out['window_kj_per_mol'] = cfg.completeness_window
    return out


def log_line(est: Dict) -> str:
    return (f"Completeness (≤ {est['window_kj_per_mol']:g} kJ/mol/molecule of the best): "
            f"{est['observations']} observations, {est['distinct']} distinct, "
            f"{est['singletons']} seen once, {est['doubletons']} twice; Chao1 "
            f"{est['chao1']:.3f} (≈ {est['chao1_richness']:.1f} structures), "
            f"Good–Turing {est['good_turing']:.3f}")


def should_stop(est: Dict, cfg, cycle: int) -> Optional[str]:
    """
    Why the run stops on completeness before `cycle`, or None. Never before
    cycle 1 has finished, nor with fewer than MIN_OBSERVATIONS in the window.
    """
    target = cfg.stop_completeness
    if target <= 0 or cycle < 2 or est['observations'] < MIN_OBSERVATIONS:
        return None
    value = est[cfg.completeness_estimator]
    if value >= target:
        return (f"{cfg.completeness_estimator} completeness {value:.3f} ≥ "
                f"active_learning.stop_completeness = {target:g}")
    return None
