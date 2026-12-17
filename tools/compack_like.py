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
compack_like.py — are two crystal structures the same packing?

    python tools/compack_like.py A.cif B.cif            # n of 20 and RMSD
    python tools/compack_like.py A.cif B.cif --n 15 --tol 0.20 --with-h

The comparison behind the benchmark of the BACH article: a reimplementation
of the cluster test of COMPACK (Chisholm and Motherwell, J. Appl. Cryst. 2005,
38, 228), the one the CSD blind tests use. A cluster of n molecules around a
central one in A is superposed on B; a molecule of A counts as matched when
every intermolecular distance constraint it shares with molecules already
matched holds in B within a relative tolerance, growing outward from the
centre. The result is (n matched of n, RMSD of the matched atoms, number of
constraints).

**The article's criterion is 20 of 20 AND RMSD of the matched atoms ≤ 0.8 Å**,
with n = 20, tolerance 25 %, hydrogens left out, and both structures minimized
with the same model. The RMSD bound is needed: without COMPACK's triangle and
angle tests, which Chisholm and Motherwell do not describe, the search with
distances alone is too permissive (two different coronene phases reach 20 of
20, at 1.06 Å). Reilly et al. (Acta Cryst. B 2016, 72, 439) take ~0.8 Å as the
largest RMSD20 still accepted.

What it does, as in the original (compack_like_v2 of the article's analysis,
ported here unchanged; same constants, same random sequence, same results):

  1. Constraints (Chisholm and Motherwell §2.1): for every pair of molecules in
     A's cluster with an atom pair closer than the sum of van der Waals radii
     plus 2 Å, as many atom-atom distances as the larger molecule has atoms,
     shortest first, every atom of both used once before any is reused.
  2. Superpositions: every molecule of B's cell as the centre, four sign
     choices of the principal axes and 60 random starts, each refined by an
     ICP on the molecular centroids; also A's mirror image, for achiral
     molecules. n is counted in every one, and the best (largest n, then
     smallest RMSD) kept.
  3. Each superposition is refined on the molecules already matched and
     recounted, up to six times, so that one biased by the cluster's edge can
     recover the centre.

Molecules are matched by their centroids, atoms within a molecule by a
Hungarian assignment that respects the element. Two limits to keep in mind:
the comparison does not tell two packings that differ only in which atom
sits where in a pseudosymmetric molecule if the elements agree, and it says
nothing about structures whose molecules are not whole after a bond search
at natural cutoffs × 1.2.
"""

import argparse
import sys
import warnings

import numpy as np
from ase.io import read
from ase.neighborlist import NeighborList, natural_cutoffs
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")

#: van der Waals radii (Å) for the contact test of the constraints.
VDW = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "F": 1.47, "Cl": 1.75}

#: The four proper sign choices of a principal frame.
SIGNS = (np.diag([1.0, 1.0, 1.0]), np.diag([1.0, -1.0, -1.0]),
         np.diag([-1.0, 1.0, -1.0]), np.diag([-1.0, -1.0, 1.0]))


# ---------------------------------------------------------------------------
# Molecules and clusters
# ---------------------------------------------------------------------------

def molecules(atoms):
    """The cell split into whole molecules, unwrapped across the boundary.

    ASE's NeighborList with its default skin of 0.3 Å, as in the original: it
    can join 1,3 pairs inside a molecule, which does not change the partition.
    """
    nl = NeighborList(natural_cutoffs(atoms, mult=1.2),
                      self_interaction=False, bothways=True)
    nl.update(atoms)
    cell = atoms.get_cell()
    seen, mols = set(), []
    for start in range(len(atoms)):
        if start in seen:
            continue
        offs = {start: np.zeros(3)}
        stack = [start]
        while stack:
            i = stack.pop()
            nb, off = nl.get_neighbors(i)
            for j, o in zip(nb, off):
                if j not in offs:
                    offs[j] = offs[i] + o            # offset accumulated from the parent
                    stack.append(j)
        idx = sorted(offs)
        pos = np.array([atoms.positions[i] + offs[i] @ cell for i in idx])
        syms = np.array([atoms.get_chemical_symbols()[i] for i in idx])
        seen.update(idx)
        mols.append((syms, pos))
    return mols


def _replicated(atoms, reps):
    cell = np.array(atoms.get_cell())
    base = molecules(atoms)
    out = []
    for i in range(-reps, reps + 1):
        for j in range(-reps, reps + 1):
            for k in range(-reps, reps + 1):
                s = np.array([i, j, k]) @ cell
                for syms, pos in base:
                    out.append((syms, pos + s))
    return base, out


def principal_frame(pos):
    """Principal axes of a molecule (geometric inertia tensor), right-handed."""
    p = pos - pos.mean(axis=0)
    _, _, Vt = np.linalg.svd(p, full_matrices=True)
    R = Vt.T
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    return R


def cluster_around(allmols, center_idx, n):
    """The n molecules nearest a centre, and the distance to the farthest."""
    cents = np.array([p.mean(axis=0) for _, p in allmols])
    d = np.linalg.norm(cents - cents[center_idx], axis=1)
    order = np.argsort(d)[:n]
    return [allmols[i] for i in order], float(d[order].max())


def pool_around(allmols, center_idx, radius):
    """The molecules within `radius` of a centre, SORTED by distance.

    The order matters: element 0 is taken to be the central molecule, used as
    origin and reference frame.
    """
    cents = np.array([p.mean(axis=0) for _, p in allmols])
    d = np.linalg.norm(cents - cents[center_idx], axis=1)
    sel = np.argsort(d)
    sel = sel[d[sel] <= radius]
    return [allmols[i] for i in sel]


def _kabsch(P, Q):
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def inverted(atoms):
    """The structure through a centre of inversion."""
    a = atoms.copy()
    a.set_positions(-atoms.get_positions())
    a.set_cell(atoms.get_cell())
    return a


def without_h(atoms):
    return atoms[[a.index for a in atoms if a.symbol != "H"]]


# ---------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------

def _constraints(A_cl):
    """Distance constraints of A's cluster (§2.1): a list of (i, a, j, b, d)."""
    out = []
    pos = [p for _, p in A_cl]
    sym = [s for s, _ in A_cl]
    for i in range(len(A_cl)):
        for j in range(i + 1, len(A_cl)):
            D = np.linalg.norm(pos[i][:, None, :] - pos[j][None, :, :], axis=2)
            lim = np.array([[VDW[x] + VDW[y] + 2.0 for y in sym[j]] for x in sym[i]])
            if not (D < lim).any():
                continue
            k = max(len(pos[i]), len(pos[j]))
            order = np.dstack(np.unravel_index(np.argsort(D, axis=None), D.shape))[0]
            used_i, used_j, sel = set(), set(), []
            for a, b in order:                       # first, every atom of both at most once
                if a not in used_i and b not in used_j:
                    sel.append((a, b)); used_i.add(a); used_j.add(b)
            for a, b in order:                       # then the atoms still missing from the larger
                if len(sel) >= k:
                    break
                if (a not in used_i) or (b not in used_j):
                    sel.append((a, b)); used_i.add(a); used_j.add(b)
            out += [(i, int(a), j, int(b), float(D[a, b])) for a, b in sel[:k]]
    return out


def _assign(R, A_cent, B_cent, A_all, B_all, A_cl, B_pool):
    """Molecules by rotated centroids; atoms by a Hungarian assignment within the element."""
    cost = np.linalg.norm((A_cent @ R.T)[:, None, :] - B_cent[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(cost)
    maps = {}
    for a_i, b_i in zip(ri, ci):
        pa, pb = A_all[a_i] @ R.T, B_all[b_i]
        if len(pa) != len(pb):
            return None
        sa, sb = A_cl[a_i][0], B_pool[b_i][0]
        cm = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2) + 1e6 * (sa[:, None] != sb[None, :])
        ai, bi = linear_sum_assignment(cm)
        if cm[ai, bi].max() > 1e5:
            return None
        maps[a_i] = (b_i, ai, bi)
    return maps


def _count(constraints, maps, B_all, n, tol):
    """The molecules matched, grown outward from the central one (index 0)."""
    def posB(i, a):
        b_i, ai, bi = maps[i]
        return B_all[b_i][bi[list(ai).index(a)]]
    ok_pair, nbrs = {}, {}
    for i, a, j, b, d in constraints:
        ok_pair.setdefault((i, j), []).append(abs(np.linalg.norm(posB(i, a) - posB(j, b)) - d) <= tol * d)
        nbrs.setdefault(i, set()).add(j); nbrs.setdefault(j, set()).add(i)
    S, changed = {0}, True
    while changed:
        changed = False
        for m in range(1, n):
            if m in S or not (nbrs.get(m, set()) & S):
                continue
            if all(all(ok_pair[(min(m, s), max(m, s))]) for s in nbrs[m] & S):
                S.add(m); changed = True
    return S


def _rmsd_matched(S, maps, A_all, B_all):
    P = np.vstack([A_all[i][maps[i][1]] for i in sorted(S)])
    Q = np.vstack([B_all[maps[i][0]][maps[i][2]] for i in sorted(S)])
    P0, Q0 = P - P.mean(axis=0), Q - Q.mean(axis=0)
    Rk = _kabsch(P0, Q0)
    return float(np.sqrt(((P0 @ Rk.T - Q0) ** 2).sum(axis=1).mean()))


def _oriented(a, b, n, tol, reps=3, pool_factor=1.7, n_restarts=60, seed=0):
    rng = np.random.default_rng(seed)
    base_a, all_a = _replicated(a, reps)
    base_b, all_b = _replicated(b, reps)
    if len(base_a[0][1]) != len(base_b[0][1]):
        return (0, np.nan, 0)
    cents_a = np.array([p.mean(axis=0) for _, p in all_a])
    ca = int(np.argmin(np.linalg.norm(cents_a - cents_a.mean(axis=0), axis=1)))
    A_cl, rad = cluster_around(all_a, ca, n)
    constraints = _constraints(A_cl)
    Ra = principal_frame(A_cl[0][1])
    cents_b = np.array([p.mean(axis=0) for _, p in all_b])
    origin_b = cents_b.mean(axis=0)
    centres = [min(range(m, len(all_b), len(base_b)), key=lambda i: np.linalg.norm(cents_b[i] - origin_b))
               for m in range(len(base_b))]
    A_cent0 = np.array([p.mean(axis=0) for _, p in A_cl])
    A_ref = A_cent0[0].copy()
    A_cent = A_cent0 - A_ref
    A_all = [p - A_ref for _, p in A_cl]
    best = (-1, np.inf)
    for cb in centres:
        B_pool = pool_around(all_b, cb, rad * pool_factor)
        if len(B_pool) < n:
            continue
        B_cent0 = np.array([p.mean(axis=0) for _, p in B_pool])
        B_ref = B_cent0[0].copy()
        B_cent = B_cent0 - B_ref
        B_all = [p - B_ref for _, p in B_pool]
        Rb = principal_frame(B_pool[0][1])
        starts = [Rb @ S @ Ra.T for S in SIGNS]
        for _ in range(n_restarts):
            Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(Q) < 0:
                Q[:, 0] *= -1
            starts.append(Q)
        for R in starts:
            for _ in range(40):                       # ICP on the centroids
                cost = np.linalg.norm((A_cent @ R.T)[:, None, :] - B_cent[None, :, :], axis=2)
                ri, ci = linear_sum_assignment(cost)
                Rn = _kabsch(A_cent[ri], B_cent[ci])
                done = np.allclose(Rn, R, atol=1e-10)
                R = Rn
                if done:
                    break
            S_prev = None
            for _ in range(6):                        # refine on the molecules already matched
                maps = _assign(R, A_cent, B_cent, A_all, B_all, A_cl, B_pool)
                if maps is None:
                    break
                S = _count(constraints, maps, B_all, n, tol)
                cand = (len(S), -_rmsd_matched(S, maps, A_all, B_all))
                if cand > (best[0], -best[1]):
                    best = (cand[0], -cand[1])
                if S_prev is not None and len(S) <= len(S_prev):
                    break
                S_prev = S
                idx = sorted(S)
                P = A_cent[idx]; Q = np.array([B_cent[maps[i][0]] for i in idx])
                if len(idx) >= 3:
                    R = _kabsch(P, Q)
                else:
                    break
    return (best[0], best[1], len(constraints))


def compack_like(a, b, n=20, tol=0.25, heavy=True, mirror=True):
    """(molecules matched of n, RMSD of the matched atoms in Å, number of constraints)."""
    if heavy:
        a, b = without_h(a), without_h(b)
    r = _oriented(a, b, n, tol)
    if mirror:
        r2 = _oriented(inverted(a), b, n, tol)
        if (r2[0], -r2[1]) > (r[0], -r[1]):
            r = r2
    return r


def same_packing(a, b, n=20, tol=0.25, max_rmsd=0.8):
    """The article's criterion: all n matched and their RMSD ≤ max_rmsd Å."""
    matched, rmsd, _ = compack_like(a, b, n, tol)
    return matched == n and rmsd <= max_rmsd


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("--n", type=int, default=20, help="molecules in the cluster")
    p.add_argument("--tol", type=float, default=0.25, help="relative distance tolerance")
    p.add_argument("--with-h", action="store_true", help="keep the hydrogens")
    p.add_argument("--no-mirror", action="store_true", help="do not try the mirror image")
    x = p.parse_args(argv)
    nm, rm, nr = compack_like(read(x.a), read(x.b), x.n, x.tol, not x.with_h, not x.no_mirror)
    verdict = "same packing" if nm == x.n and rm <= 0.8 else "different"
    print(f"{nm}/{x.n} molecules, RMSD {rm:.3f} Å ({nr} constraints): {verdict} "
          "by the article's criterion (all matched, RMSD ≤ 0.8 Å)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
