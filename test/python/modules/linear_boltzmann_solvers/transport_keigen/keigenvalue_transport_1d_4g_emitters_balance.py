#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
Balance tables of k-eigenvalue problems with emitter families.

A family made in group g (P_g per unit flux) that emits into group h (S_h per decay) acts like the
P0 transfer K(g -> h) = S_h P_g, transposed in adjoint mode. The k-eigenvalue solvers scale the
fission source by 1/k but not the transfers, and not the families either, so the tables must count
the emission without a factor 1/k. Here k is 1.18 in the cases with particle types and 2.02 in the
cases without, so a factor 1/k would show.

A 1D slab [0, 40] cm with 40 cells, fuel in [0, 25] (reflecting at z = 0) and a reflector in
[25, 40] (vacuum at z = 40), and four groups: 0, 1 neutron and 2, 3 photon. The fuel has one family
made by neutrons and one made by neutrons and photons, the reflector one made by neutrons. The
libraries have no SIGMA_A. Units 1/cm. Each case is solved with the families (E) and with the
equivalent transfers in their place (T).

Cases:
  PI    power iteration, two groupsets, with PARTICLE_TYPES
  NLK   the nonlinear k-eigenvalue solver, one groupset, with PARTICLE_TYPES
  PIU   power iteration, one groupset, without PARTICLE_TYPES, the families emitting also into the
        neutron groups
  PIUA  PIU in adjoint mode (with PARTICLE_TYPES the adjoint photon flux would be zero, and with it
        the emission, since nothing makes neutrons from photons)

Expected values, from the input, k and the integrals Phi_b,g of the run's own flux over each block
b. M is the P0 transfer matrix of the library; M and K are transposed in adjoint mode:
  species s:  absorption = sum_b sum_{g in s} [sigma_t,g - sum_{h in s} (M + K)(g -> h)] Phi_b,g,
              cross_species_transfer = sum_b sum_{h in s} sum_{g not in s} (M + K)(g -> h) Phi_b,g,
  total:      the same sum for the absorption over every pair of groups,
  production: (1/k) sum_g nu sigma_f,g Phi_0,g, in adjoint mode (1/k) sum_h nu sigma_f,h
              sum_g chi_g Phi_0,g, all of it neutrons (block 0 is the fuel).
Without PARTICLE_TYPES there is only the total.

Checks for each case C:
  EBK_<C>_CONVERGED: 1 when both solves converged.
  EBK_<C>_K_FAR_FROM_ONE: 1 when |1/k - 1| times the emission from neutrons into photons (of all
    emission without PARTICLE_TYPES) exceeds 1e-2 of the scale of the photon table (of the total).
  EBK_<C>_CLOSURE_MAX: the largest |balance| / (production + inflow + |transfer|) of the total and
    of each species, the balance also formed here from the other entries of the table.
  EBK_<C>_HAND_MAX_ERR: the largest |entry - expected| / (production + inflow + |transfer|) over
    the entries above in every table of E, and EBK_<C>_HAND_T_MAX_ERR the same for T, with its
    transfers M + K in place of M and no family.
  EBK_<C>_E_VS_T_MAX_DIFF: the largest difference of any entry of E and T, over the same scale,
    each table divided by its total production times k.
  EBK_<C>_LAYOUT: 1 when E and T have the same keys, and the species neutron and photon or, without
    PARTICLE_TYPES, none.
"""

import math
import os
import sys

from mpi4py import MPI

rank = MPI.COMM_WORLD.rank

if "opensn_console" not in globals():
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../")))
    from pyopensn.aquad import GLProductQuadrature1DSlab
    from pyopensn.fieldfunc import FieldFunctionInterpolationVolume
    from pyopensn.logvol import RPPLogicalVolume
    from pyopensn.mesh import OrthogonalMeshGenerator
    from pyopensn.solver import (
        DiscreteOrdinatesProblem,
        NonLinearKEigenSolver,
        PowerIterationKEigenSolver,
    )
    from pyopensn.xs import MultiGroupXS

NUM_GROUPS = 4
SPECIES = ["neutron", "neutron", "photon", "photon"]
BLOCKS = [(0.0, 25.0), (25.0, 40.0)]
SIGMA_T = [[0.20, 0.80, 0.10, 0.15], [0.25, 1.20, 0.08, 0.12]]
# (from, to, value)
TRANSFERS = [
    [(0, 0, 0.165), (0, 1, 0.018), (1, 1, 0.70), (0, 2, 0.004), (2, 2, 0.02), (2, 3, 0.03),
     (3, 3, 0.05)],
    [(0, 0, 0.22), (0, 1, 0.028), (1, 1, 1.18), (2, 2, 0.015), (2, 3, 0.02), (3, 3, 0.04)],
]
SIGMA_F = [0.004, 0.08, 0.0, 0.0]
NU = [2.6, 2.4, 0.0, 0.0]
NU_SIGMA_F = [n * s for n, s in zip(NU, SIGMA_F)]
CHI = [1.0, 0.0, 0.0, 0.0]
# Per block, the families as (production, spectrum).
PHOTON = [[([0.02, 0.08, 0.0, 0.0], [0.0, 0.0, 0.25, 0.75]),
           ([0.006, 0.0, 0.02, 0.0], [0.0, 0.0, 0.5, 0.8])],
          [([0.0, 0.016, 0.0, 0.0], [0.0, 0.0, 0.6, 0.4])]]
MIXED = [[([0.02, 0.08, 0.0, 0.0], [0.1, 0.2, 0.25, 0.75]),
          ([0.006, 0.0, 0.02, 0.0], [0.0, 0.3, 0.5, 0.8])],
         [([0.0, 0.016, 0.0, 0.0], [0.2, 0.5, 0.6, 0.4])]]

# name: (solver, families, typed, adjoint, groupsets)
CASES = {
    "PI": ("PI", PHOTON, True, False, [(0, 1), (2, 3)]),
    "NLK": ("NLK", PHOTON, True, False, [(0, 3)]),
    "PIU": ("PI", MIXED, False, False, [(0, 3)]),
    "PIUA": ("PI", MIXED, False, True, [(0, 3)]),
}


def matrix(entries):
    m = [[0.0] * NUM_GROUPS for _ in range(NUM_GROUPS)]
    for g_from, g_to, value in entries:
        m[g_from][g_to] += value
    return m


def equivalent(families):
    """The transfers (from, to, S_to P_from) of a block's families."""
    return [(g, h, spectrum[h] * production[g]) for production, spectrum in families
            for g in range(NUM_GROUPS) for h in range(NUM_GROUPS)
            if spectrum[h] * production[g] != 0.0]


def table_names(typed):
    return ["total"] + (["neutron", "photon"] if typed else [])


def load_xs(block, families, typed, form):
    """form: "E" (emitter sections) or "T" (equivalent transfers)."""
    table = matrix(TRANSFERS[block] + (equivalent(families) if form == "T" else []))
    lines = [f"NUM_GROUPS {NUM_GROUPS}", "NUM_MOMENTS 1"]
    if typed:
        lines += ["PARTICLE_TYPES_BEGIN"] + [f"{g} {s}" for g, s in enumerate(SPECIES)]
        lines += ["PARTICLE_TYPES_END"]
    lines += ["SIGMA_T_BEGIN"]
    lines += [f"{g} {v!r}" for g, v in enumerate(SIGMA_T[block])]
    lines += ["SIGMA_T_END", "TRANSFER_MOMENTS_BEGIN"]
    lines += [f"M_GFROM_GTO_VAL 0 {g} {h} {table[g][h]!r}" for g in range(NUM_GROUPS)
              for h in range(NUM_GROUPS) if table[g][h] != 0.0]
    lines += ["TRANSFER_MOMENTS_END"]
    if block == 0:
        for name, values in (("SIGMA_F", SIGMA_F), ("NU", NU), ("CHI", CHI)):
            lines += [f"{name}_BEGIN"] + [f"{g} {v!r}" for g, v in enumerate(values)]
            lines += [f"{name}_END"]
    if form == "E":
        lines += [f"NUM_EMITTERS {len(families)}", "EMITTER_DECAY_CONSTANTS_BEGIN"]
        lines += [f"{j} {0.1 * (j + 1)!r}" for j in range(len(families))]
        lines += ["EMITTER_DECAY_CONSTANTS_END"]
        for i, name in enumerate(("EMITTER_PRODUCTION", "EMITTER_SPECTRA")):
            lines += [f"{name}_BEGIN"]
            lines += [f"J_G_VAL {j} {g} {v!r}" for j, family in enumerate(families)
                      for g, v in enumerate(family[i]) if v != 0.0]
            lines += [f"{name}_END"]
    # Each rank reads its own copy of the file.
    path = f"keigenvalue_emitters_balance_r{rank}.xs"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def solve(case, form):
    """k, the converged flag, the balance table and the flux integrals Phi[block][group]."""
    kind, families, typed, adjoint, groupsets = CASES[case]
    grid = OrthogonalMeshGenerator(node_sets=[[float(i) for i in range(41)]]).Execute()
    grid.SetUniformBlockID(0)
    grid.SetBlockIDFromLogicalVolume(
        RPPLogicalVolume(infx=True, infy=True, zmin=BLOCKS[1][0], zmax=BLOCKS[1][1]), 1, True)
    groupset = {
        "angular_quadrature": GLProductQuadrature1DSlab(n_polar=8, scattering_order=0),
        "inner_linear_method": "petsc_gmres",
        "l_abs_tol": 1.0e-13,
        "l_max_its": 500,
        "gmres_restart_interval": 50,
    }
    problem = DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=NUM_GROUPS,
        groupsets=[dict(groupset, groups_from_to=g) for g in groupsets],
        xs_map=[{"block_ids": [b], "xs": load_xs(b, families[b], typed, form)}
                for b in (0, 1)],
        boundary_conditions=[{"name": "zmin", "type": "reflecting"}],
        options={
            "adjoint": adjoint,
            "use_precursors": False,
            "verbose_inner_iterations": False,
            "verbose_outer_iterations": False,
        },
    )
    ags = {"ags_convergence_check": "l2", "ags_tolerance": 1.0e-13, "max_ags_iterations": 100}
    if kind == "PI":
        solver = PowerIterationKEigenSolver(problem=problem, k_tol=1.0e-12, max_iters=1000,
                                            reset_phi0=True, fission_source_tol=1.0e-12, **ags)
    else:
        solver = NonLinearKEigenSolver(problem=problem, nl_abs_tol=1.0e-12, nl_rel_tol=1.0e-12,
                                       nl_max_its=100, l_abs_tol=1.0e-12, l_max_its=100, **ags)
    solver.Initialize()
    solver.Execute()
    phi = []
    for zmin, zmax in BLOCKS:
        phi.append([])
        for field in problem.GetScalarFluxFieldFunction(only_scalar_flux=True):
            ffi = FieldFunctionInterpolationVolume()
            ffi.SetOperationType("sum")
            ffi.SetLogicalVolume(RPPLogicalVolume(infx=True, infy=True, zmin=zmin, zmax=zmax))
            ffi.AddFieldFunction(field)
            ffi.Execute()
            phi[-1].append(ffi.GetValue())
    converged = bool(solver.IsConverged())
    return solver.GetEigenvalue(), converged, solver.ComputeBalanceTable(), phi


def transpose(m):
    return [list(row) for row in zip(*m)]


def emission(case, phi):
    """The emission of the families from each group into each group, over the whole slab."""
    _, families, _, adjoint, _ = CASES[case]
    total = matrix([])
    for b in range(2):
        k_b = matrix(equivalent(families[b]))
        k_b = transpose(k_b) if adjoint else k_b
        for g in range(NUM_GROUPS):
            for h in range(NUM_GROUPS):
                total[g][h] += k_b[g][h] * phi[b][g]
    return total


def expected(case, k, phi):
    """The expected entries {table: {key: value}}, "total" and one table per species."""
    _, _, typed, adjoint, _ = CASES[case]
    names = table_names(typed)
    result = {name: {"production_rate": 0.0, "absorption_rate": 0.0} for name in names}
    for name in names[1:]:
        result[name]["cross_species_transfer_rate"] = 0.0
    if adjoint:
        production = sum(NU_SIGMA_F) * sum(c * f for c, f in zip(CHI, phi[0])) / k
    else:
        production = sum(CHI) * sum(n * f for n, f in zip(NU_SIGMA_F, phi[0])) / k
    for name in names[:2]:
        result[name]["production_rate"] = production
    moved = emission(case, phi)
    for b in range(2):
        m = matrix(TRANSFERS[b])
        m = transpose(m) if adjoint else m
        for g in range(NUM_GROUPS):
            for name in {"total", SPECIES[g]} & set(names):
                result[name]["absorption_rate"] += SIGMA_T[b][g] * phi[b][g]
            for h in range(NUM_GROUPS):
                moved[g][h] += m[g][h] * phi[b][g]
    for g in range(NUM_GROUPS):
        for h in range(NUM_GROUPS):
            result["total"]["absorption_rate"] -= moved[g][h]
            if not typed:
                continue
            if SPECIES[g] == SPECIES[h]:
                result[SPECIES[g]]["absorption_rate"] -= moved[g][h]
            else:
                result[SPECIES[h]]["cross_species_transfer_rate"] += moved[g][h]
    return result


def tables(table):
    """The total and the species tables by name, the total without its species entry."""
    result = {"total": {key: v for key, v in table.items() if key != "species"}}
    result.update(table.get("species", {}))
    return result


def scale(t):
    return (t["production_rate"] + t["inflow_rate"]
            + abs(t.get("cross_species_transfer_rate", 0.0)))


def finite_max(values):
    return max(v if math.isfinite(v) else math.inf for v in values)


def closure_max(table):
    values = []
    for t in tables(table).values():
        residual = (t["production_rate"] + t["inflow_rate"] - t["outflow_rate"]
                    - t["absorption_rate"] + t.get("cross_species_transfer_rate", 0.0)
                    - t.get("inactive_transfer_rate", 0.0))
        values += [abs(t["balance"]) / scale(t), abs(residual) / scale(t)]
    return finite_max(values)


def hand_max_err(table, reference):
    values = []
    for name, entries in reference.items():
        t = tables(table).get(name)
        if t is None:
            return math.inf
        values += [abs(t.get(key, 0.0) - value) / scale(t) for key, value in entries.items()]
    return finite_max(values)


def max_diff(table, reference, k, k_reference):
    """The largest difference of two tables, each divided by its k times its production."""
    norm = k * table["production_rate"]
    norm_ref = k_reference * reference["production_rate"]
    values = []
    for name, ref in tables(reference).items():
        t = tables(table)[name]
        values += [abs(t[key] / norm - ref[key] / norm_ref) / (scale(ref) / norm_ref)
                   for key in ref]
    return finite_max(values)


if __name__ == "__main__":
    out = []
    raw = []
    for case, (_, _, typed, _, _) in CASES.items():
        k_e, converged_e, table_e, phi_e = solve(case, "E")
        k_t, converged_t, table_t, phi_t = solve(case, "T")
        raw += [(case + "_E", k_e, table_e), (case + "_T", k_t, table_t)]
        tag = f"EBK_{case}"
        e, t = tables(table_e), tables(table_t)
        names = table_names(typed)
        same = (list(e) == names and list(t) == names
                and all(set(e[name]) == set(t[name]) for name in names))
        out.append(f"{tag}_CONVERGED={int(converged_e and converged_t)}")
        out.append(f"{tag}_LAYOUT={int(same)}")
        if not same:
            continue
        emitted = emission(case, phi_e)
        counted = sum(emitted[g][h] for g in range(NUM_GROUPS) for h in range(NUM_GROUPS)
                      if not typed or SPECIES[g] != SPECIES[h])
        far = abs(1.0 / k_e - 1.0) * counted > 1.0e-2 * scale(e[names[-1]])
        out.append(f"{tag}_K_FAR_FROM_ONE={int(far)}")
        out.append(f"{tag}_K={k_e:.10f}")
        out.append(f"{tag}_CLOSURE_MAX={closure_max(table_e):.6e}")
        out.append(f"{tag}_HAND_MAX_ERR={hand_max_err(table_e, expected(case, k_e, phi_e)):.6e}")
        hand_t = hand_max_err(table_t, expected(case, k_t, phi_t))
        out.append(f"{tag}_HAND_T_MAX_ERR={hand_t:.6e}")
        out.append(f"{tag}_E_VS_T_MAX_DIFF={max_diff(table_e, table_t, k_e, k_t):.6e}")

    if rank == 0:
        for name, k, table in raw:
            print(f"EBK_TABLE {name} k={k!r} {table!r}")
        for line in out:
            print(line)
