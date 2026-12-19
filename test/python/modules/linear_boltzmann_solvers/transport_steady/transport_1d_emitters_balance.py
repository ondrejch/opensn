#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
Balance tables of fixed-source problems with emitter families.

A family made in group g (P_g per unit flux) that emits into group h (S_h per decay) acts like the
P0 transfer K(g -> h) = S_h P_g, transposed in adjoint mode, and the tables count it as such.

A 1D slab [0, 8] cm with 16 cells, reflecting at z = 0 and vacuum at z = 8, with two materials,
A in [0, 4] and B in [4, 8], and four groups: 0, 1 neutron and 2, 3 photon (PARTICLE_TYPES, left out
in the untyped cases). The libraries have no SIGMA_A, so the absorption is inferred from the
transfers. Units 1/cm. Each case is solved with the families (E) and with the equivalent transfers
in their place (T).

Cases:
  F1, F2    forward, one and two groupsets; A has one family made by neutrons and one made by both
            species, B has one made by neutrons.
  A1, A2    the same data in adjoint mode, with the adjoint source in the photon groups.
  W         forward, the families made by photons only (within one species).
  U         forward without PARTICLE_TYPES; the families also emit into the neutron groups.
  O, OA     F1 and A1 with group 3 omitted; in O both species emit into the omitted group.
  OU        O without PARTICLE_TYPES.

Expected values, from the input and the integrals Phi_b,g of the run's own flux over each block b.
M is the P0 transfer matrix of the library, both M and K transposed in adjoint mode, "all" the
groups of the library and "sim" the simulated ones:
  species s:  absorption = sum_b sum_{g in s} [sigma_t,g - sum_{h in s, all} M(g -> h)
                                               - sum_{h in s, sim} K(g -> h)] Phi_b,g,
              cross_species_transfer = sum_b sum_{h in s} sum_{g not in s} (M + K)(g -> h) Phi_b,g,
              inactive_transfer = sum_b sum_{g in s} sum_{h in s, omitted} M(g -> h) Phi_b,g,
  total:      the same sums for the absorption and the inactive transfer over every pair of groups,
  production: the source times the length of the slab.
Emission into an omitted group is thus a part of the absorption (O, OA, OU), while the equivalent
transfer of T is in the inactive transfer. The sum of the two is compared between E and T there.

Checks for each case C:
  EBT_<C>_CLOSURE_MAX: the largest |balance| / (production + inflow + |transfer|) of the total and
    of each species, the balance also formed here from the other entries of the table.
  EBT_<C>_HAND_MAX_ERR: the largest |entry - expected| / (production + inflow + |transfer|) over
    the entries above in every table of E, and EBT_<C>_HAND_T_MAX_ERR the same for T, with its
    transfers M + K in place of M and no family.
  EBT_<C>_E_VS_T_MAX_DIFF: the largest difference of any entry of E and T, over the same scale.
  EBT_<C>_LAYOUT: 1 when E and T have the same keys, species neutron and photon in that order
    (none when untyped), and inactive_transfer_rate exactly with omitted groups.
  EBT_<C>_SENSITIVE: 1 when leaving the families out of the expected values moves the total
    absorption and, when typed, an entry of a species by more than 1e-2 of the scale.
  EBT_OFF_HAND_MAX_ERR, EBT_OFF_CLOSURE_MAX, EBT_OFF_VS_NONE_MAX_DIFF: F1 with
    use_emitters = False against the expected values without families, its closure, and its tables
    against those of libraries without the emitter sections.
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
    from pyopensn.solver import DiscreteOrdinatesProblem, SteadyStateSourceSolver
    from pyopensn.source import VolumetricSource
    from pyopensn.xs import MultiGroupXS

NUM_GROUPS = 4
SPECIES = ["neutron", "neutron", "photon", "photon"]
LENGTH = 8.0
BLOCKS = [(0.0, 4.0), (4.0, 8.0)]
SIGMA_T = [[0.5, 1.0, 0.3, 0.4], [0.6, 1.4, 0.25, 0.5]]
# (from, to, value)
TRANSFERS = [
    [(0, 0, 0.3), (0, 1, 0.1), (1, 1, 0.7), (0, 2, 0.02), (2, 2, 0.1), (2, 3, 0.05), (3, 3, 0.15)],
    [(0, 0, 0.35), (0, 1, 0.2), (1, 1, 1.1), (1, 3, 0.03), (2, 2, 0.05), (2, 3, 0.1), (3, 3, 0.2)],
]
# Per block, the families as (production, spectrum).
BOTH = [[([0.04, 0.15, 0.0, 0.0], [0.0, 0.0, 0.25, 0.75]),
         ([0.02, 0.0, 0.05, 0.0], [0.0, 0.0, 0.5, 0.8])],
        [([0.0, 0.12, 0.0, 0.0], [0.0, 0.0, 0.9, 0.3])]]
WITHIN = [[([0.0, 0.0, 0.05, 0.0], [0.0, 0.0, 0.5, 0.8])],
          [([0.0, 0.0, 0.03, 0.06], [0.0, 0.0, 0.6, 0.0])]]
UNTYPED = [[([0.04, 0.15, 0.0, 0.0], [0.2, 0.1, 0.25, 0.75])],
           [([0.0, 0.12, 0.03, 0.0], [0.0, 0.3, 0.9, 0.3])]]
FORWARD_SOURCE = [1.0, 0.5, 0.2, 0.0]
ADJOINT_SOURCE = [0.0, 0.0, 1.0, 0.5]

# name: (families, typed, adjoint, groupsets)
CASES = {
    "F1": (BOTH, True, False, [(0, 3)]),
    "F2": (BOTH, True, False, [(0, 1), (2, 3)]),
    "A1": (BOTH, True, True, [(0, 3)]),
    "A2": (BOTH, True, True, [(0, 1), (2, 3)]),
    "W": (WITHIN, True, False, [(0, 3)]),
    "U": (UNTYPED, False, False, [(0, 3)]),
    "O": (BOTH, True, False, [(0, 2)]),
    "OA": (BOTH, True, True, [(0, 2)]),
    "OU": (UNTYPED, False, False, [(0, 2)]),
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


def load_xs(block, families, typed, form):
    """form: "E" (emitter sections), "T" (equivalent transfers) or "N" (neither)."""
    table = matrix(TRANSFERS[block] + (equivalent(families[block]) if form == "T" else []))
    lines = [f"NUM_GROUPS {NUM_GROUPS}", "NUM_MOMENTS 1"]
    if typed:
        lines += ["PARTICLE_TYPES_BEGIN"] + [f"{g} {s}" for g, s in enumerate(SPECIES)]
        lines += ["PARTICLE_TYPES_END"]
    lines += ["SIGMA_T_BEGIN"] + [f"{g} {v!r}" for g, v in enumerate(SIGMA_T[block])]
    lines += ["SIGMA_T_END", "TRANSFER_MOMENTS_BEGIN"]
    lines += [f"M_GFROM_GTO_VAL 0 {g} {h} {table[g][h]!r}" for g in range(NUM_GROUPS)
              for h in range(NUM_GROUPS) if table[g][h] != 0.0]
    lines += ["TRANSFER_MOMENTS_END"]
    if form == "E":
        lines += [f"NUM_EMITTERS {len(families[block])}", "EMITTER_DECAY_CONSTANTS_BEGIN"]
        lines += [f"{j} {0.1 * (j + 1)!r}" for j in range(len(families[block]))]
        lines += ["EMITTER_DECAY_CONSTANTS_END"]
        for i, name in enumerate(("EMITTER_PRODUCTION", "EMITTER_SPECTRA")):
            lines += [f"{name}_BEGIN"]
            lines += [f"J_G_VAL {j} {g} {v!r}" for j, family in enumerate(families[block])
                      for g, v in enumerate(family[i]) if v != 0.0]
            lines += [f"{name}_END"]
    # Each rank reads its own copy of the file.
    path = f"transport_1d_emitters_balance_r{rank}.xs"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def solve(case, form, use_emitters=True):
    """The balance table and the flux integrals Phi[block][group] of a case."""
    families, typed, adjoint, groupsets = CASES[case]
    num_groups = groupsets[-1][1] + 1
    grid = OrthogonalMeshGenerator(
        node_sets=[[LENGTH * i / 16 for i in range(17)]]).Execute()
    grid.SetUniformBlockID(0)
    grid.SetBlockIDFromLogicalVolume(
        RPPLogicalVolume(infx=True, infy=True, zmin=BLOCKS[1][0], zmax=BLOCKS[1][1]), 1, True)
    groupset = {
        "angular_quadrature": GLProductQuadrature1DSlab(n_polar=8, scattering_order=0),
        "inner_linear_method": "petsc_gmres",
        "l_abs_tol": 1.0e-13,
        "l_max_its": 500,
        "gmres_restart_interval": 100,
    }
    source = ADJOINT_SOURCE if adjoint else FORWARD_SOURCE
    problem = DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=num_groups,
        groupsets=[dict(groupset, groups_from_to=g) for g in groupsets],
        xs_map=[{"block_ids": [b], "xs": load_xs(b, families, typed, form)} for b in (0, 1)],
        volumetric_sources=[VolumetricSource(block_ids=[0, 1],
                                             group_strength=source[:num_groups])],
        boundary_conditions=[{"name": "zmin", "type": "reflecting"}],
        options={
            "adjoint": adjoint,
            "use_emitters": use_emitters,
            "verbose_inner_iterations": False,
            "verbose_outer_iterations": False,
        },
    )
    solver = SteadyStateSourceSolver(problem=problem, ags_convergence_check="l2",
                                     ags_tolerance=1.0e-13, max_ags_iterations=300)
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
    return solver.ComputeBalanceTable(), phi


def transpose(m):
    return [list(row) for row in zip(*m)]


def expected(case, form, phi):
    """The expected entries {table: {key: value}}, "total" and one table per species."""
    families, typed, adjoint, groupsets = CASES[case]
    num_groups = groupsets[-1][1] + 1
    source = ADJOINT_SOURCE if adjoint else FORWARD_SOURCE
    names = ["total"] + (["neutron", "photon"] if typed else [])
    result = {name: {"production_rate": 0.0, "absorption_rate": 0.0, "inactive_transfer_rate": 0.0}
              for name in names}
    for name in names[1:]:
        result[name]["cross_species_transfer_rate"] = 0.0
    for g in range(num_groups):
        for name in names:
            if name in ("total", SPECIES[g]):
                result[name]["production_rate"] += source[g] * LENGTH
    for b in range(2):
        k = equivalent(families[b])
        m_lib = matrix(TRANSFERS[b] + (k if form == "T" else []))
        m_fam = matrix(k if form == "E" else [])
        if adjoint:
            m_lib, m_fam = transpose(m_lib), transpose(m_fam)
        for g in range(num_groups):
            flux = phi[b][g]
            for name in names:
                if name not in ("total", SPECIES[g]):
                    continue
                entry = result[name]
                entry["absorption_rate"] += SIGMA_T[b][g] * flux
                for h in range(NUM_GROUPS):
                    if name == "total" or SPECIES[h] == SPECIES[g]:
                        entry["absorption_rate"] -= m_lib[g][h] * flux
                        if h < num_groups:
                            entry["absorption_rate"] -= m_fam[g][h] * flux
                        else:
                            entry["inactive_transfer_rate"] += m_lib[g][h] * flux
            for h in range(num_groups):
                if typed and SPECIES[h] != SPECIES[g]:
                    result[SPECIES[h]]["cross_species_transfer_rate"] += (
                        (m_lib[g][h] + m_fam[g][h]) * flux)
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


def max_diff(table, reference, join_inactive):
    """The largest difference of two tables with the same keys, over the scale of each table. With
    join_inactive the absorption and the inactive transfer are compared as their sum."""
    values = []
    for name, ref in tables(reference).items():
        t = tables(table)[name]
        keys = [key for key in ref]
        if join_inactive:
            keys = [key for key in ref if key not in ("absorption_rate", "inactive_transfer_rate")]
            total = [x["absorption_rate"] + x["inactive_transfer_rate"] for x in (t, ref)]
            values.append(abs(total[0] - total[1]) / scale(ref))
        values += [abs(t[key] - ref[key]) / scale(ref) for key in keys]
    return finite_max(values)


def layout(table, reference, typed, omitted):
    a, b = tables(table), tables(reference)
    names = ["total"] + (["neutron", "photon"] if typed else [])
    return int(list(a) == names and list(b) == names
               and ("species" in table) == typed
               and all(set(a[name]) == set(b[name]) for name in names)
               and all(("inactive_transfer_rate" in a[name]) == omitted for name in names))


def sensitive(table, with_families, without):
    moved = [abs(with_families[name][key] - without[name][key]) / scale(tables(table)[name])
             for name in with_families for key in with_families[name]
             if name != "total" or key == "absorption_rate"]
    total = (abs(with_families["total"]["absorption_rate"] - without["total"]["absorption_rate"])
             / scale(tables(table)["total"]))
    species = moved[1:] if len(with_families) > 1 else [total]
    return int(total > 1.0e-2 and max(species) > 1.0e-2)


if __name__ == "__main__":
    out = []
    raw = []
    for case, (_, typed, _, groupsets) in CASES.items():
        omitted = groupsets[-1][1] + 1 < NUM_GROUPS
        table_e, phi_e = solve(case, "E")
        table_t, phi_t = solve(case, "T")
        raw += [(case + "_E", table_e), (case + "_T", table_t)]
        tag = f"EBT_{case}"
        same = layout(table_e, table_t, typed, omitted)
        out.append(f"{tag}_LAYOUT={same}")
        if not same:
            continue
        hand = expected(case, "E", phi_e)
        out.append(f"{tag}_CLOSURE_MAX={closure_max(table_e):.6e}")
        out.append(f"{tag}_HAND_MAX_ERR={hand_max_err(table_e, hand):.6e}")
        hand_t = hand_max_err(table_t, expected(case, "T", phi_t))
        out.append(f"{tag}_HAND_T_MAX_ERR={hand_t:.6e}")
        out.append(f"{tag}_E_VS_T_MAX_DIFF={max_diff(table_e, table_t, omitted):.6e}")
        out.append(f"{tag}_SENSITIVE={sensitive(table_e, hand, expected(case, 'N', phi_e))}")

    table_off, phi_off = solve("F1", "E", use_emitters=False)
    table_none, _ = solve("F1", "N")
    raw += [("OFF", table_off), ("NONE", table_none)]
    hand = expected("F1", "N", phi_off)
    out.append(f"EBT_OFF_CLOSURE_MAX={closure_max(table_off):.6e}")
    out.append(f"EBT_OFF_HAND_MAX_ERR={hand_max_err(table_off, hand):.6e}")
    out.append(f"EBT_OFF_VS_NONE_MAX_DIFF={max_diff(table_off, table_none, False):.6e}")

    if rank == 0:
        for name, table in raw:
            print(f"EBT_TABLE {name} {table!r}")
        for line in out:
            print(line)
