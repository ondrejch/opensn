#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
Emitter families in the homogenized CMFD coefficients.

The problem and the cases are those of keigenvalue_transport_1d_4g_emitters_cmfd.py: a 1D slab
[0, 100] cm with 100 cells, fuel in [0, 50] cm (reflecting at z = 0) and a reflector in [50, 100]
cm (vacuum at z = 100), four groups (0, 1 neutron; 2, 3 photon), and one or two emitter families per
material with the spectra std, nfed, two or twonf. Each case is solved by PowerIterationKEigenSolver
with CMFDAcceleration from the emitter files (E) and from files with the equivalent transfers
S_jg P_jg' in place of the families (T). The homogenized coefficients are read after the solves on
every coarse cell the rank owns.

The flux weights make the coefficients of an aggregated coarse group follow the iteration error of
the flux, so E and T are compared after the same number of CMFD updates. Each solve first runs to
its own convergence (k_tol 1e-12, fission_source_tol 1e-12). The last iteration of a converged
solve is the check without CMFD, which assembles nothing, so a solve that converged in n iterations
holds the coefficients of n - 1 updates. Let m be the smaller n - 1 of E and T. A solve with more
updates is run again with max_iters = m. It stops there without converging, after m updates, also
when its accelerated iteration passes the tolerances in iteration m. Stopping both at the smaller
iteration count would not do: the solve that converged there made one update less than the other.
The rule is the same for every case.

In twelve runs (one, two and four ranks, with and without deterministic sweeps) E and T then
differed by at most 7.5e-15 of the largest coefficient, and by at most 4.6e-12 in A_GA2_NF. Its
adjoint photon groups have no source, so the weights of the photon coarse group are set by what is
left of the initial guess, which agrees to fewer digits. One update apart, the coefficients of
F_GA4_NF differ by 5.9e-9. The adjoint solves take 285 to 375 iterations, because CMFD skips its
correction when a coarse group has no source.

An emitter family acts as a transfer from g' to g, so E's coarse operator holds the same terms as
T's: the removal of a coarse group (total minus the transfers within it), the coarse transfer matrix
and the coarse production agree within roundoff, since both solves go through the same iterates
and therefore have the same flux weights. With one fine group per coarse group (group aggregation
size 1) and one coarse cell per fine cell, the weights are exactly 1, and the coefficients are the
cross sections of the cell's material:
  removal[g]           = sigma_t[g] - s(g -> g) - sum_j S_jg P_jg,
  scattering[g, g']    = s(g' -> g) + sum_j S_jg P_jg'               (forward),
  scattering[g, g']    = s(g -> g') + sum_j S_jg' P_jg               (adjoint, the transpose).

The coefficients belong to the last assembly. They do not change when the problem's cross sections
are replaced (SetXSMap with the files without emitter sections) or when its mode is switched
(SetAdjoint), with no solve in between.

Checks for each case C:
  CGET_<C>_E_CONVERGED, CGET_<C>_T_CONVERGED: 1 when the first solve converged. CGET_<C>_E_ITS and
    _T_ITS are its iteration counts (readings).
  CGET_<C>_EQUAL_UPDATES: 1 when the compared coefficients of E and T belong to the same number of
    CMFD updates: both first solves converged, and one run again stopped at the limit m.
  CGET_<C>_STOP_REL_DIFF: the largest difference, over the largest coefficient, between a solve run
    again and its converged first solve (0 when none was); at most 1e-6, so that the compared
    coefficients are those of the solution.
  CGET_<C>_<X>_REL_DIFF, X = REMOVAL, SCATTERING, PRODUCTION, DIFFUSION: the largest difference of
    E and T over every coefficient of every coarse cell and rank, over the largest |T|; at most
    1e-10.
  CGET_<C>_CELLS_MISSING: the number of coarse cells that no rank owns (zero).
  CGET_<C>_EXACT_REL_DIFF (aggregation size 1, identity mesh): the largest difference of E's removal
    and scattering from the closed forms above, over the largest closed-form value, with each cell
    assigned to the nearer material; at most 1e-12. CGET_<C>_EXACT_FUEL_CELLS and _REFLECTOR_CELLS
    count the cells assigned to each (50 and 50).
Checks for the snapshot, after the E solve of C = F_GA2_NF and A_GA2_NF:
  CSNAP_<C>_SETXSMAP_EQUAL, CSNAP_<C>_SETADJOINT_EQUAL: 1 when the removal, scattering, production
    and diffusion coefficients of every owned coarse cell are bitwise equal to those read after the
    solve, after SetXSMap and then after SetAdjoint.
  CSNAP_<C>_RAISED: 1 when a getter raised after one of the calls.
"""

import math
import os
import sys

from mpi4py import MPI

size = MPI.COMM_WORLD.size
rank = MPI.COMM_WORLD.rank

_mpi_ops = {"sum": MPI.SUM, "max": MPI.MAX, "min": MPI.MIN}


def MPIAllReduce(value, op="sum"):
    return MPI.COMM_WORLD.allreduce(value, op=_mpi_ops[op])


if "opensn_console" not in globals():
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../")))
    from pyopensn.mesh import OrthogonalMeshGenerator
    from pyopensn.xs import MultiGroupXS
    from pyopensn.aquad import GLProductQuadrature1DSlab
    from pyopensn.solver import (
        CMFDAcceleration,
        DiscreteOrdinatesProblem,
        PowerIterationKEigenSolver,
    )
    from pyopensn.logvol import RPPLogicalVolume

# Set to True on the command line (deterministic_sweeps=True) for bitwise reproducible sweeps.
DETERMINISTIC_SWEEPS = globals().get("deterministic_sweeps", False)
if not isinstance(DETERMINISTIC_SWEEPS, bool):
    raise TypeError("deterministic_sweeps must be True or False")

NUM_GROUPS = 4
MAX_ITERS = 1000

# Transfers (moment 0) as (from, to, value).
PHOTON_TRANSFERS = [(2, 2, 0.005), (2, 3, 0.01), (3, 3, 0.02)]
SPECTRA = {"std": [0.0, 0.0, 0.25, 0.75], "nfed": [0.05, 0.1, 0.25, 0.75]}
MATERIALS = {
    "fuel": {
        "sigma_t": [0.20, 0.80, 0.05, 0.10],
        "sigma_a": [0.015, 0.10, 0.035, 0.08],
        "neutron_transfers": [(0, 0, 0.17), (0, 1, 0.015), (1, 1, 0.70)],
        "fission": {"sigma_f": [0.004, 0.08, 0.0, 0.0], "nu": [2.43, 2.43, 0.0, 0.0],
                    "chi": [1.0, 0.0, 0.0, 0.0]},
        "emitter": {"decay_constant": 0.1, "production": [0.02, 0.08, 0.0, 0.0]},
        "two_families": [
            {"decay_constant": 0.1, "production": [0.02, 0.03, 0.0, 0.0],
             "two": [0.0, 0.0, 0.9, 0.1], "twonf": [0.0, 0.04, 0.9, 0.1]},
            {"decay_constant": 0.03, "production": [0.0, 0.05, 0.0, 0.0],
             "two": [0.0, 0.0, 0.2, 0.6], "twonf": [0.06, 0.02, 0.2, 0.6]},
        ],
    },
    "reflector": {
        "sigma_t": [0.25, 1.20, 0.05, 0.10],
        "sigma_a": [0.002, 0.02, 0.035, 0.08],
        "neutron_transfers": [(0, 0, 0.22), (0, 1, 0.028), (1, 1, 1.18)],
        "fission": None,
        "emitter": {"decay_constant": 0.5, "production": [0.0, 0.016, 0.0, 0.0]},
        "two_families": [
            {"decay_constant": 0.5, "production": [0.0, 0.016, 0.0, 0.0],
             "two": [0.0, 0.0, 0.25, 0.75], "twonf": [0.0, 0.1, 0.25, 0.75]},
            {"decay_constant": 0.05, "production": [0.004, 0.006, 0.0, 0.0],
             "two": [0.0, 0.0, 0.6, 0.1], "twonf": [0.05, 0.0, 0.6, 0.1]},
        ],
    },
}
SPECIES = ["neutron", "neutron", "photon", "photon"]

# name: (spectra, adjoint, coarse_mesh, group_aggregation_size, groupsets)
CASES = {
    "F_ID_STD": ("std", False, "identity", 1, [(0, 3)]),
    "F_ID_STD_B2": ("std", False, "identity", 1, [(0, 1), (2, 3)]),
    "F_GA2_STD": ("std", False, "identity", 2, [(0, 3)]),
    "F_LA_STD": ("std", False, "local_aggregation", 2, [(0, 3)]),
    "F_ID_NF": ("nfed", False, "identity", 1, [(0, 3)]),
    "F_GA2_NF": ("nfed", False, "identity", 2, [(0, 3)]),
    "F_GA4_NF": ("nfed", False, "identity", 4, [(0, 3)]),
    "A_ID_STD": ("std", True, "identity", 1, [(0, 3)]),
    "A_ID_NF": ("nfed", True, "identity", 1, [(0, 3)]),
    "A_GA2_NF": ("nfed", True, "identity", 2, [(0, 3)]),
    "F_ID_TWO": ("two", False, "identity", 1, [(0, 3)]),
    "F_GA2_TWO": ("two", False, "identity", 2, [(0, 3)]),
    "F_ID_TWONF": ("twonf", False, "identity", 1, [(0, 3)]),
    "A_ID_TWONF": ("twonf", True, "identity", 1, [(0, 3)]),
}
SNAP_CASES = ["F_GA2_NF", "A_GA2_NF"]
FISSION_SOURCE_TOL = 1.0e-12
GETTERS = ["REMOVAL", "SCATTERING", "PRODUCTION", "DIFFUSION"]


def section(name, values):
    return ([f"{name}_BEGIN"] + [f"{g} {v!r}" for g, v in enumerate(values)]
            + [f"{name}_END"])


def families(material, spectra):
    """The emitter families of a material as (decay constant, production, spectrum)."""
    data = MATERIALS[material]
    if spectra in SPECTRA:
        emitter = data["emitter"]
        return [(emitter["decay_constant"], emitter["production"], SPECTRA[spectra])]
    return [(f["decay_constant"], f["production"], f[spectra]) for f in data["two_families"]]


def emitter_transfer(material, spectra, g, gp):
    """sum_j S_jg P_jg', the equivalent transfer from g' to g."""
    return sum(spectrum[g] * production[gp] for _, production, spectrum in
               families(material, spectra))


def transfers(material, spectra, photons):
    """The moment-0 transfers {(from, to): value}; with photons == "transfers" the families'
    transfers S_jg P_jg' are added to the scattering, one family at a time."""
    data = MATERIALS[material]
    table = {}
    for gf, gt, v in data["neutron_transfers"] + PHOTON_TRANSFERS:
        table[(gf, gt)] = table.get((gf, gt), 0.0) + v
    if photons == "transfers":
        for _, production, spectrum in families(material, spectra):
            for gp in range(NUM_GROUPS):
                for g in range(NUM_GROUPS):
                    value = spectrum[g] * production[gp]
                    if value != 0.0:
                        table[(gp, g)] = table.get((gp, g), 0.0) + value
    return table


def xs_text(material, spectra, photons):
    """photons: "emitters" (the families), "none" (no family) or "transfers"."""
    data = MATERIALS[material]
    lines = [f"NUM_GROUPS {NUM_GROUPS}", "NUM_MOMENTS 1"]
    if spectra in ("std", "two"):
        lines += ["PARTICLE_TYPES_BEGIN"]
        lines += [f"{g} {SPECIES[g]}" for g in range(NUM_GROUPS)]
        lines += ["PARTICLE_TYPES_END"]
    lines += section("SIGMA_T", data["sigma_t"])
    lines += section("SIGMA_A", data["sigma_a"])
    lines.append("TRANSFER_MOMENTS_BEGIN")
    lines += [f"M_GFROM_GTO_VAL 0 {gf} {gt} {v!r}"
              for (gf, gt), v in sorted(transfers(material, spectra, photons).items())]
    lines.append("TRANSFER_MOMENTS_END")
    if data["fission"] is not None:
        for key, name in (("sigma_f", "SIGMA_F"), ("nu", "NU"), ("chi", "CHI")):
            lines += section(name, data["fission"][key])
    if photons == "emitters":
        fams = families(material, spectra)
        lines += [f"NUM_EMITTERS {len(fams)}", "EMITTER_DECAY_CONSTANTS_BEGIN"]
        lines += [f"{j} {decay!r}" for j, (decay, _, _) in enumerate(fams)]
        lines += ["EMITTER_DECAY_CONSTANTS_END", "EMITTER_PRODUCTION_BEGIN"]
        lines += [f"J_G_VAL {j} {g} {v!r}" for j, (_, production, _) in enumerate(fams)
                  for g, v in enumerate(production) if v != 0.0]
        lines += ["EMITTER_PRODUCTION_END", "EMITTER_SPECTRA_BEGIN"]
        lines += [f"J_G_VAL {j} {g} {v!r}" for j, (_, _, spectrum) in enumerate(fams)
                  for g, v in enumerate(spectrum) if v != 0.0]
        lines += ["EMITTER_SPECTRA_END"]
    return "\n".join(lines) + "\n"


def load_xs(material, spectra, photons):
    # Each rank reads its own copy of the file.
    path = f"emitters_cmfd_coefficients_{material}_{spectra}_{photons}_r{rank}.xs"
    with open(path, "w") as f:
        f.write(xs_text(material, spectra, photons))
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def xs_map(xs):
    return [{"block_ids": [0], "xs": xs["fuel"]}, {"block_ids": [1], "xs": xs["reflector"]}]


def solve(case, photons, max_iters=MAX_ITERS):
    spectra, adjoint, coarse_mesh, group_aggregation_size, groups = CASES[case]
    nodes = [float(i) for i in range(101)]
    grid = OrthogonalMeshGenerator(node_sets=[nodes]).Execute()
    grid.SetUniformBlockID(1)
    grid.SetBlockIDFromLogicalVolume(
        RPPLogicalVolume(infx=True, infy=True, zmin=-1.0, zmax=50.0), 0, True)
    quad = GLProductQuadrature1DSlab(n_polar=16, scattering_order=0, operator_method="standard")
    groupset = {
        "angular_quadrature": quad,
        "inner_linear_method": "petsc_gmres",
        "l_abs_tol": 1.0e-12,
        "l_max_its": 1000,
        "gmres_restart_interval": 30,
    }
    xs = {m: load_xs(m, spectra, photons) for m in ("fuel", "reflector")}
    problem = DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=NUM_GROUPS,
        groupsets=[dict(groupset, groups_from_to=g) for g in groups],
        xs_map=xs_map(xs),
        boundary_conditions=[{"name": "zmin", "type": "reflecting"}],
        options={
            "adjoint": adjoint,
            "use_precursors": False,
            "verbose_inner_iterations": False,
            "verbose_outer_iterations": False,
            "deterministic_sweeps": DETERMINISTIC_SWEEPS,
        },
    )
    if coarse_mesh == "local_aggregation":
        coarse_mesh = {"type": "local_aggregation", "size": 8}
    cmfd = CMFDAcceleration(problem=problem, coarse_mesh=coarse_mesh,
                            coarse_groups=NUM_GROUPS // group_aggregation_size)
    solver = PowerIterationKEigenSolver(problem=problem, acceleration=cmfd, k_tol=1.0e-12,
                                        max_iters=max_iters, reset_phi0=True,
                                        fission_source_tol=FISSION_SOURCE_TOL,
                                        ags_convergence_check="l2", ags_tolerance=1.0e-12,
                                        max_ags_iterations=100)
    solver.Initialize()
    solver.Execute()
    return problem, cmfd, bool(solver.IsConverged()), solver.GetNumPowerIterations()


def solve_pair(case):
    """Solve a case from the emitter files (E) and the equivalent transfers (T), each to its own
    convergence, and bring both to the same number of accelerated updates (see above). Returns the
    converged flag and the iteration count of each converged solve, the coefficients to compare, 1
    when both belong to the same number of updates, the largest difference that stopping early made
    to the coefficients of a solve, and the number of coarse cells."""
    photons = {"E": "emitters", "T": "transfers"}
    converged, its, tables = {}, {}, {}
    for x, form in photons.items():
        _, cmfd, converged[x], its[x] = solve(case, form)
        tables[x] = coefficients(cmfd)
    # The last iteration of a converged solve is the check without CMFD, which assembles nothing.
    updates = min(its.values()) - 1
    equal = updates > 0 and all(converged.values())
    stop_diff = 0.0
    for x, form in photons.items():
        if its[x] - 1 == updates:
            continue
        _, cmfd, stopped_converged, stopped_its = solve(case, form, max_iters=max(updates, 1))
        equal = equal and stopped_its == updates and not stopped_converged
        table = coefficients(cmfd)
        stop_diff = max([stop_diff] + [rel_diff(table, tables[x], g) for g in GETTERS])
        tables[x] = table
    return converged, its, tables, int(equal), stop_diff, cmfd.GetNumCoarseCells()


def coefficients(cmfd):
    """{coarse cell: {getter: values}} for the coarse cells this rank owns."""
    table = {}
    for cell in range(cmfd.GetNumCoarseCells()):
        try:
            removal = list(cmfd.GetHomogenizedRemovalXS(cell))
        except ValueError:
            continue
        table[cell] = {
            "REMOVAL": removal,
            "SCATTERING": list(cmfd.GetHomogenizedScatteringXS(cell)),
            "PRODUCTION": list(cmfd.GetHomogenizedProductionXS(cell)),
            "DIFFUSION": list(cmfd.GetHomogenizedDiffusionCoefficient(cell)),
        }
    return table


def finite_max_abs(values):
    """Largest |x|; a NaN gives infinity."""
    result = 0.0
    for x in values:
        result = max(result, abs(x)) if math.isfinite(x) else math.inf
    return result


def rel_diff(table_e, table_t, getter):
    """Largest |E - T| over the owned cells of every rank, over the largest |T|. A cell or a
    length that differs gives infinity."""
    diff = 0.0 if table_e.keys() == table_t.keys() else math.inf
    scale = 0.0
    for cell, row_t in table_t.items():
        t = row_t[getter]
        e = table_e.get(cell, {}).get(getter, [])
        scale = max(scale, finite_max_abs(t))
        if len(e) != len(t):
            diff = math.inf
            continue
        diff = max(diff, finite_max_abs([x - y for x, y in zip(e, t)]))
    diff = MPIAllReduce(diff, "max")
    scale = MPIAllReduce(scale, "max")
    return diff / scale if scale > 0.0 else math.inf


def exact_coefficients(material, spectra, adjoint):
    """Removal and scattering (row-major) of one fine cell, one coarse group per fine group."""
    data = MATERIALS[material]
    table = transfers(material, spectra, "none")
    removal = [data["sigma_t"][g] - table.get((g, g), 0.0)
               - emitter_transfer(material, spectra, g, g) for g in range(NUM_GROUPS)]
    scattering = []
    for g in range(NUM_GROUPS):
        for gp in range(NUM_GROUPS):
            if adjoint:
                scattering.append(table.get((g, gp), 0.0)
                                  + emitter_transfer(material, spectra, gp, g))
            else:
                scattering.append(table.get((gp, g), 0.0)
                                  + emitter_transfer(material, spectra, g, gp))
    return removal + scattering


def exact_rel_diff(table_e, spectra, adjoint):
    """The largest difference of each owned cell's removal and scattering from the closed form of
    the nearer material, over the largest closed-form value; and the cell count per material."""
    exact = {m: exact_coefficients(m, spectra, adjoint) for m in ("fuel", "reflector")}
    scale = max(finite_max_abs(values) for values in exact.values())
    counts = {"fuel": 0, "reflector": 0}
    diff = 0.0
    for row in table_e.values():
        values = row["REMOVAL"] + row["SCATTERING"]
        best = None
        for material, reference in exact.items():
            if len(values) != len(reference):
                continue
            d = finite_max_abs([x - y for x, y in zip(values, reference)])
            if best is None or d < best[0]:
                best = (d, material)
        if best is None:
            diff = math.inf
            continue
        diff = max(diff, best[0])
        counts[best[1]] += 1
    return (MPIAllReduce(diff, "max") / scale, MPIAllReduce(counts["fuel"], "sum"),
            MPIAllReduce(counts["reflector"], "sum"))


def snapshot_equal(before, after):
    return int(MPIAllReduce(int(before == after), "min"))


if __name__ == "__main__":
    out = []
    for case in CASES:
        spectra, adjoint, coarse_mesh, group_aggregation_size, _ = CASES[case]
        converged, its, tables, equal, stop_diff, num_cells = solve_pair(case)
        table_e, table_t = tables["E"], tables["T"]
        tag = f"CGET_{case}"
        for x in ("E", "T"):
            out.append(f"{tag}_{x}_CONVERGED={int(converged[x])}")
            out.append(f"{tag}_{x}_ITS={its[x]}")
        out.append(f"{tag}_EQUAL_UPDATES={equal}")
        out.append(f"{tag}_STOP_REL_DIFF={stop_diff:.6e}")
        for getter in GETTERS:
            out.append(f"{tag}_{getter}_REL_DIFF={rel_diff(table_e, table_t, getter):.6e}")
        owned = MPIAllReduce(len(table_e), "sum")
        out.append(f"{tag}_CELLS_MISSING={num_cells - owned}")
        if coarse_mesh == "identity" and group_aggregation_size == 1:
            diff, fuel, reflector = exact_rel_diff(table_e, spectra, adjoint)
            out.append(f"{tag}_EXACT_REL_DIFF={diff:.6e}")
            out.append(f"{tag}_EXACT_FUEL_CELLS={fuel}")
            out.append(f"{tag}_EXACT_REFLECTOR_CELLS={reflector}")

    for case in SNAP_CASES:
        spectra, adjoint, _, _, _ = CASES[case]
        problem, cmfd, _, _ = solve(case, "emitters")
        before = coefficients(cmfd)
        raised = 0
        tag = f"CSNAP_{case}"
        no_emitters = {m: load_xs(m, spectra, "none") for m in ("fuel", "reflector")}
        problem.SetXSMap(xs_map=xs_map(no_emitters))
        try:
            after_xs = coefficients(cmfd)
        except Exception:
            after_xs, raised = None, 1
        out.append(f"{tag}_SETXSMAP_EQUAL={snapshot_equal(before, after_xs)}")
        problem.SetAdjoint(not adjoint)
        try:
            after_mode = coefficients(cmfd)
        except Exception:
            after_mode, raised = None, 1
        out.append(f"{tag}_SETADJOINT_EQUAL={snapshot_equal(before, after_mode)}")
        out.append(f"{tag}_RAISED={int(MPIAllReduce(raised, 'max'))}")
    out.append(f"CGET_DETERMINISTIC_SWEEPS={int(DETERMINISTIC_SWEEPS)}")

    if rank == 0:
        for line in out:
            print(line)
