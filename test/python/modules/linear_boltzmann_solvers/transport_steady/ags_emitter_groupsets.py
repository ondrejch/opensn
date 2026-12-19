#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
Emitter families and the across-groupset (AGS) iteration.

An emitter family made in group g' that emits into group g feeds g from g', like a transfer from
g' to g (the other way in adjoint mode). The check of the across-groupset iteration must count it:
a family that feeds an earlier groupset from a later one makes one pass inexact, and the AGS log
names it with the order or the groups that remove it.

Every case is an infinite medium: a 1D slab [0, 10] cm with 10 cells, reflecting faces, 8 Gauss-
Legendre directions and a unit volumetric source (the adjoint source in A3). The flux is uniform and
equal to the solution of the group balance sigma_t phi = q + (transfers and families) phi. Units
1/cm. Groupsets use petsc_gmres with l_abs_tol 1e-12; the AGS check is l2 at 1e-12. "One pass" is
max_ags_iterations = 1, judged by IsConverged(); "full" is the default iteration limit.

  A1  Two groups, sigma_t 1 and 0.1, transfers 0->0 0.5, 0->1 0.3, 1->1 0.02, SIGMA_A 0.2 and 0.08,
      one family made in group 1 (0.04) emitting into group 0 (1.0); source in group 0. Groupsets
      [0], [1], forward, order auto (ascending): group 1 feeds group 0 against the order, and the
      transfer 0->1 keeps the reverse order inexact too:
        0.5 phi_0 = 1 + 0.04 phi_1,  0.08 phi_1 = 0.3 phi_0,  phi = 1/0.35, 3.75/0.35.
  A2  A1 without the transfer 0->1 (SIGMA_A 0.5, 0.08), source in group 1:
        phi_1 = 1/0.08 = 12.5,  0.5 phi_0 = 0.04 phi_1,  phi_0 = 1.
      Auto (ascending) iterates and names descending, which is exact with the same groupsets.
  A3  Two groups with PARTICLE_TYPES (0 neutron, 1 photon): sigma_t 1 and 0.1, self-transfers 0.5
      and 0.02, SIGMA_A 0.5 and 0.08, two families made in group 0 (0.05 and 0.02) emitting into
      group 1 (1.0 each). Adjoint, adjoint source in group 1:
        phi+_1 = 1/0.08 = 12.5,  0.5 phi+_0 = (0.05 + 0.02) phi+_1,  phi+_0 = 1.75.
      The transposed family feeds group 0 from group 1, so ascending iterates and names auto,
      which solves the adjoint in descending order.
  A4  Four groups, sigma_t 1, transfers 0->1, 1->2, 2->3 of 0.5, SIGMA_A 0.5, 0.5, 0.5, 1.0, one
      family made in group 3 (0.2) emitting into group 1 (1.0); source in group 0:
        phi = 1, 10/19, 5/19, 2.5/19.
      With one groupset per group, the family needs groups 1-3 in one groupset. Groupsets [0],
      [1-3] give one exact pass; [0], [1, 2], [3] and [0, 1], [2, 3] do not.
  A5  Two groups, sigma_t 1, transfer 1->0 0.3, SIGMA_A 1.0 and 0.7, one family made in group 0
      (0.5) emitting into group 1 (1.0); source in group 0:
        phi_0 = 1 + 0.3 phi_1,  phi_1 = 0.5 phi_0,  phi = 20/17, 10/17.
      The transfer blocks ascending order and is named; the family, which runs with the order,
      keeps the reverse order inexact, so the log asks for one groupset.
  A6  Three-group files in a two-group problem: transfer 0->1 0.5, sigma_t 1, SIGMA_A 0.5, 1.0,
      1.0. With one family made in group 2 (0.5) emitting into group 0 (1.0), the omitted group
      would feed a simulated one, so the problem is refused (A6_REFUSED; see also
      omitted_groups_emitters.py). With the family made in group 1 (0.5) emitting into group 2
      (1.0) it couples no simulated groups (A6_OUT_ONE): one pass is exact, phi = 1, 0.5.
  A7  A1 with use_emitters = False: phi = 2, 7.5, and one pass is exact (no reason logged).
  A8  Two groups, sigma_t 1, no transfers, SIGMA_A 1.0 and 1.0, two families: the first made in
      group 0 (0.5) emitting into group 1 (1.0), with the order, and the second made in group 1
      (0.2) emitting into group 0 (1.0), against it; source in group 0:
        phi_0 = 1 + 0.2 phi_1,  phi_1 = 0.5 phi_0,  phi = 10/9, 5/9.
      Only the second family blocks one pass, so every family must be counted.

Checks for each run R:
  AG_<R>_CONVERGED: 1 when the solve converged.
  AG_<R>_PHI_<g>_MAX_REL_ERR: the largest |phi - exact| / exact of group g over every node and
    rank, and AG_<R>_PHI_<g>_AVG_REL_ERR that of the volume average; at most 1e-10 (exact runs).
  AG_<R>_REASON_LINES: the number of "AGS will iterate because" lines the solve logged.
  AG_A6_REFUSED: 1 when the problem of that case raised the ValueError about omitted groups.
  AG_<R>_REASON [<text>]: each such line from "AGS will iterate" to its end, compared as a string.
The log is read back from the process's standard output around each solve.
"""

import ctypes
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
    from pyopensn.source import VolumetricSource
    from pyopensn.aquad import GLProductQuadrature1DSlab
    from pyopensn.solver import DiscreteOrdinatesProblem, SteadyStateSourceSolver
    from pyopensn.fieldfunc import FieldFunctionInterpolationVolume
    from pyopensn.logvol import RPPLogicalVolume

REASON_PREFIX = "AGS will iterate because"


def xs_file(sigma_t, sigma_a, transfers, families, particle_types=None):
    """An OpenSn cross-section file. transfers: (from, to, value); families: (decay constant,
    production {group: value}, spectrum {group: value})."""
    num_groups = len(sigma_t)
    lines = [f"NUM_GROUPS {num_groups}", "NUM_MOMENTS 1"]
    if particle_types is not None:
        lines += ["PARTICLE_TYPES_BEGIN"]
        lines += [f"{g} {p}" for g, p in enumerate(particle_types)]
        lines += ["PARTICLE_TYPES_END"]
    for name, values in (("SIGMA_T", sigma_t), ("SIGMA_A", sigma_a)):
        lines += [f"{name}_BEGIN"] + [f"{g} {v!r}" for g, v in enumerate(values)]
        lines += [f"{name}_END"]
    lines.append("TRANSFER_MOMENTS_BEGIN")
    lines += [f"M_GFROM_GTO_VAL 0 {gf} {gt} {v!r}" for gf, gt, v in transfers]
    lines.append("TRANSFER_MOMENTS_END")
    if families:
        lines += [f"NUM_EMITTERS {len(families)}", "EMITTER_DECAY_CONSTANTS_BEGIN"]
        lines += [f"{j} {decay!r}" for j, (decay, _, _) in enumerate(families)]
        lines += ["EMITTER_DECAY_CONSTANTS_END", "EMITTER_PRODUCTION_BEGIN"]
        lines += [f"J_G_VAL {j} {g} {v!r}" for j, (_, production, _) in enumerate(families)
                  for g, v in sorted(production.items())]
        lines += ["EMITTER_PRODUCTION_END", "EMITTER_SPECTRA_BEGIN"]
        lines += [f"J_G_VAL {j} {g} {v!r}" for j, (_, _, spectrum) in enumerate(families)
                  for g, v in sorted(spectrum.items())]
        lines += ["EMITTER_SPECTRA_END"]
    return "\n".join(lines) + "\n"


XS = {
    "A1": xs_file([1.0, 0.1], [0.2, 0.08], [(0, 0, 0.5), (0, 1, 0.3), (1, 1, 0.02)],
                  [(0.25, {1: 0.04}, {0: 1.0})]),
    "A2": xs_file([1.0, 0.1], [0.5, 0.08], [(0, 0, 0.5), (1, 1, 0.02)],
                  [(0.25, {1: 0.04}, {0: 1.0})]),
    "A3": xs_file([1.0, 0.1], [0.5, 0.08], [(0, 0, 0.5), (1, 1, 0.02)],
                  [(0.1, {0: 0.05}, {1: 1.0}), (1.0, {0: 0.02}, {1: 1.0})],
                  particle_types=["neutron", "photon"]),
    "A4": xs_file([1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 1.0],
                  [(0, 1, 0.5), (1, 2, 0.5), (2, 3, 0.5)],
                  [(0.3, {3: 0.2}, {1: 1.0})]),
    "A5": xs_file([1.0, 1.0], [1.0, 0.7], [(1, 0, 0.3)], [(0.3, {0: 0.5}, {1: 1.0})]),
    "A6": xs_file([1.0, 1.0, 1.0], [0.5, 1.0, 1.0], [(0, 1, 0.5)],
                  [(0.3, {2: 0.5}, {0: 1.0})]),
    "A6_OUT": xs_file([1.0, 1.0, 1.0], [0.5, 1.0, 1.0], [(0, 1, 0.5)],
                      [(0.3, {1: 0.5}, {2: 1.0})]),
    "A8": xs_file([1.0, 1.0], [1.0, 1.0], [],
                  [(0.3, {0: 0.5}, {1: 1.0}), (0.7, {1: 0.2}, {0: 1.0})]),
}

EXACT = {
    "A1": [1.0 / 0.35, 3.75 / 0.35],
    "A2": [1.0, 12.5],
    "A3": [1.75, 12.5],
    "A4": [1.0, 10.0 / 19.0, 5.0 / 19.0, 2.5 / 19.0],
    "A5": [20.0 / 17.0, 10.0 / 17.0],
    "A6_OUT": [1.0, 0.5],
    "A7": [2.0, 7.5],
    "A8": [10.0 / 9.0, 5.0 / 9.0],
}

# name: (data, groupsets, source group, options); one_pass sets max_ags_iterations = 1.
RUNS = {
    "A1_ONE": ("A1", [(0, 0), (1, 1)], 0, {"one_pass": True}),
    "A1_FULL": ("A1", [(0, 0), (1, 1)], 0, {}),
    "A2_AUTO_ONE": ("A2", [(0, 0), (1, 1)], 1, {"one_pass": True}),
    "A2_DESC_ONE": ("A2", [(0, 0), (1, 1)], 1,
                    {"one_pass": True, "ags_groupset_order": "descending"}),
    "A3_ASC_ONE": ("A3", [(0, 0), (1, 1)], 1,
                   {"one_pass": True, "adjoint": True, "ags_groupset_order": "ascending"}),
    "A3_AUTO_ONE": ("A3", [(0, 0), (1, 1)], 1, {"one_pass": True, "adjoint": True}),
    "A4_GS4_ONE": ("A4", [(0, 0), (1, 1), (2, 2), (3, 3)], 0, {"one_pass": True}),
    "A4_GS4_FULL": ("A4", [(0, 0), (1, 1), (2, 2), (3, 3)], 0, {}),
    "A4_GS2_ONE": ("A4", [(0, 0), (1, 3)], 0, {"one_pass": True}),
    "A4_GS3_ONE": ("A4", [(0, 0), (1, 2), (3, 3)], 0, {"one_pass": True}),
    "A4_GS22_ONE": ("A4", [(0, 1), (2, 3)], 0, {"one_pass": True}),
    "A5_ONE": ("A5", [(0, 0), (1, 1)], 0, {"one_pass": True}),
    "A5_FULL": ("A5", [(0, 0), (1, 1)], 0, {}),
    "A6_OUT_ONE": ("A6_OUT", [(0, 0), (1, 1)], 0, {"one_pass": True, "num_groups": 2}),
    "A7_ONE": ("A1", [(0, 0), (1, 1)], 0, {"one_pass": True, "use_emitters": False}),
    "A8_ONE": ("A8", [(0, 0), (1, 1)], 0, {"one_pass": True}),
    "A8_FULL": ("A8", [(0, 0), (1, 1)], 0, {}),
}
# Runs whose flux is compared with the exact values (the others stop after an inexact pass).
EXACT_RUNS = {"A1_FULL": "A1", "A2_DESC_ONE": "A2", "A3_AUTO_ONE": "A3", "A4_GS4_FULL": "A4",
              "A4_GS2_ONE": "A4", "A5_FULL": "A5", "A6_OUT_ONE": "A6_OUT",
              "A7_ONE": "A7", "A8_FULL": "A8"}

_libc = ctypes.CDLL(None)


def flush_stdout():
    sys.stdout.flush()
    _libc.fflush(None)


def load_xs(tag):
    # Each rank reads its own copy of the file.
    path = f"ags_emitter_groupsets_{tag}_r{rank}.xs"
    with open(path, "w") as f:
        f.write(XS[tag])
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def make_problem(xs, num_groups, groups, source_group, options):
    nodes = [float(i) for i in range(11)]
    grid = OrthogonalMeshGenerator(node_sets=[nodes]).Execute()
    grid.SetUniformBlockID(0)
    groupset = {
        "angular_quadrature": GLProductQuadrature1DSlab(n_polar=8, scattering_order=0),
        "inner_linear_method": "petsc_gmres",
        "l_abs_tol": 1.0e-12,
        "l_max_its": 1000,
        "gmres_restart_interval": 30,
    }
    problem_options = {
        "use_emitters": options.get("use_emitters", True),
        "adjoint": options.get("adjoint", False),
        "verbose_inner_iterations": True,
        "verbose_outer_iterations": False,
    }
    return DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=num_groups,
        groupsets=[dict(groupset, groups_from_to=g) for g in groups],
        xs_map=[{"block_ids": [0], "xs": xs}],
        volumetric_sources=[VolumetricSource(
            block_ids=[0],
            group_strength=[1.0 if g == source_group else 0.0 for g in range(num_groups)])],
        boundary_conditions=[
            {"name": "zmin", "type": "reflecting"},
            {"name": "zmax", "type": "reflecting"},
        ],
        options=problem_options,
    )


def solve_logged(problem, options):
    """Solve and return whether it converged and the reason lines it logged on this rank."""
    ags = {
        "ags_groupset_order": options.get("ags_groupset_order", "auto"),
        "ags_convergence_check": "l2",
        "ags_tolerance": 1.0e-12,
    }
    if options.get("one_pass", False):
        ags["max_ags_iterations"] = 1
    path = f"ags_emitter_groupsets_log_r{rank}.txt"
    flush_stdout()
    saved = os.dup(1)
    try:
        with open(path, "w+") as log_file:
            os.dup2(log_file.fileno(), 1)
            try:
                solver = SteadyStateSourceSolver(problem=problem, **ags)
                solver.Initialize()
                solver.Execute()
                converged = bool(solver.IsConverged())
            finally:
                flush_stdout()
                os.dup2(saved, 1)
            log_file.seek(0)
            text = log_file.read()
    finally:
        os.close(saved)
        if os.path.exists(path):
            os.remove(path)
    # Keep the solver log in the output.
    sys.stdout.write(text)
    flush_stdout()
    reasons = [line[line.find(REASON_PREFIX):].rstrip()
               for line in text.splitlines() if REASON_PREFIX in line]
    return converged, reasons


def group_average(problem, g):
    phi = problem.GetScalarFluxFieldFunction(only_scalar_flux=True)
    ffi = FieldFunctionInterpolationVolume()
    ffi.SetOperationType("avg")
    ffi.SetLogicalVolume(RPPLogicalVolume(infx=True, infy=True, infz=True))
    ffi.AddFieldFunction(phi[g])
    ffi.Execute()
    return ffi.GetValue()


def max_node_rel_err(problem, num_groups, g, exact):
    """Largest |phi - exact| / exact of group g over the nodes of every rank; NaN gives inf."""
    phi = list(problem.GetPhiNewLocal())
    local = 0.0
    for value in phi[g::num_groups]:
        err = abs(value - exact) / exact
        local = max(local, err) if err == err else float("inf")
    return MPIAllReduce(local, "max")


if __name__ == "__main__":
    out = []
    xs_cache = {}
    for run, (data, groups, source_group, options) in RUNS.items():
        if data not in xs_cache:
            xs_cache[data] = load_xs(data)
        num_groups = options.get("num_groups", len(EXACT[data]))
        problem = make_problem(xs_cache[data], num_groups, groups, source_group, options)
        converged, reasons = solve_logged(problem, options)
        tag = f"AG_{run}"
        out.append(f"{tag}_CONVERGED={int(converged)}")
        if run in EXACT_RUNS:
            exact = EXACT[EXACT_RUNS[run]]
            for g in range(num_groups):
                avg = group_average(problem, g)
                out.append(f"{tag}_PHI_{g}_AVG_REL_ERR={abs(avg - exact[g]) / exact[g]:.6e}")
                err = max_node_rel_err(problem, num_groups, g, exact[g])
                out.append(f"{tag}_PHI_{g}_MAX_REL_ERR={err:.6e}")
        out.append(f"{tag}_REASON_LINES={len(reasons)}")
        out += [f"{tag}_REASON [{reason}]" for reason in reasons]

    refused = 0
    try:
        make_problem(load_xs("A6"), 2, [(0, 0), (1, 1)], 0, {})
    except ValueError as error:
        refused = int("which the simulation omits" in str(error))
    out.append(f"AG_A6_REFUSED={MPIAllReduce(refused, 'min')}")

    if rank == 0:
        for line in out:
            print(line)
