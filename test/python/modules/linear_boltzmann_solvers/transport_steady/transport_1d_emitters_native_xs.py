#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
Emitter families in an OpenSn cross-section file, in an infinite medium.

A 1D slab [0, 10] cm with 10 cells and reflecting faces holds a uniform volumetric source of
strength 1 in group 0. With no leakage the flux is uniform and exact.

INF-2: group 0 (sigma_t = 1, self-scatter 0.5, SIGMA_A 0.5) is a neutron group and group 1
(sigma_t = 0.1, self-scatter 0.02, SIGMA_A 0.08) a photon group (PARTICLE_TYPES). The photons come
only from two emitter families with decay constants 0.1 and 1.0 /s, made in group 0 at 0.05 and
0.02 per unit flux, each emitting 1 photon per decay into group 1. At equilibrium the decay rate of
a family equals its production rate, so
  phi_0 = 1 / (1 - 0.5) = 2,
  phi_1 = (0.05 + 0.02) phi_0 / 0.08 = 1.75.

INF-3: two groups without PARTICLE_TYPES. Group 0 (sigma_t = 1, self-scatter 0.5) feeds group 1
(sigma_t = 0.1, self-scatter 0.02) by the transfer 0 -> 1 of 0.3, and a family made in group 1
(0.04 per unit flux) emits 1 particle per decay into group 0, so group 1 feeds group 0:
  0.5 phi_0 = 1 + 0.04 phi_1,  0.08 phi_1 = 0.3 phi_0,
  phi_0 = 1 / 0.35,  phi_1 = 3.75 / 0.35.
It is solved with one groupset and with one groupset per group, where the family couples the second
groupset back into the first, so a single across-groupset pass is not exact.

Checks:
  EMIT_INF2_PHI_0_AVG, EMIT_INF2_PHI_1_AVG: the INF-2 group fluxes against the exact values, within
    1e-10 of each.
  EMIT_INF2_OFF_PHI_0_AVG, EMIT_INF2_OFF_PHI_1_MAX: with use_emitters=False, phi_0 = 2 and no
    photon (exactly 0), also after the cross sections are set again with SetXSMap.
  EMIT_INF3_GS1_PHI_*, EMIT_INF3_GS2_PHI_*: the INF-3 group fluxes with one and two groupsets
    against the exact values, within 1e-10 of each.
  EMIT_NUM_EMITTERS, EMIT_NUM_EMITTERS_READ_ONLY: num_emitters of the INF-2 cross sections (2),
    and 1 when assigning it raises AttributeError.
"""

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

INF2 = "\n".join([
    "NUM_GROUPS 2",
    "NUM_MOMENTS 1",
    "PARTICLE_TYPES_BEGIN",
    "0 neutron",
    "1 photon",
    "PARTICLE_TYPES_END",
    "SIGMA_T_BEGIN",
    "0 1.0",
    "1 0.1",
    "SIGMA_T_END",
    "SIGMA_A_BEGIN",
    "0 0.5",
    "1 0.08",
    "SIGMA_A_END",
    "TRANSFER_MOMENTS_BEGIN",
    "M_GFROM_GTO_VAL 0 0 0 0.5",
    "M_GFROM_GTO_VAL 0 1 1 0.02",
    "TRANSFER_MOMENTS_END",
    "NUM_EMITTERS 2",
    "EMITTER_DECAY_CONSTANTS_BEGIN",
    "0 0.1",
    "1 1.0",
    "EMITTER_DECAY_CONSTANTS_END",
    "EMITTER_PRODUCTION_BEGIN",
    "J_G_VAL 0 0 0.05",
    "J_G_VAL 1 0 0.02",
    "EMITTER_PRODUCTION_END",
    "EMITTER_SPECTRA_BEGIN",
    "J_G_VAL 0 1 1.0",
    "J_G_VAL 1 1 1.0",
    "EMITTER_SPECTRA_END",
]) + "\n"

INF3 = "\n".join([
    "NUM_GROUPS 2",
    "NUM_MOMENTS 1",
    "SIGMA_T_BEGIN",
    "0 1.0",
    "1 0.1",
    "SIGMA_T_END",
    "TRANSFER_MOMENTS_BEGIN",
    "M_GFROM_GTO_VAL 0 0 0 0.5",
    "M_GFROM_GTO_VAL 0 0 1 0.3",
    "M_GFROM_GTO_VAL 0 1 1 0.02",
    "TRANSFER_MOMENTS_END",
    "NUM_EMITTERS 1",
    "EMITTER_DECAY_CONSTANTS_BEGIN",
    "0 0.25",
    "EMITTER_DECAY_CONSTANTS_END",
    "EMITTER_PRODUCTION_BEGIN",
    "J_G_VAL 0 1 0.04",
    "EMITTER_PRODUCTION_END",
    "EMITTER_SPECTRA_BEGIN",
    "J_G_VAL 0 0 1.0",
    "EMITTER_SPECTRA_END",
]) + "\n"


def load_xs(tag, text):
    # Each rank reads its own copy of the file.
    path = f"transport_1d_emitters_native_xs_{tag}_r{rank}.xs"
    with open(path, "w") as f:
        f.write(text)
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def make_problem(xs, groups, use_emitters=True):
    nodes = [float(i) for i in range(11)]
    grid = OrthogonalMeshGenerator(node_sets=[nodes]).Execute()
    grid.SetUniformBlockID(0)
    groupset = {
        "angular_quadrature": GLProductQuadrature1DSlab(n_polar=8, scattering_order=0),
        "inner_linear_method": "petsc_gmres",
        "l_abs_tol": 1.0e-13,
        "l_max_its": 1000,
        "gmres_restart_interval": 30,
    }
    return DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=2,
        groupsets=[dict(groupset, groups_from_to=g) for g in groups],
        xs_map=[{"block_ids": [0], "xs": xs}],
        volumetric_sources=[VolumetricSource(block_ids=[0], group_strength=[1.0, 0.0])],
        boundary_conditions=[
            {"name": "zmin", "type": "reflecting"},
            {"name": "zmax", "type": "reflecting"},
        ],
        options={
            "use_emitters": use_emitters,
            "ags_convergence_check": "l2",
            "ags_tolerance": 1.0e-13,
            "max_ags_iterations": 200,
            "verbose_inner_iterations": False,
            "verbose_outer_iterations": False,
        },
    )


def solve(problem):
    solver = SteadyStateSourceSolver(problem=problem)
    solver.Initialize()
    solver.Execute()


def group_averages(problem):
    vol = RPPLogicalVolume(infx=True, infy=True, infz=True)
    phi = problem.GetScalarFluxFieldFunction(only_scalar_flux=True)
    values = []
    for g in range(2):
        ffi = FieldFunctionInterpolationVolume()
        ffi.SetOperationType("avg")
        ffi.SetLogicalVolume(vol)
        ffi.AddFieldFunction(phi[g])
        ffi.Execute()
        values.append(ffi.GetValue())
    return values


def group_max_abs(problem, g):
    phi = list(problem.GetPhiNewLocal())
    local = max((abs(phi[i]) for i in range(g, len(phi), 2)), default=0.0)
    return MPIAllReduce(local, "max")


if __name__ == "__main__":
    out = []

    xs2 = load_xs("inf2", INF2)
    problem = make_problem(xs2, [(0, 1)])
    solve(problem)
    phi = group_averages(problem)
    out.append(f"EMIT_INF2_PHI_0_AVG={phi[0]:.17e}")
    out.append(f"EMIT_INF2_PHI_1_AVG={phi[1]:.17e}")

    problem = make_problem(xs2, [(0, 1)], use_emitters=False)
    solve(problem)
    phi = group_averages(problem)
    out.append(f"EMIT_INF2_OFF_PHI_0_AVG={phi[0]:.17e}")
    out.append(f"EMIT_INF2_OFF_PHI_1_MAX={group_max_abs(problem, 1):.17e}")
    # The option is the problem's: it stays when the cross sections are set again.
    problem.SetXSMap(xs_map=[{"block_ids": [0], "xs": xs2}])
    solve(problem)
    out.append(f"EMIT_INF2_OFF_SETXSMAP_PHI_1_MAX={group_max_abs(problem, 1):.17e}")

    xs3 = load_xs("inf3", INF3)
    for tag, groups in (("GS1", [(0, 1)]), ("GS2", [(0, 0), (1, 1)])):
        problem = make_problem(xs3, groups)
        solve(problem)
        phi = group_averages(problem)
        out.append(f"EMIT_INF3_{tag}_PHI_0_AVG={phi[0]:.17e}")
        out.append(f"EMIT_INF3_{tag}_PHI_1_AVG={phi[1]:.17e}")

    out.append(f"EMIT_NUM_EMITTERS={xs2.num_emitters}")
    read_only = 0
    try:
        xs2.num_emitters = 3
    except AttributeError:
        read_only = int(xs2.num_emitters == 2)
    out.append(f"EMIT_NUM_EMITTERS_READ_ONLY={read_only}")

    if rank == 0:
        for line in out:
            print(line)
