#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
The transient solver refuses active emitter families.

The decay source of an emitter family is its equilibrium rate, which holds in steady-state and
k-eigenvalue problems only. A 1D slab with reflecting boundaries (an infinite medium) holds two
pure absorbers, a neutron group 0 (sigma_t = 1.5, v = 1) with a uniform source Q = 1 and a photon
group 1 (sigma_t = 0.5, v = 2), and an emitter family made in group 0 (0.3 per unit flux) with one
photon per decay into group 1.

1. A time-dependent problem with these cross sections: TransientSolver.Initialize() is refused.
2. A steady-state problem solves (phi_1 = 0.3 phi_0 / 0.5 = 0.4), then SetTimeDependentMode():
   TransientSolver.Initialize() is refused.
3. With use_emitters=False the transient runs, and from zero backward Euler (theta = 1) gives the
   exact infinite-medium update phi_0 = v dt Q / (1 + v sigma_t dt) and no photon.

Checks:
  TRANSIENT_EMITTERS_REFUSED, TRANSIENT_EMITTERS_MODE_SWITCH_REFUSED: 1 if refused with the
    emitter message.
  TRANSIENT_EMITTERS_STEADY_PHI_1_MAX_REL_ERR: max |phi_1 / 0.4 - 1| of the steady solve.
  TRANSIENT_EMITTERS_OFF_PHI_0_MAX_REL_ERR: max |phi_0 / phi_exact - 1| after the step.
  TRANSIENT_EMITTERS_OFF_PHI_1_MAX: max |phi_1| after the step (exactly 0).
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
    from pyopensn.aquad import GLProductQuadrature1DSlab
    from pyopensn.mesh import OrthogonalMeshGenerator
    from pyopensn.solver import (
        DiscreteOrdinatesProblem,
        SteadyStateSourceSolver,
        TransientSolver,
    )
    from pyopensn.source import VolumetricSource
    from pyopensn.xs import MultiGroupXS

EMITTER_ERROR = "Emitter families are not supported in time-dependent problems"
SIGMA_T, VELOCITY, SOURCE, DT = 1.5, 1.0, 1.0, 0.1

XS_TEXT = "\n".join([
    "NUM_GROUPS 2",
    "NUM_MOMENTS 1",
    "PARTICLE_TYPES_BEGIN",
    "0 neutron",
    "1 photon",
    "PARTICLE_TYPES_END",
    "SIGMA_T_BEGIN",
    f"0 {SIGMA_T!r}",
    "1 0.5",
    "SIGMA_T_END",
    "SIGMA_A_BEGIN",
    f"0 {SIGMA_T!r}",
    "1 0.5",
    "SIGMA_A_END",
    "INV_VELOCITY_BEGIN",
    f"0 {1.0 / VELOCITY!r}",
    "1 0.5",
    "INV_VELOCITY_END",
    "NUM_EMITTERS 1",
    "EMITTER_DECAY_CONSTANTS_BEGIN",
    "0 0.1",
    "EMITTER_DECAY_CONSTANTS_END",
    "EMITTER_PRODUCTION_BEGIN",
    "J_G_VAL 0 0 0.3",
    "EMITTER_PRODUCTION_END",
    "EMITTER_SPECTRA_BEGIN",
    "J_G_VAL 0 1 1.0",
    "EMITTER_SPECTRA_END",
]) + "\n"


def load_xs():
    # Each rank reads its own copy of the file.
    path = f"transient_emitters_refused_r{rank}.xs"
    with open(path, "w") as f:
        f.write(XS_TEXT)
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def make_problem(grid, xs, time_dependent, use_emitters=True):
    return DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=2,
        groupsets=[
            {
                "groups_from_to": (0, 1),
                "angular_quadrature": GLProductQuadrature1DSlab(n_polar=8, scattering_order=0),
                "inner_linear_method": "petsc_gmres",
                "l_abs_tol": 1.0e-13,
                "l_max_its": 200,
            }
        ],
        xs_map=[{"block_ids": [0], "xs": xs}],
        volumetric_sources=[VolumetricSource(block_ids=[0], group_strength=[SOURCE, 0.0])],
        boundary_conditions=[
            {"name": "zmin", "type": "reflecting"},
            {"name": "zmax", "type": "reflecting"},
        ],
        options={
            "save_angular_flux": True,
            "use_emitters": use_emitters,
            "verbose_inner_iterations": False,
        },
        time_dependent=time_dependent,
    )


def make_transient(problem):
    return TransientSolver(problem=problem, dt=DT, stop_time=1.0, theta=1.0,
                           initial_state="zero", verbose=False)


def refused(problem):
    try:
        make_transient(problem).Initialize()
    except Exception as error:
        return int(EMITTER_ERROR in str(error))
    return 0


def group_values(problem, g):
    phi = list(problem.GetPhiNewLocal())
    return [phi[i] for i in range(g, len(phi), 2)]


def max_rel_err(values, exact):
    local = max((abs(v / exact - 1.0) for v in values), default=0.0)
    return MPIAllReduce(local, "max")


if __name__ == "__main__":
    nodes = [i * 10.0 / 20 for i in range(21)]
    grid = OrthogonalMeshGenerator(node_sets=[nodes]).Execute()
    grid.SetUniformBlockID(0)
    xs = load_xs()

    # Case 1
    transient_refused = refused(make_problem(grid, xs, True))

    # Case 2
    problem = make_problem(grid, xs, False)
    steady = SteadyStateSourceSolver(problem=problem)
    steady.Initialize()
    steady.Execute()
    steady_err = max_rel_err(group_values(problem, 1), 0.3 * (SOURCE / SIGMA_T) / 0.5)
    problem.SetTimeDependentMode()
    mode_switch_refused = refused(problem)

    # Case 3
    problem = make_problem(grid, xs, True, use_emitters=False)
    transient = make_transient(problem)
    transient.Initialize()
    transient.Advance()
    phi_exact = VELOCITY * DT * SOURCE / (1.0 + VELOCITY * SIGMA_T * DT)
    off_err = max_rel_err(group_values(problem, 0), phi_exact)
    off_photons = MPIAllReduce(max((abs(v) for v in group_values(problem, 1)), default=0.0),
                               "max")

    if rank == 0:
        print(f"TRANSIENT_EMITTERS_REFUSED={transient_refused}")
        print(f"TRANSIENT_EMITTERS_MODE_SWITCH_REFUSED={mode_switch_refused}")
        print(f"TRANSIENT_EMITTERS_STEADY_PHI_1_MAX_REL_ERR={steady_err:.17e}")
        print(f"TRANSIENT_EMITTERS_OFF_PHI_0_MAX_REL_ERR={off_err:.17e}")
        print(f"TRANSIENT_EMITTERS_OFF_PHI_1_MAX={off_photons:.17e}")
