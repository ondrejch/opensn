#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
The first-collision source includes the decay source of emitter families.

A point source in a two-group medium (group 0 neutron, group 1 photon, PARTICLE_TYPES and SIGMA_A
given) with P1 scattering is solved with an uncollided flux file. The photons come only from an
emitter family made in group 0 (0.25 per unit flux, decay constant 0.5) with 0.75 photons per
decay into group 1. At equilibrium the family is the moment-0 transfer 0 -> 1 of 0.25 x 0.75, so
the flux must equal that of the same medium with this transfer in place of the family. The
uncollided flux has P1 moments, which a decay source must not get. In adjoint mode, with an
adjoint uncollided file of a point detector in both groups, the family acts as the transposed
transfer and the adjoint flux must equal that of the medium with the transfer.

Checks:
  UncollidedEmitterForwardMaxRelDiff, UncollidedEmitterAdjointMaxRelDiff:
    max |phi - phi_ref| / max |phi_ref| over all flux moments (0 to round-off).
  UncollidedEmitterSensitive: 1 when, in each mode, the flux of the medium without the family
    differs from phi_ref by more than 1e-2 relative, and the P1 moments of phi_ref exceed 1e-2 of
    its largest moment, so that the comparison sees a missing decay source and a decay source in
    the P1 moments.
  UncollidedEmitterForwardClosureMax, UncollidedEmitterAdjointClosureMax: the largest
    |balance| / (production + inflow + |cross-species transfer|) of the total and of both species in
    the balance table of the medium with the family.
  UncollidedEmitterForwardTableMaxDiff, UncollidedEmitterAdjointTableMaxDiff: the largest difference
    of any entry from the table of the medium with the transfer, over the same scale.
"""

import math
import os
import sys

from mpi4py import MPI

rank = MPI.COMM_WORLD.rank
size = MPI.COMM_WORLD.size
barrier = MPI.COMM_WORLD.Barrier


def global_max(value):
    return MPI.COMM_WORLD.allreduce(value, op=MPI.MAX)


if "opensn_console" not in globals():
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../")))
    from pyopensn.aquad import GLCProductQuadrature3DXYZ
    from pyopensn.logvol import RPPLogicalVolume
    from pyopensn.mesh import OrthogonalMeshGenerator
    from pyopensn.solver import (
        DiscreteOrdinatesProblem,
        SteadyStateSourceSolver,
        UncollidedProblem,
        UncollidedSolver,
    )
    from pyopensn.source import PointSource
    from pyopensn.xs import MultiGroupXS


POINT = (1.27, 1.61, 1.43)
STRENGTH = [1.0, 0.5]
NUM_GROUPS = 2
NUM_MOMENTS = 4
PRODUCTION = 0.25
SPECTRUM = 0.75


def remove(file_name):
    if rank == 0 and os.path.exists(file_name):
        os.remove(file_name)
    barrier()


def write_xs(file_name, photons):
    """photons: "emitter" (the family), "transfer" (0 -> 1 of S P) or "none"."""
    if rank == 0:
        lines = ["NUM_GROUPS 2", "NUM_MOMENTS 2", "PARTICLE_TYPES_BEGIN", "0 neutron", "1 photon",
                 "PARTICLE_TYPES_END", "SIGMA_T_BEGIN", "0 1.0", "1 0.8", "SIGMA_T_END",
                 "SIGMA_A_BEGIN", "0 0.4", "1 0.5", "SIGMA_A_END", "TRANSFER_MOMENTS_BEGIN",
                 "M_GFROM_GTO_VAL 0 0 0 0.6", "M_GFROM_GTO_VAL 0 1 1 0.3",
                 "M_GFROM_GTO_VAL 1 0 0 0.2", "M_GFROM_GTO_VAL 1 1 1 0.1"]
        if photons == "transfer":
            lines.append(f"M_GFROM_GTO_VAL 0 0 1 {SPECTRUM * PRODUCTION!r}")
        lines.append("TRANSFER_MOMENTS_END")
        if photons == "emitter":
            lines += ["NUM_EMITTERS 1", "EMITTER_DECAY_CONSTANTS_BEGIN", "0 0.5",
                      "EMITTER_DECAY_CONSTANTS_END", "EMITTER_PRODUCTION_BEGIN",
                      f"J_G_VAL 0 0 {PRODUCTION!r}", "EMITTER_PRODUCTION_END",
                      "EMITTER_SPECTRA_BEGIN", f"J_G_VAL 0 1 {SPECTRUM!r}",
                      "EMITTER_SPECTRA_END"]
        with open(file_name, "w") as f:
            f.write("\n".join(lines) + "\n")
    barrier()
    xs = MultiGroupXS()
    xs.LoadFromOpenSn(file_name)
    remove(file_name)
    return xs


def uncollided_file(grid, xs, adjoint):
    file_name = f"uncollided_emitter_source_{int(adjoint)}.h5"
    remove(file_name)
    generator = UncollidedProblem(
        mesh=grid,
        num_groups=NUM_GROUPS,
        groupsets=[{"groups_from_to": [0, 1]}],
        xs_map=[{"block_ids": [0], "xs": xs}],
        point_sources=[PointSource(location=list(POINT), strength=STRENGTH)],
        near_source=[
            RPPLogicalVolume(
                xmin=POINT[0] - 0.6,
                xmax=POINT[0] + 0.6,
                ymin=POINT[1] - 0.6,
                ymax=POINT[1] + 0.6,
                zmin=POINT[2] - 0.6,
                zmax=POINT[2] + 0.6,
            )
        ],
        scattering_order=1,
        options={"adjoint": adjoint},
    )
    generation = UncollidedSolver(problem=generator, file_name=file_name)
    generation.Initialize()
    generation.Execute()
    return file_name


def solve(grid, xs, file_name, adjoint):
    problem = DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=NUM_GROUPS,
        groupsets=[
            {
                "groups_from_to": [0, 1],
                "angular_quadrature": GLCProductQuadrature3DXYZ(
                    n_polar=4, n_azimuthal=8, scattering_order=1
                ),
                "inner_linear_method": "petsc_gmres",
                "l_abs_tol": 1.0e-13,
                "l_max_its": 200,
            }
        ],
        xs_map=[{"block_ids": [0], "xs": xs}],
        uncollided_flux=file_name,
        options={"adjoint": adjoint, "verbose_inner_iterations": False},
    )
    solver = SteadyStateSourceSolver(problem=problem)
    solver.Initialize()
    solver.Execute()
    return list(problem.GetPhiNewLocal()), solver.ComputeBalanceTable()


def tables(table):
    """The total and the species tables by name."""
    result = {"total": {key: v for key, v in table.items() if key != "species"}}
    result.update(table["species"])
    return result


def finite_max(values):
    """The largest value; a NaN gives infinity."""
    return max(v if math.isfinite(v) else math.inf for v in values)


def table_scale(t):
    return (t["production_rate"] + t["inflow_rate"]
            + abs(t.get("cross_species_transfer_rate", 0.0)))


def is_p1(k):
    # Local flux moments are stored by node, then moment, then group.
    return (k // NUM_GROUPS) % NUM_MOMENTS != 0


if __name__ == "__main__":
    if size != 1:
        sys.exit(f"Expected one process, got {size}.")

    nodes = [0.5 * i for i in range(7)]
    grid = OrthogonalMeshGenerator(node_sets=[nodes, nodes, nodes]).Execute()
    grid.SetUniformBlockID(0)

    xs_emitter = write_xs("uncollided_emitter_source_emitter.xs", "emitter")
    xs_transfer = write_xs("uncollided_emitter_source_transfer.xs", "transfer")
    xs_none = write_xs("uncollided_emitter_source_none.xs", "none")

    out = []
    sensitive = True
    for mode, adjoint in (("Forward", False), ("Adjoint", True)):
        file_name = uncollided_file(grid, xs_transfer, adjoint)
        phi, table = solve(grid, xs_emitter, file_name, adjoint)
        phi_ref, table_ref = solve(grid, xs_transfer, file_name, adjoint)
        phi_none, _ = solve(grid, xs_none, file_name, adjoint)
        remove(file_name)

        scale = global_max(max(abs(v) for v in phi_ref))
        diff = global_max(max(abs(a - b) for a, b in zip(phi, phi_ref)))
        effect = global_max(max(abs(a - b) for a, b in zip(phi_none, phi_ref)))
        p1_scale = global_max(max(abs(v) for k, v in enumerate(phi_ref) if is_p1(k)))
        sensitive = sensitive and effect > 1.0e-2 * scale and p1_scale > 1.0e-2 * scale
        out.append(f"UncollidedEmitter{mode}EmitterEffect={effect / scale:.8e}")
        out.append(f"UncollidedEmitter{mode}P1Ratio={p1_scale / scale:.8e}")
        out.append(f"UncollidedEmitter{mode}MaxRelDiff={diff / scale:.8e}")
        rows, rows_ref = tables(table), tables(table_ref)
        closure = finite_max(abs(t["balance"]) / table_scale(t) for t in rows.values())
        table_diff = finite_max(abs(rows[name][key] - value) / table_scale(ref)
                                for name, ref in rows_ref.items() for key, value in ref.items())
        out.append(f"UncollidedEmitter{mode}ClosureMax={closure:.8e}")
        out.append(f"UncollidedEmitter{mode}TableMaxDiff={table_diff:.8e}")
    out.append(f"UncollidedEmitterSensitive={int(sensitive)}")

    if rank == 0:
        for line in out:
            print(line)
        sys.stdout.flush()
