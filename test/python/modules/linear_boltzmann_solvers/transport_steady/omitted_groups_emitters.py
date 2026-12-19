#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
Emitter families of a library with more groups than the simulation.

The flux of an omitted group is zero, so a family made in an omitted group that emits into a
simulated one would lose its source, and the problem is refused. Every other family is exact with
the omitted groups left out, so the problem is accepted.

Every case transports groups 0 and 1 of a three- or four-group library in an infinite medium: a 1D
slab [0, 10] cm with 10 cells and reflecting faces, sigma_t 1 in every group, the transfer 0 -> 1 of
0.5 (the R_TRANSFER cases add one from group 3 into group 0), and the source (1, 0.25) per cm^3,
the adjoint source in adjoint mode. Block 3, cells 0 to 4, holds the library without families and
block 7, cells 5 to 9, the same library with them, so the message must name block 7. The accepted
problems are solved with the data of block 7 everywhere, and the flux is uniform:
  forward  phi_0 = 1,  phi_1 = 0.25 + (0.5 + K) phi_0,
  adjoint  phi_1 = 0.25,  phi_0 = 1 + (0.5 + K) phi_1,
K the transfer 0 -> 1 equivalent to the families (production in 0 times emission into 1).

Refused (families as production -> emission):
  R_FORWARD, R_ADJOINT  one family, 2 -> 1.
  R_SECOND              the first family 0 -> 1, the second 3 -> 0: every family is checked.
  R_SETXSMAP            the library of R_FORWARD put into an accepted problem with SetXSMap.
  R_TRANSFER            the transfer 3 -> 0 without families: the message names no family.
  R_TRANSFER_INSIDE     the same transfer and a family 2 -> 3: the family is not the reason.
Accepted:
  A_INSIDE              one family wholly inside the omitted groups, 2 -> 3 (K = 0).
  A_OUT, A_OUT_ADJOINT  one family from simulated to omitted, 0 -> 2 (K = 0).
  A_OFF, A_OFF_ADJOINT  the library of R_FORWARD with use_emitters = False (K = 0).
  A_SEPARATE            two families, 2 -> 3 and 0 -> 1 (K = 0.2 x 1.5): the omitted production and
                        the simulated emission belong to different families.

Checks:
  OGE_<R>_REFUSED: 1 when every rank raised a ValueError whose text holds exactly the expected
    sentences on block, groups and family.
  OGE_<A>_ACCEPTED: 1 when the problem was made.
  OGE_<A>_PHI_MAX_REL_ERR: the largest relative error of both group fluxes over all nodes.
  OGE_SETXSMAP_KEEPS_PROBLEM: the same after the refused SetXSMap, which must leave the problem as
    it was.
"""

import math
import os
import sys

from mpi4py import MPI

rank = MPI.COMM_WORLD.rank

if "opensn_console" not in globals():
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../")))
    from pyopensn.aquad import GLProductQuadrature1DSlab
    from pyopensn.logvol import RPPLogicalVolume
    from pyopensn.mesh import OrthogonalMeshGenerator
    from pyopensn.solver import DiscreteOrdinatesProblem, SteadyStateSourceSolver
    from pyopensn.source import VolumetricSource
    from pyopensn.xs import MultiGroupXS

SOURCE = [1.0, 0.25]
DOWN = 0.5

# name: (groups in the library, extra transfers (from, to, value), families (production, spectrum),
#        options, (omitted group, simulated group, through a family))
REFUSED = {
    "R_FORWARD": (3, [], [({2: 0.5}, {1: 1.0})], {}, (2, 1, True)),
    "R_ADJOINT": (3, [], [({2: 0.5}, {1: 1.0})], {"adjoint": True}, (2, 1, True)),
    "R_SECOND": (4, [], [({0: 0.5}, {1: 1.0}), ({3: 0.3}, {0: 1.0})], {}, (3, 0, True)),
    "R_TRANSFER": (4, [(3, 0, 0.1)], [], {}, (3, 0, False)),
    "R_TRANSFER_INSIDE": (4, [(3, 0, 0.1)], [({2: 0.5}, {3: 1.0})], {}, (3, 0, False)),
}
# name: (groups in the library, families, options, K)
ACCEPTED = {
    "A_INSIDE": (4, [({2: 0.5}, {3: 1.0})], {}, 0.0),
    "A_OUT": (3, [({0: 0.5}, {2: 1.0})], {}, 0.0),
    "A_OUT_ADJOINT": (3, [({0: 0.5}, {2: 1.0})], {"adjoint": True}, 0.0),
    "A_OFF": (3, [({2: 0.5}, {1: 1.0})], {"use_emitters": False}, 0.0),
    "A_OFF_ADJOINT": (3, [({2: 0.5}, {1: 1.0})], {"use_emitters": False, "adjoint": True}, 0.0),
    "A_SEPARATE": (4, [({2: 0.5}, {3: 1.0}), ({0: 0.2}, {1: 1.5})], {}, 0.2 * 1.5),
}


def load_xs(num_groups, transfers, families):
    lines = [f"NUM_GROUPS {num_groups}", "NUM_MOMENTS 1", "SIGMA_T_BEGIN"]
    lines += [f"{g} 1.0" for g in range(num_groups)]
    lines += ["SIGMA_T_END", "TRANSFER_MOMENTS_BEGIN"]
    lines += [f"M_GFROM_GTO_VAL 0 {gf} {gt} {v!r}" for gf, gt, v in [(0, 1, DOWN)] + transfers]
    lines += ["TRANSFER_MOMENTS_END"]
    if families:
        lines += [f"NUM_EMITTERS {len(families)}", "EMITTER_DECAY_CONSTANTS_BEGIN"]
        lines += [f"{j} 0.3" for j in range(len(families))]
        lines += ["EMITTER_DECAY_CONSTANTS_END", "EMITTER_PRODUCTION_BEGIN"]
        lines += [f"J_G_VAL {j} {g} {v!r}" for j, (production, _) in enumerate(families)
                  for g, v in production.items()]
        lines += ["EMITTER_PRODUCTION_END", "EMITTER_SPECTRA_BEGIN"]
        lines += [f"J_G_VAL {j} {g} {v!r}" for j, (_, spectrum) in enumerate(families)
                  for g, v in spectrum.items()]
        lines += ["EMITTER_SPECTRA_END"]
    # Each rank reads its own copy of the file.
    path = f"omitted_groups_emitters_r{rank}.xs"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def xs_map(block_3, block_7):
    return [{"block_ids": [3], "xs": block_3}, {"block_ids": [7], "xs": block_7}]


def make_problem(materials, options):
    grid = OrthogonalMeshGenerator(node_sets=[[float(i) for i in range(11)]]).Execute()
    grid.SetUniformBlockID(7)
    grid.SetBlockIDFromLogicalVolume(
        RPPLogicalVolume(infx=True, infy=True, zmin=-1.0, zmax=5.0), 3, True)
    return DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=2,
        groupsets=[
            {
                "groups_from_to": (0, 1),
                "angular_quadrature": GLProductQuadrature1DSlab(n_polar=4, scattering_order=0),
                "inner_linear_method": "petsc_gmres",
                "l_abs_tol": 1.0e-12,
                "l_max_its": 200,
            }
        ],
        xs_map=materials,
        volumetric_sources=[VolumetricSource(block_ids=[3, 7], group_strength=SOURCE)],
        boundary_conditions=[{"name": name, "type": "reflecting"} for name in ("zmin", "zmax")],
        options=dict(options, verbose_inner_iterations=False, verbose_outer_iterations=False),
    )


def refused(action, omitted, simulated, through_family):
    """1 when the action raises, on every rank, the ValueError with the expected sentences."""
    expected = (
        f'Cross-sections for block "7" transfer particles from group {omitted}, which the '
        f"simulation omits, into simulated group {simulated}"
        + (" through an emitter family" if through_family else "")
        + ". The simulation transports groups 0 to 1, so no omitted group may scatter or produce "
        "particles into these groups.")
    found = 0
    try:
        action()
    except ValueError as error:
        text = str(error)
        found = int(expected in text and text.count("which the simulation omits") == 1)
    return MPI.COMM_WORLD.allreduce(found, op=MPI.MIN)


def phi_max_rel_err(problem, adjoint, k):
    solver = SteadyStateSourceSolver(problem=problem)
    solver.Initialize()
    solver.Execute()
    if adjoint:
        exact = [SOURCE[0] + (DOWN + k) * SOURCE[1], SOURCE[1]]
    else:
        exact = [SOURCE[0], SOURCE[1] + (DOWN + k) * SOURCE[0]]
    local = 0.0
    for i, value in enumerate(problem.GetPhiNewLocal()):
        err = abs(value / exact[i % 2] - 1.0)
        local = max(local, err) if math.isfinite(err) else math.inf
    return MPI.COMM_WORLD.allreduce(local, op=MPI.MAX)


if __name__ == "__main__":
    out = []
    for name, (num_groups, transfers, families, options, pair) in REFUSED.items():
        plain = load_xs(num_groups, [], [])
        coupled = load_xs(num_groups, transfers, families)
        result = refused(lambda: make_problem(xs_map(plain, coupled), options), *pair)
        out.append(f"OGE_{name}_REFUSED={result}")

    for name, (num_groups, families, options, k) in ACCEPTED.items():
        xs = load_xs(num_groups, [], families)
        try:
            problem = make_problem(xs_map(xs, xs), options)
        except ValueError as error:
            out.append(f"OGE_{name}_ACCEPTED=0")
            out.append(str(error))
            continue
        out.append(f"OGE_{name}_ACCEPTED=1")
        err = phi_max_rel_err(problem, options.get("adjoint", False), k)
        out.append(f"OGE_{name}_PHI_MAX_REL_ERR={err:.6e}")

    plain = load_xs(3, [], [])
    coupled = load_xs(3, [], REFUSED["R_FORWARD"][2])
    problem = make_problem(xs_map(plain, plain), {})
    result = refused(lambda: problem.SetXSMap(xs_map=xs_map(plain, coupled)), 2, 1, True)
    out.append(f"OGE_R_SETXSMAP_REFUSED={result}")
    out.append(f"OGE_SETXSMAP_KEEPS_PROBLEM={phi_max_rel_err(problem, False, 0.0):.6e}")

    if rank == 0:
        for line in out:
            print(line)
