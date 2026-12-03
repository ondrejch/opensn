#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
Emitter families in adjoint mode: a photon detector response against the forward solve.

A 1D slab [0, 100] cm with 100 cells has fuel in [0, 50] cm (reflecting at z = 0) and a reflector
in [50, 100] cm (vacuum at z = 100), with the synthetic four-group data of
keigenvalue_transport_1d_4g_emitters.py without fission: two neutron groups (0 fast, 1 thermal)
and two photon groups (2, 3), PARTICLE_TYPES and SIGMA_A given. The photons come from one emitter
family per material (fuel: production 0.02 and 0.08 in groups 0 and 1; reflector: 0.016 in group
1; both 0.25 photons per decay into group 2 and 0.75 into group 3).

The forward problem has a unit volumetric source in group 0 of the fuel. The response is the
group-3 flux integrated over the reflector, R = <q_det, phi> with q_det a unit source in group 3 of
the reflector, evaluated with the forward flux moments. The adjoint problem, driven by q_det, gives
R = <q, phi_adj> with the adjoint flux moments; the adjoint source of the family is the transpose
of the forward one, from the photon groups into the neutron groups, from the later groupset into
the earlier one with two groupsets.

Both solves use l_abs_tol = ags_tolerance = 1e-14. The difference of the two responses is set by
these iteration tolerances (about 2e-11 at 1e-12), so the tighter setting keeps it far below the
bound.

Checks:
  EMIT_ADJ_<V>_REL_DIFF: |R_adj / R_fwd - 1| for one groupset [0, 3] (V = B1) and for the
    groupsets [0, 1] and [2, 3] (V = B2), at most 1e-10.
  EMIT_ADJ_<V>_RESPONSE: R_fwd (a reading).
"""

import os
import sys

from mpi4py import MPI

size = MPI.COMM_WORLD.size
rank = MPI.COMM_WORLD.rank
barrier = MPI.COMM_WORLD.Barrier

if "opensn_console" not in globals():
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../")))
    from pyopensn.aquad import GLProductQuadrature1DSlab
    from pyopensn.logvol import RPPLogicalVolume
    from pyopensn.mesh import OrthogonalMeshGenerator
    from pyopensn.response import ResponseEvaluator
    from pyopensn.solver import DiscreteOrdinatesProblem, SteadyStateSourceSolver
    from pyopensn.source import VolumetricSource
    from pyopensn.xs import MultiGroupXS

SPECTRUM = [0.0, 0.0, 0.25, 0.75]
PHOTON_TRANSFERS = [(2, 2, 0.005), (2, 3, 0.01), (3, 3, 0.02)]
MATERIALS = {
    "fuel": {
        "sigma_t": [0.20, 0.80, 0.05, 0.10],
        "sigma_a": [0.015, 0.10, 0.035, 0.08],
        "transfers": [(0, 0, 0.17), (0, 1, 0.015), (1, 1, 0.70)] + PHOTON_TRANSFERS,
        "emitter": {"decay_constant": 0.1, "production": [0.02, 0.08, 0.0, 0.0]},
    },
    "reflector": {
        "sigma_t": [0.25, 1.20, 0.05, 0.10],
        "sigma_a": [0.002, 0.02, 0.035, 0.08],
        "transfers": [(0, 0, 0.22), (0, 1, 0.028), (1, 1, 1.18)] + PHOTON_TRANSFERS,
        "emitter": {"decay_constant": 0.5, "production": [0.0, 0.016, 0.0, 0.0]},
    },
}


def xs_text(material):
    data = MATERIALS[material]
    lines = ["NUM_GROUPS 4", "NUM_MOMENTS 1", "PARTICLE_TYPES_BEGIN", "0 neutron", "1 neutron",
             "2 photon", "3 photon", "PARTICLE_TYPES_END"]
    for name, key in (("SIGMA_T", "sigma_t"), ("SIGMA_A", "sigma_a")):
        lines += [f"{name}_BEGIN"] + [f"{g} {v!r}" for g, v in enumerate(data[key])]
        lines += [f"{name}_END"]
    lines.append("TRANSFER_MOMENTS_BEGIN")
    lines += [f"M_GFROM_GTO_VAL 0 {gf} {gt} {v!r}" for gf, gt, v in data["transfers"]]
    lines.append("TRANSFER_MOMENTS_END")
    emitter = data["emitter"]
    lines += ["NUM_EMITTERS 1", "EMITTER_DECAY_CONSTANTS_BEGIN",
              f"0 {emitter['decay_constant']!r}", "EMITTER_DECAY_CONSTANTS_END",
              "EMITTER_PRODUCTION_BEGIN"]
    lines += [f"J_G_VAL 0 {g} {v!r}" for g, v in enumerate(emitter["production"]) if v != 0.0]
    lines += ["EMITTER_PRODUCTION_END", "EMITTER_SPECTRA_BEGIN"]
    lines += [f"J_G_VAL 0 {g} {v!r}" for g, v in enumerate(SPECTRUM) if v != 0.0]
    lines += ["EMITTER_SPECTRA_END"]
    return "\n".join(lines) + "\n"


def load_xs(material):
    # Each rank reads its own copy of the file.
    path = f"response_1d_4g_emitters_{material}_r{rank}.xs"
    with open(path, "w") as f:
        f.write(xs_text(material))
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def make_problem(grid, xs_map, groups, adjoint, source):
    quad = GLProductQuadrature1DSlab(n_polar=16, scattering_order=0, operator_method="standard")
    groupset = {
        "angular_quadrature": quad,
        "inner_linear_method": "petsc_gmres",
        "l_abs_tol": 1.0e-14,
        "l_max_its": 1000,
        "gmres_restart_interval": 30,
    }
    return DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=4,
        groupsets=[dict(groupset, groups_from_to=g) for g in groups],
        xs_map=xs_map,
        volumetric_sources=[source],
        boundary_conditions=[{"name": "zmin", "type": "reflecting"}],
        options={
            "adjoint": adjoint,
            "ags_convergence_check": "l2",
            "ags_tolerance": 1.0e-14,
            "max_ags_iterations": 100,
            "verbose_inner_iterations": False,
            "verbose_outer_iterations": False,
        },
    )


def solve(problem):
    solver = SteadyStateSourceSolver(problem=problem)
    solver.Initialize()
    solver.Execute()


def response(problem, prefix, block_id, strength):
    evaluator = ResponseEvaluator(problem=problem)
    evaluator.SetOptions(
        data=[{"name": "phi", "file_prefixes": {"flux_moments": prefix}}],
        sources={"material": [{"block_id": block_id, "strength": strength}]},
    )
    return evaluator.EvaluateResponse("phi")


def remove_files(prefix):
    barrier()
    path = f"{prefix}{rank}.h5"
    if os.path.exists(path):
        os.remove(path)
    barrier()


if __name__ == "__main__":
    nodes = [float(i) for i in range(101)]
    grid = OrthogonalMeshGenerator(node_sets=[nodes]).Execute()
    grid.SetUniformBlockID(1)
    grid.SetBlockIDFromLogicalVolume(
        RPPLogicalVolume(infx=True, infy=True, zmin=-1.0, zmax=50.0), 0, True)
    xs_map = [{"block_ids": [0], "xs": load_xs("fuel")},
              {"block_ids": [1], "xs": load_xs("reflector")}]
    source = [1.0, 0.0, 0.0, 0.0]
    detector = [0.0, 0.0, 0.0, 1.0]

    out = []
    for name, groups in (("B1", [(0, 3)]), ("B2", [(0, 1), (2, 3)])):
        fwd = make_problem(grid, xs_map, groups, False,
                           VolumetricSource(block_ids=[0], group_strength=source))
        solve(fwd)
        fwd_prefix = f"response_1d_4g_emitters_{name}_fwd_"
        fwd.WriteFluxMoments(fwd_prefix)

        adj = make_problem(grid, xs_map, groups, True,
                           VolumetricSource(block_ids=[1], group_strength=detector))
        solve(adj)
        adj_prefix = f"response_1d_4g_emitters_{name}_adj_"
        adj.WriteFluxMoments(adj_prefix)

        r_fwd = response(adj, fwd_prefix, 1, detector)
        r_adj = response(adj, adj_prefix, 0, source)
        remove_files(fwd_prefix)
        remove_files(adj_prefix)
        out.append(f"EMIT_ADJ_{name}_RESPONSE={r_fwd:.17e}")
        out.append(f"EMIT_ADJ_{name}_ADJOINT_RESPONSE={r_adj:.17e}")
        out.append(f"EMIT_ADJ_{name}_REL_DIFF={abs(r_adj / r_fwd - 1.0):.17e}")

    if rank == 0:
        for line in out:
            print(line)
