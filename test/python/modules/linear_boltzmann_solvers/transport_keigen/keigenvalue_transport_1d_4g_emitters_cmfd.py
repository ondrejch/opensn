#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
Emitter families with CMFD acceleration: forward and adjoint power iteration.

A 1D slab [0, 100] cm with 100 cells has fuel in [0, 50] cm (reflecting at z = 0) and a reflector
in [50, 100] cm (vacuum at z = 100), with the synthetic four-group data of
keigenvalue_transport_1d_4g_emitters.py: two neutron groups (0 fast, 1 thermal), two photon
groups (2, 3), and one emitter family per material
  fuel       decay constant 0.1, production 0.02 (group 0) and 0.08 (group 1),
  reflector  decay constant 0.5, production 0.016 (group 1).
Two sets of spectra (particles per decay):
  std   0.25 into group 2 and 0.75 into group 3, with PARTICLE_TYPES;
  nfed  also 0.05 into group 0 and 0.1 into group 1, without PARTICLE_TYPES. The family then
        feeds the neutron groups, also from group 1 into group 0, and the emitter transfers
        S_g P_g' lie within a coarse group as well as across coarse groups.
Two further sets give each material two families whose yields and spectra differ
(production by group 0 and 1; spectrum into groups 0 to 3):
  fuel       family 0: decay constant 0.1,  production 0.02, 0.03;   two [0, 0, 0.9, 0.1],
                                                                    twonf [0, 0.04, 0.9, 0.1]
             family 1: decay constant 0.03, production 0, 0.05;      two [0, 0, 0.2, 0.6],
                                                                    twonf [0.06, 0.02, 0.2, 0.6]
  reflector  family 0: decay constant 0.5,  production 0, 0.016;     two [0, 0, 0.25, 0.75],
                                                                    twonf [0, 0.1, 0.25, 0.75]
             family 1: decay constant 0.05, production 0.004, 0.006; two [0, 0, 0.6, 0.1],
                                                                    twonf [0.05, 0, 0.6, 0.1]
  (two with PARTICLE_TYPES, twonf without). The transfer is then the sum over the families,
  sum_j S_jg P_jg', which differs from the product of the summed spectra and summed yields.
At equilibrium a family j is the transfer S_jg P_jg' from g' to g. Each case is solved by
PowerIterationKEigenSolver with CMFDAcceleration (k_tol 1e-12, at most 1000 power iterations) from
the emitter files (E) and from files with the equivalent transfers in place of the families (T).
The coarse operators of E and T then hold the same terms, so both converge and agree. Cases
(name: spectra, mode, coarse mesh, group aggregation size, groupsets):
  F_ID_STD     std,  forward, identity,                   1, [0, 3]
  F_ID_STD_B2  std,  forward, identity,                   1, [0, 1] and [2, 3]
  F_GA2_STD    std,  forward, identity,                   2, [0, 3]
  F_LA_STD     std,  forward, local aggregation (size 8), 2, [0, 3]
  F_ID_NF      nfed, forward, identity,                   1, [0, 3]
  F_GA2_NF     nfed, forward, identity,                   2, [0, 3]
  F_GA4_NF     nfed, forward, identity,                   4, [0, 3]
  A_ID_STD     std,  adjoint, identity,                   1, [0, 3]
  A_ID_NF      nfed, adjoint, identity,                   1, [0, 3]
  A_GA2_NF     nfed, adjoint, identity,                   2, [0, 3]
  F_ID_TWO     two,  forward, identity,                   1, [0, 3]
  F_GA2_TWO    two,  forward, identity,                   2, [0, 3]
  F_ID_TWONF   twonf, forward, identity,                  1, [0, 3]
  A_ID_TWONF   twonf, adjoint, identity,                  1, [0, 3]

Checks for each case C:
  EMIT_CMFD_<C>_E_CONVERGED, EMIT_CMFD_<C>_T_CONVERGED: 1 when the solve converged, i.e. k met
    its tolerance and the CMFD transport-current balance residual met balance_residual_tolerance.
  EMIT_CMFD_<C>_K_REL_DIFF: |k_E / k_T - 1|, at most 1e-11.
  EMIT_CMFD_<C>_PHI_MAX_REL_DIFF: the largest difference of a flux moment over the largest flux
    moment of any group of T, at most 1e-9. The whole-flux scale is used because the adjoint
    photon groups have no source: their flux is what is left of the initial guess, 1e-50 or less
    of the neutron flux. The power iteration stops on k, so the flux keeps an iteration error
    (5e-11 in F_GA4_NF on four ranks, below 4e-14 elsewhere).
  EMIT_CMFD_<C>_E_ITS, _T_ITS, _E_SKIPPED, _PHOTON_FRACTION: the iteration counts, the number of
    skipped CMFD corrections of E, and the largest photon flux moment over the largest neutron
    flux moment of E (readings).
Checks for use_emitters=False, with the emitter files against files without emitter sections:
  EMIT_CMFD_OFF_<C>_*: the relative difference of k, the largest difference of any flux moment
    over the largest flux moment, and the difference of the iteration counts (all zero), for
    C = F_ID_NF, F_GA2_STD and A_GA2_NF, and whether the run with use_emitters=False converged.
EMIT_CMFD_DETERMINISTIC_SWEEPS is 1 when the solves use the deterministic_sweeps option.

On several ranks the default sweeps add the flux moments in message-arrival order, so two solves of
the same problem can differ in the last bits. The multi-rank entries pass deterministic_sweeps=True.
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
NEUTRONS = [0, 1]
PHOTONS = [2, 3]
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
OFF_CASES = ["F_ID_NF", "F_GA2_STD", "A_GA2_NF"]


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
    """photons: "emitters" (the family), "none" (no family) or "transfers"."""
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
    path = f"emitters_cmfd_{material}_{spectra}_{photons}_r{rank}.xs"
    with open(path, "w") as f:
        f.write(xs_text(material, spectra, photons))
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def solve(case, photons, use_emitters=True):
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
        xs_map=[
            {"block_ids": [0], "xs": xs["fuel"]},
            {"block_ids": [1], "xs": xs["reflector"]},
        ],
        boundary_conditions=[{"name": "zmin", "type": "reflecting"}],
        options={
            "adjoint": adjoint,
            "use_precursors": False,
            "use_emitters": use_emitters,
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
                                        max_iters=MAX_ITERS, reset_phi0=True,
                                        ags_convergence_check="l2", ags_tolerance=1.0e-12,
                                        max_ags_iterations=100)
    solver.Initialize()
    solver.Execute()
    return {
        "k": solver.GetEigenvalue(),
        "its": solver.GetNumPowerIterations(),
        "converged": bool(solver.IsConverged()),
        "skipped": cmfd.GetNumSkippedCorrections(),
        "phi": list(problem.GetPhiNewLocal()),
    }


def max_abs_diff(a, b):
    """Largest |a_i - b_i| on this rank; a NaN or a length mismatch gives infinity."""
    if len(a) != len(b):
        return math.inf
    diff = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        # A NaN must fail the check, and max() would skip it.
        diff = max(diff, d) if math.isfinite(d) else math.inf
    return diff


def group_moments(run, groups):
    """The flux moments (one moment per node, groups fastest) of the given groups of a run."""
    phi = run["phi"]
    if len(phi) % NUM_GROUPS != 0:
        return [math.nan]
    return [phi[i * NUM_GROUPS + g] for i in range(len(phi) // NUM_GROUPS) for g in groups]


def global_max_abs(values):
    local = 0.0
    for x in values:
        local = max(local, abs(x)) if math.isfinite(x) else math.inf
    return MPIAllReduce(local, "max")


def rel_flux_diff(a, b):
    """Largest |a_i - b_i| over the largest |b_i|, over all ranks."""
    diff = MPIAllReduce(max_abs_diff(a, b), "max")
    scale = global_max_abs(b)
    return diff / scale if scale > 0.0 else math.inf


if __name__ == "__main__":
    out = []
    for case in CASES:
        run_e = solve(case, "emitters")
        run_t = solve(case, "transfers")
        tag = f"EMIT_CMFD_{case}"
        out.append(f"{tag}_E_CONVERGED={int(run_e['converged'])}")
        out.append(f"{tag}_T_CONVERGED={int(run_t['converged'])}")
        out.append(f"{tag}_E_ITS={run_e['its']}")
        out.append(f"{tag}_T_ITS={run_t['its']}")
        out.append(f"{tag}_E_SKIPPED={run_e['skipped']}")
        out.append(f"{tag}_K_E={run_e['k']:.17e}")
        out.append(f"{tag}_K_REL_DIFF={abs(run_e['k'] / run_t['k'] - 1.0):.17e}")
        out.append(f"{tag}_PHI_MAX_REL_DIFF={rel_flux_diff(run_e['phi'], run_t['phi']):.17e}")
        photon_fraction = (global_max_abs(group_moments(run_e, PHOTONS))
                           / global_max_abs(group_moments(run_e, NEUTRONS)))
        out.append(f"{tag}_PHOTON_FRACTION={photon_fraction:.17e}")

    for case in OFF_CASES:
        run_off = solve(case, "emitters", use_emitters=False)
        run_none = solve(case, "none")
        tag = f"EMIT_CMFD_OFF_{case}"
        out.append(f"{tag}_CONVERGED={int(run_off['converged'])}")
        out.append(f"{tag}_K_REL_DIFF={abs(run_off['k'] / run_none['k'] - 1.0):.17e}")
        out.append(f"{tag}_PHI_MAX_REL_DIFF={rel_flux_diff(run_off['phi'], run_none['phi']):.17e}")
        out.append(f"{tag}_ITS_DIFF={run_off['its'] - run_none['its']}")
    out.append(f"EMIT_CMFD_DETERMINISTIC_SWEEPS={int(DETERMINISTIC_SWEEPS)}")

    if rank == 0:
        for line in out:
            print(line)
