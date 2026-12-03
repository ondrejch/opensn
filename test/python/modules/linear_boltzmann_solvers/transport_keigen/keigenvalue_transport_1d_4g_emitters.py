#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
Emitter families in OpenSn cross-section files: coupled neutron-photon power iteration.

A 1D slab [0, 100] cm with 100 cells has fuel in [0, 50] cm (reflecting at z = 0) and a reflector
in [50, 100] cm (vacuum at z = 100). The synthetic data have two neutron groups (0 fast,
1 thermal) and two photon groups (2, 3). Every file gives SIGMA_A and a PARTICLE_TYPES section.
The photons come from one emitter family per material, which replaces the neutron-to-photon
transfers:
  fuel       decay constant 0.1, production 0.02 (group 0) and 0.08 (group 1),
  reflector  decay constant 0.5, production 0.016 (group 1),
both with 0.25 photons per decay into group 2 and 0.75 into group 3. At equilibrium the family is
the transfer S_g P_g' from g' to g, whatever its decay constant. Three variants are solved:
  A   the neutron groups only (groups 0-1, one groupset, no emitter family),
  B2  all four groups, groupsets [0, 1] and [2, 3],
  B1  all four groups, one groupset [0, 3].

Checks:
  EMIT_D1_N<N>_*: A and B2 stopped after N = 5 and N = 20 power iterations (neither converged):
    the iteration counts, the relative difference of k and the largest difference of a neutron
    flux moment over the largest neutron flux moment (zero). The families add nothing to the
    fission production.
  EMIT_D2_*: converged B2 and B1 against A, |k - k_A|/k_A. B2 is checked against the sum of the
    two runs' k tolerances (2e-12); B1, whose single groupset takes other inner iterates, is
    printed only.
  EMIT_D3_*: B2 with use_emitters=False against B2 from files without the emitter sections: the
    relative difference of k, the largest difference of any flux moment over the largest flux
    moment, and the difference of the iteration counts (zero). EMIT_D3_PHOTON_FRACTION is the
    largest photon flux moment over the largest neutron flux moment of the run with
    use_emitters=False: the photon groups have no source, and what is left of the initial guess
    of the power iteration is below 1e-20.
  EMIT_EQ_B2_*: B2 against B2 from files with the equivalent transfers S_g P_g' in place of the
    families: k and the neutron flux moments (bitwise), and for each photon group the largest
    difference of its flux moments over their largest magnitude (at most 1e-12).
  EMIT_EQ_B1_*: the same for B1 (k and photon flux moments within 1e-10).
  EMIT_LAMBDA_*: B2 with other decay constants (fuel 2.0, reflector 7.0) against B2: the relative
    difference of k and the largest difference of any flux moment (zero).
  EMIT_PHOTON_FRACTION: the largest photon flux moment over the largest neutron flux moment of B2
    (a reading that the photon groups are fed).
  EMIT_NUM_EMITTERS_*: the number of families of each material.
  EMIT_DETERMINISTIC_SWEEPS: 1 when the solves use the deterministic_sweeps option, else 0.

On several ranks the default sweeps add the flux moments in message-arrival order, so two solves of
the same problem can differ in the last bits. The two-rank entry passes deterministic_sweeps=True.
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
    from pyopensn.solver import DiscreteOrdinatesProblem, PowerIterationKEigenSolver
    from pyopensn.logvol import RPPLogicalVolume

# Set to True on the command line (deterministic_sweeps=True) for bitwise reproducible sweeps.
DETERMINISTIC_SWEEPS = globals().get("deterministic_sweeps", False)
if not isinstance(DETERMINISTIC_SWEEPS, bool):
    raise TypeError("deterministic_sweeps must be True or False")

NEUTRON_GROUPS = 2

# Transfers (moment 0) as (from, to, value).
PHOTON_TRANSFERS = [(2, 2, 0.005), (2, 3, 0.01), (3, 3, 0.02)]
SPECTRUM = [0.0, 0.0, 0.25, 0.75]
MATERIALS = {
    "fuel": {
        "sigma_t": [0.20, 0.80, 0.05, 0.10],
        "sigma_a": [0.015, 0.10, 0.035, 0.08],
        "neutron_transfers": [(0, 0, 0.17), (0, 1, 0.015), (1, 1, 0.70)],
        "fission": {"sigma_f": [0.004, 0.08, 0.0, 0.0], "nu": [2.43, 2.43, 0.0, 0.0],
                    "chi": [1.0, 0.0, 0.0, 0.0]},
        "emitter": {"decay_constant": 0.1, "production": [0.02, 0.08, 0.0, 0.0]},
    },
    "reflector": {
        "sigma_t": [0.25, 1.20, 0.05, 0.10],
        "sigma_a": [0.002, 0.02, 0.035, 0.08],
        "neutron_transfers": [(0, 0, 0.22), (0, 1, 0.028), (1, 1, 1.18)],
        "fission": None,
        "emitter": {"decay_constant": 0.5, "production": [0.0, 0.016, 0.0, 0.0]},
    },
}
OTHER_DECAY_CONSTANTS = {"fuel": 2.0, "reflector": 7.0}
SPECIES = ["neutron", "neutron", "photon", "photon"]


def section(name, values):
    return ([f"{name}_BEGIN"] + [f"{g} {v!r}" for g, v in enumerate(values)]
            + [f"{name}_END"])


def equivalent_transfers(material):
    """The transfers S_g P_g' (from g', to g) of the material's emitter family."""
    production = MATERIALS[material]["emitter"]["production"]
    return [(gp, g, SPECTRUM[g] * production[gp])
            for gp in range(4) for g in range(4)
            if SPECTRUM[g] * production[gp] != 0.0]


def xs_text(material, num_groups, photons="emitters", decay_constant=None):
    """photons: "emitters" (the family), "none" (no source of photons) or "transfers"."""
    data = MATERIALS[material]
    transfers = list(data["neutron_transfers"])
    if num_groups > NEUTRON_GROUPS:
        transfers += PHOTON_TRANSFERS
        if photons == "transfers":
            transfers += equivalent_transfers(material)
    lines = [f"NUM_GROUPS {num_groups}", "NUM_MOMENTS 1"]
    lines += ["PARTICLE_TYPES_BEGIN"]
    lines += [f"{g} {SPECIES[g]}" for g in range(num_groups)]
    lines += ["PARTICLE_TYPES_END"]
    lines += section("SIGMA_T", data["sigma_t"][:num_groups])
    lines += section("SIGMA_A", data["sigma_a"][:num_groups])
    lines.append("TRANSFER_MOMENTS_BEGIN")
    lines += [f"M_GFROM_GTO_VAL 0 {gf} {gt} {v!r}" for gf, gt, v in transfers]
    lines.append("TRANSFER_MOMENTS_END")
    if data["fission"] is not None:
        for key, name in (("sigma_f", "SIGMA_F"), ("nu", "NU"), ("chi", "CHI")):
            lines += section(name, data["fission"][key][:num_groups])
    if num_groups > NEUTRON_GROUPS and photons == "emitters":
        emitter = data["emitter"]
        lam = emitter["decay_constant"] if decay_constant is None else decay_constant
        lines += ["NUM_EMITTERS 1", "EMITTER_DECAY_CONSTANTS_BEGIN", f"0 {lam!r}",
                  "EMITTER_DECAY_CONSTANTS_END", "EMITTER_PRODUCTION_BEGIN"]
        lines += [f"J_G_VAL 0 {g} {v!r}" for g, v in enumerate(emitter["production"]) if v != 0.0]
        lines += ["EMITTER_PRODUCTION_END", "EMITTER_SPECTRA_BEGIN"]
        lines += [f"J_G_VAL 0 {g} {v!r}" for g, v in enumerate(SPECTRUM) if v != 0.0]
        lines += ["EMITTER_SPECTRA_END"]
    return "\n".join(lines) + "\n"


def load_xs(material, num_groups, photons="emitters", decay_constant=None):
    # Each rank reads its own copy of the file.
    tag = "" if decay_constant is None else "_other_lambda"
    path = f"emitters_{material}_{num_groups}_{photons}{tag}_r{rank}.xs"
    with open(path, "w") as f:
        f.write(xs_text(material, num_groups, photons, decay_constant))
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def solve(variant, max_iters, photons="emitters", use_emitters=True, other_lambda=False):
    num_groups = NEUTRON_GROUPS if variant == "A" else 4
    if variant == "A":
        groups = [(0, 1)]
    elif variant == "B2":
        groups = [(0, 1), (2, 3)]
    else:
        groups = [(0, 3)]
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
    xs = {m: load_xs(m, num_groups, photons,
                     OTHER_DECAY_CONSTANTS[m] if other_lambda else None)
          for m in ("fuel", "reflector")}
    problem = DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=num_groups,
        groupsets=[dict(groupset, groups_from_to=g) for g in groups],
        xs_map=[
            {"block_ids": [0], "xs": xs["fuel"]},
            {"block_ids": [1], "xs": xs["reflector"]},
        ],
        boundary_conditions=[{"name": "zmin", "type": "reflecting"}],
        options={
            "use_precursors": False,
            "use_emitters": use_emitters,
            "verbose_inner_iterations": False,
            "verbose_outer_iterations": False,
            "deterministic_sweeps": DETERMINISTIC_SWEEPS,
        },
    )
    solver = PowerIterationKEigenSolver(problem=problem, k_tol=1.0e-12, max_iters=max_iters,
                                        reset_phi0=True,
                                        ags_convergence_check="l2", ags_tolerance=1.0e-12,
                                        max_ags_iterations=100)
    solver.Initialize()
    solver.Execute()
    return {
        "k": solver.GetEigenvalue(),
        "its": solver.GetNumPowerIterations(),
        "converged": bool(solver.IsConverged()),
        "phi": list(problem.GetPhiNewLocal()),
        "num_groups": num_groups,
        "num_emitters": {m: xs[m].num_emitters for m in xs},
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
    g_total = run["num_groups"]
    phi = run["phi"]
    if len(phi) % g_total != 0:
        return [math.nan]
    return [phi[i * g_total + g] for i in range(len(phi) // g_total) for g in groups]


def rel_flux_diff(a, b):
    """Largest |a_i - b_i| over the largest |b_i|, over all ranks."""
    diff = MPIAllReduce(max_abs_diff(a, b), "max")
    scale = MPIAllReduce(max((abs(x) for x in b), default=0.0), "max")
    return diff / scale if scale > 0.0 else math.inf


def global_max_abs(values):
    return MPIAllReduce(max((abs(x) for x in values), default=0.0), "max")


if __name__ == "__main__":
    out = []
    neutrons = list(range(NEUTRON_GROUPS))

    # D1: fixed trajectory
    for n in (5, 20):
        run_a = solve("A", n)
        run_b2 = solve("B2", n)
        out.append(f"EMIT_D1_N{n}_ITS_A={run_a['its']}")
        out.append(f"EMIT_D1_N{n}_ITS_B2={run_b2['its']}")
        out.append(f"EMIT_D1_N{n}_CONVERGED_ANY={int(run_a['converged'] or run_b2['converged'])}")
        out.append(f"EMIT_D1_N{n}_K_A={run_a['k']:.17e}")
        out.append(f"EMIT_D1_N{n}_K_REL_DIFF={abs(run_b2['k'] / run_a['k'] - 1.0):.17e}")
        phi_diff = rel_flux_diff(group_moments(run_b2, neutrons), group_moments(run_a, neutrons))
        out.append(f"EMIT_D1_N{n}_PHI_N_MAX_REL_DIFF={phi_diff:.17e}")

    # D2: converged
    run_a = solve("A", 1000)
    run_b2 = solve("B2", 1000)
    run_b1 = solve("B1", 1000)
    for name, run in (("A", run_a), ("B2", run_b2), ("B1", run_b1)):
        out.append(f"EMIT_D2_{name}_K={run['k']:.17e}")
        out.append(f"EMIT_D2_{name}_ITS={run['its']}")
        out.append(f"EMIT_D2_{name}_CONVERGED={int(run['converged'])}")
    out.append(f"EMIT_D2_B2_K_REL_ERR={abs(run_b2['k'] - run_a['k']) / run_a['k']:.17e}")
    out.append(f"EMIT_D2_B1_K_REL_ERR={abs(run_b1['k'] - run_a['k']) / run_a['k']:.17e}")
    photon_fraction = (global_max_abs(group_moments(run_b2, [2, 3]))
                       / global_max_abs(group_moments(run_b2, neutrons)))
    out.append(f"EMIT_PHOTON_FRACTION={photon_fraction:.17e}")
    for material in ("fuel", "reflector"):
        out.append(f"EMIT_NUM_EMITTERS_{material.upper()}={run_b2['num_emitters'][material]}")

    # D3: use_emitters=False reproduces the data without emitters
    run_off = solve("B2", 1000, use_emitters=False)
    run_none = solve("B2", 1000, photons="none")
    out.append(f"EMIT_D3_K_REL_DIFF={abs(run_off['k'] / run_none['k'] - 1.0):.17e}")
    out.append(f"EMIT_D3_PHI_MAX_REL_DIFF={rel_flux_diff(run_off['phi'], run_none['phi']):.17e}")
    out.append(f"EMIT_D3_ITS_DIFF={run_off['its'] - run_none['its']}")
    off_photons = (global_max_abs(group_moments(run_off, [2, 3]))
                   / global_max_abs(group_moments(run_off, neutrons)))
    out.append(f"EMIT_D3_PHOTON_FRACTION={off_photons:.17e}")

    # Equivalence with the transfers S_g P_g'
    for name, run in (("B2", run_b2), ("B1", run_b1)):
        ref = solve(name, 1000, photons="transfers")
        out.append(f"EMIT_EQ_{name}_K_REL_DIFF={abs(run['k'] / ref['k'] - 1.0):.17e}")
        out.append(f"EMIT_EQ_{name}_ITS_DIFF={run['its'] - ref['its']}")
        diff = rel_flux_diff(group_moments(run, neutrons), group_moments(ref, neutrons))
        out.append(f"EMIT_EQ_{name}_PHI_N_MAX_REL_DIFF={diff:.17e}")
        for g in (2, 3):
            diff = rel_flux_diff(group_moments(run, [g]), group_moments(ref, [g]))
            out.append(f"EMIT_EQ_{name}_PHI_{g}_MAX_REL_DIFF={diff:.17e}")

    # The decay constants cancel at equilibrium
    run_lambda = solve("B2", 1000, other_lambda=True)
    out.append(f"EMIT_LAMBDA_K_REL_DIFF={abs(run_lambda['k'] / run_b2['k'] - 1.0):.17e}")
    diff = rel_flux_diff(run_lambda["phi"], run_b2["phi"])
    out.append(f"EMIT_LAMBDA_PHI_MAX_REL_DIFF={diff:.17e}")
    out.append(f"EMIT_DETERMINISTIC_SWEEPS={int(DETERMINISTIC_SWEEPS)}")

    if rank == 0:
        for line in out:
            print(line)
