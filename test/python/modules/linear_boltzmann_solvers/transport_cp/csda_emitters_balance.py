#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""
CSDA balance tables with emitter families.

A family made in group g (P_g per unit flux) that emits into group h (S_h per decay) acts like the
P0 transfer K(g -> h) = S_h P_g. In the CSDA energy balance each emitted particle carries the
midpoint energy of its group, as a transferred one does.

A five-group CEPXS CSDA library (electron groups 0, 1, photon group 2, positron groups 3, 4, with
the midpoint energies 2.5, 1.5, 2.0, 2.5 and 1.5 MeV) is combined with a native library of the same
groups that holds two emitter families: one made by electrons, emitting electrons, photons and
positrons, and one made by photons and positrons, emitting photons and positrons. A slab [0, 4] cm
with 16 cells, reflecting at z = 0 and vacuum at z = 4, and a source in groups 0, 2 and 3. It
is solved with the families (E) and with the equivalent transfers in the native library (T). Both
libraries name the particle types, which a CEPXS library with several blocks requires with CSDA.

Expected values, from the input and the flux integrals Phi_g of the run (M the P0 transfers of both
libraries, E_g the midpoint energies, s a species):
  absorption = sum_{g in s} [sigma_t,g - sum_{h in s} (M + K)(g -> h)] Phi_g
  cross_species_transfer = sum_{h in s} sum_{g not in s} (M + K)(g -> h) Phi_g
  csda_energy_collision_loss = sum_{g in s} [E_g sigma_t,g - sum_{h in s} E_h (M + K)(g -> h)] Phi_g
  csda_energy_cross_species_transfer = sum_{h in s} E_h sum_{g not in s} (M + K)(g -> h) Phi_g
and for the total the first sum over every pair of groups. The total collision loss is not in the
table. It is the total energy production and net inflow less the continuous loss of the species
and less the residual that csda_energy_balance gives.

The csda_energy_deposition field function does not know the families. Its collision loss is the one
without them, so its integral is larger than production + inflow - outflow (the total energy
entries) by the emitted energy, the sum of E_h K(g -> h) Phi_g over every pair of groups. With the
equivalent transfers the two are equal.

Checks:
  EBC_LAYOUT: 1 when E and T have the same keys and the species electron, photon, positron.
  EBC_CLOSURE_MAX: the largest |csda_particle_balance| and |csda_energy_balance| of the total and
    of each species.
  EBC_HAND_MAX_ERR: the largest |entry - expected| over the entries above in every table of E, over
    production + inflow + |transfer| (particles or energy), and EBC_HAND_T_MAX_ERR the same for T.
  EBC_E_VS_T_MAX_DIFF: the largest difference of any entry of E and T, over the same scales.
  EBC_SENSITIVE: 1 when leaving the families out of the expected values moves each of the four
    entries of some species by more than 1e-2 of its scale.
  EBC_TOTAL_LOSS_ERR: the total collision loss formed as above against its expected value, over
    production + inflow.
  EBC_DEPOSITION_ERR: |integral of csda_energy_deposition - (production + inflow - outflow) -
    emitted energy| / (production + inflow) for E, and EBC_DEPOSITION_T_ERR the same for T, with no
    emitted energy.
  EBC_EMITTED_SEEN: 1 when the emitted energy exceeds 1e-2 of production + inflow.
"""

import math
import os
import struct
import sys
import tempfile

from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.rank

if "opensn_console" not in globals():
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../")))
    from pyopensn.aquad import GLProductQuadrature1DSlab
    from pyopensn.fieldfunc import FieldFunctionInterpolationVolume
    from pyopensn.logvol import RPPLogicalVolume
    from pyopensn.mesh import OrthogonalMeshGenerator
    from pyopensn.solver import DiscreteOrdinatesProblem, SteadyStateSourceSolver
    from pyopensn.source import VolumetricSource
    from pyopensn.xs import MultiGroupXS

NUM_GROUPS = 5
SPECIES = ["electron", "electron", "photon", "positron", "positron"]
ORDER = ["electron", "photon", "positron"]
ENERGY = [2.5, 1.5, 2.0, 2.5, 1.5]
STOPPING = [0.8, 0.8, 0.0, 0.8, 0.8]
SOURCE = [1.0, 0.0, 2.0, 1.5, 0.0]
LENGTH = 4.0
# The CEPXS library and the native library, transfers as (from, to, value), P0
CEPXS_SIGMA_T = 1.0
CEPXS_TRANSFERS = [(g, g, 0.1) for g in range(5)] + [
    (0, 1, 0.1), (3, 4, 0.1), (2, 1, 0.1), (1, 2, 0.05), (2, 3, 0.05)]
NATIVE_SIGMA_T = 0.2
NATIVE_TRANSFERS = [(g, g, 0.05) for g in range(5)]
# (production, spectrum)
FAMILIES = [([0.1, 0.06, 0.0, 0.0, 0.0], [0.0, 0.3, 0.5, 0.0, 0.2]),
            ([0.0, 0.0, 0.08, 0.05, 0.0], [0.0, 0.0, 0.6, 0.4, 0.0])]
EQUIVALENT = [(g, h, s * p) for production, spectrum in FAMILIES
              for g, p in enumerate(production) for h, s in enumerate(spectrum) if s * p != 0.0]


def load_cepxs():
    """The CEPXS fixture: 13 entries per group, the total in row 8 (index 7), the self-scatter in
    row 10 (index 9), the upscatter before it and the downscatter after it."""
    n = 13
    table = [0.0] * (n * NUM_GROUPS)
    for g in range(NUM_GROUPS):
        table[n * g + 1] = 0.01
        table[n * g + 2] = 0.1
        table[n * g + 4] = STOPPING[g]
        table[n * g + 7] = CEPXS_SIGMA_T
    for g_from, g_to, value in CEPXS_TRANSFERS:
        table[n * g_to + 9 + (g_to - g_from)] = value
    path = None
    if rank == 0:
        with tempfile.NamedTemporaryFile(dir=os.getcwd(), suffix=".bxslib", delete=False) as f:
            path = f.name
            for payload in (b"CSDA EMITTERS", struct.pack("<8i", 5, 1, n, 8, 10, 1, 0, 1),
                            struct.pack("<6d", 3.0, 2.0, 1.0, 1.0, 2.0, 1.0),
                            struct.pack(f"<{n * NUM_GROUPS}d", *table)):
                marker = struct.pack("<I", len(payload))
                f.write(marker + payload + marker)
    path = comm.bcast(path, root=0)
    xs = MultiGroupXS()
    xs.LoadFromCEPXS(path, material_id=0, csda_format=True, particle_order=ORDER)
    comm.Barrier()
    if rank == 0:
        os.remove(path)
    return xs


def load_native(form):
    """form: "E" (emitter sections) or "T" (equivalent transfers)."""
    table = {}
    for g, h, value in NATIVE_TRANSFERS + (EQUIVALENT if form == "T" else []):
        table[g, h] = table.get((g, h), 0.0) + value
    lines = [f"NUM_GROUPS {NUM_GROUPS}", "NUM_MOMENTS 1"]
    lines += ["PARTICLE_TYPES_BEGIN"] + [f"{g} {s}" for g, s in enumerate(SPECIES)]
    lines += ["PARTICLE_TYPES_END"]
    lines += ["SIGMA_T_BEGIN"] + [f"{g} {NATIVE_SIGMA_T!r}" for g in range(NUM_GROUPS)]
    lines += ["SIGMA_T_END", "TRANSFER_MOMENTS_BEGIN"]
    lines += [f"M_GFROM_GTO_VAL 0 {g} {h} {value!r}" for (g, h), value in sorted(table.items())]
    lines += ["TRANSFER_MOMENTS_END"]
    if form == "E":
        lines += [f"NUM_EMITTERS {len(FAMILIES)}", "EMITTER_DECAY_CONSTANTS_BEGIN"]
        lines += [f"{j} {0.1 * (j + 1)!r}" for j in range(len(FAMILIES))]
        lines += ["EMITTER_DECAY_CONSTANTS_END"]
        for i, name in enumerate(("EMITTER_PRODUCTION", "EMITTER_SPECTRA")):
            lines += [f"{name}_BEGIN"]
            lines += [f"J_G_VAL {j} {g} {v!r}" for j, family in enumerate(FAMILIES)
                      for g, v in enumerate(family[i]) if v != 0.0]
            lines += [f"{name}_END"]
    # Each rank reads its own copy of the file.
    path = f"csda_emitters_balance_r{rank}.xs"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    xs = MultiGroupXS()
    try:
        xs.LoadFromOpenSn(path)
    finally:
        os.remove(path)
    return xs


def integral(field):
    ffi = FieldFunctionInterpolationVolume()
    ffi.SetOperationType("sum")
    ffi.SetLogicalVolume(RPPLogicalVolume(infx=True, infy=True, infz=True))
    ffi.AddFieldFunction(field)
    ffi.Execute()
    return ffi.GetValue()


def solve(form):
    """The balance table, the flux integrals and the deposited energy."""
    xs = MultiGroupXS.Combine([(load_cepxs(), 1.0), (load_native(form), 1.0)])
    grid = OrthogonalMeshGenerator(
        node_sets=[[LENGTH * i / 16 for i in range(17)]]).Execute()
    grid.SetUniformBlockID(0)
    problem = DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=NUM_GROUPS,
        groupsets=[
            {
                "groups_from_to": (0, NUM_GROUPS - 1),
                "angular_quadrature": GLProductQuadrature1DSlab(n_polar=8, scattering_order=0),
                "angle_aggregation_type": "single",
                "inner_linear_method": "petsc_gmres",
                "l_abs_tol": 1.0e-13,
                "l_max_its": 1000,
                "gmres_restart_interval": 300,
            }
        ],
        xs_map=[{"block_ids": [0], "xs": xs}],
        volumetric_sources=[VolumetricSource(block_ids=[0], group_strength=SOURCE)],
        boundary_conditions=[{"name": "zmin", "type": "reflecting"},
                             {"name": "zmax", "type": "vacuum"}],
        options={
            "csda_enabled": True,
            "verbose_inner_iterations": False,
            "verbose_outer_iterations": False,
        },
    )
    solver = SteadyStateSourceSolver(problem=problem)
    solver.Initialize()
    solver.Execute()
    phi = [integral(f) for f in problem.GetScalarFluxFieldFunction(only_scalar_flux=True)]
    deposited = integral(problem.CreateFieldFunction("deposition", "csda_energy_deposition"))
    return solver.ComputeBalanceTable(), phi, deposited


def expected(phi, with_families=True):
    """{table: {key: value}} of the entries above; the total also has its collision loss."""
    sigma_t = CEPXS_SIGMA_T + NATIVE_SIGMA_T
    pairs = CEPXS_TRANSFERS + NATIVE_TRANSFERS + (EQUIVALENT if with_families else [])
    result = {"total": {"absorption_rate": 0.0, "collision_loss": 0.0}}
    for name in ORDER:
        result[name] = {"absorption_rate": 0.0, "cross_species_transfer_rate": 0.0,
                        "csda_energy_collision_loss_rate": 0.0,
                        "csda_energy_cross_species_transfer_rate": 0.0}
    for g, flux in enumerate(phi):
        result["total"]["absorption_rate"] += sigma_t * flux
        result["total"]["collision_loss"] += ENERGY[g] * sigma_t * flux
        result[SPECIES[g]]["absorption_rate"] += sigma_t * flux
        result[SPECIES[g]]["csda_energy_collision_loss_rate"] += ENERGY[g] * sigma_t * flux
    for g, h, value in pairs:
        rate = value * phi[g]
        result["total"]["absorption_rate"] -= rate
        result["total"]["collision_loss"] -= ENERGY[h] * rate
        if SPECIES[g] == SPECIES[h]:
            result[SPECIES[g]]["absorption_rate"] -= rate
            result[SPECIES[g]]["csda_energy_collision_loss_rate"] -= ENERGY[h] * rate
        else:
            result[SPECIES[h]]["cross_species_transfer_rate"] += rate
            result[SPECIES[h]]["csda_energy_cross_species_transfer_rate"] += ENERGY[h] * rate
    return result


def tables(table):
    """The total and the species tables by name, the total without its species entry."""
    result = {"total": {key: v for key, v in table.items() if key != "species"}}
    result.update(table["species"])
    return result


def scale(t, key):
    prefix = "csda_energy_" if key.startswith("csda_energy") else ""
    return (t[prefix + "production_rate"] + t[prefix + "inflow_rate"]
            + abs(t.get(prefix + "cross_species_transfer_rate", 0.0)))


def finite_max(values):
    return max(v if math.isfinite(v) else math.inf for v in values)


def hand_max_err(table, reference):
    return finite_max([abs(tables(table)[name][key] - value) / scale(tables(table)[name], key)
                       for name, entries in reference.items() for key, value in entries.items()
                       if key != "collision_loss"])


def max_diff(table, reference):
    values = []
    for name, ref in tables(reference).items():
        t = tables(table)[name]
        # The two CSDA balances are relative already.
        values += [abs(t[key] - ref[key])
                   / (1.0 if key in ("csda_particle_balance", "csda_energy_balance")
                      else scale(ref, key)) for key in ref]
    return finite_max(values)


def deposition_err(table, deposited, emitted):
    t = tables(table)["total"]
    gain = t["csda_energy_production_rate"] + t["csda_energy_inflow_rate"]
    return abs(deposited - (gain - t["csda_energy_outflow_rate"]) - emitted) / gain


def total_loss_err(table, reference):
    t = tables(table)["total"]
    energy = t["csda_energy_production_rate"] + t["csda_energy_inflow_rate"]
    residual = t["csda_energy_balance"] * energy
    continuous = sum(s["csda_energy_continuous_loss_rate"] for s in table["species"].values())
    loss = energy - t["csda_energy_outflow_rate"] - continuous - residual
    return abs(loss - reference["total"]["collision_loss"]) / energy


if __name__ == "__main__":
    out = []
    table_e, phi_e, deposited_e = solve("E")
    table_t, phi_t, deposited_t = solve("T")
    e, t = tables(table_e), tables(table_t)
    same = (set(e) == set(t) == {"total", *ORDER}
            and all(set(e[name]) == set(t[name]) for name in e))
    out.append(f"EBC_LAYOUT={int(same)}")
    if same:
        closure = finite_max([abs(x[f"csda_{kind}_balance"]) for x in e.values()
                              for kind in ("particle", "energy")])
        hand = expected(phi_e)
        without = expected(phi_e, with_families=False)
        moved = [max(abs(hand[name][key] - without[name][key]) / scale(e[name], key)
                     for name in ORDER) for key in hand["electron"]]
        emitted = sum(ENERGY[h] * value * phi_e[g] for g, h, value in EQUIVALENT)
        seen = emitted > 1.0e-2 * scale(e["total"], "csda_energy_balance")
        out.append(f"EBC_CLOSURE_MAX={closure:.6e}")
        out.append(f"EBC_HAND_MAX_ERR={hand_max_err(table_e, hand):.6e}")
        out.append(f"EBC_HAND_T_MAX_ERR={hand_max_err(table_t, expected(phi_t)):.6e}")
        out.append(f"EBC_E_VS_T_MAX_DIFF={max_diff(table_e, table_t):.6e}")
        out.append(f"EBC_SENSITIVE={int(min(moved) > 1.0e-2)}")
        out.append(f"EBC_TOTAL_LOSS_ERR={total_loss_err(table_e, hand):.6e}")
        out.append(f"EBC_DEPOSITION_ERR={deposition_err(table_e, deposited_e, emitted):.6e}")
        out.append(f"EBC_DEPOSITION_T_ERR={deposition_err(table_t, deposited_t, 0.0):.6e}")
        out.append(f"EBC_EMITTED_SEEN={int(seen)}")

    if rank == 0:
        print(f"EBC_TABLE E {table_e!r}")
        print(f"EBC_TABLE T {table_t!r}")
        for line in out:
            print(line)
