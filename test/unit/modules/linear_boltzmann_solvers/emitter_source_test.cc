// SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
// SPDX-License-Identifier: MIT

#include "test/unit/common/mesh_builders.h"
#include "modules/linear_boltzmann_solvers/discrete_ordinates_problem/discrete_ordinates_problem.h"
#include "modules/linear_boltzmann_solvers/lbs_problem/compute/lbs_compute.h"
#include "modules/linear_boltzmann_solvers/lbs_problem/flux_moment_layout.h"
#include "modules/linear_boltzmann_solvers/lbs_problem/groupset_blocked_vector.h"
#include "modules/linear_boltzmann_solvers/lbs_problem/source_functions/source_flags.h"
#include "framework/materials/multi_group_xs/multi_group_xs.h"
#include "framework/math/quadratures/angular/product_quadrature.h"
#include "framework/math/spatial_discretization/spatial_discretization.h"
#include "framework/parameters/parameter_block.h"
#include "framework/runtime.h"
#include <gtest/gtest.h>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace opensn;

namespace
{

constexpr unsigned int kNumGroups = 4;

// Transfers kTransfer[ell][to][from]: P0 with down- and upscatter, P1 self-scatter. All values are
// dyadic, so every source moment made from dyadic flux moments is exact in double precision and
// the order of the sums does not matter.
constexpr double kTransfer[2][4][4] = {{{0.25, 0.0, 0.0, 0.0},
                                        {0.125, 0.5, 0.0, 0.0},
                                        {0.0, 0.0, 0.125, 0.03125},
                                        {0.0, 0.0, 0.0625, 0.0625}},
                                       {{0.0625, 0.0, 0.0, 0.0},
                                        {0.0, 0.0625, 0.0, 0.0},
                                        {0.0, 0.0, 0.0625, 0.0},
                                        {0.0, 0.0, 0.0, 0.0625}}};

/// One emitter family: decay constant, production per group, particles per decay per group.
struct Family
{
  double lambda;
  std::vector<double> production;
  std::vector<double> spectrum;
};

// Family 0 is made in the neutron groups and decays into the photon groups (across the groupsets
// [0, 1] and [2, 3]); family 1 is made in group 2 and decays into groups 2 and 3, so it has a
// within-group term in group 2; family 2 is made in group 3 and decays into group 0, from a later
// groupset into an earlier one. The decay constants differ from 1, so a source that keeps them
// is seen.
const std::vector<Family> kFamilies = {{0.5, {0.25, 0.5, 0.0, 0.0}, {0.0, 0.0, 0.75, 0.25}},
                                       {4.0, {0.0, 0.0, 0.125, 0.0}, {0.0, 0.0, 0.5, 0.5}},
                                       {2.0, {0.0, 0.0, 0.0, 0.25}, {0.5, 0.0, 0.0, 0.0}}};

std::shared_ptr<MultiGroupXS>
LoadXS(const std::string& contents)
{
  static int counter = 0;
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto path = std::filesystem::temp_directory_path() /
                    ("opensn_emitter_source_r" + std::to_string(mpi_comm.rank()) + "_" +
                     std::to_string(now) + "_" + std::to_string(counter++) + ".xs");
  {
    std::ofstream out(path);
    out << contents;
  }
  auto xs = std::make_shared<MultiGroupXS>(MultiGroupXS::LoadFromOpenSn(path.string()));
  std::filesystem::remove(path);
  return xs;
}

std::string
EmitterSections()
{
  std::string text = "NUM_EMITTERS " + std::to_string(kFamilies.size()) + "\n";
  text += "EMITTER_DECAY_CONSTANTS_BEGIN\n";
  for (size_t j = 0; j < kFamilies.size(); ++j)
    text += std::to_string(j) + " " + std::to_string(kFamilies[j].lambda) + "\n";
  text += "EMITTER_DECAY_CONSTANTS_END\nEMITTER_PRODUCTION_BEGIN\n";
  for (size_t j = 0; j < kFamilies.size(); ++j)
    for (unsigned int g = 0; g < kNumGroups; ++g)
      if (kFamilies[j].production[g] != 0.0)
        text += "J_G_VAL " + std::to_string(j) + " " + std::to_string(g) + " " +
                std::to_string(kFamilies[j].production[g]) + "\n";
  text += "EMITTER_PRODUCTION_END\nEMITTER_SPECTRA_BEGIN\n";
  for (size_t j = 0; j < kFamilies.size(); ++j)
    for (unsigned int g = 0; g < kNumGroups; ++g)
      if (kFamilies[j].spectrum[g] != 0.0)
        text += "J_G_VAL " + std::to_string(j) + " " + std::to_string(g) + " " +
                std::to_string(kFamilies[j].spectrum[g]) + "\n";
  return text + "EMITTER_SPECTRA_END\n";
}

/// The cross sections above; with fission data in the neutron groups when `fissile`.
std::string
XSText(bool with_emitters, bool fissile = false)
{
  std::string text = "NUM_GROUPS 4\nNUM_MOMENTS 2\n"
                     "SIGMA_T_BEGIN\n0 1.0\n1 2.0\n2 0.5\n3 0.25\nSIGMA_T_END\n"
                     "TRANSFER_MOMENTS_BEGIN\n";
  for (unsigned int ell = 0; ell < 2; ++ell)
    for (unsigned int g = 0; g < kNumGroups; ++g)
      for (unsigned int gp = 0; gp < kNumGroups; ++gp)
        if (kTransfer[ell][g][gp] != 0.0)
          text += "M_GFROM_GTO_VAL " + std::to_string(ell) + " " + std::to_string(gp) + " " +
                  std::to_string(g) + " " + std::to_string(kTransfer[ell][g][gp]) + "\n";
  text += "TRANSFER_MOMENTS_END\n";
  if (fissile)
    text += "SIGMA_F_BEGIN\n0 0.0625\n1 0.125\nSIGMA_F_END\n"
            "NU_BEGIN\n0 2.5\n1 2.5\nNU_END\n"
            "CHI_BEGIN\n0 1.0\nCHI_END\n";
  if (with_emitters)
    text += EmitterSections();
  return text;
}

/// A 1D problem with P1 scattering and the given groupsets.
std::shared_ptr<DiscreteOrdinatesProblem>
MakeProblem(const std::vector<std::pair<int, int>>& groupset_ranges,
            const std::shared_ptr<MultiGroupXS>& xs,
            const bool adjoint = false,
            const bool use_emitters = true)
{
  auto grid = BuildLineMesh(4.0, 4, 0.0);
  grid->SetUniformBlockID(0);

  const auto quadrature =
    std::shared_ptr<AngularQuadrature>(std::make_shared<GLProductQuadrature1DSlab>(4, 1));
  ParameterBlock groupsets("groupsets");
  for (size_t i = 0; i < groupset_ranges.size(); ++i)
  {
    ParameterBlock groupset(std::to_string(i));
    groupset.AddParameter(ParameterBlock(
      "groups_from_to", std::vector<int>{groupset_ranges[i].first, groupset_ranges[i].second}));
    groupset.AddParameter("angular_quadrature", quadrature);
    groupsets.AddParameter(groupset);
  }
  groupsets.ChangeToArray();

  ParameterBlock xs_entry("0");
  xs_entry.AddParameter(ParameterBlock("block_ids", std::vector<int>{0}));
  xs_entry.AddParameter("xs", xs);
  ParameterBlock xs_map("xs_map");
  xs_map.AddParameter(xs_entry);
  xs_map.ChangeToArray();

  ParameterBlock options("options");
  options.AddParameter("adjoint", adjoint);
  options.AddParameter("use_emitters", use_emitters);

  ParameterBlock params;
  params.AddParameter("mesh", grid);
  params.AddParameter("num_groups", static_cast<int>(kNumGroups));
  params.AddParameter(groupsets);
  params.AddParameter(xs_map);
  params.AddParameter(options);
  return DiscreteOrdinatesProblem::Create(params);
}

/// Dyadic values offset + step * (k % period), k the local index.
std::vector<double>
MakeVector(std::size_t size, double offset, double step, std::size_t period)
{
  std::vector<double> values(size);
  for (std::size_t k = 0; k < size; ++k)
    values[k] = offset + step * static_cast<double>(k % period);
  return values;
}

struct Flags
{
  bool ags;
  bool wgs;
  bool suppress;
};

SourceFlags
ToSourceFlags(const Flags& flags)
{
  SourceFlags source_flags;
  if (flags.ags)
    source_flags |= APPLY_AGS_SCATTER_SOURCES;
  if (flags.wgs)
    source_flags |= APPLY_WGS_SCATTER_SOURCES;
  if (flags.suppress)
    source_flags |= SUPPRESS_WG_SCATTER;
  return source_flags;
}

/// The scattering source moments of the groupset's groups, written independently of the source
/// function. The transfers act on every moment of their degree, transposed in adjoint mode, and
/// SUPPRESS_WG_SCATTER drops the within-group transfer only. An emitter family acts on the moments
/// of degree 0 only, as the transfer sum_j S_j[g] P_j[gp] from gp to g (forward) or as its
/// transpose (adjoint): the rate sum_gp P_j[gp] phi_gp counts the groups outside the groupset
/// under the across-groupset flag and those inside under the within-groupset flag, never the decay
/// constant, and no flag suppresses an emitter term.
std::vector<double>
ReferenceSource(const LBSProblem& problem,
                const LBSGroupset& groupset,
                const std::vector<double>& phi,
                const Flags& flags,
                const bool adjoint,
                const bool with_emitters)
{
  const auto& sdm = problem.GetSpatialDiscretization();
  const auto& uk_man = problem.GetUnknownManager();
  const auto& moment_map = groupset.quadrature->GetMomentToHarmonicsIndexMap();
  const auto first = groupset.first_group;
  const auto last = groupset.last_group;
  const auto counted = [&](unsigned int gp)
  {
    const bool inside = gp >= first and gp <= last;
    return inside ? flags.wgs : flags.ags;
  };

  std::vector<double> q(phi.size(), 0.0);
  for (const auto& cell : problem.GetGrid()->GetLocalCells())
    for (unsigned int i = 0; i < sdm.GetCellNumNodes(*cell); ++i)
      for (unsigned int m = 0; m < problem.GetNumMoments(); ++m)
      {
        const auto ell = moment_map[m].ell;
        const auto phi_at = [&](unsigned int gp)
        { return phi[sdm.MapDOFLocal(*cell, i, uk_man, m, gp)]; };
        for (unsigned int g = first; g <= last; ++g)
        {
          double value = 0.0;
          for (unsigned int gp = 0; gp < kNumGroups; ++gp)
          {
            if (not counted(gp))
              continue;
            if (flags.suppress and gp == g)
              continue;
            value += (adjoint ? kTransfer[ell][gp][g] : kTransfer[ell][g][gp]) * phi_at(gp);
          }
          if (with_emitters and ell == 0)
            for (const auto& family : kFamilies)
            {
              const auto& from = adjoint ? family.spectrum : family.production;
              const auto& to = adjoint ? family.production : family.spectrum;
              double rate = 0.0;
              for (unsigned int gp = 0; gp < kNumGroups; ++gp)
                if (counted(gp))
                  rate += from[gp] * phi_at(gp);
              value += to[g] * rate;
            }
          q[sdm.MapDOFLocal(*cell, i, uk_man, m, g)] = value;
        }
      }
  return q;
}

/// The source moments that the problem's source function adds to zero for the groupset. `phi` and
/// the result are in [node][moment][group] order, the order of the unknown manager.
std::vector<double>
SourceOf(const LBSProblem& problem,
         const LBSGroupset& groupset,
         const std::vector<double>& phi,
         const SourceFlags& flags)
{
  const auto& layout = problem.GetFluxMomentLayout();
  const auto phi_blocks = layout.FromNodeMomentGroupOrder(phi);
  std::vector<double> q_blocks(phi.size(), 0.0);
  problem.GetActiveSetSourceFunction()(groupset,
                                       GroupsetBlockedSpan<double>(q_blocks, layout),
                                       GroupsetBlockedSpan<const double>(phi_blocks, layout),
                                       flags);
  return layout.ToNodeMomentGroupOrder(q_blocks);
}

const std::vector<std::vector<std::pair<int, int>>> kLayouts = {{{0, 1}, {2, 3}}, {{0, 3}}};

const std::vector<Flags> kFlagSets = {{true, false, false},
                                      {false, true, false},
                                      {true, true, false},
                                      {false, true, true},
                                      {true, true, true}};

/// For each layout, groupset and scattering flag set, the source function equals the reference;
/// with emitters the reference differs from that of the transfers alone wherever an emitter term
/// is counted.
void
CheckAgainstReference(const bool adjoint, const bool use_emitters)
{
  const auto xs = LoadXS(XSText(true));
  for (const auto& layout : kLayouts)
  {
    auto problem = MakeProblem(layout, xs, adjoint, use_emitters);
    const auto phi = MakeVector(problem->GetPhiNewLocal().Size(), 1.0, 0.125, 11);
    for (size_t gs = 0; gs < layout.size(); ++gs)
      for (const auto& flags : kFlagSets)
      {
        SCOPED_TRACE("groupsets " + std::to_string(layout.size()) + " groupset " +
                     std::to_string(gs) + " flags ags " + std::to_string(flags.ags) + " wgs " +
                     std::to_string(flags.wgs) + " suppress " + std::to_string(flags.suppress));
        const auto& groupset = problem->GetGroupset(gs);
        const auto q = SourceOf(*problem, groupset, phi, ToSourceFlags(flags));
        EXPECT_EQ(q, ReferenceSource(*problem, groupset, phi, flags, adjoint, use_emitters));
      }
  }
}

} // namespace

// The scattering source of a problem with emitter families equals the reference above: forward.
TEST(EmitterSourceTest, ForwardSourceIsTheEquilibriumTransfer)
{
  CheckAgainstReference(false, true);
}

// The same in adjoint mode: the emitter transfer is transposed with the transfer matrices.
TEST(EmitterSourceTest, AdjointSourceIsTransposed)
{
  CheckAgainstReference(true, true);
}

// With use_emitters false the source is that of the transfers alone, in both modes.
TEST(EmitterSourceTest, UseEmittersFalseIgnoresTheFamilies)
{
  CheckAgainstReference(false, false);
  CheckAgainstReference(true, false);
}

// The reference is sensitive to the emitter terms of each check above: every family contributes
// to some counted source, and the forward and adjoint sources differ.
TEST(EmitterSourceTest, ReferenceSeesEveryEmitterTerm)
{
  const auto xs = LoadXS(XSText(true));
  auto problem = MakeProblem({{0, 1}, {2, 3}}, xs);
  const auto phi = MakeVector(problem->GetPhiNewLocal().Size(), 1.0, 0.125, 11);
  const auto& neutrons = problem->GetGroupset(0);
  const auto& photons = problem->GetGroupset(1);
  // Family 0 (neutrons to photons) and family 2 (photons to neutrons) act across groupsets,
  // family 1 within the photon groupset, also with SUPPRESS_WG_SCATTER.
  for (const auto& [groupset, flags] :
       std::vector<std::pair<const LBSGroupset*, Flags>>{{&photons, {true, false, false}},
                                                         {&neutrons, {true, false, false}},
                                                         {&photons, {false, true, false}},
                                                         {&photons, {false, true, true}}})
  {
    EXPECT_NE(ReferenceSource(*problem, *groupset, phi, flags, false, true),
              ReferenceSource(*problem, *groupset, phi, flags, false, false));
    EXPECT_NE(ReferenceSource(*problem, *groupset, phi, flags, false, true),
              ReferenceSource(*problem, *groupset, phi, flags, true, true));
  }
}

// Emitter terms ride the scattering flags only: the fission and fixed-source flags add none.
TEST(EmitterSourceTest, FissionAndFixedFlagsAddNoEmitterSource)
{
  const auto xs = LoadXS(XSText(true));
  for (const bool adjoint : {false, true})
  {
    auto problem = MakeProblem({{0, 3}}, xs, adjoint);
    const auto phi = MakeVector(problem->GetPhiNewLocal().Size(), 1.0, 0.125, 11);
    const std::vector<double> zero(phi.size(), 0.0);
    const auto& groupset = problem->GetGroupset(0);
    EXPECT_EQ(
      SourceOf(*problem, groupset, phi, APPLY_AGS_FISSION_SOURCES | APPLY_WGS_FISSION_SOURCES),
      zero);
    EXPECT_EQ(SourceOf(*problem, groupset, phi, SourceFlags(APPLY_FIXED_SOURCES)), zero);
  }
}

// ComputeEmitterTransfer(xs, to, from) is sum_j S_j[to] P_j[from].
TEST(EmitterSourceTest, EmitterTransferIsTheSumOverFamilies)
{
  const auto xs = LoadXS(XSText(true));
  const auto plain = LoadXS(XSText(false));
  for (unsigned int to = 0; to < kNumGroups; ++to)
    for (unsigned int from = 0; from < kNumGroups; ++from)
    {
      double expected = 0.0;
      for (const auto& family : kFamilies)
        expected += family.spectrum[to] * family.production[from];
      EXPECT_EQ(ComputeEmitterTransfer(*xs, to, from), expected) << to << " " << from;
      EXPECT_EQ(ComputeEmitterTransfer(*plain, to, from), 0.0);
    }
  EXPECT_EQ(ComputeEmitterTransfer(*xs, 2, 1), 0.75 * 0.5);
  EXPECT_EQ(ComputeEmitterTransfer(*xs, 0, 3), 0.5 * 0.25);
}

// The fission production does not count emitter production: it equals that of the same data
// without the families, bit for bit, and use_emitters is the problem's option.
TEST(EmitterSourceTest, FissionProductionIgnoresEmitters)
{
  auto with = MakeProblem({{0, 1}, {2, 3}}, LoadXS(XSText(true, true)));
  auto without = MakeProblem({{0, 1}, {2, 3}}, LoadXS(XSText(false, true)));
  const auto phi = MakeVector(with->GetPhiNewLocal().Size(), 1.0, 0.125, 11);
  ASSERT_EQ(phi.size(), without->GetPhiNewLocal().Size());
  const double production = ComputeFissionProduction(*with, phi);
  EXPECT_GT(production, 0.0);
  EXPECT_EQ(production, ComputeFissionProduction(*without, phi));

  EXPECT_TRUE(UseEmitters(*with));
  auto off = MakeProblem({{0, 1}, {2, 3}}, LoadXS(XSText(true, true)), false, false);
  EXPECT_FALSE(UseEmitters(*off));
  EXPECT_FALSE(off->GetOptions().use_emitters);
}
