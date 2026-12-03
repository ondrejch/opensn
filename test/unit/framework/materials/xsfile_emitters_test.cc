// SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
// SPDX-License-Identifier: MIT

#include "framework/materials/multi_group_xs/xsfile.h"
#include "framework/materials/multi_group_xs/multi_group_xs.h"
#include "framework/runtime.h"
#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace opensn;

namespace
{

/// Writes the text to a fresh cross-section file of this rank and returns its path.
std::string
WriteXSFile(const std::string& stem, const std::string& text)
{
  static int counter = 0;
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto path = std::filesystem::temp_directory_path() /
                    (stem + "_r" + std::to_string(mpi_comm.rank()) + "_" + std::to_string(now) +
                     "_" + std::to_string(counter++) + ".xs");
  std::ofstream out(path);
  out << text;
  out.close();
  return path.string();
}

/// Reads the file with XSFile and returns the message of the logic error it raises, or the empty
/// string when it reads without error. The path of the file read is stored in `path_read`.
std::string
ReadError(const std::string& text, std::string* path_read = nullptr)
{
  const auto path = WriteXSFile("opensn_xsfile_emitters_read", text);
  if (path_read)
    *path_read = path;
  std::string message;
  try
  {
    XSFile xsf(path);
    xsf.Read();
  }
  catch (const std::logic_error& err)
  {
    message = err.what();
    if (message.empty())
      message = "(empty message)";
  }
  std::filesystem::remove(path);
  return message;
}

/// Reads the file with XSFile and returns it.
XSFile
ReadFile(const std::string& text)
{
  const auto path = WriteXSFile("opensn_xsfile_emitters_file", text);
  XSFile xsf(path);
  try
  {
    xsf.Read();
  }
  catch (...)
  {
    std::filesystem::remove(path);
    throw;
  }
  std::filesystem::remove(path);
  return xsf;
}

/// Loads the file with LoadFromOpenSn. Throws what the loader throws.
MultiGroupXS
Load(const std::string& text)
{
  const auto path = WriteXSFile("opensn_xsfile_emitters_load", text);
  try
  {
    auto xs = MultiGroupXS::LoadFromOpenSn(path);
    std::filesystem::remove(path);
    return xs;
  }
  catch (...)
  {
    std::filesystem::remove(path);
    throw;
  }
}

std::shared_ptr<MultiGroupXS>
LoadShared(const std::string& text)
{
  return std::make_shared<MultiGroupXS>(Load(text));
}

std::string
Section(const std::string& name, const std::vector<std::string>& entries)
{
  std::string text = name + "_BEGIN\n";
  for (const auto& entry : entries)
    text += entry + "\n";
  return text + name + "_END\n";
}

/// Concatenates the parts.
template <typename... Parts>
std::string
Cat(const Parts&... parts)
{
  std::string text;
  (text += ... += parts);
  return text;
}

bool
Contains(const std::string& text, const std::string& part)
{
  return text.find(part) != std::string::npos;
}

/// True when the message starts with the reader's file line, Error reading OpenSn cross-section
/// file "<path>". and a newline, and names no file a second time.
bool
NamesTheFile(const std::string& message, const std::string& path)
{
  const std::string lead = "Error reading OpenSn cross-section file ";
  return message.starts_with(Cat(lead, "\"", path, "\".\n")) and
         message.find(lead, 1) == std::string::npos;
}

/// True when the message names the file exactly once, as "Error reading OpenSn cross-section file
/// "<path>".", wherever it starts.
bool
NamesTheFileOnce(const std::string& message, const std::string& path)
{
  const std::string lead = "Error reading OpenSn cross-section file ";
  const auto pos = message.find(Cat(lead, "\"", path, "\".\n"));
  return pos != std::string::npos and message.find(lead, pos + 1) == std::string::npos and
         message.find(lead) == pos;
}

/// Four groups: two neutron groups (0, 1) and two photon groups (2, 3).
const std::string kHeader = "NUM_GROUPS 4\n"
                            "NUM_MOMENTS 1\n"
                            "SIGMA_T_BEGIN\n"
                            "0 1.0\n"
                            "1 2.0\n"
                            "2 0.5\n"
                            "3 0.25\n"
                            "SIGMA_T_END\n";

const std::string kAbsorption = "SIGMA_A_BEGIN\n"
                                "0 0.5\n"
                                "1 1.0\n"
                                "2 0.25\n"
                                "3 0.125\n"
                                "SIGMA_A_END\n";

const std::string kTypes =
  Section("PARTICLE_TYPES", {"0 neutron", "1 neutron", "2 photon", "3 photon"});

const std::string kTransfers = "TRANSFER_MOMENTS_BEGIN\n"
                               "M_GFROM_GTO_VAL 0 0 0 0.25\n"
                               "M_GFROM_GTO_VAL 0 0 1 0.125\n"
                               "M_GFROM_GTO_VAL 0 1 1 0.5\n"
                               "M_GFROM_GTO_VAL 0 2 2 0.125\n"
                               "M_GFROM_GTO_VAL 0 2 3 0.0625\n"
                               "M_GFROM_GTO_VAL 0 3 3 0.0625\n"
                               "TRANSFER_MOMENTS_END\n";

const std::string kFission = "SIGMA_F_BEGIN\n0 0.004\n1 0.08\nSIGMA_F_END\n"
                             "NU_BEGIN\n0 2.43\n1 2.43\nNU_END\n"
                             "CHI_BEGIN\n0 1.0\nCHI_END\n";

/// Two families, entries out of order and with comments. Family 1 is made by photons (activation
/// in group 2) and emits 2.5 particles per decay: spectra are counts, not normalized.
const std::string kNumEmitters = "NUM_EMITTERS 2\n";
const std::string kDecay =
  Section("EMITTER_DECAY_CONSTANTS", {"# family lambda", "1 1.5e-2  # slow", "0 0.1"});
const std::string kProduction = Section("EMITTER_PRODUCTION",
                                        {"# J_G_VAL family group value",
                                         "J_G_VAL 1 2 1.0e-4",
                                         "J_G_VAL 0 1 0.08",
                                         "J_G_VAL 0 0 0.02",
                                         "",
                                         "J_G_VAL 1 1 3.0e-3"});
const std::string kSpectra =
  Section("EMITTER_SPECTRA", {"J_G_VAL 0 3 0.75", "J_G_VAL 1 3 2.5", "J_G_VAL 0 2 0.25"});
const std::string kEmitters = kNumEmitters + kDecay + kProduction + kSpectra;

const std::vector<double> kExpectedDecay = {std::stod("0.1"), std::stod("1.5e-2")};
const std::vector<std::vector<double>> kExpectedProduction = {
  {std::stod("0.02"), std::stod("0.08"), 0.0, 0.0}, {0.0, std::stod("3.0e-3"), 1.0e-4, 0.0}};
const std::vector<std::vector<double>> kExpectedSpectra = {
  {0.0, 0.0, std::stod("0.25"), std::stod("0.75")}, {0.0, 0.0, 0.0, std::stod("2.5")}};

/// One family made in the thermal group: the reflector of the K-het problem.
const std::string kOneEmitter =
  Cat("NUM_EMITTERS 1\n",
      Section("EMITTER_DECAY_CONSTANTS", {"0 0.5"}),
      Section("EMITTER_PRODUCTION", {"J_G_VAL 0 1 0.016"}),
      Section("EMITTER_SPECTRA", {"J_G_VAL 0 2 0.25", "J_G_VAL 0 3 0.75"}));

void
ExpectEmittersEqual(const std::vector<MultiGroupXS::Emitter>& actual,
                    const std::vector<double>& decay,
                    const std::vector<std::vector<double>>& production,
                    const std::vector<std::vector<double>>& spectra)
{
  ASSERT_EQ(actual.size(), decay.size());
  for (size_t j = 0; j < actual.size(); ++j)
  {
    SCOPED_TRACE("family " + std::to_string(j));
    EXPECT_EQ(actual[j].decay_constant, decay[j]);
    EXPECT_EQ(actual[j].production, production[j]);
    EXPECT_EQ(actual[j].spectrum, spectra[j]);
  }
}

} // namespace

// The three sections are read into the file's members bitwise, family by family, whatever the
// order of the entries; entries not given are zero.
TEST(XSFileEmittersTest, ReadsTheSections)
{
  for (const auto& types : {std::string(), kTypes})
  {
    SCOPED_TRACE(types.empty() ? "without PARTICLE_TYPES" : "with PARTICLE_TYPES");
    const auto xsf = ReadFile(Cat(kHeader, types, kAbsorption, kTransfers, kEmitters));
    EXPECT_EQ(xsf.num_emitters_, 2U);
    EXPECT_EQ(xsf.emitter_decay_constants_, kExpectedDecay);
    EXPECT_EQ(xsf.emitter_production_, kExpectedProduction);
    EXPECT_EQ(xsf.emitter_spectra_, kExpectedSpectra);

    const auto xs = Load(Cat(kHeader, types, kAbsorption, kTransfers, kEmitters));
    EXPECT_EQ(xs.GetNumEmitters(), 2U);
    ExpectEmittersEqual(xs.GetEmitters(), kExpectedDecay, kExpectedProduction, kExpectedSpectra);
  }

  // The sections may come in any order, before or after the other data.
  const auto reordered =
    Load(Cat(kHeader, kNumEmitters, kSpectra, kAbsorption, kDecay, kTransfers, kProduction));
  ExpectEmittersEqual(
    reordered.GetEmitters(), kExpectedDecay, kExpectedProduction, kExpectedSpectra);

  // A spectrum is the number of particles per decay: it is not normalized.
  const auto xs = Load(Cat(kHeader, kAbsorption, kEmitters));
  double sum = 0.0;
  for (const auto value : xs.GetEmitters()[1].spectrum)
    sum += value;
  EXPECT_EQ(sum, 2.5);
}

TEST(XSFileEmittersTest, FileWithoutEmittersHasNone)
{
  const auto xsf = ReadFile(Cat(kHeader, kAbsorption, kTransfers));
  EXPECT_EQ(xsf.num_emitters_, 0U);
  EXPECT_TRUE(xsf.emitter_decay_constants_.empty());
  EXPECT_TRUE(xsf.emitter_production_.empty());
  EXPECT_TRUE(xsf.emitter_spectra_.empty());

  const auto xs = Load(Cat(kHeader, kAbsorption, kTransfers));
  EXPECT_EQ(xs.GetNumEmitters(), 0U);
  EXPECT_TRUE(xs.GetEmitters().empty());

  // NUM_EMITTERS 0 needs no section.
  const auto zero = Load(Cat(kHeader, "NUM_EMITTERS 0\n", kAbsorption, kTransfers));
  EXPECT_EQ(zero.GetNumEmitters(), 0U);
  EXPECT_TRUE(zero.GetEmitters().empty());
}

TEST(XSFileEmittersTest, RefusesMalformedHeaderAndSections)
{
  const auto decay = [](const std::vector<std::string>& entries)
  { return Section("EMITTER_DECAY_CONSTANTS", entries); };
  const auto production = [](const std::vector<std::string>& entries)
  { return Section("EMITTER_PRODUCTION", entries); };
  const auto spectra = [](const std::vector<std::string>& entries)
  { return Section("EMITTER_SPECTRA", entries); };

  // Each file is refused, with a message naming the reason. Non-finite values are refused by the
  // number parser or by the finiteness checks, so only the refusal is checked for them.
  const std::vector<std::pair<std::string, std::string>> cases = {
    {Cat("NUM_EMITTERS -1\n", kDecay, kProduction, kSpectra),
     "The number of emitter families must be non-negative."},
    {Cat("NUM_EMITTERS 1001\n"), "(1001) is implausibly large"},
    {Cat("NUM_EMITTERS two\n", kDecay, kProduction, kSpectra), "Failed parsing NUM_EMITTERS"},
    {Cat(kNumEmitters, kNumEmitters, kDecay, kProduction, kSpectra),
     "Duplicate top-level header \"NUM_EMITTERS\""},
    // Decay constants: positive and finite, every family given.
    {Cat(kNumEmitters, decay({"0 0.1", "1 0.0"}), kProduction, kSpectra),
     "Emitter decay constants must be positive."},
    {Cat(kNumEmitters, decay({"0 -0.1", "1 0.5"}), kProduction, kSpectra),
     "Emitter decay constants must be positive."},
    {Cat(kNumEmitters, decay({"0 0.1"}), kProduction, kSpectra),
     "Emitter decay constants must be positive."},
    {Cat(kNumEmitters, decay({"0 0.1", "1 inf"}), kProduction, kSpectra), ""},
    {Cat(kNumEmitters, decay({"0 nan", "1 0.5"}), kProduction, kSpectra), ""},
    {Cat(kNumEmitters, decay({"0 1e400", "1 0.5"}), kProduction, kSpectra), ""},
    {Cat(kNumEmitters, decay({"0 0.1", "1 0.5", "2 0.5"}), kProduction, kSpectra),
     "1D data index out of range"},
    // Production: non-negative and finite.
    {Cat(kNumEmitters, kDecay, production({"J_G_VAL 0 0 0.02", "J_G_VAL 1 3 -1.0e-6"}), kSpectra),
     "Emitter production for family 1 must be non-negative."},
    {Cat(kNumEmitters, kDecay, production({"J_G_VAL 0 0 inf"}), kSpectra), ""},
    {Cat(kNumEmitters, kDecay, production({"J_G_VAL 0 0 nan"}), kSpectra), ""},
    {Cat(kNumEmitters, kDecay, production({"J_G_VAL 0 0 -1e400"}), kSpectra), ""},
    {Cat(kNumEmitters, kDecay, production({"J_G_VAL 2 0 0.02"}), kSpectra),
     "2D row index out of range"},
    {Cat(kNumEmitters, kDecay, production({"J_G_VAL 0 4 0.02"}), kSpectra),
     "2D column index out of range"},
    {Cat(kNumEmitters, kDecay, production({"J_G_VAL 0 1 0.02", "J_G_VAL 0 1 0.02"}), kSpectra),
     "Duplicate 2D data index"},
    {Cat(kNumEmitters, kDecay, production({"G_J_VAL 0 1 0.02"}), kSpectra),
     "Unknown entry token \"G_J_VAL\""},
    // Spectra: non-negative and finite.
    {Cat(kNumEmitters, kDecay, kProduction, spectra({"J_G_VAL 0 2 -0.25", "J_G_VAL 1 3 1.0"})),
     "Emitter spectrum for family 0 must be non-negative."},
    {Cat(kNumEmitters, kDecay, kProduction, spectra({"J_G_VAL 1 3 inf"})), ""},
    {Cat(kNumEmitters, kDecay, kProduction, spectra({"J_G_VAL 1 3 1e400"})), ""},
    // Sections are unique.
    {Cat(kNumEmitters, kDecay, kDecay, kProduction, kSpectra),
     "Duplicate section \"EMITTER_DECAY_CONSTANTS_BEGIN\""},
    {Cat(kNumEmitters, kDecay, kProduction, kProduction, kSpectra),
     "Duplicate section \"EMITTER_PRODUCTION_BEGIN\""},
    {Cat(kNumEmitters, kDecay, kProduction, kSpectra, kSpectra),
     "Duplicate section \"EMITTER_SPECTRA_BEGIN\""},
    // Each section needs NUM_EMITTERS first.
    {Cat(kDecay, kNumEmitters, kProduction, kSpectra),
     "NUM_EMITTERS must be specified before reading emitter data."},
    {Cat(kProduction, kNumEmitters, kDecay, kSpectra),
     "NUM_EMITTERS must be specified before reading emitter data."},
    {Cat(kSpectra, kNumEmitters, kDecay, kProduction),
     "NUM_EMITTERS must be specified before reading emitter data."},
  };
  for (const auto& [body, reason] : cases)
  {
    SCOPED_TRACE(body);
    const auto text = Cat(kHeader, kAbsorption, body);
    const auto message = ReadError(text);
    EXPECT_FALSE(message.empty());
    EXPECT_TRUE(Contains(message, reason)) << message;
    EXPECT_THROW(Load(text), std::logic_error);
  }
}

// With NUM_EMITTERS positive, the three sections must all be given. The message names the file
// once (after the name of the reading function).
TEST(XSFileEmittersTest, PositiveCountNeedsAllThreeSections)
{
  const std::vector<std::string> bodies = {Cat(kNumEmitters, kProduction, kSpectra),
                                           Cat(kNumEmitters, kDecay, kSpectra),
                                           Cat(kNumEmitters, kDecay, kProduction),
                                           kNumEmitters};
  for (const auto& body : bodies)
  {
    SCOPED_TRACE(body);
    std::string path;
    const auto text = Cat(kHeader, kAbsorption, body);
    const auto message = ReadError(text, &path);
    EXPECT_TRUE(Contains(message,
                         "EMITTER_DECAY_CONSTANTS, EMITTER_PRODUCTION, and EMITTER_SPECTRA must "
                         "all be given when NUM_EMITTERS is positive."))
      << message;
    EXPECT_TRUE(NamesTheFileOnce(message, path)) << message;
    EXPECT_THROW(Load(text), std::logic_error);
  }
}

// The count is capped at 1000 families: 1000 is read, 1001 refused.
TEST(XSFileEmittersTest, CountIsCappedAtOneThousand)
{
  std::vector<std::string> decay;
  std::vector<std::string> production;
  std::vector<std::string> spectra;
  for (int j = 0; j < 1000; ++j)
  {
    decay.push_back(std::to_string(j) + " " + std::to_string(j + 1) + ".0");
    production.push_back("J_G_VAL " + std::to_string(j) + " 1 0.5");
    spectra.push_back("J_G_VAL " + std::to_string(j) + " 3 1.0");
  }
  const auto sections = Cat(Section("EMITTER_DECAY_CONSTANTS", decay),
                            Section("EMITTER_PRODUCTION", production),
                            Section("EMITTER_SPECTRA", spectra));
  const auto xs = Load(Cat(kHeader, kAbsorption, "NUM_EMITTERS 1000\n", sections));
  ASSERT_EQ(xs.GetNumEmitters(), 1000U);
  EXPECT_EQ(xs.GetEmitters()[999].decay_constant, 1000.0);
  EXPECT_EQ(xs.GetEmitters()[999].production[1], 0.5);
  EXPECT_EQ(xs.GetEmitters()[999].spectrum[3], 1.0);

  const auto message = ReadError(Cat(kHeader, kAbsorption, "NUM_EMITTERS 1001\n", sections));
  EXPECT_TRUE(Contains(message,
                       "The number of emitter families (1001) is implausibly large. "
                       "Values greater than 1000 are rejected."))
    << message;
}

// With PARTICLE_TYPES, emitter spectra must vanish in the neutron groups (explicit zeros are
// accepted). Production is not restricted: activation by photons is allowed. Without the section
// spectra may feed any group.
TEST(XSFileEmittersTest, SpectraMustVanishInNeutronGroupsWithParticleTypes)
{
  const auto with_spectra = [](const std::vector<std::string>& entries)
  { return Cat(kNumEmitters, kDecay, kProduction, Section("EMITTER_SPECTRA", entries)); };
  const std::vector<std::pair<std::vector<std::string>, std::string>> refused = {
    {{"J_G_VAL 0 2 0.25", "J_G_VAL 1 1 1.0e-9"}, "family 1 is nonzero in group 1"},
    {{"J_G_VAL 0 0 0.5", "J_G_VAL 1 3 1.0"}, "family 0 is nonzero in group 0"},
  };
  for (const auto& [entries, reason] : refused)
  {
    SCOPED_TRACE(reason);
    std::string path;
    const auto text = Cat(kHeader, kTypes, kAbsorption, with_spectra(entries));
    const auto message = ReadError(text, &path);
    EXPECT_TRUE(Contains(message, Cat("EMITTER_SPECTRA of ", reason, ", a neutron group.")))
      << message;
    EXPECT_TRUE(Contains(message, "Emitter spectra must vanish in the neutron groups.")) << message;
    EXPECT_TRUE(NamesTheFile(message, path)) << message;
    EXPECT_THROW(Load(text), std::logic_error);

    // The same file without the section loads.
    const auto xs = Load(Cat(kHeader, kAbsorption, with_spectra(entries)));
    EXPECT_EQ(xs.GetNumEmitters(), 2U);
  }

  const auto zeros =
    Load(Cat(kHeader,
             kTypes,
             kAbsorption,
             with_spectra({"J_G_VAL 0 0 0.0", "J_G_VAL 1 1 0.0", "J_G_VAL 1 2 1.0"})));
  EXPECT_EQ(zeros.GetNumEmitters(), 2U);
  EXPECT_EQ(zeros.GetEmitters()[1].spectrum, (std::vector<double>{0.0, 0.0, 1.0, 0.0}));

  // kProduction makes family 1 in photon group 2.
  const auto photons = Load(Cat(kHeader, kTypes, kAbsorption, kEmitters));
  EXPECT_EQ(photons.GetEmitters()[1].production[2], 1.0e-4);
}

// Emitter families are not fission data: a file with them has the fission, precursor and
// scattering data of the file without them, and a non-fissionable material keeps its families.
TEST(XSFileEmittersTest, EmittersAreNotFissionData)
{
  const auto precursors = Cat("NUM_PRECURSORS 1\n",
                              Section("PRECURSOR_DECAY_CONSTANTS", {"0 0.08"}),
                              Section("PRECURSOR_FRACTIONAL_YIELDS", {"0 1.0"}),
                              Section("CHI_DELAYED", {"G_PRECURSOR_VAL 0 0 1.0"}));
  const auto fission_prompt = Cat(Section("SIGMA_F", {"0 0.004", "1 0.08"}),
                                  Section("NU_PROMPT", {"0 2.4", "1 2.4"}),
                                  Section("NU_DELAYED", {"0 0.03", "1 0.03"}),
                                  Section("CHI_PROMPT", {"0 1.0"}));
  for (const auto& extra : {kFission, Cat(fission_prompt, precursors)})
  {
    SCOPED_TRACE(extra);
    const auto with = Load(Cat(kHeader, kTypes, kAbsorption, kTransfers, extra, kEmitters));
    const auto without = Load(Cat(kHeader, kTypes, kAbsorption, kTransfers, extra));
    ASSERT_EQ(with.GetNumEmitters(), 2U);
    EXPECT_TRUE(with.IsFissionable());
    EXPECT_EQ(with.IsFissionable(), without.IsFissionable());
    EXPECT_EQ(with.GetSigmaTotal(), without.GetSigmaTotal());
    EXPECT_EQ(with.GetSigmaAbsorption(), without.GetSigmaAbsorption());
    EXPECT_EQ(with.GetSigmaFission(), without.GetSigmaFission());
    EXPECT_EQ(with.GetNuSigmaF(), without.GetNuSigmaF());
    EXPECT_EQ(with.GetNuPromptSigmaF(), without.GetNuPromptSigmaF());
    EXPECT_EQ(with.GetNuDelayedSigmaF(), without.GetNuDelayedSigmaF());
    EXPECT_EQ(with.GetChi(), without.GetChi());
    EXPECT_EQ(with.GetProductionMatrix(), without.GetProductionMatrix());
    EXPECT_EQ(with.GetNumPrecursors(), without.GetNumPrecursors());
    ASSERT_EQ(with.GetPrecursors().size(), without.GetPrecursors().size());
    for (size_t j = 0; j < with.GetPrecursors().size(); ++j)
    {
      EXPECT_EQ(with.GetPrecursors()[j].decay_constant, without.GetPrecursors()[j].decay_constant);
      EXPECT_EQ(with.GetPrecursors()[j].fractional_yield,
                without.GetPrecursors()[j].fractional_yield);
      EXPECT_EQ(with.GetPrecursors()[j].emission_spectrum,
                without.GetPrecursors()[j].emission_spectrum);
    }
    ASSERT_EQ(with.GetTransferMatrices().size(), without.GetTransferMatrices().size());
    EXPECT_EQ(with.GetTransferMatrices()[0].rowI_indices,
              without.GetTransferMatrices()[0].rowI_indices);
    EXPECT_EQ(with.GetTransferMatrices()[0].rowI_values,
              without.GetTransferMatrices()[0].rowI_values);
  }

  // A reflector (no fission data) keeps its family: activation makes emitters too.
  const auto reflector = Load(Cat(kHeader, kTypes, kAbsorption, kTransfers, kOneEmitter));
  EXPECT_FALSE(reflector.IsFissionable());
  ASSERT_EQ(reflector.GetNumEmitters(), 1U);
  EXPECT_EQ(reflector.GetEmitters()[0].decay_constant, 0.5);
  EXPECT_EQ(reflector.GetEmitters()[0].production, (std::vector<double>{0.0, 0.016, 0.0, 0.0}));
  EXPECT_EQ(reflector.GetEmitters()[0].spectrum, (std::vector<double>{0.0, 0.0, 0.25, 0.75}));
}

// Scale leaves the emitter families unscaled, at every call.
TEST(XSFileEmittersTest, ScaleLeavesEmittersUnscaled)
{
  auto xs = Load(Cat(kHeader, kTypes, kAbsorption, kTransfers, kFission, kEmitters));
  const auto sigma_t = xs.GetSigmaTotal();
  for (const double factor : {2.0, 0.5, 3.0})
  {
    SCOPED_TRACE(factor);
    xs.Scale(factor);
    EXPECT_EQ(xs.GetSigmaTotal()[1], factor * sigma_t[1]);
    ExpectEmittersEqual(xs.GetEmitters(), kExpectedDecay, kExpectedProduction, kExpectedSpectra);
  }
}

// Combine keeps the families of every input apart and in input order, fissionable or not, weights
// their production by the density, and keeps their decay constants and spectra.
TEST(XSFileEmittersTest, CombineKeepsEveryFamily)
{
  const auto fuel = LoadShared(Cat(kHeader, kTypes, kAbsorption, kTransfers, kFission, kEmitters));
  const auto reflector = LoadShared(Cat(kHeader, kTypes, kAbsorption, kTransfers, kOneEmitter));
  const auto plain = LoadShared(Cat(kHeader, kTypes, kAbsorption, kTransfers));
  ASSERT_TRUE(fuel->IsFissionable());
  ASSERT_FALSE(reflector->IsFissionable());

  const double d_fuel = 0.3;
  const double d_reflector = 0.7;
  const auto scaled = [](double density, const std::vector<double>& values)
  {
    std::vector<double> result(values.size());
    for (size_t g = 0; g < values.size(); ++g)
      result[g] = density * values[g];
    return result;
  };
  const std::vector<double> reflector_production = {0.0, 0.016, 0.0, 0.0};
  const std::vector<double> reflector_spectrum = {0.0, 0.0, 0.25, 0.75};

  const auto mix = MultiGroupXS::Combine({{fuel, d_fuel}, {plain, 0.25}, {reflector, d_reflector}});
  ExpectEmittersEqual(mix.GetEmitters(),
                      {kExpectedDecay[0], kExpectedDecay[1], 0.5},
                      {scaled(d_fuel, kExpectedProduction[0]),
                       scaled(d_fuel, kExpectedProduction[1]),
                       scaled(d_reflector, reflector_production)},
                      {kExpectedSpectra[0], kExpectedSpectra[1], reflector_spectrum});
  EXPECT_EQ(mix.GetNumEmitters(), 3U);

  // The fission data of the mixture do not see the families.
  const auto mix_plain =
    MultiGroupXS::Combine({{plain, d_fuel}, {plain, 0.25}, {plain, d_reflector}});
  const auto fuel_only =
    MultiGroupXS::Combine({{fuel, d_fuel}, {plain, 0.25}, {plain, d_reflector}});
  const auto fuel_plain = LoadShared(Cat(kHeader, kTypes, kAbsorption, kTransfers, kFission));
  const auto reference =
    MultiGroupXS::Combine({{fuel_plain, d_fuel}, {plain, 0.25}, {plain, d_reflector}});
  EXPECT_EQ(fuel_only.GetNuSigmaF(), reference.GetNuSigmaF());
  EXPECT_EQ(fuel_only.GetProductionMatrix(), reference.GetProductionMatrix());
  EXPECT_EQ(fuel_only.GetSigmaAbsorption(), reference.GetSigmaAbsorption());
  EXPECT_EQ(mix_plain.GetNumEmitters(), 0U);

  // Non-fissionable inputs alone keep their families too.
  const auto reflectors =
    MultiGroupXS::Combine({{plain, 0.5}, {reflector, 2.0}, {reflector, 0.25}});
  ExpectEmittersEqual(reflectors.GetEmitters(),
                      {0.5, 0.5},
                      {scaled(2.0, reflector_production), scaled(0.25, reflector_production)},
                      {reflector_spectrum, reflector_spectrum});
}
