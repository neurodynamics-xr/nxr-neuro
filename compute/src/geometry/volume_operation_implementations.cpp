// nxr::geometry — a volume's implementations run as steps (lane route-inputs-2; nxr/geometry/operation_implementations.h): L-M28, a volume registered affinely
// to a template volume (registerAffine), given as a transition from the template's millimetres to the moving volume's and a record of the fit.
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/geometry/operation_implementations.h"
#include "nxr/geometry/volume_registration.h"

namespace nxr::geometry {

namespace {

namespace ops = nxr::operators;

std::string textOr(const ops::OperationParameters& parameters, const std::string& name) { return ops::hasParameter(parameters, name) ? ops::textOf(parameters, name) : std::string(); }

// a read field on a lattice as a Volume: its values, its lattice's counts and voxel-to-mm (stated by the route as `<role>_shape`, `<role>_voxel_to_mm`)
Volume volumeOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters, const std::string& role, const std::string& operation) {
  if (!ops::hasParameter(parameters, role + "_shape") || !ops::hasParameter(parameters, role + "_voxel_to_mm"))
    throw std::invalid_argument(operation + "`" + role + "` (" + textOr(parameters, role + "_name") + ") lies on '" + textOr(parameters, role + "_manifold_name") + "', which is no volume");
  const auto& shape = ops::numbersOf(parameters, role + "_shape");
  const auto& transform = ops::numbersOf(parameters, role + "_voxel_to_mm");
  if (shape.size() != 3 || transform.size() != 16) throw std::invalid_argument(operation + "the volume of `" + role + "` states no shape of three axes and no voxel-to-mm transform");
  Volume v;
  for (std::size_t a = 0; a < 3; ++a) v.counts[a] = static_cast<std::int64_t>(shape[a]);
  for (std::size_t k = 0; k < 16; ++k) v.voxel_to_mm[k] = transform[k];
  v.values = ops::realsOf(reads.at(role + "/values"), role + "'s values");
  if (static_cast<std::int64_t>(v.values.size()) != v.counts[0] * v.counts[1] * v.counts[2])
    throw std::invalid_argument(operation + "`" + role + "` holds " + std::to_string(v.values.size()) + " values, not one a voxel of its volume (one channel)");
  return v;
}

std::vector<int> wholeNumbersOf(const ops::OperationParameters& parameters, const std::string& name, const std::string& operation) {
  std::vector<int> out;
  for (const double v : ops::numbersOf(parameters, name)) {
    if (v < 1 || v != std::floor(v)) throw std::invalid_argument(operation + "`levels` and `iterations` are whole numbers of at least 1, not " + std::to_string(v));
    out.push_back(static_cast<int>(v));
  }
  return out;
}

ops::OperationArray one(double value) { return ops::OperationArray::of(std::vector<double>{value}, {1}); }

// L-M28: `moving` registered to `template` (fields on lattices); `brain` marks the template's brain on its lattice (the share outside the moving volume's head is
// refused above `max_cut`, the refusal naming cut_fraction). Gives the transition's values (the first three rows of template mm -> moving mm) and the record.
ops::OperationArrays registerVolumeAffine(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "register_affine: ";
  AffineOptions options;
  options.levels = wholeNumbersOf(parameters, "levels", op);
  options.iterations = wholeNumbersOf(parameters, "iterations", op);
  if (options.levels.size() != options.iterations.size())
    throw std::invalid_argument(op + "`levels` and `iterations` have one entry for each level (" + std::to_string(options.levels.size()) + " levels, " +
                                std::to_string(options.iterations.size()) + " counts of steps)");
  options.learning_rate = ops::numberOf(parameters, "learning_rate");
  options.foreground = ops::numberOf(parameters, "foreground");
  options.head_level = ops::numberOf(parameters, "head_level");
  options.max_cut = ops::numberOf(parameters, "max_cut");
  options.start_pitches = ops::numbersOf(parameters, "start_pitches");
  options.start_rises = ops::numbersOf(parameters, "start_rises");
  if (options.learning_rate <= 0) throw std::invalid_argument(op + "`learning_rate` is above 0");
  if (options.foreground < 0 || options.foreground >= 1) throw std::invalid_argument(op + "`foreground` is a share of the template's maximum, from 0 up to 1");
  if (options.head_level < 0 || options.head_level >= 1) throw std::invalid_argument(op + "`head_level` is a share of the volume's 99.9th percentile, from 0 up to 1");
  if (options.max_cut < 0 || options.max_cut > 1) throw std::invalid_argument(op + "`max_cut` is a share of the template's brain, from 0 to 1");
  const Volume moving = volumeOf(reads, parameters, "moving", op), templ = volumeOf(reads, parameters, "template", op);
  if (textOr(parameters, "brain_manifold") != textOr(parameters, "template_manifold"))
    throw std::invalid_argument(op + "`brain` lies on another lattice than the template's (" + textOr(parameters, "template_manifold_name") + ")");
  const std::vector<double> mask = ops::realsOf(reads.at("brain/values"), "brain's values");
  if (mask.size() != templ.values.size())
    throw std::invalid_argument(op + "`brain` has " + std::to_string(mask.size()) + " values, one on each of the template's " + std::to_string(templ.values.size()) + " voxels");
  std::vector<bool> inside(mask.size());
  for (std::size_t k = 0; k < mask.size(); ++k) inside[k] = mask[k] != 0;
  AffineResult result;
  try {
    result = registerAffine(moving, templ, inside, options);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(op + e.what());   // a refusal (the cut share above `max_cut`) names its reason
  }
  ops::OperationArrays given;
  given["transition/values"] = ops::OperationArray::of(std::vector<double>(result.template_to_moving.begin(), result.template_to_moving.begin() + 12), {3, 4});
  given["record/positions"] = ops::OperationArray::of(std::vector<double>{0, 0, 0}, {1, 3});
  given["loss/values"] = one(result.loss);
  given["start_pitch/values"] = one(result.start_pitch);
  given["start_rise/values"] = one(result.start_rise);
  given["cut_fraction/values"] = one(result.cut_fraction);
  return given;
}

}  // namespace

void bindVolumeImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    auto callable = std::make_shared<ops::ArrayCallable>();
    callable->call = registerVolumeAffine;
    ops::bindOperationCallable("L-M28", "C++", "registerVolumeAffine", std::move(callable));
  });
}

}  // namespace nxr::geometry
