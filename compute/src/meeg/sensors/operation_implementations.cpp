// nxr::meeg — the sensor space's implementations run as steps (nxr/meeg/sensors/operation_implementations.h): the montage's own functions (montage.h) between the
// arrays their signatures declare.
#include "nxr/meeg/sensors/operation_implementations.h"

#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/meeg/sensors/channels.h"
#include "nxr/meeg/sensors/montage.h"
#include "nxr/meeg/sensors/spherical_spline.h"

namespace nxr::meeg {

namespace {

namespace ops = nxr::operators;

// the scalp's vertices [V x 3] and faces [F x 3] as the montage functions take them
struct Scalp {
  std::vector<double> vertices;
  std::vector<std::int32_t> faces;
  bool single = false;   // the vertices came as float32: the positions are given back in float32
};

Scalp scalpOf(const ops::OperationArrays& reads, const std::string& operation) {
  Scalp scalp;
  const ops::OperationArray& positions = reads.at("surface/positions");
  if (positions.shape.size() != 2 || positions.shape[1] != 3) throw std::invalid_argument(operation + ": the scalp's positions are not [vertices x 3]");
  scalp.single = positions.dtype == "float32";
  scalp.vertices = ops::realsOf(positions, "the scalp's positions");
  const ops::OperationArray& faces = reads.at("surface/faces");
  if (faces.shape.size() != 2 || faces.shape[1] != 3) throw std::invalid_argument(operation + ": the scalp's faces are not [faces x 3]");
  for (const auto i : ops::integersOf(faces, "the scalp's faces")) scalp.faces.push_back(static_cast<std::int32_t>(i));
  return scalp;
}

// the scalp and the landmarks must lie in one coordinate system when both name theirs
void requireOneSystem(const ops::OperationParameters& parameters, const std::string& operation) {
  const std::string scalp = ops::hasParameter(parameters, "surface_frame") ? ops::textOf(parameters, "surface_frame") : std::string();
  const std::string landmarks = ops::hasParameter(parameters, "landmarks_frame") ? ops::textOf(parameters, "landmarks_frame") : std::string();
  if (!scalp.empty() && !landmarks.empty() && scalp != landmarks)
    throw std::invalid_argument(operation + ": the scalp is in '" + scalp + "' and the landmarks in '" + landmarks + "': place them in one system first");
}

Point pointAt(const std::vector<double>& rows, std::size_t row) { return {rows[3 * row], rows[3 * row + 1], rows[3 * row + 2]}; }

// L-M23: the inion by the stated convention (the farthest crossing of the line from the nasion through the midpoint of the preauricular points with the scalp), or
// the caller's `inion`. The landmarks are the points nasion, LPA, RPA in that order; the result the four the 10-05 rule takes: nasion, inion, LPA, RPA.
ops::OperationArrays inionFromLandmarksStep(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "inionFromLandmarks";
  requireOneSystem(parameters, op);
  const Scalp scalp = scalpOf(reads, op);
  const ops::OperationArray& given = reads.at("landmarks/positions");
  if (given.shape.size() != 2 || given.shape[1] != 3 || given.shape[0] != 3)
    throw std::invalid_argument(op + ": the landmarks hold " + std::to_string(given.shape.empty() ? 0 : given.shape[0]) + " points, not the nasion, LPA and RPA");
  const std::vector<double> landmarks = ops::realsOf(given, "the landmarks' positions");
  const Point nasion = pointAt(landmarks, 0), lpa = pointAt(landmarks, 1), rpa = pointAt(landmarks, 2);
  Point inion{};
  if (ops::hasParameter(parameters, "inion")) {
    const std::vector<double>& stated = ops::numbersOf(parameters, "inion");
    if (stated.size() != 3) throw std::invalid_argument(op + ": inion is [x, y, z] in the scalp's unit, or left out for the convention");
    inion = {stated[0], stated[1], stated[2]};
  } else {
    inion = inionFromLandmarks(scalp.vertices, scalp.faces, nasion, lpa, rpa);
  }
  std::vector<double> four;
  for (const Point* p : std::initializer_list<const Point*>{&nasion, &inion, &lpa, &rpa}) four.insert(four.end(), p->begin(), p->end());
  ops::OperationArrays out;
  if (scalp.single) {
    std::vector<float> narrow(four.begin(), four.end());
    out["landmarks_with_inion/positions"] = ops::OperationArray::of(std::move(narrow), {4, 3});
  } else {
    out["landmarks_with_inion/positions"] = ops::OperationArray::of(std::move(four), {4, 3});
  }
  return out;
}

// L-M23: the 10-05 positions (Oostenveld and Praamstra 2001) on the scalp, from the four landmarks nasion, inion, LPA, RPA. Cz's iteration, how far it still moved, and how
// far each landmark was moved onto the scalp are given as the record of the positions.
ops::OperationArrays tenFivePositionsStep(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "tenFivePositions";
  requireOneSystem(parameters, op);
  const Scalp scalp = scalpOf(reads, op);
  const ops::OperationArray& given = reads.at("landmarks/positions");
  if (given.shape.size() != 2 || given.shape[1] != 3 || given.shape[0] != 4)
    throw std::invalid_argument(op + ": the landmarks are [4 x 3] (nasion, inion, LPA, RPA)");
  const std::vector<double> landmarks = ops::realsOf(given, "the landmarks' positions");
  Landmarks marks;
  marks.nasion = pointAt(landmarks, 0);
  marks.inion = pointAt(landmarks, 1);
  marks.lpa = pointAt(landmarks, 2);
  marks.rpa = pointAt(landmarks, 3);
  Options options;
  options.tolerance = ops::numberOf(parameters, "tolerance");
  options.max_iterations = static_cast<int>(ops::numberOf(parameters, "max_iterations"));
  if (!(options.tolerance > 0)) throw std::invalid_argument(op + ": tolerance is a fraction of the nasion - inion distance, a number > 0");
  if (options.max_iterations < 1) throw std::invalid_argument(op + ": max_iterations is a count, a whole number >= 1");
  Placement placement = tenFive(scalp.vertices, scalp.faces, marks, options);
  const auto count = static_cast<std::int64_t>(placement.labels.size());
  ops::OperationArrays out;
  if (scalp.single) {
    std::vector<float> narrow(placement.positions.begin(), placement.positions.end());
    out["positions/positions"] = ops::OperationArray::of(std::move(narrow), {count, 3});
  } else {
    out["positions/positions"] = ops::OperationArray::of(std::move(placement.positions), {count, 3});
  }
  out["positions/cz_iterations"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(placement.iterations)}, {1});
  out["positions/cz_residual"] = ops::OperationArray::of(std::vector<double>{placement.cz_residual}, {1});
  out["positions/landmark_shift"] = ops::OperationArray::of(std::vector<double>(placement.landmark_shift, placement.landmark_shift + 4), {4});
  // lane route-inputs: the points' names, a labelling (point k is code k) whose names are the 10-05 names in placement order
  std::vector<std::int32_t> codes(static_cast<std::size_t>(count));
  for (std::int32_t k = 0; k < static_cast<std::int32_t>(count); ++k) codes[static_cast<std::size_t>(k)] = k;
  out["names/values"] = ops::OperationArray::of(std::move(codes), {count});
  out["names/names"] = ops::OperationArray::of(std::move(placement.labels), {count});
  return out;
}

// ── lane route-inputs: the channels' and the montage's LABELLINGS READ BY THEIR NAMES (`<role>_names`, OperationObject::names) ──

// a labelling's name of each cell: its codes (`<role>/values`) looked up in its names (`<role>_names`); a code outside them (-1: none) is ""
std::vector<std::string> namesPerCell(const ops::OperationArrays& reads, const ops::OperationParameters& parameters, const std::string& role) {
  const std::vector<std::string>& names = ops::textsOf(parameters, role + "_names");
  std::vector<std::string> out;
  for (const auto code : ops::integersOf(reads.at(role + "/values"), "the " + role + " labelling's codes"))
    out.push_back(code >= 0 && code < static_cast<std::int64_t>(names.size()) ? names[static_cast<std::size_t>(code)] : std::string());
  return out;
}

ops::OperationArray picked(const std::vector<std::int32_t>& chosen) {
  return ops::OperationArray::of(std::vector<std::int64_t>(chosen.begin(), chosen.end()), {static_cast<std::int64_t>(chosen.size())});
}

// L-S05: the good channels of one sensor type (MEG: MEG, MEG MAG, MEG GRAD; EEG), from the channels' type and quality labellings read by their names
ops::OperationArrays goodChannelsOfOneType(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  ops::OperationArrays out;
  out["pick/values"] = picked(goodChannelsOfType(namesPerCell(reads, parameters, "type"), namesPerCell(reads, parameters, "quality"), ops::textOf(parameters, "sensor_type")));
  return out;
}

// L-S05: the good channels of the types asked, from the channels' type labelling (needed when types are asked) and their quality: the recording's own flags when
// read, else the quality labelling, else every channel good
ops::OperationArrays goodChannelsOfLabellings(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "goodChannelsOfLabellings";
  const std::vector<std::string>& wanted = ops::textsOf(parameters, "channel_types");
  std::vector<std::string> types, quality;
  if (reads.count("type/values")) types = namesPerCell(reads, parameters, "type");
  else if (!wanted.empty()) throw std::invalid_argument(op + ": the channels of the types asked cannot be told: no `type` labelling is read");
  if (reads.count("flags/values")) quality = namesPerCell(reads, parameters, "flags");
  else if (reads.count("quality/values")) quality = namesPerCell(reads, parameters, "quality");
  if (types.empty()) types.assign(quality.size(), std::string());   // no types asked and none read: the quality alone counts the channels
  if (types.empty()) throw std::invalid_argument(op + ": neither the type nor the quality labelling of the channels is read");
  ops::OperationArrays out;
  out["channels/values"] = picked(goodChannels(types, quality, wanted));
  return out;
}

// L-S05: the narrowest standard system of each point of a montage (0 10-20, 1 10-10, 2 10-05), from the points' names labelling read by its names
ops::OperationArrays montageSystems(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::vector<std::string> names = namesPerCell(reads, parameters, "names");
  const std::vector<std::int32_t> codes = narrowestSystem(names);
  for (std::size_t k = 0; k < codes.size(); ++k)
    if (codes[k] < 0) throw std::invalid_argument("montageSystems: the point '" + names[k] + "' (" + std::to_string(k) + ") has no name of the 10-05 system");
  ops::OperationArrays out;
  out["system/values"] = ops::OperationArray::of(std::vector<std::int32_t>(codes), {static_cast<std::int64_t>(codes.size())});
  return out;
}

// L-M23 (lane route-inputs): the spherical spline of the sensors' points (`from`) onto another manifold's points (`to`), an operator [targets x sensors]
// (Perrin, Pernier, Bertrand and Echallier 1989). Both in one coordinate system and unit when both state one; `centre` the sphere's centre in their frame,
// or none: the sphere fitted to the sensors.
ops::OperationArrays sphericalSplineOperator(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "interpolate_sensors: ";
  const auto frame = [&](const std::string& role, const char* what) { return ops::hasParameter(parameters, role + what) ? ops::textOf(parameters, role + what) : std::string(); };
  if (frame("from", "_frame") != frame("to", "_frame") || frame("from", "_frame_unit") != frame("to", "_frame_unit"))
    throw std::invalid_argument(op + "the sensors and the target are in different coordinate systems ('" + frame("from", "_frame") + "' in '" + frame("from", "_frame_unit") +
                                "', '" + frame("to", "_frame") + "' in '" + frame("to", "_frame_unit") + "')");
  const std::string to_kind = ops::textOf(parameters, "to_kind");
  if (to_kind != "surface" && to_kind != "points") throw std::invalid_argument(op + "`to` is a surface or points manifold (where the values are read), not a " + to_kind);
  SphericalSplineOptions options;
  options.stiffness = ops::numberOf(parameters, "stiffness");
  options.legendreTerms = static_cast<int>(ops::numberOf(parameters, "legendre_terms"));
  options.regularization = ops::numberOf(parameters, "regularization");
  if (!(options.stiffness > 0)) throw std::invalid_argument(op + "`stiffness` is above 0");
  if (!(options.regularization >= 0)) throw std::invalid_argument(op + "`regularization` is not below 0");
  if (ops::hasParameter(parameters, "centre")) {
    const auto& c = ops::numbersOf(parameters, "centre");
    if (c.size() != 3 || !std::isfinite(c[0]) || !std::isfinite(c[1]) || !std::isfinite(c[2]))
      throw std::invalid_argument(op + "`centre` is three finite numbers (the sphere's centre in the points' frame), or absent: the sphere fitted to the sensors");
    options.centre = std::array<double, 3>{c[0], c[1], c[2]};
  }
  const std::vector<double> sensors = ops::realsOf(reads.at("from/positions"), "the sensors' positions"), targets = ops::realsOf(reads.at("to/positions"), "the target's positions");
  if (sensors.size() % 3 != 0 || targets.size() % 3 != 0) throw std::invalid_argument(op + "positions are [n x 3]");
  const auto S = static_cast<std::int64_t>(sensors.size() / 3), T = static_cast<std::int64_t>(targets.size() / 3);
  ops::OperationArrays given;
  given["interpolation/values"] = ops::OperationArray::of(sphericalSplineMatrix(sensors, targets, options), {T, S});
  return given;
}

}  // namespace

// lane route-inputs: the channels' and the montage's selections and labellings (L-S05)
void bindSensorSelectionImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    const auto bind = [](const char* function, std::function<ops::OperationArrays(const ops::OperationArrays&, const ops::OperationParameters&)> call, const char* id = "L-S05") {
      auto callable = std::make_shared<ops::ArrayCallable>();
      callable->call = std::move(call);
      ops::bindOperationCallable(id, "C++", function, std::move(callable));
    };
    bind("goodChannelsOfOneType", goodChannelsOfOneType);
    bind("goodChannelsOfLabellings", goodChannelsOfLabellings);
    bind("montageSystems", montageSystems);
    bind("sphericalSplineOperator", sphericalSplineOperator, "L-M23");
  });
}

void bindSensorImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    const auto bind = [](const char* function, std::function<ops::OperationArrays(const ops::OperationArrays&, const ops::OperationParameters&)> call) {
      auto callable = std::make_shared<ops::ArrayCallable>();
      callable->call = std::move(call);
      ops::bindOperationCallable("L-M23", "C++", function, std::move(callable));
    };
    bind("inionFromLandmarks", inionFromLandmarksStep);
    bind("tenFivePositions", tenFivePositionsStep);
  });
}

}  // namespace nxr::meeg
