// nxr::meeg — the sensor space's implementations run as steps (nxr/meeg/sensors/operation_implementations.h): the montage's own functions (montage.h) between the
// arrays their signatures declare.
#include "nxr/meeg/sensors/operation_implementations.h"

#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/meeg/sensors/montage.h"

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
  return out;
}

}  // namespace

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
