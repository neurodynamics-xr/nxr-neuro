/**
 * test_field_registry.cpp — Field type system: catalogue, operator coupling,
 * conversion graph, routing.
 * Build: cmake --build build --target test_field_registry
 * Run:   ./build/test_field_registry
 */
#include "nxr/spectral_geometry/registry/field_registry.h"
#include "nxr/spectral_geometry/registry/operator_registry.h"
#include "nxr/core/errors.h"
#include <iostream>
#include <string>

using namespace nxr::geometry;
using namespace nxr::geometry::registry;

static int g_failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cerr << "FAIL: " << (msg) << "\n"; ++g_failures; } } while (0)

static void test_scalar_skeleton() {
    const FieldVariant* sv = fieldById("scalarVertex");
    CHECK(sv != nullptr, "scalarVertex present");
    if (sv) {
        CHECK(sv->descriptor.domain == Domain::vertex, "scalarVertex domain=vertex");
        CHECK(sv->descriptor.bundle == Bundle::scalar, "scalarVertex bundle=scalar");
        CHECK(sv->descriptor.n_form == NForm::zero,    "scalarVertex n_form=zero");
    }
    CHECK(fieldById("doesNotExist") == nullptr, "unknown id -> nullptr");
}

static void test_full_catalogue() {
    const char* ids[] = {"scalarVertex","oneFormEdge","twoFormFace","tangentVertex",
                         "tangentFace","ambientVertexWorld","ambientVertexLocal",
                         "ambientEdge","ambientFaceWorld","immersionVertex","immersionFace"};
    for (const char* id : ids) CHECK(fieldById(id) != nullptr, std::string("variant present: ") + id);

    const FieldVariant* tv = fieldById("tangentVertex");
    CHECK(tv && tv->descriptor.bundle == Bundle::tangent && tv->descriptor.field_type == FieldType::complex,
          "tangentVertex tangent+complex");
    CHECK(tv && tv->descriptor.representation == Representation::intrinsic_complex, "tangentVertex repr");
    const FieldVariant* aw = fieldById("ambientVertexWorld");
    CHECK(aw && aw->descriptor.representation == Representation::world, "ambientVertexWorld repr=world");
    const FieldVariant* al = fieldById("ambientVertexLocal");
    CHECK(al && al->descriptor.representation == Representation::local_frame, "ambientVertexLocal repr=local_frame");
    const FieldVariant* iv = fieldById("immersionVertex");
    CHECK(iv && iv->descriptor.bundle == Bundle::immersion && iv->descriptor.field_type == FieldType::quaternion,
          "immersionVertex immersion+quaternion");
    const FieldVariant* of = fieldById("oneFormEdge");
    CHECK(of && of->descriptor.domain == Domain::edge && of->descriptor.n_form == NForm::one, "oneFormEdge edge 1-form");

    const FieldVariant* te = fieldById("tangentEdge");
    CHECK(te && te->descriptor.domain == Domain::edge && te->descriptor.bundle == Bundle::tangent
          && te->descriptor.field_type == FieldType::complex, "tangentEdge edge/tangent/complex");
}

static void test_operator_io_integrity() {
    for (const auto& op : operatorRegistry()) {
        CHECK(!op.input_field.empty(),  std::string("operator has input_field: ")  + op.id);
        CHECK(!op.output_field.empty(), std::string("operator has output_field: ") + op.id);
        CHECK(fieldById(op.input_field)  != nullptr, std::string("input_field resolves: ")  + op.id + " -> " + op.input_field);
        CHECK(fieldById(op.output_field) != nullptr, std::string("output_field resolves: ") + op.id + " -> " + op.output_field);
    }
    const OperatorVariant* f2 = operatorById("faceLaplacian2Form");
    const OperatorVariant* rf = operatorById("relativeFaceDirac");
    CHECK(f2 && f2->input_field == "twoFormFace",   "faceLaplacian2Form input twoFormFace");
    CHECK(rf && rf->input_field == "immersionFace", "relativeFaceDirac input immersionFace");
}

static void test_routing() {
    const FieldDescriptor& scalarV = fieldById("scalarVertex")->descriptor;
    const FieldDescriptor& tangV   = fieldById("tangentVertex")->descriptor;
    const FieldDescriptor& immV    = fieldById("immersionVertex")->descriptor;

    bool ok = true;
    try { requireField(scalarV, "laplaceBeltrami"); } catch (const nxr::core::Error&) { ok = false; }
    CHECK(ok, "scalarVertex accepted by laplaceBeltrami");

    bool threw = false;
    try { requireField(tangV, "laplaceBeltrami"); } catch (const nxr::core::Error&) { threw = true; }
    CHECK(threw, "tangentVertex rejected by laplaceBeltrami");

    threw = false;
    try { requireField(immV, "flatCovariantLaplacian"); } catch (const nxr::core::Error&) { threw = true; }
    CHECK(threw, "immersionVertex rejected by ambient operator");

    auto ops = operatorsAccepting(scalarV);
    bool hasLB = false, hasGL = false;
    for (auto& id : ops) { if (id == "laplaceBeltrami") hasLB = true; if (id == "graphLaplacian") hasGL = true; }
    CHECK(hasLB && hasGL, "operatorsAccepting(scalarVertex) includes laplaceBeltrami and graphLaplacian");

    CHECK(componentsPerElement(scalarV) == 1, "scalar components=1");
    CHECK(componentsPerElement(tangV) == 1, "tangent components=1 (one complex per element)");
    CHECK(componentsPerElement(fieldById("ambientVertexWorld")->descriptor) == 3, "ambient components=3");
    CHECK(componentsPerElement(immV) == 4, "immersion components=4");

    bool shapeOk = true;
    try { validateFieldShape(scalarV, 12, /*nV*/12, /*nE*/30, /*nF*/20); } catch (const nxr::core::Error&) { shapeOk = false; }
    CHECK(shapeOk, "scalarVertex 12 scalars valid on 12-vertex mesh");
    bool shapeThrew = false;
    try { validateFieldShape(scalarV, 11, 12, 30, 20); } catch (const nxr::core::Error&) { shapeThrew = true; }
    CHECK(shapeThrew, "scalarVertex wrong scalar count rejected");
    // ambient field: totalScalars = 3 * nV (NOT nV) — locks the flat-count convention.
    const FieldDescriptor& ambV = fieldById("ambientVertexLocal")->descriptor;
    bool ambOk = true;
    try { validateFieldShape(ambV, 3 * 12, 12, 30, 20); } catch (const nxr::core::Error&) { ambOk = false; }
    CHECK(ambOk, "ambientVertexLocal 3*nV scalars valid");
    bool ambThrew = false;
    try { validateFieldShape(ambV, 12, 12, 30, 20); } catch (const nxr::core::Error&) { ambThrew = true; }
    CHECK(ambThrew, "ambientVertexLocal nV (un-flattened) rejected");

    // fieldsWhere is part of the public API — exercise it.
    auto immersionFields = fieldsWhere([](const FieldVariant& v){ return v.descriptor.bundle == Bundle::immersion; });
    CHECK(immersionFields.size() == 2, "fieldsWhere(immersion) == {immersionVertex, immersionFace}");
}

static void test_conversion_graph() {
    const auto& edges = conversionGraph();
    CHECK(!edges.empty(), "conversion graph non-empty");
    for (const auto& e : edges) {
        CHECK(fieldById(e.from) != nullptr, std::string("conversion from resolves: ") + e.from);
        CHECK(fieldById(e.to)   != nullptr, std::string("conversion to resolves: ")   + e.to);
        if (e.implemented) CHECK(!e.impl.empty(), std::string("implemented edge names impl: ") + e.from + "->" + e.to);
    }
    bool hasLift = false;
    for (const auto& e : edges)
        if (e.from == "ambientVertexWorld" && e.to == "ambientVertexLocal" && e.implemented) hasLift = true;
    CHECK(hasLift, "world->local lift edge present and implemented");
}

static void test_cellA_registry() {
    const OperatorVariant* lg = operatorById("leviCivitaConnectionGradient");
    CHECK(lg && lg->op_id == OperatorId::ConnectionGradient, "leviCivitaConnectionGradient op_id");
    CHECK(lg && lg->square.present && lg->square.isSquaresTo
          && lg->square.target == "leviCivitaConnectionLaplacian", "lg squares_to LC connection L");
    CHECK(lg && lg->input_field == "tangentVertex" && lg->output_field == "tangentEdge", "lg field I/O");
    // v1 is Levi-Civita gauge only — trivialConnectionGradient is deferred (the
    // trivial-gauge root needs the phi-correction), so it must NOT be catalogued.
    CHECK(operatorById("trivialConnectionGradient") == nullptr, "trivialConnectionGradient not catalogued (v1 LC-only)");
}

int main() {
    test_scalar_skeleton();
    test_full_catalogue();
    test_operator_io_integrity();
    test_routing();
    test_conversion_graph();
    test_cellA_registry();
    std::cout << (g_failures ? "FIELD REGISTRY TESTS FAILED\n" : "ALL FIELD REGISTRY TESTS PASSED\n");
    return g_failures ? 1 : 0;
}
