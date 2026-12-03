// The values that cross the WebAssembly boundary, shared by every file of the compute binding: typed arrays out (a copy JavaScript owns) and in, a sparse matrix as
// coordinate lists ({row, col, data, rows, cols}), a nullable number. A face: no maths, no rule.
#pragma once

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <Eigen/Sparse>
#include <cstdint>
#include <string>
#include <vector>

#include "nxr/core/errors.h"

namespace nxrwasm {

using emscripten::val;

/** a typed array JavaScript owns: a copy of `n` values at `data` (the source may go out of scope) */
template <typename T>
val toJsArrayCopy(const T* data, std::size_t n) {
    val view = val(emscripten::typed_memory_view(n, data));
    return view.call<val>("slice");
}

/** the input is wrong: [INVALID_INPUT] and the reason */
[[noreturn]] inline void invalidInput(const std::string& msg) { throw nxr::core::Error(nxr::core::ErrorCode::InvalidInput, msg); }

inline bool isMissing(const val& v) { return v.isUndefined() || v.isNull(); }

/** whole numbers as a Float64Array (exact to 2^53; the heap has no 64-bit integer view JavaScript reads without BigInt) */
inline val idsOut(const std::vector<std::int64_t>& v) {
    std::vector<double> d(v.begin(), v.end());
    return toJsArrayCopy(d.data(), d.size());
}
inline val doublesOut(const std::vector<double>& v) { return toJsArrayCopy(v.data(), v.size()); }
inline val int32sOut(const std::vector<std::int32_t>& v) { return toJsArrayCopy(v.data(), v.size()); }
/** short whole-number lists (radices, counts, member numbers) as a plain Array */
inline val numbersOut(const std::vector<std::int64_t>& v) {
    val out = val::array();
    for (std::size_t i = 0; i < v.size(); ++i) out.set(static_cast<unsigned>(i), static_cast<double>(v[i]));
    return out;
}

inline std::vector<double> doublesIn(const val& a) { return emscripten::convertJSArrayToNumberVector<double>(a); }
inline std::vector<std::int32_t> int32sIn(const val& a) { return emscripten::convertJSArrayToNumberVector<std::int32_t>(a); }
inline std::vector<std::int64_t> idsIn(const val& a) {
    const std::vector<double> d = doublesIn(a);
    return std::vector<std::int64_t>(d.begin(), d.end());
}

/** a sparse matrix as {row, col, data, rows, cols, nnz} (coordinate lists) */
inline val sparseToVal(const Eigen::SparseMatrix<double>& M) {
    int nnz = static_cast<int>(M.nonZeros());
    std::vector<std::int32_t> rows(nnz), cols(nnz);
    std::vector<double> vals(nnz);
    int k = 0;
    for (int outer = 0; outer < M.outerSize(); outer++) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(M, outer); it; ++it) {
            rows[k] = static_cast<std::int32_t>(it.row());
            cols[k] = static_cast<std::int32_t>(it.col());
            vals[k] = it.value();
            k++;
        }
    }
    val obj = val::object();
    obj.set("row",  toJsArrayCopy(rows.data(), nnz));
    obj.set("col",  toJsArrayCopy(cols.data(), nnz));
    obj.set("data", toJsArrayCopy(vals.data(), nnz));
    obj.set("rows", static_cast<int>(M.rows()));
    obj.set("cols", static_cast<int>(M.cols()));
    obj.set("nnz",  nnz);
    return obj;
}

/** a COO object {row, col, data, rows, cols} (as `sparseToVal` returns) → Eigen sparse */
inline Eigen::SparseMatrix<double> valToSparse(const val& coo, const char* name) {
    if (!coo.hasOwnProperty("row") || !coo.hasOwnProperty("col") || !coo.hasOwnProperty("data") || !coo.hasOwnProperty("rows") || !coo.hasOwnProperty("cols"))
        invalidInput(std::string(name) + ": expected {row, col, data, rows, cols}");
    const int rows = coo["rows"].as<int>(), cols = coo["cols"].as<int>();
    const auto r = emscripten::convertJSArrayToNumberVector<std::int32_t>(coo["row"]);
    const auto c = emscripten::convertJSArrayToNumberVector<std::int32_t>(coo["col"]);
    const auto d = emscripten::convertJSArrayToNumberVector<double>(coo["data"]);
    if (r.size() != c.size() || r.size() != d.size()) invalidInput(std::string(name) + ": row/col/data length mismatch");
    std::vector<Eigen::Triplet<double>> trip;
    trip.reserve(r.size());
    for (std::size_t i = 0; i < r.size(); ++i) {
        if (r[i] < 0 || r[i] >= rows || c[i] < 0 || c[i] >= cols) invalidInput(std::string(name) + ": index out of bounds");
        trip.emplace_back(r[i], c[i], d[i]);
    }
    Eigen::SparseMatrix<double> M(rows, cols);
    M.setFromTriplets(trip.begin(), trip.end());
    M.makeCompressed();
    return M;
}

}  // namespace nxrwasm
