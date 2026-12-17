#pragma once
// AN ANALYTIC EXPRESSION (the operations library's L-P11): a formula in named variables, evaluated over whole columns at once (each node of the formula
// is one pass over the n values; no per-value interpretation). Its variables are a manifold's coordinates, named by its attributes (a time line's
// `time`, a volume's axes and x y z); checking which names a manifold offers is the caller's (nxr::session::check_fits).
//
//   numbers (1, 2.5, 1e-3), names, + - * / ^ (power, right-associative), unary -, parentheses;
//   functions sin cos tan asin acos atan sinh cosh tanh exp log log10 sqrt abs floor ceil sign (one argument), atan2 pow min max hypot (two);
//   constants pi and e (not variables).
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace nxr::operators {

class Expression {
 public:
  /** the formula parsed; std::invalid_argument naming the position and what was expected */
  static Expression parse(const std::string& text);
  /** the variables it reads, sorted, each once (constants excluded) */
  const std::vector<std::string>& variables() const { return variables_; }
  /** its canonical text: fully parenthesised, numbers in shortest round-trip form; equal formulas written differently may differ */
  std::string canonical() const;
  /** its values at n points: `columns[k]` holds the n values of variables()[k]; `out` n values */
  void evaluate(const std::vector<const double*>& columns, std::size_t n, double* out) const;

  struct Node;

 private:
  std::shared_ptr<const Node> root_;
  std::vector<std::string> variables_;
};

}  // namespace nxr::operators
