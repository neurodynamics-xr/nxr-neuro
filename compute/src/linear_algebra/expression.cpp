// An analytic expression: parsed by recursive descent, evaluated node by node over whole columns (nxr/linear_algebra/expression.h).
#include "nxr/linear_algebra/expression.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>

namespace nxr::operators {

struct Expression::Node {
  enum Kind { number, variable, unary, binary, call } kind;
  double value = 0;
  std::string name;   // variable or function; binary: the operator
  std::vector<std::shared_ptr<const Node>> args;
};

namespace {

using NodeP = std::shared_ptr<const Expression::Node>;
using N = Expression::Node;

const std::map<std::string, double (*)(double)>& unary_functions() {
  static const std::map<std::string, double (*)(double)> f = {
      {"sin", [](double x) { return std::sin(x); }},     {"cos", [](double x) { return std::cos(x); }},     {"tan", [](double x) { return std::tan(x); }},
      {"asin", [](double x) { return std::asin(x); }},   {"acos", [](double x) { return std::acos(x); }},   {"atan", [](double x) { return std::atan(x); }},
      {"sinh", [](double x) { return std::sinh(x); }},   {"cosh", [](double x) { return std::cosh(x); }},   {"tanh", [](double x) { return std::tanh(x); }},
      {"exp", [](double x) { return std::exp(x); }},     {"log", [](double x) { return std::log(x); }},     {"log10", [](double x) { return std::log10(x); }},
      {"sqrt", [](double x) { return std::sqrt(x); }},   {"abs", [](double x) { return std::fabs(x); }},    {"floor", [](double x) { return std::floor(x); }},
      {"ceil", [](double x) { return std::ceil(x); }},   {"sign", [](double x) { return double((x > 0) - (x < 0)); }}};
  return f;
}
const std::map<std::string, double (*)(double, double)>& binary_functions() {
  static const std::map<std::string, double (*)(double, double)> f = {
      {"atan2", [](double a, double b) { return std::atan2(a, b); }}, {"pow", [](double a, double b) { return std::pow(a, b); }},
      {"min", [](double a, double b) { return std::min(a, b); }},     {"max", [](double a, double b) { return std::max(a, b); }},
      {"hypot", [](double a, double b) { return std::hypot(a, b); }}};
  return f;
}

class Parser {
 public:
  explicit Parser(const std::string& t) : t_(t) {}
  NodeP parse() {
    NodeP e = sum();
    skip();
    if (p_ != t_.size()) fail("an operator or the end");
    return e;
  }

 private:
  [[noreturn]] void fail(const std::string& expected) const {
    throw std::invalid_argument("the expression '" + t_ + "': at " + std::to_string(p_) + ", expected " + expected);
  }
  void skip() {
    while (p_ < t_.size() && std::isspace(static_cast<unsigned char>(t_[p_]))) ++p_;
  }
  bool eat(char c) {
    skip();
    if (p_ < t_.size() && t_[p_] == c) { ++p_; return true; }
    return false;
  }
  static NodeP make(N::Kind k, std::string name, std::vector<NodeP> args, double value = 0) {
    auto n = std::make_shared<N>();
    n->kind = k;
    n->name = std::move(name);
    n->args = std::move(args);
    n->value = value;
    return n;
  }
  NodeP sum() {
    NodeP a = product();
    for (;;) {
      if (eat('+')) a = make(N::binary, "+", {a, product()});
      else if (eat('-')) a = make(N::binary, "-", {a, product()});
      else return a;
    }
  }
  NodeP product() {
    NodeP a = signed_();
    for (;;) {
      if (eat('*')) a = make(N::binary, "*", {a, signed_()});
      else if (eat('/')) a = make(N::binary, "/", {a, signed_()});
      else return a;
    }
  }
  NodeP signed_() {
    if (eat('-')) return make(N::unary, "-", {signed_()});
    if (eat('+')) return signed_();
    return power();
  }
  NodeP power() {
    NodeP base = primary();
    if (eat('^')) return make(N::binary, "^", {base, signed_()});   // right-associative; -x^2 is -(x^2)
    return base;
  }
  NodeP primary() {
    skip();
    if (p_ >= t_.size()) fail("a number, a name or '('");
    if (eat('(')) {
      NodeP e = sum();
      if (!eat(')')) fail("')'");
      return e;
    }
    const char c = t_[p_];
    if (std::isdigit(static_cast<unsigned char>(c)) || c == '.') {
      char* end = nullptr;
      const double v = std::strtod(t_.c_str() + p_, &end);
      if (end == t_.c_str() + p_) fail("a number");
      p_ = static_cast<std::size_t>(end - t_.c_str());
      return make(N::number, "", {}, v);
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      const std::size_t start = p_;
      while (p_ < t_.size() && (std::isalnum(static_cast<unsigned char>(t_[p_])) || t_[p_] == '_')) ++p_;
      const std::string name = t_.substr(start, p_ - start);
      if (eat('(')) {
        std::vector<NodeP> args{sum()};
        while (eat(',')) args.push_back(sum());
        if (!eat(')')) fail("')' closing " + name + "(");
        const bool one = unary_functions().count(name), two = binary_functions().count(name);
        if (!one && !two) { p_ = start; fail("a known function (" + name + " is not one)"); }
        if ((one && args.size() != 1) || (two && args.size() != 2)) { p_ = start; fail(name + " with " + std::string(one ? "one argument" : "two arguments")); }
        return make(N::call, name, std::move(args));
      }
      if (name == "pi") return make(N::number, "pi", {}, 3.14159265358979323846);
      if (name == "e") return make(N::number, "e", {}, 2.71828182845904523536);
      return make(N::variable, name, {});
    }
    fail("a number, a name or '('");
  }
  const std::string& t_;
  std::size_t p_ = 0;
};

void collect(const NodeP& n, std::set<std::string>& out) {
  if (n->kind == N::variable) out.insert(n->name);
  for (const auto& a : n->args) collect(a, out);
}

std::string text_of(const NodeP& n) {
  switch (n->kind) {
    case N::number: {
      if (!n->name.empty()) return n->name;
      char buf[32];
      std::snprintf(buf, sizeof buf, "%.17g", n->value);
      return buf;
    }
    case N::variable: return n->name;
    case N::unary: return "(-" + text_of(n->args[0]) + ")";
    case N::binary: return "(" + text_of(n->args[0]) + " " + n->name + " " + text_of(n->args[1]) + ")";
    case N::call: {
      std::string s = n->name + "(";
      for (std::size_t k = 0; k < n->args.size(); ++k) s += (k ? ", " : "") + text_of(n->args[k]);
      return s + ")";
    }
  }
  return "";
}

// one node over the n values: its arguments' columns first, then one loop
std::vector<double> run(const NodeP& n, const std::map<std::string, const double*>& vars, std::size_t count) {
  std::vector<double> out(count);
  switch (n->kind) {
    case N::number: std::fill(out.begin(), out.end(), n->value); break;
    case N::variable: std::copy(vars.at(n->name), vars.at(n->name) + count, out.begin()); break;
    case N::unary: {
      out = run(n->args[0], vars, count);
      for (auto& v : out) v = -v;
      break;
    }
    case N::binary: {
      const auto a = run(n->args[0], vars, count), b = run(n->args[1], vars, count);
      const char op = n->name[0];
      for (std::size_t k = 0; k < count; ++k)
        out[k] = op == '+' ? a[k] + b[k] : op == '-' ? a[k] - b[k] : op == '*' ? a[k] * b[k] : op == '/' ? a[k] / b[k] : std::pow(a[k], b[k]);
      break;
    }
    case N::call: {
      if (n->args.size() == 1) {
        out = run(n->args[0], vars, count);
        const auto f = unary_functions().at(n->name);
        for (auto& v : out) v = f(v);
      } else {
        const auto a = run(n->args[0], vars, count), b = run(n->args[1], vars, count);
        const auto f = binary_functions().at(n->name);
        for (std::size_t k = 0; k < count; ++k) out[k] = f(a[k], b[k]);
      }
      break;
    }
  }
  return out;
}

}  // namespace

Expression Expression::parse(const std::string& text) {
  Expression e;
  e.root_ = Parser(text).parse();
  std::set<std::string> vars;
  collect(e.root_, vars);
  e.variables_.assign(vars.begin(), vars.end());
  return e;
}

std::string Expression::canonical() const { return text_of(root_); }

void Expression::evaluate(const std::vector<const double*>& columns, std::size_t n, double* out) const {
  if (columns.size() != variables_.size())
    throw std::invalid_argument("the expression '" + canonical() + "' reads " + std::to_string(variables_.size()) + " variable(s), given " + std::to_string(columns.size()));
  std::map<std::string, const double*> vars;
  for (std::size_t k = 0; k < columns.size(); ++k) vars[variables_[k]] = columns[k];
  const auto v = run(root_, vars, n);
  std::copy(v.begin(), v.end(), out);
}

}  // namespace nxr::operators
