// Cell keys (cells.h): the parser on plain, dual, product and stacked keys, and its refusals.
#include "check.h"
#include "nxr/io/cells.h"
#include "nxr/io/errors.h"

using namespace nxr::io;

namespace {
bool refused(const std::string& key) { try { parse_cell(key); } catch (const Error& e) { return std::string(e.code()) == code::invalid_argument; } return false; }
}  // namespace

int main() {
  CHECK(parse_cell("2").size() == 1 && parse_cell("2")[0].rank == 2 && !parse_cell("2")[0].dual && !cell_stacked("2"));
  CHECK(parse_cell("1*")[0].rank == 1 && parse_cell("1*")[0].dual);
  const auto product = parse_cell("0,2*");
  CHECK(product.size() == 2 && product[1].rank == 2 && product[1].dual && !cell_stacked("0,2*"));
  const auto stacked = parse_cell("0+1+2");
  CHECK(cell_stacked("0+1+2") && stacked.size() == 3 && stacked[0].rank == 0 && stacked[1].rank == 1 && stacked[2].rank == 2 && !stacked[2].dual);
  for (const char* bad : {"", "4", "0+4", "0+", "+1", "0+1*", "0+1,2", "0,", "a", "0**"}) CHECK(refused(bad));
  return nxrtest::finish("cells");
}
