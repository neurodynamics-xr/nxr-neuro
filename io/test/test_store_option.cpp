// The store option (nxr/io/store_option.h): each value parsed and written back, NAME=VALUE and JSON, the defaults (outputs to the subject, intermediates for
// the run), a bad value refused; `missing` and the stored state.
#include <functional>

#include "check.h"
#include "nxr/io/errors.h"
#include "nxr/io/store_option.h"

using namespace nxr::io;

namespace {
bool refused(const std::function<void()>& f) {
  try { f(); } catch (const Error& e) { return e.code() == code::invalid_argument; }
  return false;
}
}  // namespace

int main() {
  for (const char* t : {"subject", "session", "run", "file:/a/b.field.zarr"}) CHECK_EQ(StoreOption::parse(t).text(), std::string(t));
  CHECK(StoreOption::parse("file:x").target == StoreTarget::file);
  CHECK_EQ(StoreOption::parse("file:x").path, std::string("x"));
  CHECK(StoreOption::parse("subject").stored() && StoreOption::parse("file:x").stored());
  CHECK(!StoreOption::parse("run").stored() && !StoreOption::parse("session").stored());
  CHECK(refused([] { StoreOption::parse("disk"); }));
  CHECK(refused([] { StoreOption::parse("file:"); }));

  StoreOptions d;                                        // the defaults: today's behaviour
  CHECK(d.is_default());
  CHECK(d.for_output("spectra").target == StoreTarget::subject);
  CHECK(d.for_intermediate("x").target == StoreTarget::run);

  StoreOptions o;
  o.assign("spectra=run");
  o.assign("default=subject");
  o.assign("intermediates=session");
  CHECK(!o.is_default());
  CHECK(o.for_output("spectra").target == StoreTarget::run);
  CHECK(o.for_output("other").target == StoreTarget::subject);
  CHECK(o.for_intermediate("x").target == StoreTarget::session);
  CHECK(refused([&] { o.assign("spectra"); }));
  CHECK(refused([&] { o.assign("=run"); }));
  CHECK(refused([&] { o.assign("spectra=nowhere"); }));
  const std::vector<std::string> unknown = o.unknown({"other"});
  CHECK(unknown.size() == 1 && unknown[0] == "spectra");

  const StoreOptions back = StoreOptions::from_json(o.to_json());
  CHECK(back.to_json() == o.to_json());
  CHECK(StoreOptions::from_json(Json()).is_default());
  CHECK(refused([] { StoreOptions::from_json(Json{{"spectra", 3}}); }));

  CHECK(missing_from("recompute") == Missing::recompute && missing_from("refuse") == Missing::refuse);
  CHECK_EQ(text(Missing::refuse), std::string("refuse"));
  CHECK(refused([] { missing_from("ignore"); }));
  CHECK(stored_state_from("recipe") == StoredState::recipe && text(StoredState::written) == "written");
  CHECK(refused([] { stored_state_from("half"); }));
  return nxrtest::finish("test_store_option");
}
