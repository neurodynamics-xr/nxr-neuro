// The golden files of the session's forms (session/test/golden/gen_<form>.py): one line a value list, `<case> <key> <numbers...>`.
#pragma once
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace golden {

struct Cases {
  std::map<std::string, std::map<std::string, std::vector<double>>> by_case;
  std::vector<std::string> order;   // the cases in the file's order

  const std::vector<double>& at(const std::string& name, const std::string& key) const { return by_case.at(name).at(key); }
  std::int64_t whole(const std::string& name, const std::string& key) const { return static_cast<std::int64_t>(at(name, key).at(0)); }

  static Cases read(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open golden " + path);
    Cases c;
    std::string line;
    while (std::getline(in, line)) {
      std::istringstream words(line);
      std::string name, key;
      if (!(words >> name >> key)) continue;
      if (!c.by_case.count(name)) c.order.push_back(name);
      auto& values = c.by_case[name][key];
      double v;
      while (words >> v) values.push_back(v);
    }
    return c;
  }
};

}  // namespace golden
