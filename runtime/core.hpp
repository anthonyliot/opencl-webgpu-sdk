#pragma once
#include "abi.hpp"
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
namespace clwebgpu {
struct Limits { Size local; uint64_t invocations; Size groups; };
struct WorkGroupCaps {
 unsigned dimensions = 1;
 std::array<size_t, 3> axes{1,1,1};
 size_t invocations = 1;
};
class Registry {
 std::vector<Package> entries_;
public:
 WorkGroupCaps workGroupCaps(BindingLimits, const Limits&) const;
 bool add(Package p);
 bool hasSource(std::string_view source) const {
  for (const auto& p:entries_) if (p.source==source) return true;
  return false;
 }
 std::optional<Package> find(std::string_view source, std::string_view options) const;
};
std::optional<Size> dispatch(unsigned dims, Size global, Size local, Size offset, Limits limits);
}
