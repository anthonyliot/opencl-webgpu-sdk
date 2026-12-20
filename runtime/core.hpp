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
// Offline 1D partition proof only. An NDRange remains a single command.
// No dispatch code consumes this plan until a generated shader proves base-ID
// reconstruction, logical size and cross-chunk independence.
struct GroupSlice {
 uint32_t firstGroup, firstItem, groups, items;
 bool operator==(const GroupSlice&) const = default;
};
struct LogicalInvocation {
 uint32_t globalId, groupId, localId;
 uint32_t globalSize, groupCount, localSize;
};
class GroupPlan {
 uint32_t groups_, width_, perSlice_;
 GroupPlan(uint32_t groups, uint32_t width, uint32_t perSlice)
   : groups_(groups), width_(width), perSlice_(perSlice) {}
public:
 static std::optional<GroupPlan> make(uint64_t items, uint64_t width,
                                      const Limits& limits, uint64_t budget);
 uint32_t count() const { return 1 + (groups_-1)/perSlice_; }
 std::optional<GroupSlice> at(uint64_t index) const;
 // Physical group and lane are relative to a single dispatch. Its firstItem
 // is an internal displacement, never an OpenCL global_work_offset.
 std::optional<LogicalInvocation> reconstruct(uint64_t index, GroupSlice slice,
                                               uint64_t group, uint64_t lane) const;
};
std::optional<Size> dispatch(unsigned dims, Size global, Size local, Size offset, Limits limits);
}
