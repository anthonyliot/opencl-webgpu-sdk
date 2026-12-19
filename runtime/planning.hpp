#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>
namespace clwebgpu {
struct Transfer { uint64_t offset, size, prefix; bool direct; };
// Aligned enclosing range; allocation must include padding. Writes requiring
// preservation must use ordered read-modify-write, not overwrite padding blindly.
std::optional<Transfer> plan_transfer(uint64_t logical, uint64_t allocation, uint64_t offset, uint64_t size);
// A row index is flattened as z*height + y. Construct with plan_rect only.
struct Rect {
    size_t offset, width, height, rows, pitch, slice;
    size_t at(size_t i) const { return offset + (i/height)*slice + (i%height)*pitch; }
    bool aligned() const { return !((offset|width|pitch|slice)&3); }
};
std::optional<Rect> plan_rect(size_t capacity, const size_t* origin, const size_t* region,
                              size_t pitch, size_t slice);
bool intersects(const Rect&, const Rect&);
struct PodField { size_t offset, size, alignment; };
class PodBlock {
 std::vector<PodField> fields_; std::vector<std::byte> bytes_; std::vector<bool> set_;
 PodBlock(size_t size, std::vector<PodField> fields);
public:
 static std::optional<PodBlock> create(size_t size, std::vector<PodField> fields);
 bool set(size_t index, std::span<const std::byte> value);
 bool complete() const;
 std::vector<std::byte> snapshot() const { return bytes_; }
};
enum class EventState { queued, submitted, running, complete, failed };
bool valid_transition(EventState from, EventState to);
}
