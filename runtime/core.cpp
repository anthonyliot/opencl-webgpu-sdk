#include "core.hpp"
#include <algorithm>
#include <utility>
namespace clwebgpu {
WorkGroupCaps Registry::workGroupCaps(BindingLimits bindings, const Limits& limits) const {
 WorkGroupCaps caps;
 for (const auto& p : entries_) {
  if (!supported(p, bindings)) continue;
  for (const auto& e : p.entries) {
   auto account = [&](Size local) {
   if (!dispatch(e.dimensions, local, local, {}, limits)) return;
   caps.dimensions = std::max(caps.dimensions, e.dimensions);
   size_t total = 1;
   for (unsigned i = 0; i < e.dimensions; ++i) {
    caps.axes[i] = std::max(caps.axes[i], size_t(local[i]));
    total *= local[i];
   }
   caps.invocations = std::max(caps.invocations, total);
   };
   if (e.automatic) for (const auto& variant : p.variants) account(variant.local);
   else account(e.local);
  }
 }
 return caps;
}
bool Registry::add(Package p) {
 if(p.source.empty() || find(p.source,p.options)) return false;
 if(p.version==2) {
  if(!supported(p,{16,8,1,64})) return false;
 } else if(p.wgsl.empty() || !p.variants.empty() || !p.policy.empty() || p.schemaVersion) return false;
 entries_.push_back(std::move(p)); return true;
}
std::optional<Package> Registry::find(std::string_view source,std::string_view options) const {
 for(const auto& p:entries_) if(p.source==source && p.options==options) return p;
 return std::nullopt;
}
std::optional<GroupPlan> GroupPlan::make(uint64_t items, uint64_t width,
                                          const Limits& limits, uint64_t budget) {
 if (!items || items > UINT32_MAX || !width || items%width || !budget || budget > UINT32_MAX) return {};
 const Size local{width,1,1};
 if (!dispatch(1,local,local,{},limits)) return {};
 const uint64_t groups = items/width;
 const uint64_t per = std::min(groups,limits.groups[0]);
 if (1+(groups-1)/per > budget) return {};
 return GroupPlan(uint32_t(groups),uint32_t(width),uint32_t(per));
}

std::optional<GroupSlice> GroupPlan::at(uint64_t index) const {
 if (index >= count()) return {};
 // Index is at most floor((groups-1)/perSlice). Both products below
 // are bounded by the logical item count already checked against UINT32_MAX.
 const uint32_t base = uint32_t(index)*perSlice_;
 const uint32_t n = std::min(perSlice_,groups_-base);
 return GroupSlice{base,base*width_,n,n*width_};
}

std::optional<LogicalInvocation> GroupPlan::reconstruct(uint64_t index, GroupSlice slice,
                                                         uint64_t group, uint64_t lane) const {
 const auto expected = at(index);
 if (!expected || slice != *expected || group >= slice.groups || lane >= width_) return {};
 // The canonical slice lies wholly inside the logical range. In particular
 // group*width + lane < slice.items, and the last slice ends at globalSize.
 const uint32_t local = uint32_t(lane);
 const uint32_t physical = uint32_t(group)*width_ + local;
 return LogicalInvocation{slice.firstItem + physical, slice.firstGroup + uint32_t(group), local,
                          groups_*width_, groups_, width_};
}

std::optional<Size> dispatch(unsigned dims, Size g, Size l, Size o, Limits lim) {
 if(dims<1 || dims>3) return {};
 Size result{1,1,1}; uint64_t product=1;
 for(unsigned i=0;i<3;++i) {
  if(o[i]!=0) return {};
  if(i>=dims) { if(g[i]!=1 || l[i]!=1) return {}; continue; }
  if(!g[i] || !l[i] || l[i]>lim.local[i] || g[i]%l[i] || product>lim.invocations/l[i]) return {};
  product*=l[i]; result[i]=g[i]/l[i]; if(result[i]>lim.groups[i]) return {};
 }
 return result;
}
}
