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
