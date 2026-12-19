#include "planning.hpp"
#include <algorithm>
#include <limits>
#include <utility>
namespace clwebgpu {
std::optional<Transfer> plan_transfer(uint64_t logical,uint64_t allocation,uint64_t offset,uint64_t size) {
 if(!size || logical>allocation || offset>logical || size>logical-offset) return {};
 auto end=offset+size; auto start=offset&~uint64_t(3);
 if(end>std::numeric_limits<uint64_t>::max()-3) return {};
 auto aligned=(end+3)&~uint64_t(3); if(aligned>allocation) return {};
 return Transfer{start,aligned-start,offset-start,start==offset && aligned==end};
}
std::optional<Rect> plan_rect(size_t capacity, const size_t* origin, const size_t* region,
                              size_t pitch, size_t slice) {
    if (!region || !origin) return {};
    const auto w=region[0], h=region[1], d=region[2];
    // Budget the encoder, even for many one-word rows.
    if (!w || !h || !d || d>4096/h) return {};
    if (!pitch) pitch=w;
    if (pitch<w || h>SIZE_MAX/pitch) return {};
    if (!slice) slice=h*pitch;
    if (slice<h*pitch || slice%pitch) return {};
    size_t pos=0;
    auto add=[&](size_t count, size_t scale) {
        if (count>(capacity-pos)/scale) return false;
        pos+=count*scale;
        return true;
    };
    if (!add(origin[2],slice) || !add(origin[1],pitch) || !add(origin[0],1)) return {};
    const Rect r{pos,w,h,h*d,pitch,slice};
    if (!add(d-1,slice) || !add(h-1,pitch) || !add(w,1)) return {};
    return r;
}
bool intersects(const Rect& a, const Rect& b) {
    // Valid pitches make each row sequence sorted and internally disjoint.
    for(size_t i=0,j=0;i<a.rows && j<b.rows;){
        if(a.at(i)+a.width<=b.at(j)) ++i;
        else if(b.at(j)+b.width<=a.at(i)) ++j;
        else return true;
    }
    return false;
}
PodBlock::PodBlock(size_t size,std::vector<PodField> fields):fields_(std::move(fields)),bytes_(size),set_(fields_.size(),false){}
std::optional<PodBlock> PodBlock::create(size_t size,std::vector<PodField> fields) {
 for(size_t i=0;i<fields.size();++i){auto f=fields[i];
  if(!f.size || !f.alignment || (f.alignment&(f.alignment-1)) || f.offset%f.alignment || f.offset>size || f.size>size-f.offset) return {};
  for(size_t j=0;j<i;++j){auto g=fields[j]; if(f.offset<g.offset+g.size && g.offset<f.offset+f.size) return {};}
 }
 return PodBlock(size,std::move(fields));
}
bool PodBlock::set(size_t i,std::span<const std::byte> v){if(i>=fields_.size()||v.size()!=fields_[i].size)return false; std::copy(v.begin(),v.end(),bytes_.begin()+fields_[i].offset);set_[i]=true;return true;}
bool PodBlock::complete()const{return std::all_of(set_.begin(),set_.end(),[](bool b){return b;});}
bool valid_transition(EventState a,EventState b){return a!=EventState::complete && a!=EventState::failed && (b==EventState::failed || static_cast<int>(b)>static_cast<int>(a));}
}
