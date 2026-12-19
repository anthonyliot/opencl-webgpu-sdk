// Closed SPIR-V 1.0 instruction vocabulary and NonSemantic.ClspvReflection.5.
// All modules are validated by SPIRV-Tools before decoding. Never edit assembly.
import {requireFact} from './frontend.mjs';
const op={Select:169,FUnordGreaterThan:187,FOrdLessThanEqual:188,Undef:1,VectorShuffle:79,CompositeInsert:82,Source:3,String:7,Extension:10,ExtInstImport:11,ExtInst:12,MemoryModel:14,
  EntryPoint:15,ExecutionMode:16,Capability:17,TypeVoid:19,TypeBool:20,TypeInt:21,
  TypeFloat:22,Bitcast:124,FNegate:127,FAdd:129,FSub:131,FMul:133,TypeVector:23,TypeRuntimeArray:29,TypeStruct:30,TypePointer:32,TypeFunction:33,
  Constant:43,ConstantComposite:44,SpecConstant:50,SpecConstantComposite:51,Function:54,
  FunctionEnd:56,Variable:59,Load:61,Store:62,AccessChain:65,Decorate:71,MemberDecorate:72,
  CompositeConstruct:80,CompositeExtract:81,IAdd:128,ISub:130,IMul:132,ULessThan:176,
  ShiftRightLogical:194,ShiftLeftLogical:196,BitwiseOr:197,BitwiseXor:198,BitwiseAnd:199,Not:200,Phi:245,SelectionMerge:247,Label:248,
  Branch:249,BranchConditional:250,Return:253};
const names=new Map(Object.entries(op).map(([name,id])=>[id,name]));
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
function check(ok,code='E_SPIRV',details){requireFact(ok,code,'spirv',details);}
function literal(words) {
  const bytes=Buffer.from(Uint32Array.from(words).buffer);
  const end=bytes.indexOf(0);
  check(end>=0);
  return bytes.subarray(0,end).toString();
}
export const spelling=Object.freeze({u32:'uint',f32:'float',f32x2:'float2',f32x4:'float4'});
function decode(bytes,relaxed,choice=false,probe) {
  check(bytes.length%4===0&&bytes.length<=4*1024*1024);
  const words=Array.from(new Uint32Array(bytes.buffer,bytes.byteOffset,bytes.length/4));
  check(words[0]===0x07230203&&words[1]===0x10000);
  const ins=[];
  for(let i=5;i<words.length;){
    const count=words[i]>>>16,id=words[i]&65535;
    check(count>0&&i+count<=words.length&&(names.has(id)||probe?.names.has(id)),'E_OPCODE',{opcode:id});
    ins.push({op:names.get(id)??probe.names.get(id),a:words.slice(i+1,i+count)});
    i+=count;
  }
  const all=kind=>ins.filter(i=>i.op===kind).map(i=>i.a);
  const one=(kind,p=()=>true)=>{
    const hits=all(kind).filter(p);check(hits.length===1,'E_MAPPING',{kind});return hits[0];
  };
  const decorate=(id,tag)=>one('Decorate',a=>a[0]===id&&a[1]===tag)[2];
  const constant=id=>one('Constant',a=>a[1]===id)[2];
  const builtin=number=>all('Decorate').filter(a=>a[1]===11&&a[2]===number).map(a=>a[0]);
  check(same(all('Capability'),choice?[[1],[4441],[4442]]:[[1]])&&same(one('MemoryModel'),[0,1])&&same(one('Source'),[3,120]));
  for(const a of all('Extension'))check(['SPV_KHR_storage_buffer_storage_class','SPV_KHR_non_semantic_info',...(choice?['SPV_KHR_variable_pointers']:[])].includes(literal(a)),'E_EXTENSION');
  for(const [,tag,value] of all('Decorate'))check([1,2,6,33,34].includes(tag)||(relaxed&&tag===42)||
    (tag===11&&[25,28].includes(value)),'E_DECORATION',{tag});
  for(const [,,tag] of all('MemberDecorate'))check(tag===35,'E_DECORATION',{tag});
  const [uint,width,signed]=one('TypeInt');
  check(width===32&&signed===0,'E_TYPE');
  const vector=one('TypeVector',a=>a[1]===uint);
  check(vector[1]===uint&&vector[2]===3,'E_TYPE');
  const types=new Map([[uint,'u32']]);
  const fp=all('TypeFloat');
  check(relaxed?fp.length===1&&fp[0][1]===32:!fp.length,'E_FP_TYPE');
  if(relaxed)types.set(fp[0][0],'f32');
  for(const [id,t,width] of all('TypeVector')){
    if(id===vector[0])continue;
    check(relaxed&&types.get(t)==='f32'&&[2,4].includes(width),'E_TYPE');
    types.set(id,'f32x'+width);
  }
  checkVectorLanes(ins,types,probe);
  for(const [,type] of all('TypeRuntimeArray'))check(types.has(type),'E_TYPE');
  const imports=all('ExtInstImport'),math=imports.filter(a=>literal(a.slice(1))==='GLSL.std.450');
  check(math.length<=Number(relaxed)&&imports.every(a=>a===math[0]||literal(a.slice(1))==='NonSemantic.ClspvReflection.5'),'E_IMPORT');
  const operations={};
  if(all('FNegate').length){
    check(!probe&&!choice&&relaxed&&math.length===1,'E_FP_OPERATION');
    operations.negatedAddends=negatedAddends(ins,types,math[0][0],all);
  }
  if(relaxed&&(!probe||probe.elementary))for(const [type,,bits] of all('Constant')){
    if(types.get(type)==='f32')check((bits&0x7f800000)!==0x7f800000,'E_FP_LITERAL');
  }
  for(const [type,,word] of all('Bitcast')){
    check(!probe&&relaxed&&types.get(type)==='f32'&&!operations.bitPattern,'E_BIT_PATTERN');
    const rhs=(op,id)=>{
      const node=one(op,a=>a[1]===id);
      check(node[0]===uint&&node.length===4,'E_BIT_PATTERN');
      const c=one('Constant',a=>a[1]===node[3]);
      check(c[0]===uint&&c.length===3,'E_BIT_PATTERN');
      return [node[2],c[2]];
    };
    const [and,bits]=rhs('BitwiseOr',word),[input,mask]=rhs('BitwiseAnd',and);
    check(one('Load',a=>a[1]===input)[0]===uint,'E_BIT_PATTERN');
    operations.bitPattern=[mask,bits];
  }
  for(const {op,a} of ins){
    if(op==='ShiftLeftLogical'||op==='ShiftRightLogical'){
      // Pixel probes keep their own, narrower packing checks.
      check(probe?probe.names.get(op==='ShiftLeftLogical'?196:194)===op:!relaxed,'E_SHIFT');
      const count=all('Constant').find(c=>c[1]===a[3]);
      check(a.length===4&&a[0]===uint&&count?.[0]===uint&&count[2]<32,'E_SHIFT');
    }
    const fused=op==='ExtInst'&&a[2]===math[0]?.[0];
    if(fused&&probe?.elementary)continue; // exact opcode and operands checked per entry
    if(fused)check(a[3]===50&&a.length===7,'E_FP_OPERATION');
    if(fused||['FAdd','FSub','FMul'].includes(op)){
      check(relaxed&&types.get(a[0])?.startsWith('f32'),'E_FP_TYPE');
      const k=fused?'contractedPair':op;
      operations[k]=(operations[k]??0)+1;
    }
  }
  const decorations=all('Decorate').filter(a=>a[1]===42);
  for(const [id] of decorations)check(ins.some(i=>(['FAdd','FSub','FMul','FNegate'].includes(i.op)||(probe?.elementary&&i.op==='FDiv')||(probe&&relaxed&&i.op==='ConvertUToF'))&&i.a[1]===id),'E_DECORATION');
  return {all,one,constant,decorate,builtin,ins,gidType:vector[0],header:words.slice(0,5),uint,types,
    math:math[0]?.[0],operations,noContraction:decorations.length};
}

// clspv lowers scalar a*b-c to Fma(a,b,FNegate(c)). Prove the
// decorated sign operation stays a single-use scalar addend, never a
// multiplicand, store, comparison or control operand. SPIRV-Tools checks
// operand typing and dominance independently before this narrower check.
function negatedAddends(ins,types,math,all){
  const signs=new Map(),result=[];
  const entryNames=new Map(all('EntryPoint').map(a=>[a[1],literal(a.slice(2))]));
  const annotations=all('Decorate').filter(a=>a[1]===42);
  let entry;
  for(const {op,a} of ins){
    if(op==='Function')entry=entryNames.get(a[1]);
    if(op==='FunctionEnd')entry=undefined;
    if(op!=='FNegate')continue;
    const [type,id,input]=a;
    check(entry&&a.length===3&&types.get(type)==='f32','E_FP_OPERATION');
    check(annotations.filter(t=>t[0]===id).length===1&&
      annotations.some(t=>t[0]===id&&t.length===2),'E_DECORATION');
    const producer=ins.find(v=>v.a[1]===input&&v.a[0]===type&&
      (v.op==='Load'||(v.op==='ExtInst'&&v.a[2]===math&&v.a[3]===50)));
    check(producer,'E_FP_OPERATION');
    signs.set(id,{entry,type,origin:producer.op==='Load'?'load':'fma',used:false});
  }
  for(const {op,a} of ins){
    if(op==='Function')entry=entryNames.get(a[1]);
    if(op==='FunctionEnd')entry=undefined;
    if(!entry)continue;
    // Only value operands can consume the validated f32 result.
    const start=op==='Store'?1:op==='ExtInst'?4:2;
    const end=op==='Store'?2:op==='CompositeExtract'||op==='Load'?3:op==='CompositeInsert'||op==='VectorShuffle'?4:a.length;
    for(let i=start;i<end;i++){
      const sign=signs.get(a[i]);
      if(!sign)continue;
      check(!sign.used&&entry===sign.entry&&op==='ExtInst'&&i===6&&a[0]===sign.type&&
        a[2]===math&&a[3]===50,'E_FP_OPERATION');
      sign.used=true;
      result.push([entry,sign.origin]);
    }
  }
  check(result.length===signs.size,'E_FP_OPERATION');
  return result;
}

// clspv constructs splats and swizzles with an unused undef operand.
// Track partially defined vectors and forbid any other use of their IDs.
function checkVectorLanes(ins,types,probe){
  const partial=new Map(),count=t=>({f32x2:2,f32x4:4})[types.get(t)];
  for(const {op,a} of ins){
    if(op==='Undef'){
      // Only the optional loop verifier can prove scalar exit-edge deadness.
      if(probe?.verifyDeadExit&&['u32','f32'].includes(types.get(a[0])))continue;
      check(count(a[0]),'E_UNDEFINED');
      partial.set(a[1],new Set());
    }else if(op==='CompositeInsert'){
      check(a.length===5&&!partial.has(a[2])&&a[4]<count(a[0]),'E_UNDEFINED');
      if(partial.has(a[3]))partial.set(a[1],new Set([...partial.get(a[3]),a[4]]));
    }else if(op==='VectorShuffle'){
      const n=count(a[0]);
      check(n&&a.length===4+n&&a.slice(4).every(i=>{
        const input=a[i<n?2:3];
        return i<2*n&&(!partial.has(input)||partial.get(input).has(i%n));
      }),'E_UNDEFINED');
    }else if(op==='FunctionEnd'||op==='Function'||op==='Label')continue;
    else if(['Store','Phi','Select','CompositeConstruct','CompositeExtract','ExtInst','FNegate','FMul','FSub','FAdd'].includes(op)){
      const values=op==='Store'?a.slice(1,2):op==='CompositeExtract'?a.slice(2,3):a.slice(op==='ExtInst'?4:2);
      check(values.every(id=>!partial.has(id)),'E_UNDEFINED');
    }
  }
}

// A value choice can be optimized into a storage pointer choice. Reconstruct
// the two mutually exclusive loads at their original evaluation site. No
// speculation, reordering across stores, pointer phi or escaping pointer.
// Vulkan validation of the result is mandatory (including all other uses).
export function splitLoads(bytes,choice){
  const m=decode(bytes,true,true);
  const invert=choice.kind==='nonpositive';
  const predicate=m.one(invert?'FUnordGreaterThan':'ULessThan');
  const ptrs=m.all('Select').filter(a=>m.all('TypePointer').some(t=>t[0]===a[0]));
  const loads=m.all('Load').filter(a=>ptrs.some(p=>p[1]===a[2]));
  check(m.all('Function').length===1&&ptrs.length===choice.pairs.length&&
    m.all('Select').length===ptrs.length+Number(invert)&&loads.length===ptrs.length&&
    new Set(loads.map(a=>a[2])).size===loads.length,'E_SELECTION');
  const start=m.ins.findIndex(i=>i.a===loads[0]);
  const rows=loads.map((load,i)=>{
    const select=ptrs.find(p=>p[1]===load[2]);
    const [,space,t]=m.one('TypePointer',a=>a[0]===select[0]);
    check(m.ins[start+i].a===load&&select[2]===predicate[1]&&
      m.types.get(t)==='f32x4'&&space===12&&t===load[0]&&
      select.slice(3).every(id=>m.all('AccessChain').some(a=>a[1]===id)),'E_SELECTION');
    return {load,select,ids:[]};
  });
  const words=m.header.slice(),fresh=()=>words[3]++;
  const yes=fresh(),no=fresh(),end=fresh();
  const emit=(name,...a)=>words.push(((1+a.length)<<16)|op[name],...a);
  for(const {op:kind,a} of m.ins){
    if((kind==='Capability'&&a[0]!==1)||(kind==='Extension'&&literal(a)==='SPV_KHR_variable_pointers'))continue;
    // !(unordered greater) == ordered <=, including NaN. Swap every arm.
    if(a===predicate&&invert){emit('FOrdLessThanEqual',...a);continue;}
    if(kind==='Select'){
      if(ptrs.includes(a))continue;
      check(invert&&a[2]===predicate[1]&&m.types.get(a[0])==='f32','E_SELECTION');
      emit(kind,a[0],a[1],a[2],a[4],a[3]);continue;
    }
    if(a!==loads[0]){
      if(!loads.includes(a))emit(kind,...a);
      continue;
    }
    emit('SelectionMerge',end,0);
    emit('BranchConditional',predicate[1],yes,no);
    for(const block of [yes,no]){
      emit('Label',block);
      for(const {load,select,ids} of rows){
        const id=fresh();ids.push(id);
        emit('Load',load[0],id,select[(block===yes)!==invert?3:4],...load.slice(3));
      }
      emit('Branch',end);
    }
    emit('Label',end);
    for(const {load,ids} of rows)emit('Phi',load[0],load[1],ids[0],yes,ids[1],no);
  }
  return Buffer.from(Uint32Array.from(words).buffer);
}

export function reflect(bytes,front,relaxed=false,probe) {
  const m=decode(bytes,relaxed,false,probe),{one,all,constant:c,decorate}=m;
  check(same(front.flatMap(e=>e.bitPattern??[]),m.operations.bitPattern??[])&&
    (!m.operations.bitPattern||front.length===1),'E_BIT_PATTERN');
  const [set,...importName]=one('ExtInstImport',a=>a[0]!==m.math);
  check(literal(importName)==='NonSemantic.ClspvReflection.5','E_REFLECTION_VERSION');
  const str=id=>literal(one('String',a=>a[0]===id).slice(1));
  const records=all('ExtInst').filter(a=>a[2]!==m.math);
  for(const [,,id,kind] of records)check(id===set&&[1,2,3,6,12,24].includes(kind),'E_REFLECTION');
  const rows=kind=>records.filter(r=>r[3]===kind);
  check(rows(1).length===front.length&&all('EntryPoint').length===front.length,'E_ENTRY');
  const usedInfo=new Set();
  const entries=front.map(f=>{
    const hit=rows(1).filter(r=>str(r[5])===f.name);
    check(hit.length===1&&hit[0].length===9&&c(hit[0][6])===f.args.length&&c(hit[0][7])===0,'E_ENTRY');
    const [,key,,,id]=hit[0];
    check(literal(one('EntryPoint',a=>a[1]===id).slice(2))===f.name,'E_ENTRY');
    const fixed=rows(24).filter(r=>r[4]===key);
    check(fixed.length===(f.requiredLocal?1:0)&&(!fixed.length||
      same(fixed[0].slice(5).map(c),f.requiredLocal)),'E_LOCAL_SIZE');
    const args=f.args.map(arg=>{
      const detail={entry:f.name,ordinal:arg.ordinal};
      const match=records.filter(r=>[3,6].includes(r[3])&&r[4]===key&&c(r[5])===arg.ordinal);
      const buffer=arg.kind==='buffer';
      check(match.length===1,'E_MAPPING',detail);
      const r=match[0];
      check(r[3]===(buffer?3:6)&&r.length===(buffer?9:11)&&c(r[6])===0,'E_LAYOUT',detail);
      const info=one('ExtInst',a=>a[1]===r.at(-1)&&a[2]===set&&a[3]===2);
      usedInfo.add(info[1]);
      check(info.length===9&&str(info[4])===arg.name&&str(info[5])===spelling[arg.type]+(buffer?'*':'')&&
        c(info[6])===(buffer?4507:4510)&&c(info[7])===4515&&c(info[8])===Number(arg.constant),'E_QUALIFIER',detail);
      const binding=c(r[7]);
      check(binding<16,'E_LAYOUT',detail);
      if(buffer)return {...arg,group:0,binding,stride:arg.alignment,physical:'read_write',minBytes:0};
      check(c(r[9])===arg.hostBytes&&c(r[8])%arg.alignment===0,'E_LAYOUT',detail);
      return {...arg,group:0,binding,offset:c(r[8]),copyBytes:arg.hostBytes};
    });
    const storage=args.filter(a=>a.kind==='buffer'),pod=args.filter(a=>a.kind==='pod').sort((a,b)=>a.offset-b.offset);
    let cursor=0;
    for(const a of pod){
      cursor=Math.ceil(cursor/a.alignment)*a.alignment;
      check(a.offset===cursor,'E_LAYOUT');
      cursor+=a.copyBytes;
    }
    const uniform=pod.length?{group:0,binding:pod[0].binding,bytes:Math.ceil(cursor/16)*16}:null;
    check(storage.length>=1&&storage.length<=8&&pod.length<=16&&
      new Set(storage.map(a=>a.binding)).size===storage.length&&
      storage.every(a=>a.binding!==uniform?.binding)&&pod.every(a=>a.binding===uniform.binding),'E_LAYOUT');
    return {...f,id,args,uniform};
  });
  check(rows(3).length+rows(6).length===front.reduce((sum,f)=>sum+f.args.length,0)&&
    usedInfo.size===rows(2).length&&rows(24).length===front.filter(f=>f.requiredLocal).length,'E_MAPPING');
  const required=front[0].requiredLocal;
  check(front.every(f=>same(f.requiredLocal,required)),'E_LOCAL_SIZE');
  const spec=all('SpecConstant');
  let ids=[];
  if(required) {
    check(rows(12).length===0&&!spec.length&&!m.builtin(25).length,'E_LOCAL_SIZE');
    checkModes(m,entries,required);
  }else{
    check(!all('ExecutionMode').length&&spec.length===3&&rows(12).length===1,'E_LOCAL_SIZE');
    ids=rows(12)[0].slice(4).map(c);
    const [type,key,...axes]=one('SpecConstantComposite');
    check(type===m.gidType&&same(m.builtin(25),[key])&&axes.length===3&&ids.length===3&&
      new Set(ids).size===3&&axes.every((id,i)=>decorate(id,1)===ids[i]&&
        spec.some(([t,k,v])=>t===m.uint&&k===id&&v===1)),'E_LOCAL_SIZE');
  }
  audit(m,entries,probe);
  return {entries,ids,required,relaxed,operations:m.operations,noContraction:m.noContraction};
}

function checkModes(m,entries,local) {
  const modes=m.all('ExecutionMode');
  check(modes.length===entries.length&&entries.every(e=>modes.some(a=>same(a,[e.id,17,...local]))),'E_LOCAL_SIZE');
}

// Each accessed descriptor is resolved in its own entry, even if two entries
// use the same binding number for different types. No pointer-producing phi,
// select, calls or indirect addressing in this subset.
function audit(m,entries,probe) {
  if(probe)probe.verify(m,entries);
  const {all,one,decorate,constant,uint}=m;
  const gid=m.builtin(28);
  check(gid.length===1&&all('Function').length===entries.length,'E_ENTRY');
  const variables=new Map(all('Variable').map(([ptr,id,space])=>{
    const [,s,type]=one('TypePointer',a=>a[0]===ptr);
    check(s===space&&[1,2,6,12].includes(space),'E_ADDRESS');
    if(space===1)check(id===gid[0]&&type===m.gidType,'E_ADDRESS');
    if(space===6)check(type===m.gidType,'E_ADDRESS');
    return [id,{space,type}];
  }));
  const used=new Set();
  const member=(id,i)=>one('MemberDecorate',a=>a[0]===id&&a[1]===i&&a[2]===35)[3];
  const struct=id=>one('TypeStruct',a=>a[0]===id).slice(1);
  let e,addrs,lanes,effects,condition,guarded,merge,body,block,storeCount;
  let first,reads,countValues,phi,other,writes,join,scalarSelect;
  const nonpositive=()=>e.selection?.kind==='nonpositive';
  const guardedFP=()=>e.guard!==null&&e.args.some(a=>a.type!=='u32');
  for(const {op,a} of m.ins){
    if(op==='Function'){
      e=entries.find(x=>x.id===a[1]);check(e,'E_ENTRY');
      addrs=new Map();lanes=new Set();effects=new Map();condition=merge=body=block=null;
      guarded=false;storeCount=0;
      reads=[];countValues=new Set();first=phi=other=scalarSelect=undefined;
      writes=[];join=[];
    }else if(op==='AccessChain'){
      const [ptr,result,root,index,lane]=a;
      const v=variables.get(root);
      check(v&&constant(index)===0,'E_ADDRESS');
      const [,s,pointee]=one('TypePointer',x=>x[0]===ptr);
      check(s===v.space,'E_ADDRESS');
      if(s===1){
        check(a.length===4&&pointee===uint,'E_ADDRESS');
        addrs.set(result,{kind:'gid',alignment:16});
        continue;
      }
      check([2,12].includes(s)&&decorate(root,34)===0&&member(v.type,0)===0,'E_LAYOUT');
      used.add(root);
      const binding=decorate(root,33),members=struct(v.type);
      const [type]=members;
      check(members.length===1,'E_LAYOUT');
      if(s===12){
        check(a.length===5&&lanes.has(lane),'E_BOUNDS_INDIRECT',{entry:e.name,binding});
        const arg=e.args.find(a=>a.kind==='buffer'&&a.binding===binding);
        check(arg&&m.types.get(pointee)===arg.type&&one('TypeRuntimeArray',r=>r[0]===type)[1]===pointee&&
          decorate(type,6)===arg.stride,'E_LAYOUT');
        addrs.set(result,{kind:'buffer',binding,alignment:arg.stride});
      }else{
        const pod=e.args.filter(arg=>arg.kind==='pod').sort((a,b)=>a.offset-b.offset);
        const fields=struct(type);
        check(a.length===4&&pointee===type&&binding===e.uniform?.binding&&fields.length===pod.length&&
          fields.every((t,i)=>m.types.get(t)===pod[i].type&&member(type,i)===pod[i].offset),'E_LAYOUT');
        addrs.set(result,{kind:'pod',binding,alignment:Math.max(...pod.map(a=>a.alignment))});
      }
    }else if(op==='Load'||op==='Store'){
      const load=op==='Load',ref=addrs.get(load?a[2]:a[0]),flags=a.slice(load?3:2);
      check(ref&&(!flags.length||same(flags,[2,ref.alignment])),'E_MEMORY_OPERAND');
      if(ref.kind==='gid'){
        check(load&&a[0]===uint,'E_ADDRESS');lanes.add(a[1]);
      }else{
        check(load||ref.kind==='buffer','E_ACCESS');
        if(guardedFP()){
          if(ref.kind==='pod')countValues.add(a[1]);
          if(load&&ref.kind==='buffer'&&!e.selection){
            check(guarded&&block===body,'E_GUARD_LOAD');reads.push(a[1]);
          }
        }
        if(ref.kind==='buffer'){
          const ordinal=e.args.find(arg=>arg.kind==='buffer'&&arg.binding===ref.binding).ordinal;
          if(!load)writes.push(ordinal);
          if(e.selection){
            if(load){
              const arm=block===body?0:block===other?1:-1;
              if(arm<0)check(nonpositive()&&!e.selection.pairs.some(([yes])=>yes===ordinal),'E_GUARD_LOAD');
              else reads.push({ordinal,arm,id:a[1]});
            }else check(block===merge&&(nonpositive()||a[1]===phi),'E_GUARD_STORE');
          }
        }
        const next=load?'read':'write',old=effects.get(ref.binding);
        effects.set(ref.binding,old&&old!==next?'read_write':next);
        if(!load){
          storeCount++;
          if(e.selection)check(guarded,'E_SELECTION');
          else if(e.conditionalLoad)check(phi&&a[1]===phi&&block===merge,'E_GUARD_STORE');
          else check(e.guard===null||block===body,'E_GUARD');
        }
      }
    }else if(op==='CompositeExtract'&&countValues?.has(a[2])&&a.length===4&&a[3]===0){
      countValues.add(a[1]);
    }else if(op==='CompositeConstruct'&&a.length===3&&countValues?.has(a[2])){
      countValues.add(a[1]);
    }else if(probe&&probe.control.has(op)){
      // Verified separately. All memory operations still pass the shared audit.
      continue;
    }else if(op==='FUnordGreaterThan')check(false,'E_GUARD');
    else if(op==='FOrdLessThanEqual'){
      check(nonpositive()&&!condition&&constant(a[3])===0,'E_GUARD');
      condition=a[1];
    }else if(op==='Select'){
      check(nonpositive()&&condition&&a[2]===condition&&!scalarSelect&&m.types.get(a[0])==='f32'&&
        a[4]===one('FOrdLessThanEqual')[2]&&constant(a[3])===new Uint32Array(Float32Array.of(e.selection.replacement).buffer)[0],
        'E_SELECTION');
      scalarSelect=a[1];
    }else if(op==='Phi'){
      if(e.selection){
        check(guarded&&block===merge&&a.length===6&&a[3]===body&&a[5]===other&&
          m.types.get(a[0])==='f32x4','E_GUARD_PHI');
        const pair=[a[2],a[4]].map((id,arm)=>reads.find(r=>r.arm===arm&&r.id===id)?.ordinal);
        check(e.selection.pairs.some(p=>same(p,pair))&&!join.includes(pair[0]),'E_GUARD_PHI');
        join.push(pair[0]);phi=a[1];continue;
      }
      check(e.conditionalLoad&&!phi&&guarded&&block===merge&&a.length===6&&reads.length===1&&
        a[3]===first&&a[4]===reads[0]&&a[5]===body&&m.types.get(a[0])==='f32'&&
        all('Constant').some(([t,id])=>id===a[2]&&t===a[0]),'E_GUARD_PHI');
      phi=a[1];
    }else if(op==='ULessThan'){
      if(guardedFP())check(countValues.has(a[3]),'E_GUARD_COUNT');
      check(!condition&&lanes.has(a[2])&&e.guard!==null,'E_GUARD');condition=a[1];
    }else if(op==='SelectionMerge'){
      check(!merge&&condition&&a[1]===0,'E_CONTROL');merge=a[0];
    }else if(op==='BranchConditional'){
      check(!guarded&&condition&&merge&&a[0]===condition&&
        (e.selection?new Set([a[1],a[2],merge]).size===3:a[2]===merge),'E_GUARD');
      if(e.selection)other=a[2];
      body=a[1];guarded=true;
    }else if(op==='Label'){
      if(block!==null)check(guarded&&(a[0]===merge||a[0]===body||a[0]===other),'E_CONTROL');
      first??=a[0];block=a[0];
    }else if(op==='Branch'){
      check(guarded&&(block===body||block===other)&&a[0]===merge,'E_CONTROL');
    }else if(op==='FunctionEnd'){
      if(e.selection)check(join.length===e.selection.pairs.length&&reads.length===join.length*2&&
        nonpositive()===Boolean(scalarSelect),'E_GUARD_LOAD');
      else if(guardedFP())check(reads.length===1&&Boolean(e.conditionalLoad)===Boolean(phi),'E_GUARD_LOAD');
      check((e.outputs?same(writes,e.outputs):storeCount===1)&&guarded===(e.guard!==null||!!e.selection),'E_CONTROL');
      check(effects.size===new Set(e.args.map(a=>a.binding)).size&&e.args.every(arg=>
        effects.get(arg.binding)===(arg.kind==='buffer'?arg.access:'read')),'E_ACCESS',{entry:e.name});
      e=null;
    }
  }
  for(const [id,v] of variables)if([2,12].includes(v.space))check(used.has(id),'E_UNUSED_RESOURCE');
}

export function normalize(bytes,{entries,required,relaxed,operations,noContraction},local,probe) {
  const m=decode(bytes,relaxed,false,probe);
  check(same(operations,m.operations)&&noContraction===m.noContraction,'E_FP_OPERATION');
  check(m.all('ExtInst').every(a=>a[2]===m.math)&&m.all('ExtInstImport').every(a=>a[0]===m.math)&&!m.all('SpecConstant').length&&
    !m.all('SpecConstantComposite').length&&!m.all('Decorate').some(a=>a[1]===1),'E_SPECIALIZATION');
  if(required){
    check(same(local,required),'E_LOCAL_SIZE');checkModes(m,entries,local);
  }else{
    const [type,id,...axes]=m.one('ConstantComposite',a=>m.builtin(25).includes(a[1]));
    check(type===m.gidType&&same(m.builtin(25),[id])&&
      same(axes.map(m.constant),local)&&!m.all('ExecutionMode').length,'E_LOCAL_SIZE');
  }
  audit(m,entries,probe);
  const words=m.header.slice();
  const append=(kind,operands)=>words.push(((operands.length+1)<<16)|(op[kind]??probe.ids[kind]),...operands);
  let removed=0,remaining=entries.length;
  for(const {op:kind,a} of m.ins){
    const length=kind==='Load'?3:kind==='Store'?2:a.length;
    if(a.length>length)removed++; // audit permits only proved redundant Aligned
    append(kind,a.slice(0,length));
    if(kind==='EntryPoint'&&!--remaining&&!required)
      for(const entry of entries)append('ExecutionMode',[entry.id,17,...local]);
  }
  const result=Buffer.from(Uint32Array.from(words).buffer);
  const normalized=decode(result,relaxed,false,probe);
  check(same(operations,normalized.operations)&&normalized.noContraction===noContraction&&
    same(normalized.all('Decorate'),m.all('Decorate')),'E_FP_OPERATION');
  audit(normalized,entries,probe);checkModes(normalized,entries,local);
  return {result,removed};
}
