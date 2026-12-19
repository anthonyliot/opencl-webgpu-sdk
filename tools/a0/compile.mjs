import fs from 'node:fs';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {isDeepStrictEqual as equal} from 'node:util';
import {root,pinnedTools,pins,fileHash,sha256} from '../toolchain.mjs';
import {requireFact,checkInput,readFrontend} from './frontend.mjs';
import {reflect,normalize,splitLoads,spelling} from './spirv.mjs';

const policy='buffers-v1',schemaVersion=1,runtimeABI=2;
const clangHash='fe846756f34c6c37838e9f461d0425d14a02323e1b5682bc6665b0db6c7b29ae';
const headerHash='336753785edb7e8dde80b475e0d5f48b166fd3d870b6eed3f9bd7c8e448b8050';
const passes=['clang-ast/1','pod-ubo/1','reflection-5/1','metadata/1','local/1','memory/1','wgsl/1'];
const check=(ok,code,stage,details)=>requireFact(ok,code,stage,details);
const json=data=>JSON.stringify(data,null,2)+'\n';

export function variants(group) {
  const list=group.split(';').map(s=>s.split(',').map(n=>/^[1-9][0-9]{0,2}$/.test(n)?Number(n):0));
  check(list.length<=8&&new Set(list.map(l=>l[0])).size===list.length&&
    list.every(l=>l.length===3&&l[0]>=1&&l[0]<=256&&l[1]===1&&l[2]===1),'E_LOCAL_SIZE','declaration');
  return list.sort((a,b)=>a[0]-b[0]);
}

export function reconcile(entries,local,inspected) {
  check(entries.length===inspected.length,'E_ENTRY','wgsl');
  for(const e of entries) {
    const rows=inspected.filter(i=>i.entryPoint===(e.wgslName??e.name));
    check(rows.length===1&&equal(rows[0].local,local),'E_LOCAL_SIZE','wgsl',{entry:e.name});
    const storage=e.args.filter(a=>a.kind==='buffer'),pod=e.args.filter(a=>a.kind==='pod');
    const expected=storage.map(({binding,access,stride,physical,type})=>({binding,access,stride,physical,type}));
    if(e.uniform){
      const align=Math.max(...pod.map(a=>a.alignment));
      const end=pod.at(-1).offset+pod.at(-1).copyBytes;
      expected.push({binding:e.uniform.binding,bytes:Math.ceil(end/align)*align,
        offsets:pod.map(a=>a.offset),types:pod.map(a=>a.type)});
    }
    check(expected.every((b,i)=>b.binding===i)&&
      equal(expected,rows[0].bindings.slice().sort((a,b)=>a.binding-b.binding)),
      'E_LAYOUT','wgsl',{entry:e.name});
  }
}

// Never interpolate compiler input into C++ syntax.
function bytes(data) {
  const b=Buffer.from(data);
  return 'std::string({'+Array.from(b,x=>'char('+x+')').join(',')+'})';
}
function registry(id,source,entries,shaders,relaxed,attributes,options='') {
  const lines=['#pragma once','#include "opencl.hpp"','namespace clwebgpu {',
    'inline Package make_'+id+'() {','Package p{};','p.version=2; p.schemaVersion=1; p.policy="buffers-v1";',
    'p.compiler="'+pins.clspv.checkout+'";','p.source='+bytes(source)+';'];
  if(options)lines.push('p.options='+bytes(options)+';');
  if(relaxed)lines.push('p.features={"relaxed-fp32-v1"};');
  for(const {local,wgsl} of shaders)
    lines.push('p.variants.push_back({{'+local+'},'+bytes(wgsl)+'});');
  for(const e of entries){
    lines.push('{ Entry e{};','e.name='+bytes(e.name)+'; e.wgslName='+bytes(e.wgslName??e.name)+';',
      'e.local=p.variants.back().local; e.builtins={"global_invocation_id"};',
      'e.automatic=BufferContract{'+[e.uniform?.bytes??0,e.requiredLocal?.[0]??0,e.recordBytes?'Capacity::packed_triples':'Capacity::full_dispatch_u32',
        relaxed?'{'+e.args.map(a=>'Element::'+a.type)+'}':'{}',
        '{'+(e.outputs??[]).slice().sort((a,b)=>a-b)+'}',...(e.recordBytes?['0',String(e.recordBytes)]:e.recordSlots?[String(e.recordSlots)]:[])]+'};');
    if(attributes)lines.push('e.automatic->attributes='+bytes(attributes.get(e.name))+';');
    if(options)for(const m of e.argumentInfo)
      lines.push('e.automatic->argumentInfo.push_back({'+[bytes(m.name),bytes(m.typeName),m.sourceOffset,m.pointeeConst].join(',')+'});');
    for(const a of e.args)lines.push('e.args.push_back({'+[a.ordinal,0,a.binding,
      a.kind==='pod'?'Kind::pod_ubo':'Kind::storage','Access::'+a.access,a.offset??0,a.copyBytes??0,a.alignment]+'});');
    lines.push('p.entries.push_back(std::move(e)); }');
  }
  return lines.concat('return p;','}','}','').join('\n');
}

function compileIn(dir,bytesIn,locals,mode,sdk,numerics,proof,options) {
  const relaxed=numerics==='relaxed-fp32-v1';
  const tools=pinnedTools('clspv','spirvTools','naga');
  tools.clang=fs.realpathSync(process.env.A0_CLANG??path.resolve(path.dirname(tools.clspv),'../third_party/llvm/bin/clang'));
  const header=path.resolve(path.dirname(tools.clang),'../lib/clang/24/include/opencl-c-base.h');
  check(fileHash(tools.clang)===clangHash&&fileHash(header)===headerHash,'E_CLANG_PIN','input');
  tools.inspect=path.join(root,'tools/a0/clwgpu-inspect');
  if(proof?.pass==='triples-v0'||proof?.pass==='private-graph-v1')tools.records=path.join(root,'tools/distance/inspect');
  else if(proof?.records)tools.records=path.join(root,'tools/records/inspect');
  else if(proof&&!proof.elementary)tools.pixel=path.join(root,'tools/pixel/inspect');
  const toolchain={clangHash,headerHash,clspv:pins.clspv,spirvTools:pins.spirvTools,naga:pins.naga,
    inspector:fileHash(tools.inspect),rules:sha256(JSON.stringify(sdk.installed)),sdk:sdk.key};
  const commands=[];
  let ignored=0;
  function run(tool,...args){
    const r=spawnSync(tools[tool],args,{cwd:dir,timeout:30000,maxBuffer:16*1024*1024,
      env:{LC_ALL:'C',HOME:dir,TMPDIR:dir,PATH:'/usr/bin:/bin'},encoding:'utf8'});
    commands.push({tool,args,status:r.status});
    const warnings=relaxed&&tool==='naga'&&args.length===2&&r.stderr?
      r.stderr.trimEnd().split('\n'):[];
    const known=warnings.length&&warnings.every(s=>/^\[[^\]]+ WARN +naga::front::spv\] Unknown decoration NoContraction$/.test(s));
    ignored=known?warnings.length:0;
    const advisory=proof?.records&&tool==='clspv'&&proof.advisory(r.stderr);
    if(advisory)commands.at(-1).warnings=r.stderr;
    check(r.status===0&&(!r.stderr||known||advisory),'E_'+(tool==='inspect'?'WGSL_LAYOUT':tool.toUpperCase().replaceAll('-','_')),
      'tool',{tool,status:r.status,reason:r.error?.code??(r.stderr?'diagnostic':'failed')});
    return r.stdout;
  }
  const write=(file,data)=>fs.writeFileSync(path.join(dir,file),data);
  const read=file=>fs.readFileSync(path.join(dir,file));
  const validate=file=>run('spirv-val','--target-env','vulkan1.0',file);
  const flags=['-cl-std=CL1.2','-pod-ubo','-cl-kernel-arg-info'];
  write('input.cl',bytesIn);
  if(proof?.records){
    const {entry,shader,commands:unused,...report}=proof.records({run,write,read,validate,flags,locals,relaxed,warnings:()=>ignored});
    const source={sha256:sha256(bytesIn),byteLength:bytesIn.length,options:'',optionsSha256:sha256(''),dependencies:[]};
    const key=sha256(JSON.stringify({schemaVersion,runtimeABI,policy,numerics,mode,source,toolchain,flags,locals,report}));
    const factory='auto_'+key;
    write('program.json',json({key,schemaVersion,runtimeABI,policy,numerics,mode,source,flags,toolchain,locals,
      passes:[proof.pass??'records-v0'],entries:[entry],commands,...report}));
    write('clwebgpu_'+factory+'.hpp',registry(factory,bytesIn,[entry],[{local:locals[0],wgsl:shader}],true));
    write('factories.txt',factory+'\n');
    return key;
  }
  const ast=JSON.parse(run('clang','-target','spir','-x','cl','-cl-std=CL1.2',
    '-Werror','-Xclang','-ast-dump=json','-fsyntax-only','input.cl'));
  const front=readFrontend(ast,relaxed,proof?.sourceLoop);
  // The automatic frontend admits at most one unexpanded source attribute.
  // Keep its Clang byte range, never infer an attribute from a target variant.
  const attributes=new Map(front.map(({name,requiredLocal})=>{
    const fn=ast.inner.find(n=>n.name===name&&!n.isImplicit&&!n.loc?.includedFrom);
    const attr=fn.inner.find(n=>n.kind==='ReqdWorkGroupSizeAttr');
    if(!attr)return [name,''];
    const {begin,end}=attr.range;
    const after=end.offset+end.tokLen;
    check(requiredLocal&&Number.isInteger(begin.offset)&&begin.offset>=0&&begin.offset<after&&
      Number.isInteger(after)&&after<=bytesIn.length,'E_LOCAL_SIZE','frontend');
    return [name,bytesIn.subarray(begin.offset,after).toString().replaceAll(/[\r\n]/g,'').trim()];
  }));
  if(proof?.elementary)flags.push('--use-native-builtins=sin,cos,pow,native_sqrt');
  else if(proof)check(front.length===1&&front[0].loop,'E_LOOP','frontend');
  const guarded=relaxed&&front.some(e=>e.guard!==null||e.selection);
  const choice=front[0].selection;
  check(!guarded||front.length===1,'E_GUARD','frontend');
  write('frontend.json',json(front));
  run('clspv',...flags,'input.cl','-o','raw.spv');
  validate('raw.spv');
  run('clspv-reflection','--target-env','vulkan1.0','-o','reflection.csv','raw.spv');
  let input='raw.spv';
  if(choice){
    input='split.spv';
    write(input,splitLoads(read('raw.spv'),choice));
    validate(input);
  }
  const info=reflect(read(input),front,relaxed,proof?.loopProof);
  // The Clang declaration and pre-strip reflection must already agree on
  // name, type, address space and qualifiers. Payloads are opt-in only.
  if(options)for(const e of info.entries){
    const fn=ast.inner.find(n=>n.name===e.name&&!n.isImplicit&&!n.loc?.includedFrom);
    const params=fn.inner.filter(n=>n.kind==='ParmVarDecl');
    check(params.length===e.args.length,'E_ARGUMENT_INFO','frontend');
    e.argumentInfo=e.args.map((a,i)=>{
      const {name,loc}=params[i];
      check(i===a.ordinal&&a.name===name&&Number.isSafeInteger(loc.offset)&&loc.offset>=0&&
        loc.tokLen===Buffer.byteLength(name)&&bytesIn.subarray(loc.offset,loc.offset+loc.tokLen).equals(Buffer.from(name)),
        'E_ARGUMENT_INFO','frontend',{entry:e.name,ordinal:i});
      return {name,typeName:spelling[a.type]+(a.kind==='buffer'?'*':''),sourceOffset:loc.offset,pointeeConst:a.constant};
    });
  }
  write('reflection.json',json(info));
  check(!info.required||equal(locals,[info.required]),'E_LOCAL_SIZE','specialization',{required:info.required});
  const opt=['--target-env=vulkan1.0','--preserve-bindings','--validate-after-all'];
  run('spirv-opt',...opt,'--strip-nonsemantic',input,'-o','stripped.spv');
  validate('stripped.spv');
  const shaders=[],table=[];
  for(const local of locals){
    const prefix='x'+local[0];
    const frozen=prefix+'.frozen.spv',spv=prefix+'.spv',file=prefix+'.wgsl';
    if(info.required)write(frozen,read('stripped.spv'));
    else run('spirv-opt',...opt,'--set-spec-const-default-value',info.ids.map((id,i)=>id+':'+local[i]).join(' '),
      '--freeze-spec-const','--fold-spec-const-op-composite','stripped.spv','-o',frozen);
    validate(frozen);
    const {result,removed}=normalize(read(frozen),info,local,proof?.loopProof);
    write(spv,result);validate(spv);
    run('naga',spv,file);
    check(ignored===info.noContraction,'E_FP_CONTRACT','wgsl');
    const ignoredNoContraction=ignored;
    run('naga','--capabilities','none',file);
    const signs=info.operations.negatedAddends;
    check(!signs||(!guarded&&!proof),'E_FP_OPERATION','spirv');
    const inspected=JSON.parse(run('inspect',file,...(proof?.elementary?['elementary']:signs?['signed-addends']:choice?['choice',JSON.stringify({...choice,pairs:choice.pairs.map(pair=>pair.map(i=>info.entries[0].args[i].binding))})]:guarded?[front[0].conditionalLoad?'conditional':'guard']:[])));
    // Naga disambiguates identifiers ending in digits. Only accept a
    // one-to-one suffix on a single entry, invariant across variants.
    const sole=info.entries[0];
    if(!table.length&&info.entries.length===1&&inspected.length===1&&
      /[0-9]$/.test(sole.name)&&inspected[0].entryPoint===sole.name+'_')sole.wgslName=sole.name+'_';
    reconcile(info.entries,local,inspected);
    if(signs)for(const e of info.entries){
      const row=inspected.find(v=>v.entryPoint===(e.wgslName??e.name));
      check(equal(row.negatedAddends,signs.filter(([name])=>name===e.name).map(([,origin])=>origin)),
        'E_FP_CONTRACT','wgsl',{entry:e.name});
    }
    check(equal(inspected.flatMap(e=>e.bitPatterns??[]),front.filter(e=>e.bitPattern).map(e=>e.bitPattern)),
      'E_BIT_PATTERN','wgsl');
    if(proof?.elementary)proof.verifyOutput(info.entries,inspected);
    else if(proof){
      const {width,bound}=front[0].loop;
      run('pixel',file,String(bound),String(width));
    }
    write(prefix+'.layout.json',json(inspected));
    const wgsl=read(file);
    table.push({local,ignoredNoContraction,frozenSha256:sha256(read(frozen)),spirvSha256:sha256(result),
      wgslSha256:sha256(wgsl),removedAligned:removed,mode:info.required?'required':'specialized'});
    shaders.push({local,wgsl});
  }
  const source={sha256:sha256(bytesIn),byteLength:bytesIn.length,options,optionsSha256:sha256(options),dependencies:[]};
  const inputs={schemaVersion,runtimeABI,policy,numerics,mode,source,flags,passes:proof?[...passes,proof.elementary?'elementary-v0':'pixel-loop-v0']:choice?[...passes,'split-loads/1']:passes,locals,toolchain};
  const key=sha256(JSON.stringify(inputs));
  const factory='auto_'+key;
  const entries=info.entries.map(({id,name,args,...other})=>({
    name,attributes:attributes.get(name),entryPoint:other.wgslName??name,...other,rank:1,zeroOffset:true,arguments:args,builtins:['global_invocation_id'],
    staticWorkgroupBytes:0,requiredFeatures:[],aliasPolicy:'distinct-buffers',numericPolicy:numerics??'integer-defined-v1',
    expressions:args.filter(a=>a.kind==='buffer').map(a=>({ordinal:a.ordinal,op:'mulChecked',
      a:{op:'global',axis:0},b:{op:'constant',value:a.stride}})),
    variants:table.map((v,shader)=>({local:v.local,shader}))
  }));
  write('program.json',json({...inputs,key,rawSha256:sha256(read('raw.spv')),
    ...(choice?{splitSha256:sha256(read(input))}:{}),reflectionSha256:sha256(read('reflection.json')),variants:table,entries,commands,operations:info.operations,diagnostics:info.noContraction?
      [{code:'W_NO_CONTRACTION',stage:'wgsl',count:info.noContraction}]:[]}));
  write('clwebgpu_'+factory+'.hpp',registry(factory,bytesIn,info.entries,shaders,relaxed,attributes,options));
  write('factories.txt',factory+'\n');
  return key;
}

export function compile({out,file,options,group,mode,sdk,numerics,proof}) {
  check(numerics===undefined||numerics==='relaxed-fp32-v1','E_NUMERICS','input');
  check(options===''||(!proof&&options==='-cl-kernel-arg-info'),'E_OPTIONS','input');
  check(['production','debug','production-lto','debug-lto'].includes(mode),'E_MODE','input');
  const locals=variants(group),source=fs.readFileSync(file);
  checkInput(source);
  const dest=path.resolve(out);
  fs.mkdirSync(path.dirname(dest),{recursive:true});
  const dir=fs.mkdtempSync(dest+'.tmp-');
  try {
    const key=compileIn(dir,source,locals,mode,sdk,numerics,proof,options);
    check(source.equals(fs.readFileSync(file)),'E_CHANGED_SOURCE','output');
    // No trust in cached code. Re-prove on configure, re-use identical files
    // without touching their mtimes, and fail closed on a changed generation.
    if(fs.existsSync(dest)){
      const names=fs.readdirSync(dir).sort();
      check(fs.lstatSync(dest).isDirectory()&&equal(names,fs.readdirSync(dest).sort())&&names.every(f=>{
        const to=path.join(dest,f);
        return fs.lstatSync(to).isFile()&&fileHash(to)===fileHash(path.join(dir,f));
      }),'E_CACHE_INTEGRITY','output',{key});
    }else fs.renameSync(dir,dest);
  } finally {fs.rmSync(dir,{recursive:true,force:true});}
}
