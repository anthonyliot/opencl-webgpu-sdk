// Offline gallery assembly or independent installation from verified SDK inputs.
import {sdkInputs,version} from './sdk-inputs.mjs';
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {root,pinnedTools,pins,fileHash,sha256} from './toolchain.mjs';

assert(process.argv.length===4&&process.argv[2]==='--sdk','Usage: node tools/install-port.mjs --sdk DEST');
const release=true,base=path.resolve(process.argv[3]),batch=false;
process.chdir(root);
assert(!fs.existsSync(base+'/sdk')&&!fs.existsSync(base+'/archive'),'Use a fresh SDK destination');
const sdk=path.join(base,'sdk');
const env={...process.env,EM_CACHE:path.join(base,'cache'),EM_PORTS:path.join(base,'ports')};
assert.ok(!env.EMCC_LOCAL_PORTS,'Do not override the pinned upstream port');
const headers={
  'build/runtime/OpenCL-Headers-v2024.10.24.tar.gz':'159f2a550592bae49859fee83d372acd152328fdf95c0dcd8b9409f8fad5db93',
  'build/5d/clhpp.tar.gz':'51aebe848514b3bc74101036e111f8ee98703649eec7035944831dc6e05cec14'
};
const kit=release?sdkInputs(base,headers):null;
const {emcc,emcmake}=kit??pinnedTools('emscripten');
const lib=kit?.lib??path.resolve(path.dirname(fs.realpathSync(emcc)),'../libexec');
const dawn=pins.emscripten.emdawnwebgpu;
const driver={'emcc.py':pins.emscripten.driverSHA256,'tools/ports/emdawnwebgpu.py':dawn.recipeSHA256,
  'tools/ports/__init__.py':'9de0aba48ecbda910eee377e0e92d0d6baa3a24534e042daca2b2bbb3b6886d4'};
for(const [file,hash] of Object.entries(driver)) assert.equal(fileHash(path.join(lib,file)),hash,file);
const zip=kit?.zip??'build/emdawn/ports/emdawnwebgpu.'+dawn.version.split('.').at(-1)+'.zip';
assert.equal(createHash('sha512').update(fs.readFileSync(zip)).digest('hex'),dawn.archiveSHA512);
const run=(cmd,...args)=>{
  console.log(cmd,...args);
  execFileSync(cmd,args,{env,stdio:'inherit',timeout:cmd==='cargo'?600000:180000});
};
const installed={};
const copy=(file,to)=>{
  const dest=path.join(sdk,to);
  installed[to]=fileHash(file);
  fs.mkdirSync(path.dirname(dest),{recursive:true});
  if(!fs.existsSync(dest)||fileHash(dest)!==fileHash(file))fs.copyFileSync(file,dest);
};
const upstream=path.join(env.EM_PORTS,'emdawnwebgpu');
fs.mkdirSync(upstream,{recursive:true});
run('unzip','-oq',zip,'-d',upstream);
fs.writeFileSync(path.join(upstream,'.emscripten_url'),
  'https://github.com/google/dawn/releases/download/'+dawn.version+'/emdawnwebgpu_pkg-'+dawn.version+'.zip\n');
const pkg=path.join(upstream,'emdawnwebgpu_pkg');
assert.equal(fileHash(path.join(pkg,'emdawnwebgpu.port.py')),
  'e7b10f47f448d48b7bbecd5968d970cab16daff8847936c3b0dbb766c9d66719');
for(const [file,digest] of Object.entries(kit?.archives??headers)){
  assert.equal(fileHash(file),digest,file);
  run('tar','-xzf',file,'-C',base);
}
const c=base+'/OpenCL-Headers-2024.10.24',cpp=base+'/OpenCL-CLHPP-2024.10.24';
for(const file of fs.readdirSync(c+'/CL')) copy(c+'/CL/'+file,'include/CL/'+file);
copy(cpp+'/include/CL/opencl.hpp','include/CL/opencl.hpp');
copy(c+'/LICENSE','licenses/OpenCL-Headers.txt');
copy(cpp+'/LICENSE.txt','licenses/CLHPP.txt');
copy(lib+'/LICENSE','licenses/Emscripten.txt');
copy(lib+'/system/lib/libc/musl/COPYRIGHT','licenses/musl.txt');
for(const name of ['libcxx','libcxxabi','compiler-rt','libunwind'])
  copy(lib+'/system/lib/'+name+'/LICENSE.TXT','licenses/'+name+'.txt');
copy(pkg+'/webgpu_cpp/LICENSE','licenses/Dawn.txt');
copy(pkg+'/webgpu/src/LICENSE','licenses/Emdawn.txt');
fs.writeFileSync(sdk+'/licenses/WebGPU.txt',fs.readFileSync(pkg+'/webgpu/include/webgpu/webgpu.h','utf8').split('#ifndef')[0]);
const source=['emscripten/port/CMakeLists.txt','emscripten/port/opencl-webgpu.py',
  'emscripten/runtime/backend.cpp','emscripten/runtime/trace.cpp',
  ...fs.readdirSync('runtime').filter(f=>/\.(cpp|hpp)$/.test(f)).sort().map(f=>'runtime/'+f)];
for(const name of ['abi','planning','core','opencl','byte-transfer'])copy('runtime/'+name+'.hpp','private/'+name+'.hpp');
const inputs=Object.fromEntries(source.map(f=>[f,fileHash(f)]));
const variantInputs=batch?{queue:'event-free-v1'}:release?{version,launchers:kit.bin,compilerVersion:kit.compiler}:{};
const key=sha256(JSON.stringify({inputs,headers,driver,compiler:pins.emscripten,...variantInputs}));
const archives={};
for(const variant of ['production','debug','production-lto','debug-lto']) {
  const debug=variant.startsWith('debug'),lto=variant.endsWith('-lto');
  const location='lib/wasm32/'+variant+'/'+key;
  const folder=path.join(base,'archive',variant,key);
  run(emcmake,'cmake','-S','emscripten/port','-B',folder,'-G','Ninja','-DHEADERS='+sdk+'/include',
    '-DVARIANT='+location,'-DCLWEBGPU_BATCH='+(batch?'ON':'OFF'),'-DTRACE='+(debug?'ON':'OFF'),'-DLTO='+(lto?'ON':'OFF'),
    ...(release?['-DCMAKE_CXX_FLAGS=-ffile-prefix-map='+root+'=src/ -ffile-prefix-map='+base+'=work -ffile-prefix-map='+lib+'=emscripten']:[]),
    '-DCMAKE_INSTALL_PREFIX='+sdk,'-DCMAKE_EXPORT_COMPILE_COMMANDS=ON');
  run('cmake','--build',folder,'--verbose');
  run('cmake','--install',folder);
  const file=location+'/libOpenCL.a',archive=path.join(sdk,file);
  const llvm=kit?.llvm??lib+'/llvm/bin/';
  const members=execFileSync(llvm+'llvm-ar',['t',archive],{encoding:'utf8'}).trim().split('\n');
  assert.deepEqual(members.map(m=>m.replace(/\.cpp\.o$/,'')).sort(),
    ['abi','backend','core','opencl','planning',...(debug?['trace']:[])]);
  for(const name of members) {
    const bytes=execFileSync(llvm+'llvm-ar',['p',archive,name],{maxBuffer:32*1024*1024});
    assert.equal(bytes.subarray(0,4).toString('hex'),lto?'4243c0de':'0061736d',name);
    assert.ok(!bytes.includes('@compute'));
  }
  const symbols=execFileSync(llvm+'llvm-nm',['-C','--defined-only',archive],{encoding:'utf8',maxBuffer:16*1024*1024});
  assert.match(symbols,/ T clBuildProgram\b/);
  assert.match(symbols,/ T clwebgpu::install\(/);
  assert.doesNotMatch(symbols,/ T (?:__original_)?main\b/);
  assert.equal(symbols.includes('clwebgpu::trace::emit('),debug);
  fs.writeFileSync(folder+'/symbols.txt',symbols);
  archives[variant]={file,sha256:fileHash(archive),members,lto,debug};
}
copy('emscripten/port/opencl-webgpu.py','ports/opencl-webgpu.py');
copy('cmake/OpenCLConfig.cmake','lib/cmake/OpenCL/OpenCLConfig.cmake');
copy('emscripten/port/lifecycle.hpp','private/lifecycle.hpp');
copy('emscripten/port/lifecycle.h','include/opencl-webgpu/lifecycle.h');
copy('emscripten/port/registry.cpp.in','private/registry.cpp.in');
copy('emscripten/runtime/trace.mjs','tools/trace.mjs');
const minimal=['toolchain','compile-twice','spirv-ubo-normalize','emit-package','port-aot'];
for(const script of minimal)
  copy('tools/'+script+'.mjs','tools/'+script+'.mjs');
copy('tools/toolchain.json','tools/toolchain.json');
assert(path.isAbsolute(process.env.CARGO_TARGET_DIR??''),'Set an absolute CARGO_TARGET_DIR');
assert.match(execFileSync('rustc',['-V'],{encoding:'utf8'}),/^rustc 1\.95\.0 /);
const automatic=true;
{
  assert(!env.RUSTFLAGS&&!env.CARGO_ENCODED_RUSTFLAGS,'Remove Rust flag overrides');
  const cargo=path.resolve(env.CARGO_HOME||path.join(env.HOME,'.cargo'));
  env.CARGO_ENCODED_RUSTFLAGS=[[cargo,'registry-root'],[env.CARGO_TARGET_DIR,'target'],[root,'src/']].map(([f,to])=>'--remap-path-prefix='+f+'='+to).join('\x1f');
  run('cargo','build','--locked','--release','--manifest-path','tools/a0/inspect/Cargo.toml');
  copy(path.resolve(process.env.CARGO_TARGET_DIR,'release/clwgpu-inspect'),'tools/a0/clwgpu-inspect');
  for(const f of ['frontend.mjs','spirv.mjs','compile.mjs','inspect/Cargo.lock','inspect/Cargo.toml','inspect/src/main.rs'])
    copy('tools/a0/'+f,'tools/a0/'+f);
}
if(release){
  copy('tools/sdk-inputs.mjs','tools/sdk-inputs.mjs');
  copy(fs.existsSync('docs/release/LICENSE')?'docs/release/LICENSE':'LICENSE','licenses/OpenCL-WebGPU.txt');
  copy('docs/SDK_DEPENDENCIES.json','licenses/SDK_DEPENDENCIES.json');
  copy('docs/SDK_NOTICES.md','licenses/SDK_NOTICES.md');
}
installed['licenses/WebGPU.txt']=fileHash(sdk+'/licenses/WebGPU.txt');
fs.writeFileSync(sdk+'/sdk.json',JSON.stringify({key,driver,inputs,headers,archives,installed,...variantInputs,...(automatic?{policies:['buffers-v1']}:{}),...(release?{profiles:['twice_v1']}:{} )},null,2)+'\n');
console.log('Verified external port',sdk,key);
