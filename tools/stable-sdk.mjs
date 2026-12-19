// Pristine macOS arm64 build from the official emsdk 7.0.5 release map.
// Use the system Node and generate a local EM_CONFIG without modifying the SDK.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {execFileSync} from 'node:child_process';
import {checkedInput} from './sdk-inputs.mjs';

assert.equal(process.platform+'-'+process.arch,'darwin-arm64');
assert.ok(process.argv.length===3,'Usage: node tools/stable-sdk.mjs DEST');
const dir=path.resolve(process.argv[2]);
assert.ok(!fs.existsSync(path.join(dir,'install')),'Use an empty destination');
const release='0c579737e35d4ae5609d3984dbda51ac113f7dff';
const file=checkedInput(path.join(dir,'stable.tar.xz'),'a62346f3b926c82133d6ffea9c82b79532e6ba26de3c3a99bc61dbeb74e3dbbc',
  'https://storage.googleapis.com/webassembly/emscripten-releases-builds/mac/'+release+'/wasm-binaries-arm64.tar.xz');
execFileSync('tar',['-xf',file,'-C',dir]);
const config={LLVM_ROOT:dir+'/install/bin',BINARYEN_ROOT:dir+'/install',NODE_JS:process.execPath};
fs.writeFileSync(dir+'/emscripten.conf',Object.entries(config).map(([k,v])=>k+' = '+JSON.stringify(v)).join('\n')+'\n',{flag:'wx'});
console.log('Set EM_CONFIG to',dir+'/emscripten.conf','and prepend to PATH:',dir+'/install/emscripten');
