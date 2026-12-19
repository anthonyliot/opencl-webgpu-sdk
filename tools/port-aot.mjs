// Installed native compiler entry point. Never pass unreviewed options to clspv.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {root,sha256,fileHash} from './toolchain.mjs';
import {compileTwice} from './compile-twice.mjs';
import {emitPackage} from './emit-package.mjs';

const [out,name,file,options,group]=process.argv.slice(2);
assert.equal(process.argv.length,7);
if(!name.startsWith('buffers-v1:'))assert.equal(options,'','Unsupported build options');

const sdk=JSON.parse(fs.readFileSync(path.join(root,'sdk.json')));
for(const [input,digest] of Object.entries(sdk.installed))
  assert.equal(fileHash(path.join(root,input)),digest,'SDK input changed: '+input);
if(name.startsWith('buffers-v1:')){
  if(!sdk.policies?.includes('buffers-v1'))throw Error('E_POLICY SDK lacks buffers-v1');
  const {compile}=await import('./a0/compile.mjs');
  try {
    const [mode,...numeric]=name.slice(11).split(':');
    const proof=undefined;
    assert(numeric.length<=1,'Unavailable compiler policy');
    compile({out,file,options,group,mode,sdk,proof,numerics:numeric.length?numeric.join(':'):undefined});
  } catch(error) {
    const issue=error.diagnostic??{code:'E_TOOLCHAIN',stage:'driver',reason:error.code??'unexpected failure'};
    console.error(JSON.stringify({schemaVersion:1,policy:'buffers-v1',diagnostics:[issue]}));
    process.exitCode=1;
  }
  process.exit(process.exitCode??0);
}
// Use exactly the existing reviewed transformation, source and options gates.
function factories(names) {
  fs.writeFileSync(path.join(out,'factories.txt'),names.join('\n')+'\n');
}
if(sdk.profiles){
  assert.ok(sdk.profiles.includes(name),'Profile unavailable in this SDK');
  const {verifyNative}=await import('./sdk-inputs.mjs');
  verifyNative();
}
assert.equal(name,'twice_v1');
assert.equal(group,'1;1;1','Unsupported workgroup');
const bytes=fs.readFileSync(file);
fs.mkdirSync(out,{recursive:true});
const {shader,...metadata}=compileTwice(out,bytes);
emitPackage(out,name,bytes.toString(),options,shader,metadata.entries);
factories([name]);
fs.writeFileSync(path.join(out,'program.json'),JSON.stringify({name,options,...metadata},null,2)+'\n');
