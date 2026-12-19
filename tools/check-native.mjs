// macOS arm64. Never print embedded strings from tool binaries.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {fileHash} from './toolchain.mjs';
import {verifyNative} from './sdk-inputs.mjs';

const paths=verifyNative();
const entries=Object.entries(paths);
const report={};
const command=(cmd,...args)=>execFileSync(cmd,args,{encoding:'utf8'}).trim();
for(const [name,file] of entries){
  const loads=command('otool','-l',file);
  const arch=command('lipo','-archs',file);
  assert.equal(arch,'arm64',name);
  const rpaths=Array.from(loads.matchAll(/cmd LC_RPATH\s+cmdsize \d+\s+path (\S+)/g),m=>m[1]);
  assert.ok(rpaths.every(p=>p==='@loader_path/../lib'),name);
  const libraries=Array.from(loads.matchAll(/cmd LC_(?:LOAD|LOAD_WEAK|REEXPORT)_DYLIB\s+cmdsize \d+\s+name (\S+)/g),m=>m[1]);
  for(const library of libraries){
    if(library.startsWith('/usr/lib/'))continue;
    const leaf=path.basename(library);
    let target;
    if(path.isAbsolute(library)&&leaf==='libzstd.1.dylib')target=library;
    else{
      assert.ok(/^@rpath\/libSPIRV-Tools(-opt)?\.dylib$/.test(library)&&rpaths.length===1,name);
      target=path.resolve(path.dirname(file),'../lib',leaf);
    }
    if(!paths[leaf]){
      paths[leaf]=fs.realpathSync(target);
      entries.push([leaf,paths[leaf]]);
    }
    assert.equal(fs.realpathSync(target),paths[leaf]);
  }
  const bytes=fs.readFileSync(file).toString('latin1');
  const markers=['Users','Volumes','private/tmp','private/var','Applications','opt/homebrew/Cellar'];
  const references=Object.fromEntries(markers.map(k=>[k,bytes.split('/'+k+'/').length-1]));
  report[name]={sha256:fileHash(file),arch,libraries,rpaths,references,
    minimum:loads.match(/\bminos (\S+)/)?.[1],sdk:loads.match(/\bsdk (\S+)/)?.[1]};
  assert.ok(libraries.length&&report[name].minimum);
}
assert.equal(Object.keys(report).length,10);
console.log(JSON.stringify(report,null,2));
