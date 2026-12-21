// External source installation. The gallery still uses its original offline inputs.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {fileHash,pins} from './toolchain.mjs';

export const version='0.4.0-alpha.5';
const stable={
  emcc:'33857101ce8e022ca9c427422154a11c21f03e03439ab2baa1690cbbcc829343',
  'em++':'33857101ce8e022ca9c427422154a11c21f03e03439ab2baa1690cbbcc829343',
  emcmake:'190e8c7cb567753045e36c16e3794b8fed4c387225eb85cd68b68697b9816131'
};

export function checkedInput(file,hash,url) {
  const check=f=>assert.equal(createHash(hash.length===128?'sha512':'sha256')
    .update(fs.readFileSync(f)).digest('hex'),hash,'Unverified input '+path.basename(f));
  if(!fs.existsSync(file)){
    fs.mkdirSync(path.dirname(file),{recursive:true});
    const temp=file+'.'+process.pid;
    try{
      execFileSync('curl',['--disable','--proto','=https','--proto-redir','=https','-fsSL',
        '--max-time','360',url,'-o',temp],{stdio:'inherit'});
      check(temp);
      fs.renameSync(temp,file);
    }finally{fs.rmSync(temp,{force:true});}
  }
  check(file);
  return file;
}

// Verify the non-system Mach-O dependencies as well as each executable.
export function verifyNative(){
  assert.equal(process.platform+'-'+process.arch,pins.platform);
  const libs={
    'libSPIRV-Tools.dylib':'df1a0a3a8733eae75ad0e08c539c85897f7e03801b18a83ce98aedab7144bba9',
    'libSPIRV-Tools-opt.dylib':'84b3f6495d64c655f1208a2b04dd36c98d966d18daa45d82e6c2e3a03e34e272',
    'libzstd.1.dylib':'91b46027de259efcb7c77c3fd1c482304912d501edf360d1364c9f346bc80ad7'
  };
  assert.ok(!Object.keys(process.env).some(k=>k.startsWith('DYLD_')),'Remove dynamic loader overrides');
  const tools={};
  for(const group of ['clspv','spirvTools','naga']){
    for(const [name,hash] of Object.entries(pins[group].sha256)){
      const file=fs.realpathSync(find(name));
      assert.equal(fileHash(file),hash,name);
      tools[name]=file;
      if(group==='spirvTools')for(const lib of ['libSPIRV-Tools.dylib','libSPIRV-Tools-opt.dylib'])
        assert.equal(fileHash(path.resolve(path.dirname(file),'../lib',lib)),libs[lib],lib);
    }
  }
  const zstd=execFileSync('otool',['-L',tools.clspv],{encoding:'utf8'})
    .split('\n').map(l=>l.trim().split(' ')[0]).find(l=>l.endsWith('/libzstd.1.dylib'));
  assert.ok(zstd&&path.isAbsolute(zstd),'Missing pinned zstd load command');
  assert.equal(fileHash(zstd),libs[path.basename(zstd)],'zstd');
  return tools;
}

function find(name){
  const file=process.env.PATH.split(path.delimiter).filter(path.isAbsolute)
    .map(d=>path.join(d,name)).find(f=>fs.existsSync(f));
  assert.ok(file,'Missing binary on PATH: '+name);
  return file;
}

export function sdkInputs(base,headers){
  assert.equal(process.platform+'-'+process.arch,pins.platform);
  const emcc=find('emcc'),emcmake=find('emcmake');
  const upstream=fileHash(emcc)===stable.emcc;
  const bin=upstream?stable:pins.emscripten.sha256;
  for(const [n,h] of Object.entries(bin))assert.equal(fileHash(find(n)),h,n);
  const lib=path.resolve(path.dirname(fs.realpathSync(emcc)),upstream?'.':'../libexec');
  const llvm=path.resolve(lib,upstream?'../bin':'llvm/bin')+'/';
  const compiler=fs.readFileSync(path.join(lib,'emscripten-version.txt'),'utf8').trim();
  assert.equal(compiler,upstream?'7.0.5':pins.emscripten.version);
  verifyNative();
  const dep=(name,hash,url)=>checkedInput(path.join(base,'inputs',name),hash,url);
  const dawn=pins.emscripten.emdawnwebgpu;
  const zip=dep('emdawn.zip',dawn.archiveSHA512,
    'https://github.com/google/dawn/releases/download/'+dawn.version+'/emdawnwebgpu_pkg-'+dawn.version+'.zip');
  const archives=Object.fromEntries(['OpenCL-Headers','OpenCL-CLHPP'].map((name,i)=>{
    const hash=Object.values(headers)[i];
    return [dep(name+'.tar.gz',hash,'https://codeload.github.com/KhronosGroup/'+name+'/tar.gz/refs/tags/v2024.10.24'),hash];
  }));
  return {emcc,emcmake,lib,llvm,compiler,archives,zip,bin};
}
