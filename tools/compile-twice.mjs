// Only the reviewed guarded float input/output and uint count ABI.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {sha256,fileHash,pinnedTools} from './toolchain.mjs';
import {checkRawSpecialization,normalizeFrozenSpirv} from './spirv-ubo-normalize.mjs';

export const hashes=Object.freeze({
  'twice.cl':'a123e4a6a2b654e351ae726bea76120259f880d46a6a492b94ba467e99f7f894',
  'raw.spv':'8c27b963479bda2359e38cce0c1aa24b38be85427815bbbe1ea21912fadec826',
  'twice.csv':'54e5d45b2638e28a7a9a87f92cf34b3d1b0dcd155da2977a63ae997ce765ab3d',
  'frozen.spv':'7cc5d47b44b4e890668e276388c15d8eb60594606982794b4180fa42621b0134',
  'normalized.spv':'fbf6f292e24135a5b7fe0c9f315d464fae616605a8542330f03738142c0e0283',
  'twice.wgsl':'d9489d71f8bac5e7c044ce82081380ff2354a809d096083c659992056189fff5'
});

export function reflectTwice(csv) {
  assert.equal(sha256(csv),hashes['twice.csv'],'Unreviewed twice reflection');
  const rows=csv.trimEnd().split('\n').map(line=>line.split(','));
  const kernel=rows[0][1];
  const args=rows.slice(1,4).map(r=>({name:r[3],ordinal:+r[5],group:+r[7],binding:+r[9],
    offset:+r[11],kind:r[13],...(r[15]?{size:+r[15]}:{})}));
  const ids=rows.slice(4).map(r=>+r[3]);
  return {kernel,args,ids,dimensions:1};
}

export function compileTwice(out,source) {
  assert.equal(sha256(source),hashes['twice.cl'],'Unapproved twice source');
  const tools=pinnedTools('clspv','spirvTools','naga');
  const file=f=>path.join(out,f);
  const read=f=>fs.readFileSync(file(f),'utf8');
  const commands=[];
  function run(tool,...args) {
    const {status,stdout,stderr}=spawnSync(tools[tool],args,{cwd:out,encoding:'utf8',timeout:60000});
    commands.push({tool,args,status,stdout,stderr});
    fs.writeFileSync(file('commands.json'),JSON.stringify(commands,null,2)+'\n');
    assert.equal(status,0,tool+': '+stderr);
    if(stderr)process.stderr.write(stderr);
  }
  function verify(f) {assert.equal(fileHash(file(f)),hashes[f],f);}
  function validate(f) {
    verify(f);
    run('spirv-val','--target-env','vulkan1.0',f);
  }
  fs.writeFileSync(file('twice.cl'),source);
  run('clspv','-cl-std=CL1.2','-pod-ubo','twice.cl','-o','raw.spv');
  validate('raw.spv');
  run('clspv-reflection','--target-env','vulkan1.0','-o','twice.csv','raw.spv');
  const entry=reflectTwice(read('twice.csv'));
  run('spirv-dis','raw.spv','-o','raw.spvasm');
  const spec=checkRawSpecialization(read('raw.spvasm'));
  assert.deepEqual(entry.ids,spec.specialization_ids);
  run('spirv-opt','--target-env=vulkan1.0','--preserve-bindings','--strip-nonsemantic',
    '--freeze-spec-const','--fold-spec-const-op-composite','--validate-after-all','raw.spv','-o','frozen.spv');
  validate('frozen.spv');
  run('spirv-dis','frozen.spv','-o','frozen.spvasm');
  const {assembly,details}=normalizeFrozenSpirv(read('frozen.spvasm'));
  assert.equal(details.no_contraction_decorations_preserved,1);
  assert.deepEqual(details.local_size,spec.local_size);
  fs.writeFileSync(file('normalized.spvasm'),assembly);
  run('spirv-as','--target-env','vulkan1.0','normalized.spvasm','-o','normalized.spv');
  validate('normalized.spv');
  run('naga','normalized.spv','twice.wgsl');
  verify('twice.wgsl');
  run('naga','--capabilities','none','twice.wgsl');
  verify('twice.cl');
  return {hashes,details,entries:[{...entry,local:spec.local_size}],shader:read('twice.wgsl')};
}
