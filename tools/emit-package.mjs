import fs from 'node:fs';
import path from 'node:path';
import {pins} from './toolchain.mjs';
const quote=JSON.stringify;

// Reflection supplies ordinals and binding locations. Only the audited source
// identity determines access, matrix roles and the allowed memory layout.
export function emitPackage(out, name, source, options, shader, entries) {
  const initializers = entries.map(({kernel,wgslName=kernel,local,group,args,dimensions,roles,tiles,builtins,raster,fixedElements}) => {
    const fields = args.map(a => {
      const storage = a.kind === 'buffer';
      const kind = storage ? 'storage' : a.kind==='host_only' ? 'host_only' : 'pod_ubo';
      const access = !storage ? 'uniform' : fixedElements ? a.access : name==='lorenz' ? 'read_write' :
        ['input','A','B'].includes(a.name) ? 'read' : 'write';
      const alignment = a.size===16 || ['posArray','colorArray'].includes(a.name) ? 16 : 4;
      return '{' + [a.ordinal, a.group ?? group, a.binding, 'Kind::' + kind,
        'Access::' + access, a.offset, a.size ?? 0, alignment,...(a.fixedWords ? ['{'+a.fixedWords+'}'] : [])].join(',') + '}';
    });
    const shape = roles ? 'MatrixLayout{' + roles.map(n=>args.find(a=>a.name===n).ordinal) + ',' + !!tiles + '}' : '{}';
    const inputs = (builtins ?? ['global_invocation_id']).map(n=>quote(n));
    const extent = fixedElements ? [0,'{}',fixedElements] : raster ? [0,'Size{'+raster+'}'] :
      name==='lorenz' ? [128**3] : [];
    return '{' + [quote(kernel),quote(wgslName),'{'+local+'}','{'+fields+'}','{'+inputs+'}',
      dimensions,shape,'{'+(tiles??[])+'}',...extent].join(',') + '}';
  });
  const init = [quote(source),quote(options),quote(shader),1,quote(pins.clspv.checkout),'{}','{'+initializers+'}'];
  const inc = (name==='hello' ? 'package' : name)+'.inc';
  const file = path.join(out,inc);
  const contents = '{' + init.join(',\n') + '}\n';
  if (!fs.existsSync(file) || fs.readFileSync(file,'utf8') !== contents) fs.writeFileSync(file,contents);
  const header=path.join(out,'clwebgpu_'+name+'.hpp');
  const wrapper=`#pragma once
#include "opencl.hpp"
namespace clwebgpu {
inline Package make_${name}() {
    return
#include "${inc}"
    ;
}
}
`;
  if (!fs.existsSync(header) || fs.readFileSync(header,'utf8')!==wrapper) fs.writeFileSync(header,wrapper);
}
