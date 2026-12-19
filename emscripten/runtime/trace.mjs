// Included only by the trace-enabled page. Also used directly by Node tests.
const categories = ['COMPILER','API','WEBGPU','ASYNC','ERROR'];
const errors = new Map([
  [-1,'No matching hardware device'], [-5,'Check the GPU wait and device status'],
  [-11,'Check exact AOT source, ABI and build log'], [-30,'Check sizes, offsets and flags'],
  [-34,'Use objects from the same context'], [-36,'Check queue lifetime'],
  [-37,'Check the host pointer and COPY_HOST_PTR'], [-38,'Check the buffer handle and lifetime'],
  [-43,'Use empty options for the registered package'], [-45,'Build the program successfully first'],
  [-46,'Entry absent from the package'], [-49,'Check the reflected argument ordinal'],
  [-50,'Missing argument value'], [-51,'Check argument byte size against reflection'],
  [-52,'Set every kernel argument'], [-53,'Match the registered work dimension'], [-54,'Match the frozen local size'],
  [-56,'Use zero offset'], [-57,'Check the event count, list and context'],
  [-59,'Operation unsupported or invalid in the current state'], [-61,'Check aligned allocation size'],
  [-63,'Check global extent, device limits and buffer lengths'],
]);

export function formatTrace(r) {
  const ids = [r.call && 'call=' + r.call, r.command && 'cmd=' + r.command].filter(Boolean).join(' ');
  return ['[' + r.category + ']', ids, r.action, r.name, JSON.stringify(r.args), r.message, r.stack]
    .filter(Boolean).join(' ');
}

// Emscripten's current get_callstack returns a mixed browser stack. The
// legacy C-only flag is a no-op. Keep named Wasm frames when available.
export function selectFrames(text, mode) {
  if (mode === 'none') return '';
  return text.split('\n').filter(line => {
    const wasm = /wasm-function|\.wasm\b|\[wasm code\]|wasm:\/\//i.test(line);
    return mode === 'both' || (mode === 'c' ? wasm : !wasm);
  }).map(line => line.replace(/(?:https?|file):\/\/[^\s)]+/g, '<location>')
    .replace(/[?#][^\s)]*/g, '')).join('\n');
}

export function createTrace({categories: selected = categories, level = 1, stacks = 'none',
                             grab = false, print = true} = {}, output = console.info.bind(console)) {
  const allowed = new Set(selected);
  if (![1,2].includes(level) || !Array.isArray(selected) || selected.some(c => !categories.includes(c)))
    throw Error('Invalid CL_TRACE categories or level');
  if (!['none','c','js','both'].includes(stacks)) throw Error('Invalid CL_TRACE stack mode');
  const records = [];
  let seq = 0, dropped = 0;
  const enabled = (category, detail) => allowed.has(category) && detail <= level;
  function emit(category, action, name, call, command, args, detail = 1, stack = '') {
    if (!enabled(category, detail)) return;
    const r = {seq: ++seq, category, action, name, call, command, args};
    if (category === 'ERROR') r.message = errors.get(args.status) ?? 'Inspect the operation and build or device diagnostics';
    if (stack && stacks !== 'none') r.stack = selectFrames(stack,stacks);
    if (grab && records.length < 4096) records.push(r);
    else if (grab) ++dropped;
    if (print) {
      try { output(formatTrace(r)); } catch { ++dropped; }
    }
  }
  return { enabled, emit, grab, captureStacks: allowed.has('API') && stacks !== 'none',
    snapshot: () => ({version:1, dropped, records:records.slice()}) };
}
