// Narrow assembly normalization for the reproduced clspv UBO experiment.
// This does not translate OpenCL C or establish floating-point equivalence.
import assert from 'node:assert/strict';

function parse(assembly) {
  return assembly.split('\n').map(line => {
    // Keep quoted debug strings intact and ignore assembly comments.
    const tokens = line.match(/"(?:\\.|[^"\\])*"|;.*$|[^\s;]+/g) ?? [];
    return tokens.filter(t => !t.startsWith(';'));
  });
}

function workgroup(tokens, specialized) {
  assert.ok(!tokens.some(t => t.includes('PushConstant')), 'Push constants are unsupported');
  assert.ok(!tokens.some(t => t[0]?.startsWith('OpExecutionMode')), 'Pre-existing execution modes are unsupported');
  const builtins = tokens.filter(t => t[0] === 'OpDecorate' && t[2] === 'BuiltIn' && t[3] === 'WorkgroupSize');
  assert.equal(builtins.length, 1, 'Expected one WorkgroupSize builtin');
  const definitions = new Map(tokens.filter(t => t[1] === '=').map(t => [t[0], t]));
  const composite = definitions.get(builtins[0][1]);
  assert.equal(composite?.[2], specialized ? 'OpSpecConstantComposite' : 'OpConstantComposite', 'Expected a constant WorkgroupSize composite');
  assert.equal(composite.length, 7, 'Expected three workgroup dimensions');
  const vector = definitions.get(composite[3]);
  assert.equal(vector?.[2], 'OpTypeVector', 'WorkgroupSize must be a vector');
  assert.equal(vector[4], '3');
  const integer = definitions.get(vector[3]);
  assert.deepEqual(integer?.slice(2), ['OpTypeInt', '32', '0'], 'Expected unsigned 32-bit workgroup dimensions');
  const ids = composite.slice(4);
  const dimensions = ids.map(id => {
    const scalar = definitions.get(id);
    assert.equal(scalar?.[2], specialized ? 'OpSpecConstant' : 'OpConstant', 'Unresolved workgroup dimension');
    assert.equal(scalar[3], vector[3], 'Workgroup dimension type mismatch');
    assert.equal(scalar.length, 5);
    return Number(scalar[4]);
  });
  assert.deepEqual(dimensions, [1, 1, 1], 'Only the reproduced default 1x1x1 variant is supported');
  return { ids, dimensions, compositeId: composite[0] };
}

export function checkRawSpecialization(assembly) {
  const tokens = parse(assembly);
  const { ids, dimensions, compositeId } = workgroup(tokens, true);
  assert.equal(new Set(ids).size, 3, 'Expected distinct workgroup specialization IDs');
  const specs = tokens.filter(t => t[2]?.startsWith('OpSpecConstant'));
  assert.equal(specs.length, 4, 'Non-workgroup specialization is unsupported');
  assert.ok(specs.every(t => [...ids, compositeId].includes(t[0])), 'Non-workgroup specialization is unsupported');
  const decorations = tokens.filter(t => t[0] === 'OpDecorate' && t[2] === 'SpecId');
  assert.equal(decorations.length, 3, 'Unexpected specialization decorations');
  ids.forEach((id, axis) => {
    assert.equal(decorations.filter(t => t[1] === id && t[3] === String(axis)).length, 1,
      'Expected workgroup specialization IDs 0, 1, 2');
  });
  return { local_size: dimensions, specialization_ids: [0, 1, 2] };
}

export function normalizeFrozenSpirv(assembly) {
  const tokens = parse(assembly);
  assert.ok(!tokens.some(t => t[2]?.startsWith('OpSpecConstant') ||
    (t[0] === 'OpDecorate' && t[2] === 'SpecId')), 'Specialization constants must be frozen first');
  assert.ok(!tokens.some(t => t[2] === 'OpExtInstImport' && t[3]?.startsWith('"NonSemantic.')),
    'Extract reflection and strip nonsemantic instructions first');
  const { dimensions } = workgroup(tokens, false);
  const entries = tokens.filter(t => t[0] === 'OpEntryPoint');
  assert.ok(entries.length > 0 && entries.every(t => t[1] === 'GLCompute'), 'Expected compute entry points');
  let removed = 0;
  const lines = assembly.split('\n').map((line, i) => {
    const t = tokens[i];
    const base = t[2] === 'OpLoad' ? 5 : t[0] === 'OpStore' ? 3 : null;
    if (base === null || t.length === base) return line;
    assert.equal(t.length, base + 2, 'Unsupported memory operands');
    assert.equal(t[base], 'Aligned', 'Unsupported memory access flag');
    const alignment = Number(t[base + 1]);
    assert.ok(Number.isSafeInteger(alignment) && alignment > 0 && alignment <= 0x80000000 &&
      Number.isInteger(Math.log2(alignment)), 'Invalid memory alignment');
    removed++;
    return t.slice(0, base).join(' ');
  });
  const insertion = tokens.findLastIndex(t => t[0] === 'OpEntryPoint') + 1;
  lines.splice(insertion, 0, ...entries.map(t => `OpExecutionMode ${t[2]} LocalSize ${dimensions.join(' ')}`));
  return {
    assembly: lines.join('\n'),
    details: {
      local_size: dimensions, entry_point_ids: entries.map(t => t[2]),
      aligned_operands_removed: removed,
      no_contraction_decorations_preserved: tokens.filter(t => t[0] === 'OpDecorate' && t[2] === 'NoContraction').length,
    },
  };
}

// Keep this guard separate from the general assembly checks. Naga currently
// warns on these decorations, so the only admitted experiment is three
// decorated products and no other floating-point arithmetic.
export function checkHelloProducts(assembly) {
  const tokens = parse(assembly);
  const ops = tokens.filter(t => t[1] === '=' && /^OpF(?!unction)/.test(t[2]));
  assert.deepEqual(ops.map(t => t[2]), ['OpFMul', 'OpFMul', 'OpFMul'], 'Unexpected floating-point operations');
  const decorated = tokens.filter(t => t[0] === 'OpDecorate' && t[2] === 'NoContraction').map(t => t[1]);
  assert.deepEqual(decorated.sort(), ops.map(t => t[0]).sort(), 'Expected NoContraction on every product');
  return decorated;
}
