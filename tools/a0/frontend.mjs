// Only typed, unexpanded Clang nodes can establish source-level admission.
export function requireFact(ok,code,stage,details={}) {
  if(!ok)throw Object.assign(new Error(code),{diagnostic:{code,stage,...details}});
}

export function checkInput(bytes) {
  requireFact(bytes.length>0 && bytes.length<=65536 && bytes.every(c=>c && c<128),
    'E_SOURCE','input');
  // No directives, escaped newlines, trigraphs, digraphs or pragmas.
  // A leading line comment cannot introduce a directive. No continuations.
  let start=0;
  while(bytes[start]===47&&bytes[start+1]===47){
    const lf=bytes.indexOf(10,start);
    requireFact(lf>=0&&!bytes.subarray(start,lf).includes(13),'E_PREPROCESS','input');
    start=lf+1;
  }
  requireFact(!bytes.subarray(start).includes(35),'E_PREPROCESS','input');
  for(const token of ['\\','??','%:','_Pragma','__has_','__FILE__','__TIME__','__DATE__','__TIMESTAMP__'])
    requireFact(!bytes.includes(token),'E_PREPROCESS','input');
}

export function readFrontend(ast,relaxed=false,sourceProof) {
  const functions=ast.inner.filter(n=>!n.isImplicit&&!n.loc?.includedFrom);
  requireFact(functions.length>0 && functions.length<=16,'E_ENTRY','frontend');
  return functions.map(fn=>analyze(fn,relaxed,sourceProof));
}

function analyze(fn,relaxed,sourceProof) {
  const check=(ok,code='E_SOURCE_SHAPE',ordinal)=>requireFact(ok,code,'frontend',{entry:fn.name,ordinal});
  const kids=(n,kind)=>(n.inner??[]).filter(e=>e.kind===kind);
  check(fn.kind==='FunctionDecl' && fn.name && kids(fn,'DeviceKernelAttr').length===1,'E_ENTRY');
  const walk=n=>{
    check(!n.range?.begin?.expansionLoc&&!n.range?.end?.expansionLoc,'E_PREPROCESS');
    for(const e of n.inner??[])walk(e);
  };
  walk(fn);
  // Clang can attach a plain documentation banner directly to a kernel.
  // Keep it in the source identity and the expansion walk. Do not skip
  // attributes, directives, commands or executable nodes at any depth.
  const plain=e=>e.kind==='FullComment'&&(e.inner??[]).every(p=>
    p.kind==='ParagraphComment'&&(p.inner??[]).every(t=>t.kind==='TextComment'&&!t.inner?.length));
  check(fn.inner.every(e=>['ParmVarDecl','CompoundStmt','ReqdWorkGroupSizeAttr','DeviceKernelAttr'].includes(e.kind)||plain(e)));
  const fixed=kids(fn,'ReqdWorkGroupSizeAttr');
  check(fixed.length<=1,'E_LOCAL_SIZE');
  const requiredLocal=fixed.length?fixed[0].inner.map(e=>{
    check(e.kind==='IntegerLiteral','E_LOCAL_SIZE');return Number(e.value);
  }):null;
  const refs=new Map();
  const args=kids(fn,'ParmVarDecl').map((e,ordinal)=>{
    const type=e.type.qualType;
    const types=relaxed?{uint:'u32',float:'f32',float2:'f32x2',float4:'f32x4'}:{uint:'u32'};
    const spelling=Object.keys(types).find(t=>['__global '+t+' *__private','const __global '+t+' *__private',
      '__private '+t].includes(type));
    check(!e.inner?.length&&e.name&&spelling,'E_TYPE',ordinal);
    const buffer=type!=='__private '+spelling;
    const width=spelling==='float4'?16:spelling==='float2'?8:4;
    const a={name:e.name,ordinal,kind:buffer?'buffer':'pod',type:types[spelling],alignment:width,
      address:buffer?'global':'private',constant:type.startsWith('const '),hostBytes:buffer?4:width};
    refs.set(e.id,a);
    return a;
  });
  if(relaxed)check(args.some(a=>a.type.startsWith('f32')),'E_NUMERICS');
  check(args.length>0&&args.length<=24,'E_ARGUMENTS');
  function unwrap(n) {
    while(n?.kind==='ParenExpr'||n?.kind==='ImplicitCastExpr'){
      if(n.kind==='ImplicitCastExpr')check(
        (relaxed&&n.castKind==='VectorSplat'&&n.inner[0].type.qualType==='float'&&
          ['float2','float4'].includes(n.type.qualType))||['LValueToRValue','FunctionToPointerDecay'].includes(n.castKind)||
        (n.castKind==='IntegralCast'&&n.inner[0].kind==='IntegerLiteral'&&
          n.inner[0].type.qualType==='int'&&Number(n.inner[0].value)>=0&&
          ['unsigned int','uint'].includes(n.type.qualType)),'E_CONVERSION');
      n=n.inner[0];
    }
    return n;
  }
  const ref=n=>refs.get(unwrap(n)?.referencedDecl?.id);
  const locals=new Map();
  let lane;
  function isLane(node) {
    const n=unwrap(node);
    if(n.kind==='DeclRefExpr')return !!lane&&n.referencedDecl.id===lane;
    return n.kind==='CallExpr' && n.inner.length===2 &&
      unwrap(n.inner[0]).referencedDecl?.name==='get_global_id' &&
      unwrap(n.inner[1]).kind==='IntegerLiteral'&&unwrap(n.inner[1]).value==='0'&&
      n.type.desugaredQualType==='unsigned int';
  }
  function access(n,mode) {
    check(n.kind==='ArraySubscriptExpr','E_ADDRESS');
    const a=ref(n.inner[0]);
    check(a?.kind==='buffer','E_POINTER');
    check(isLane(n.inner[1]),'E_BOUNDS_INDIRECT',a.ordinal);
    check(!a.constant||mode==='read','E_ACCESS',a.ordinal);
    a.access=a.access&&a.access!==mode?'read_write':mode;
    return a.ordinal;
  }
  let bitPattern;
  function value(node) {
    const n=unwrap(node);
    if(isLane(n))return;
    if(relaxed&&n.kind==='FloatingLiteral')return check(n.type.qualType==='float'&&Number.isFinite(Number(n.value)),'E_FP_LITERAL');
    if(n.kind==='IntegerLiteral')return check(['int','unsigned int'].includes(n.type.qualType)&&Number(n.value)<=0xffffffff,'E_TYPE');
    if(n.kind==='ArraySubscriptExpr')return access(n,'read');
    if(n.kind==='DeclRefExpr'){
      if(locals.has(n.referencedDecl.id))return;
      const a=ref(n);
      check(a?.kind==='pod','E_POINTER');
      a.access='uniform';return;
    }
    if(relaxed&&n.kind==='AsTypeExpr'){
      // Only one scalar reinterpretation of a directly read u32 with a
      // constant, normal exponent. No union punning or numeric conversion.
      const requireBits=ok=>check(ok,'E_BIT_PATTERN');
      requireBits(!bitPattern&&n.type.qualType==='float'&&n.inner?.length===1);
      const split=(expr,op)=>{
        const b=unwrap(expr);
        requireBits(b.kind==='BinaryOperator'&&b.opcode===op&&b.type.qualType==='unsigned int');
        const [left,right]=b.inner;
        requireBits(right.kind==='IntegerLiteral'&&right.type.qualType==='unsigned int');
        return [unwrap(left),Number(right.value)];
      };
      const [and,bits]=split(n.inner[0],'|'),[word,mask]=split(and,'&');
      const exponent=bits>>>23&255;
      requireBits(mask>0&&(mask&0x7f800000)===0&&(mask&bits)===0&&exponent>0&&exponent<255);
      requireBits(word.kind==='ArraySubscriptExpr'&&ref(word.inner[0])?.type==='u32');
      access(word,'read');
      bitPattern=[mask,bits];
      return;
    }
    if(relaxed&&n.kind==='ExtVectorElementExpr'&&n.inner.length===1){
      check(['float','float2','float4'].includes(n.type.qualType.split(' ').at(-1)),'E_TYPE');
      return value(n.inner[0]);
    }
    if(relaxed&&['float','float2','float4'].includes(n.type?.qualType)){
      check(n.kind==='BinaryOperator'&&['+','-','*'].includes(n.opcode),'E_FP_OPERATION');
      return n.inner.forEach(value);
    }
    check((n.type?.desugaredQualType??n.type?.qualType)==='unsigned int','E_TYPE');
    if(!relaxed&&n.kind==='BinaryOperator'&&['<<','>>'].includes(n.opcode)){
      const [word,count]=n.inner;
      check((word.type.desugaredQualType??word.type.qualType)==='unsigned int'&&
        count.kind==='IntegerLiteral'&&count.type.qualType==='unsigned int'&&
        Number(count.value)<32,'E_SHIFT');
      return value(word);
    }
    check((n.kind==='BinaryOperator'&&['+','-','*','^','|','&'].includes(n.opcode))||
      (n.kind==='UnaryOperator'&&n.opcode==='~'),'E_OPERATION');
    n.inner.forEach(value);
  }
  const body=kids(fn,'CompoundStmt')[0]?.inner?.slice();
  check(body?.length,'E_BODY');
  if(body[0].kind==='DeclStmt'){
    const d=body.shift();
    const v=d.inner[0];
    check(d.inner.length===1&&v.kind==='VarDecl'&&
      ['__private uint','const __private uint','__private size_t',...(relaxed?['__private unsigned int']:[])].includes(v.type.qualType)&&
      v.inner?.length===1&&isLane(v.inner[0]),'E_ADDRESS');
    lane=v.id;
  }
  // An offline capability probe can inspect the same typed argument prefix.
  // The installed buffers-v1 compiler never supplies a probe.
  if(sourceProof){
    const loop=sourceProof({args,refs,requiredLocal,body,lane,relaxed});
    return {name:fn.name,requiredLocal,args,guard:null,loop};
  }
  let guard=null,conditionalLoad=false;
  function countGuard(condition) {
    const cond=unwrap(condition);
    check(cond.kind==='BinaryOperator'&&cond.opcode==='<'&&isLane(cond.inner[0]),'E_GUARD');
    const count=ref(cond.inner[1]);
    check(count?.kind==='pod'&&count.type==='u32','E_GUARD');
    count.access='uniform';
    guard=count.ordinal;
  }
  // Straight-line updates of disjoint float4 arrays. No aliasable locals,
  // partially initialized vectors, control-flow joins of pointers or loops.
  const outputs=[];
  let selection;
  function finish(){
    for(const a of args)check(a.access,'E_OMITTED_ARGUMENT',a.ordinal);
    if(bitPattern)check(guard===null&&args.length===2&&args.every(a=>a.kind==='buffer'&&
      a.access===(a.type==='u32'?'read':'write')),'E_BIT_PATTERN');
    return {name:fn.name,requiredLocal,args,guard,...(bitPattern?{bitPattern}:{}),...(conditionalLoad?{conditionalLoad}: {}),
      ...(selection?{selection}:{}),...(outputs.length>1?{outputs}:{})};
  }
  if(relaxed&&body.length>1){
    check(args.every(a=>a.type==='f32x4'||(a.kind==='pod'&&a.type==='f32'))&&body.length<=32,'E_CONTROL');
    const local=n=>n.kind==='DeclRefExpr'&&locals.get(n.referencedDecl.id);
    const component=n=>n.kind==='ExtVectorElementExpr'&&n.inner.length===1&&
      n.type.qualType.split(' ').at(-1)==='float';
    for(const stmt of body){
      if(stmt.kind==='DeclStmt'){
        const d=stmt.inner[0];
        check(!selection&&!outputs.length&&stmt.inner.length===1&&d.kind==='VarDecl'&&
          !d.storageClass&&d.inner?.length===1&&['__private float4','__private float'].includes(d.type.qualType),'E_CONTROL');
        const rhs=unwrap(d.inner[0]);
        const vector=d.type.qualType==='__private float4';
        if(vector)check(rhs.kind==='ArraySubscriptExpr','E_ADDRESS');
        const source=value(rhs);
        locals.set(d.id,{vector,source});
      }else if(stmt.kind==='IfStmt'){
        const [cond,yes]=stmt.inner;
        check(!selection&&!outputs.length&&stmt.inner.length===2&&yes.kind==='CompoundStmt'&&
          cond.kind==='BinaryOperator'&&cond.opcode==='<=','E_GUARD');
        const [left,right]=cond.inner;
        const flag=local(unwrap(left));
        check(flag&&!flag.vector&&right.kind==='ImplicitCastExpr'&&right.castKind==='IntegralToFloating'&&
          right.type.qualType==='float'&&right.inner[0].kind==='IntegerLiteral'&&right.inner[0].value==='0','E_GUARD');
        const pairs=[];
        let replacement;
        for(const set of yes.inner??[]){
          check(set.kind==='BinaryOperator'&&set.opcode==='=','E_GUARD');
          const target=local(set.inner[0]),rhs=unwrap(set.inner[1]);
          check(target&&!target.changed,'E_GUARD');
          target.changed=true;
          if(target.vector){
            check(rhs.kind==='ArraySubscriptExpr','E_GUARD');
            pairs.push([access(rhs,'read'),target.source]);
          }else{
            check(target===flag&&rhs.kind==='FloatingLiteral','E_GUARD');
            value(rhs);replacement=Number(rhs.value);
          }
        }
        check(pairs.length&&new Set(pairs.flat()).size===pairs.length*2&&replacement!==undefined,'E_GUARD');
        selection={kind:'nonpositive',pairs,replacement};
      }else{
        check((stmt.kind==='BinaryOperator'&&stmt.opcode==='=')||
          (stmt.kind==='CompoundAssignOperator'&&['-=','+='].includes(stmt.opcode)),'E_CONTROL');
        const [target,rhs]=stmt.inner,part=component(target);
        const root=part?target.inner[0]:target;
        if(local(root)){
          const l=local(root);
          check(!outputs.length&&l.vector===part&&stmt.type.qualType==='float','E_CONTROL');
          if(l.vector)l.changed=true;
        }else{
          check(stmt.opcode==='=','E_CONTROL');
          const index=access(root,part?'read_write':'write');
          check(!outputs.includes(index),'E_ACCESS');
          outputs.push(index);
        }
        value(rhs);
      }
    }
    check(outputs.length>=2,'E_CONTROL');
    if(selection)check(selection.pairs.every(([input])=>args[input].access==='read'),'E_ACCESS');
    return finish();
  }
  check(body.length===1,'E_CONTROL');
  let store=body[0];
  if(store.kind==='IfStmt'){
    const [condition,yes]=store.inner;
    check(store.inner.length===2,'E_GUARD');
    countGuard(condition);
    store=yes;
    if(yes.kind==='CompoundStmt'){
      check(yes.inner?.length===1,'E_CONTROL');store=yes.inner[0];
    }
  }
  check(store.kind==='BinaryOperator'&&store.opcode==='=','E_CONTROL');
  access(store.inner[0],'write');
  const rhs=unwrap(store.inner[1]);
  if(relaxed&&rhs.kind==='ConditionalOperator'){
    check(guard===null&&rhs.inner.length===3,'E_GUARD');
    const [condition,yes,no]=rhs.inner;
    countGuard(condition);
    if(unwrap(no).kind==='ArraySubscriptExpr'&&rhs.type.qualType==='float4'){
      check(args.length===4&&args.filter(a=>a.kind==='pod').length===1&&
        args.filter(a=>a.type==='f32x4').length===3,'E_GUARD');
      const pairs=[[access(unwrap(yes),'read'),access(unwrap(no),'read')]];
      check(pairs[0][0]!==pairs[0][1]&&args.filter(a=>a.access==='read').length===2,'E_GUARD');
      selection={kind:'count',pairs};
      return finish();
    }
    check(unwrap(yes).kind==='ArraySubscriptExpr'&&unwrap(no).kind==='FloatingLiteral','E_GUARD');
    value(yes);value(no);conditionalLoad=true;
  }else value(rhs);
  if(relaxed&&guard!==null){
    // The first guarded tier has one count, one distinct input and one output.
    check(args.length===3&&args.filter(a=>a.kind==='pod').length===1&&
      args.some(a=>a.access==='read')&&args.some(a=>a.access==='write'),'E_GUARD');
  }
  return finish();
}
