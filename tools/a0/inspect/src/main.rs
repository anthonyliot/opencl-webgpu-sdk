//! Audit the actual WGSL after translation. Types are independently compared with source and SPIR-V.
use naga::{
    proc::Layouter,
    valid::{Capabilities, GlobalUse, ValidationFlags, Validator},
    AddressSpace, ArraySize, Binding, BuiltIn, Expression, Handle, Module, Scalar, ShaderStage,
    StorageAccess, Type, TypeInner,
};
use serde_json::{json, Value};

fn element(ty: &TypeInner) -> &'static str {
    match ty {
        TypeInner::Scalar(Scalar::U32) => "u32",
        TypeInner::Scalar(Scalar::F32) => "f32",
        TypeInner::Vector {size:naga::VectorSize::Bi,scalar:Scalar::F32} => "f32x2",
        TypeInner::Vector {size:naga::VectorSize::Quad,scalar:Scalar::F32} => "f32x4",
        _ => panic!("unsupported element"),
    }
}

fn fields(module: &Module, ty: Handle<Type>, base: u32, out: &mut Vec<(u32,&'static str)>) {
    match &module.types[ty].inner {
        TypeInner::Struct { members, .. } => {
            for m in members {
                fields(module, m.ty, base.checked_add(m.offset).unwrap(), out);
            }
        }
        ty => out.push((base,element(ty))),
    }
}

// Naga's SPIR-V reader emits a private vec3 for the global-id input.
// A dynamic access must use that vector's x component directly.
fn check_indices(module: &Module, fun: &naga::Function, gid: Handle<naga::GlobalVariable>, types: &naga::valid::FunctionInfo, patterns: &mut Vec<[u32;2]>) {
    use Expression::*;
    let expr = &fun.expressions;
    for (_, e) in expr.iter() {
        if let Binary { op: naga::BinaryOperator::ShiftLeft | naga::BinaryOperator::ShiftRight, left, right } = *e {
            assert!(matches!(types[left].ty.inner_with(&module.types), TypeInner::Scalar(Scalar::U32)), "shift word");
            assert!(matches!(expr[right], Literal(naga::Literal::U32(0..=31))), "shift count");
        }
        if let Bitcast { expr: word, ty } = *e {
            assert!(matches!(module.types[ty].inner,TypeInner::Scalar(Scalar::F32)));
            let Binary { op: naga::BinaryOperator::InclusiveOr, left: masked, right: fixed } = expr[word]
                else { panic!("missing fixed exponent") };
            let Binary { op: naga::BinaryOperator::And, left, right } = expr[masked]
                else { panic!("missing bit mask") };
            assert!(matches!(expr[left], Load { .. }));
            assert!(matches!(types[left].ty.inner_with(&module.types), TypeInner::Scalar(Scalar::U32)));
            let Literal(naga::Literal::U32(mask)) = expr[right] else { panic!("dynamic mask") };
            let Literal(naga::Literal::U32(bits)) = expr[fixed] else { panic!("dynamic exponent") };
            patterns.push([mask,bits]);
        }
        if let Access { index, base } = *e {
            let AccessIndex { base: obj, index: 0 } = expr[base] else { panic!("storage member") };
            let GlobalVariable(buffer) = expr[obj] else { panic!("storage root") };
            assert!(matches!(module.global_variables[buffer].space, AddressSpace::Storage { .. }));
            let Load { pointer: component } = expr[index] else { panic!("indirect address") };
            let AccessIndex { base: pointer, index: 0 } = expr[component] else { panic!("computed address") };
            assert!(matches!(expr[pointer], GlobalVariable(h) if h == gid));
        }
    }
}

// Guarded FP entries have one uniform leaf (the u32 count). Walk the actual
// expression evaluation sites, not just the data dependencies of the store.
fn check_guard(m: &Module, gid: Handle<naga::GlobalVariable>, conditional: bool) {
    use Expression::*;
    use naga::Statement::*;
    assert_eq!(m.functions.len(),1);
    let (target,f) = m.functions.iter().next().unwrap();
    let calls=m.entry_points[0].function.body.iter().filter(|s|
        matches!(s, Call{function,..} if *function==target)).count();
    assert_eq!(calls,1);
    let expr=&f.expressions;
    let mut guard=None;
    for s in f.body.iter() {
        match s {
            If { condition, accept, reject } => {
                assert!(guard.is_none() && reject.is_empty());
                let Binary {op:naga::BinaryOperator::Less,left,right}=expr[*condition] else { panic!("predicate") };
                let Load {pointer}=expr[left] else {panic!("lane")};
                let AccessIndex {base,index:0}=expr[pointer] else {panic!("lane component")};
                assert!(matches!(expr[base],GlobalVariable(var) if var==gid));
                let mut count=right;
                loop {
                    count=match &expr[count] {
                        AccessIndex{base,index:0}=>*base,
                        Load{pointer}=>*pointer,
                        Compose{components,..} if components.len()==1=>components[0],
                        GlobalVariable(h) if m.global_variables[*h].space==AddressSpace::Uniform=>break,
                        _=>panic!("count"),
                    };
                }
                assert!(accept.iter().all(|s|matches!(s,Emit(_)|Store{..})));
                guard=Some(accept);
            }
            Emit(_)|Store{..}|Return{value:None}=>{},
            _=>panic!("unsupported flow"),
        }
    }
    let body=guard.unwrap();
    let mut reads=0;
    for (id,e) in expr.iter() {
        if let Load{pointer}=*e {
            if matches!(expr[pointer],Access{..}){
                assert!(body.iter().any(|s|matches!(s,Emit(r) if r.clone().any(|h|h==id))));
                reads+=1;
            }
        }
    }
    assert_eq!(reads,1);
    let writes=|b:&naga::Block|b.iter().filter(|s|matches!(s,Store{pointer,..}
        if matches!(expr[*pointer],Access{..}))).count();
    assert_eq!((writes(body),writes(&f.body)),if conditional {(0,1)}else{(1,0)});
}

// Reconcile both arms at their evaluation sites and pair the phi locals.
// All storage indices are independently checked by check_indices.
fn check_choice(m: &Module, gid: Handle<naga::GlobalVariable>, plan: &Value) {
    use Expression::*;
    use naga::Statement::*;
    assert_eq!(m.functions.len(),1);
    let (target,f)=m.functions.iter().next().unwrap();
    assert_eq!(m.entry_points[0].function.body.iter().filter(|s|
        matches!(s,Call{function,..} if *function==target)).count(),1);
    let expr=&f.expressions;
    let mut arms=None;
    let count=plan["kind"]=="count";
    let pairs=plan["pairs"].as_array().unwrap();
    for s in f.body.iter(){
        match s {
            If{condition,accept,reject}=>{
                assert!(arms.is_none());
                let Binary{op,left,right}=expr[*condition] else {panic!("predicate")};
                if count {
                    assert_eq!(op,naga::BinaryOperator::Less);
                    let Load{pointer}=expr[left] else {panic!("lane")};
                    let AccessIndex{base,index:0}=expr[pointer] else {panic!("lane component")};
                    assert!(matches!(expr[base],GlobalVariable(h) if h==gid));
                    let mut n=right;
                    loop {
                        n=match &expr[n] {
                            AccessIndex{base,index:0}=>*base,
                            Load{pointer}=>*pointer,
                            Compose{components,..} if components.len()==1=>components[0],
                            GlobalVariable(h) if m.global_variables[*h].space==AddressSpace::Uniform=>break,
                            _=>panic!("count"),
                        };
                    }
                } else {
                    assert_eq!(op,naga::BinaryOperator::LessEqual);
                    assert!(matches!(expr[right],Literal(naga::Literal::F32(v)) if v==0.0));
                    assert!(expr.iter().any(|(_,e)|matches!(e,Select{condition:c,reject,..} if c==condition && *reject==left)));
                }
                arms=Some([accept,reject]);
            }
            Emit(_)|Return{value:None}=>{},
            Store{pointer,..}=>assert!(arms.is_some() && matches!(expr[*pointer],Access{..})),
            _=>panic!("control"),
        }
    }
    let arms=arms.unwrap();
    let mut selected=std::collections::HashMap::new();
    for (i,b) in arms.iter().enumerate(){
        for s in b.iter(){
            match s {
                Emit(_)=>{},
                Store{pointer,value}=>{
                    let LocalVariable(local)=expr[*pointer] else {panic!("phi local")};
                    let pair=selected.entry(local).or_insert([None,None]);
                    assert!(pair[i].replace(*value).is_none());
                }
                _=>panic!("arm"),
            }
        }
    }
    assert_eq!(selected.len(),pairs.len());
    let mut matched=std::collections::HashMap::new();
    for (id,e) in expr.iter(){
        if let Load{pointer}=*e {
            if let Access{base,..}=expr[pointer] {
                let AccessIndex{base:obj,..}=expr[base] else {panic!("storage")};
                let GlobalVariable(h)=expr[obj] else {panic!("buffer")};
                let binding=m.global_variables[h].binding.unwrap().binding;
                let arm=arms.iter().position(|b|b.iter().any(|s|matches!(s,Emit(r) if r.clone().any(|x|x==id))));
                if let Some(i)=arm {
                    assert!(matched.insert((i,binding),id).is_none());
                }else{
                    assert!(!count&&!pairs.iter().any(|p|p[0]==binding));
                }
            }
        }
    }
    assert_eq!(matched.len(),pairs.len()*2);
    for pair in pairs {
        let ids=[0,1].map(|i|matched.get(&(i,u32::try_from(pair[i].as_u64().unwrap()).unwrap())).copied());
        assert!(ids.iter().all(Option::is_some)&&selected.values().any(|v|*v==ids));
    }
}

// This opt-in contract is intentionally limited to straight-line kernels.
// Check the sign in the validated WGSL graph, independent of SPIR-V IDs.
fn signed_addends(m: &Module, info: &naga::valid::ModuleInfo, entry: &naga::Function) -> Vec<&'static str> {
    use Expression::*;
    let mut calls=entry.body.iter().filter_map(|s|match s {
        naga::Statement::Call{function,..}=>Some(*function),
        _=>None,
    });
    let h=calls.next().expect("missing compute body");
    assert!(calls.next().is_none());
    let f=&m.functions[h];
    let mut origins=Vec::new();
    let mut count=0;
    for (id,e) in f.expressions.iter(){
        if let Unary{op:naga::UnaryOperator::Negate,..}=*e {
            assert!(matches!(info[h][id].ty.inner_with(&m.types),TypeInner::Scalar(Scalar::F32)));
            assert_eq!(info[h][id].ref_count,1);
            count+=1;
        }
        if let Math{fun:naga::MathFunction::Fma,arg2:Some(z),..}=*e {
            if let Unary{op:naga::UnaryOperator::Negate,expr}=f.expressions[z] {
                origins.push(match f.expressions[expr] {
                    Load{..}=>"load",
                    Math{fun:naga::MathFunction::Fma,..}=>"fma",
                    _=>panic!("negation producer"),
                });
            }
        }
    }
    assert_eq!(count,origins.len());
    origins
}

// Reconstruct one scalar operator and its ordered storage inputs after Naga.
fn elementary_op(m:&Module, entry:&naga::Function)->&'static str {
    use naga::{Expression as E, Statement as S, BinaryOperator as B, MathFunction as M};
    let mut calls=entry.body.iter().filter_map(|s|if let S::Call{function,..}=s{Some(*function)}else{None});
    let f=&m.functions[calls.next().unwrap()];
    assert!(calls.next().is_none());
    let e=&f.expressions;
    let binding=|p:Handle<E>|{
        let E::Access{base,..}=e[p] else { panic!("storage") };
        let E::AccessIndex{base,index:0}=e[base] else { panic!("member") };
        let E::GlobalVariable(g)=e[base] else { panic!("global") };
        m.global_variables[g].binding.as_ref().unwrap().binding
    };
    let mut result=None;
    for s in f.body.iter(){
        match *s {
            S::Store{pointer,value}=>assert!(result.replace((binding(pointer),value)).is_none()),
            S::Emit(_)|S::Return{value:None}=>(),
            _=>panic!("control"),
        }
    }
    let (out,v)=result.unwrap();
    let (op,a,b)=match e[v] {
        E::As{expr,target:Scalar::U32}=>("truncate",expr,None),
        E::Binary{op:B::Divide,left,right}=>("native_divide",left,Some(right)),
        E::Math{fun,arg,arg1,arg2:None,arg3:None}=>(
            match fun {M::Cos=>"cos",M::Sin=>"sin",M::Pow=>"pow",M::Sqrt=>"native_sqrt",_=>panic!("math")},arg,arg1),
        E::Select{condition,accept,reject}=>{
            assert!(matches!(e[accept],E::Literal(naga::Literal::F32(x)) if x==1.));
            assert!(matches!(e[reject],E::Literal(naga::Literal::F32(x)) if x==0.));
            let E::Binary{op:B::Less,left,right}=e[condition] else {panic!("mask")};
            ("less",left,Some(right))
        },
        _=>panic!("operator"),
    };
    assert_eq!(out,if b.is_some(){2}else{1});
    for (i,id) in std::iter::once(a).chain(b).enumerate(){
        let E::Load{pointer}=e[id] else {panic!("operand")};
        assert_eq!(binding(pointer),i as u32);
    }
    op
}

fn main() {
    let text = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    let m = naga::front::wgsl::parse_str(&text).unwrap();
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty()).validate(&m).unwrap();
    let mut layout = Layouter::default();
    layout.update(m.to_ctx()).unwrap();
    assert!(m.overrides.is_empty());
    let mut entries: Vec<Value> = vec![];
    let mut reached = std::collections::HashSet::new();
    for (i, ep) in m.entry_points.iter().enumerate() {
        assert_eq!(ep.stage, ShaderStage::Compute);
        assert!(ep.workgroup_size_overrides.is_none());
        let f = &ep.function;
        assert_eq!(f.arguments.len(), 1);
        assert!(matches!(f.arguments[0].binding, Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId))));
        let mut gid = None;
        for statement in f.body.iter() {
            if let naga::Statement::Store {pointer, value} = *statement {
                assert!(matches!(f.expressions[value], Expression::FunctionArgument(0)));
                let Expression::GlobalVariable(h) = f.expressions[pointer] else { panic!("input root") };
                assert_eq!(m.global_variables[h].space, AddressSpace::Private);
                assert!(gid.replace(h).is_none());
            }
        }
        let gid = gid.unwrap();
        let signed=std::env::args().nth(2).as_deref()==Some("signed-addends");
        let elementary=std::env::args().nth(2).as_deref()==Some("elementary");
        if let Some(mode)=std::env::args().nth(2).filter(|_|!signed&&!elementary) {
            assert_eq!(m.entry_points.len(),1);
            if mode=="choice"{
                check_choice(&m,gid,&serde_json::from_str(&std::env::args().nth(3).unwrap()).unwrap());
            }else{
                assert!(mode=="conditional"||mode=="guard");
                check_guard(&m,gid,mode=="conditional");
            }
        }
        let mut patterns=Vec::new();
        check_indices(&m, f, gid, info.get_entry_point(i), &mut patterns);
        for (h, fun) in m.functions.iter() {
            assert!(!info[h][gid].contains(GlobalUse::WRITE));
            check_indices(&m, fun, gid, &info[h], &mut patterns);
        }
        let mut bindings = vec![];
        for (h, var) in m.global_variables.iter() {
            if var.space == AddressSpace::Private { continue; }
            let use_flags = info.get_entry_point(i)[h];
            if use_flags.is_empty() { continue; }
            reached.insert(h);
            let b = var.binding.unwrap();
            assert_eq!(b.group, 0);
            let access = match use_flags.bits() {
                1 => "read", 2 => "write", 3 => "read_write", _ => panic!("unknown access"),
            };
            bindings.push(match var.space {
                AddressSpace::Uniform => {
                    assert_eq!(access, "read");
                    let mut offsets = vec![];
                    fields(&m, var.ty, 0, &mut offsets);
                    let (positions,types): (Vec<_>,Vec<_>) = offsets.into_iter().unzip();
                    json!({"binding":b.binding,"offsets":positions,"types":types,"bytes":layout[var.ty].size})
                }
                AddressSpace::Storage { access: flags } => {
                    assert_eq!(flags, StorageAccess::LOAD | StorageAccess::STORE);
                    let TypeInner::Struct { ref members, .. } = m.types[var.ty].inner else { panic!("block") };
                    assert_eq!(members.len(), 1);
                    assert_eq!(members[0].offset, 0);
                    let TypeInner::Array { base, size: ArraySize::Dynamic, stride } =
                        m.types[members[0].ty].inner else { panic!("storage array") };
                    let t = element(&m.types[base].inner);
                    json!({"type":t,"binding":b.binding,"access":access,"stride":stride,"physical":"read_write"})
                }
                _ => panic!("unsupported address space"),
            });
        }
        let mut entry=json!({"entryPoint":ep.name,"local":ep.workgroup_size,"bindings":bindings});
        if !patterns.is_empty() { entry["bitPatterns"]=json!(patterns); }
        if elementary { entry["elementary"]=json!(elementary_op(&m,f)); }
        if signed { entry["negatedAddends"]=json!(signed_addends(&m,&info,f)); }
        entries.push(entry);
    }
    assert!(m.global_variables.iter().all(|(h,v)| v.space == AddressSpace::Private || reached.contains(&h)));
    println!("{}", json!(entries));
}
