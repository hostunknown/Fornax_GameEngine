//! Sandboxed stack-based bytecode virtual machine for FornaxScript (`.fx`).

use crate::bytecode::{CompiledScript, NativeFn, OpCode, Value};
use crate::compiler::{GLOBAL_DT, GLOBAL_ENTITY_ID, GLOBAL_TIME};
use crate::lexer::ScriptError;
use fornax_math::{Quat, Transform, Vec3};

const MAX_CALL_DEPTH: usize = 256;
const DEFAULT_MAX_INSTRUCTIONS: usize = 100_000;

/// Host context trait exposing frame timing, entity identity, transform access, and console logging.
pub trait ScriptHost {
    fn time(&self) -> f64;
    fn dt(&self) -> f64;
    fn entity_id(&self) -> u64;
    fn transform(&self) -> Transform;
    fn set_transform(&mut self, transform: Transform);
    fn log(&mut self, message: &str);
}

/// Ready-to-use concrete [`ScriptHost`] bound to a single entity's [`Transform`] and log buffer.
#[derive(Clone, Debug)]
pub struct EntityScriptHost {
    pub time: f64,
    pub dt: f64,
    pub entity_id: u64,
    pub transform: Transform,
    pub logs: Vec<String>,
}

impl Default for EntityScriptHost {
    fn default() -> Self {
        Self {
            time: 0.0,
            dt: 0.0,
            entity_id: 0,
            transform: Transform::IDENTITY,
            logs: Vec::new(),
        }
    }
}

impl EntityScriptHost {
    pub fn new(entity_id: u64, transform: Transform, time: f64, dt: f64) -> Self {
        Self {
            time,
            dt,
            entity_id,
            transform,
            logs: Vec::new(),
        }
    }
}

impl ScriptHost for EntityScriptHost {
    #[inline]
    fn time(&self) -> f64 {
        self.time
    }

    #[inline]
    fn dt(&self) -> f64 {
        self.dt
    }

    #[inline]
    fn entity_id(&self) -> u64 {
        self.entity_id
    }

    #[inline]
    fn transform(&self) -> Transform {
        self.transform
    }

    #[inline]
    fn set_transform(&mut self, transform: Transform) {
        self.transform = transform;
    }

    fn log(&mut self, message: &str) {
        self.logs.push(message.to_string());
    }
}

#[derive(Copy, Clone, Debug)]
struct CallFrame {
    func_idx: Option<u16>,
    ip: usize,
    base: usize,
}

/// Fast stack-based FornaxScript virtual machine with instruction-budget sandboxing.
#[derive(Clone, Debug)]
pub struct ScriptVm {
    pub max_instructions: usize,
    globals: Vec<Value>,
    stack: Vec<Value>,
    frames: Vec<CallFrame>,
    instructions_executed: usize,
}

impl Default for ScriptVm {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptVm {
    pub fn new() -> Self {
        Self::with_max_instructions(DEFAULT_MAX_INSTRUCTIONS)
    }

    pub fn with_max_instructions(max_instructions: usize) -> Self {
        Self {
            max_instructions,
            globals: Vec::new(),
            stack: Vec::with_capacity(64),
            frames: Vec::with_capacity(16),
            instructions_executed: 0,
        }
    }

    /// Number of bytecode instructions executed during the most recent `execute` or `call`.
    #[inline]
    pub fn instructions_executed(&self) -> usize {
        self.instructions_executed
    }

    /// Reads the current value of a global variable by name after execution.
    pub fn get_global(&self, script: &CompiledScript, name: &str) -> Option<&Value> {
        let idx = script.find_global(name)? as usize;
        self.globals.get(idx)
    }

    /// Executes the top-level chunk of `script` against `host`.
    pub fn execute(
        &mut self,
        script: &CompiledScript,
        host: &mut dyn ScriptHost,
    ) -> Result<Value, ScriptError> {
        self.prepare_globals(script, host);
        self.stack.clear();
        self.frames.clear();
        self.instructions_executed = 0;

        self.stack.resize(script.main.local_count as usize, Value::Null);
        self.frames.push(CallFrame { func_idx: None, ip: 0, base: 0 });
        self.run_loop(script, host)
    }

    /// Invokes a named function defined inside `script` with the provided arguments.
    pub fn call(
        &mut self,
        script: &CompiledScript,
        fn_name: &str,
        args: &[Value],
        host: &mut dyn ScriptHost,
    ) -> Result<Value, ScriptError> {
        let func_idx = script.find_function(fn_name).ok_or_else(|| {
            ScriptError::Runtime(format!("function '{fn_name}' not found in script"))
        })?;
        let func = &script.functions[func_idx as usize];
        if args.len() != func.arity as usize {
            return Err(ScriptError::Runtime(format!(
                "function '{fn_name}' expects {} arguments, got {}",
                func.arity,
                args.len()
            )));
        }

        self.prepare_globals(script, host);
        self.stack.clear();
        self.frames.clear();
        self.instructions_executed = 0;

        self.stack.extend_from_slice(args);
        self.stack.resize(func.chunk.local_count as usize, Value::Null);
        self.frames.push(CallFrame {
            func_idx: Some(func_idx),
            ip: 0,
            base: 0,
        });
        self.run_loop(script, host)
    }

    fn prepare_globals(&mut self, script: &CompiledScript, host: &dyn ScriptHost) {
        if self.globals.len() < script.globals.len() {
            self.globals.resize(script.globals.len(), Value::Null);
        }
        if self.globals.len() > GLOBAL_ENTITY_ID as usize {
            self.globals[GLOBAL_TIME as usize] = Value::Float(host.time());
            self.globals[GLOBAL_DT as usize] = Value::Float(host.dt());
            self.globals[GLOBAL_ENTITY_ID as usize] = Value::Float(host.entity_id() as f64);
        }
    }

    fn pop(&mut self) -> Result<Value, ScriptError> {
        self.stack
            .pop()
            .ok_or_else(|| ScriptError::Runtime("operand stack underflow".into()))
    }

    fn pop_f64(&mut self) -> Result<f64, ScriptError> {
        match self.pop()? {
            Value::Float(v) => Ok(v),
            other => Err(ScriptError::Runtime(format!(
                "expected numeric operand, got '{other}'"
            ))),
        }
    }

    fn run_loop(
        &mut self,
        script: &CompiledScript,
        host: &mut dyn ScriptHost,
    ) -> Result<Value, ScriptError> {
        loop {
            self.instructions_executed += 1;
            if self.instructions_executed > self.max_instructions {
                return Err(ScriptError::InstructionLimitExceeded(self.max_instructions));
            }

            let frame = self
                .frames
                .last_mut()
                .ok_or_else(|| ScriptError::Runtime("empty call frame stack".into()))?;
            let chunk = match frame.func_idx {
                None => &script.main,
                Some(idx) => &script.functions[idx as usize].chunk,
            };
            let op = *chunk
                .code
                .get(frame.ip)
                .ok_or_else(|| ScriptError::Runtime("instruction pointer out of bounds".into()))?;
            frame.ip += 1;
            let frame_base = frame.base;

            match op {
                OpCode::LoadConst(idx) => {
                    let val = chunk.constants[idx as usize].clone();
                    self.stack.push(val);
                }
                OpCode::LoadLocal(slot) => {
                    let val = self.stack[frame_base + slot as usize].clone();
                    self.stack.push(val);
                }
                OpCode::StoreLocal(slot) => {
                    let val = self
                        .stack
                        .last()
                        .ok_or_else(|| ScriptError::Runtime("stack underflow on StoreLocal".into()))?
                        .clone();
                    self.stack[frame_base + slot as usize] = val;
                }
                OpCode::LoadGlobal(slot) => {
                    let val = self.globals[slot as usize].clone();
                    self.stack.push(val);
                }
                OpCode::StoreGlobal(slot) => {
                    let val = self
                        .stack
                        .last()
                        .ok_or_else(|| {
                            ScriptError::Runtime("stack underflow on StoreGlobal".into())
                        })?
                        .clone();
                    self.globals[slot as usize] = val;
                }
                OpCode::Add => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    let res = match (a, b) {
                        (Value::Float(x), Value::Float(y)) => Value::Float(x + y),
                        (Value::Str(x), other) => Value::Str(format!("{x}{other}")),
                        (other, Value::Str(y)) => Value::Str(format!("{other}{y}")),
                        (l, r) => {
                            return Err(ScriptError::Runtime(format!(
                                "cannot add '{l}' and '{r}'"
                            )));
                        }
                    };
                    self.stack.push(res);
                }
                OpCode::Sub => {
                    let b = self.pop_f64()?;
                    let a = self.pop_f64()?;
                    self.stack.push(Value::Float(a - b));
                }
                OpCode::Mul => {
                    let b = self.pop_f64()?;
                    let a = self.pop_f64()?;
                    self.stack.push(Value::Float(a * b));
                }
                OpCode::Div => {
                    let b = self.pop_f64()?;
                    let a = self.pop_f64()?;
                    if b == 0.0 {
                        return Err(ScriptError::Runtime("division by zero".into()));
                    }
                    self.stack.push(Value::Float(a / b));
                }
                OpCode::Mod => {
                    let b = self.pop_f64()?;
                    let a = self.pop_f64()?;
                    if b == 0.0 {
                        return Err(ScriptError::Runtime("modulo by zero".into()));
                    }
                    self.stack.push(Value::Float(a % b));
                }
                OpCode::Neg => {
                    let v = self.pop_f64()?;
                    self.stack.push(Value::Float(-v));
                }
                OpCode::Not => {
                    let v = self.pop()?;
                    self.stack.push(Value::Bool(!v.is_truthy()));
                }
                OpCode::Eq => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(Value::Bool(a == b));
                }
                OpCode::Lt => {
                    let b = self.pop_f64()?;
                    let a = self.pop_f64()?;
                    self.stack.push(Value::Bool(a < b));
                }
                OpCode::Gt => {
                    let b = self.pop_f64()?;
                    let a = self.pop_f64()?;
                    self.stack.push(Value::Bool(a > b));
                }
                OpCode::Jump(target) => {
                    self.frames.last_mut().expect("active frame").ip = target as usize;
                }
                OpCode::JumpIfFalse(target) => {
                    let cond = self.pop()?;
                    if !cond.is_truthy() {
                        self.frames.last_mut().expect("active frame").ip = target as usize;
                    }
                }
                OpCode::Call { func_idx, arg_count } => {
                    if self.frames.len() >= MAX_CALL_DEPTH {
                        return Err(ScriptError::StackOverflow);
                    }
                    let argc = arg_count as usize;
                    if self.stack.len() < argc {
                        return Err(ScriptError::Runtime("stack underflow on Call".into()));
                    }
                    let new_base = self.stack.len() - argc;
                    let local_count = script.functions[func_idx as usize].chunk.local_count as usize;
                    if local_count > argc {
                        self.stack.resize(new_base + local_count, Value::Null);
                    }
                    self.frames.push(CallFrame {
                        func_idx: Some(func_idx),
                        ip: 0,
                        base: new_base,
                    });
                }
                OpCode::CallNative { native, arg_count } => {
                    let argc = arg_count as usize;
                    if self.stack.len() < argc {
                        return Err(ScriptError::Runtime("stack underflow on CallNative".into()));
                    }
                    let start = self.stack.len() - argc;
                    let res = eval_native(native, &self.stack[start..], host)?;
                    self.stack.truncate(start);
                    self.stack.push(res);
                }
                OpCode::Return => {
                    let ret_val = self.pop()?;
                    let finished = self.frames.pop().expect("active frame");
                    self.stack.truncate(finished.base);
                    if self.frames.is_empty() {
                        return Ok(ret_val);
                    }
                    self.stack.push(ret_val);
                }
                OpCode::Pop => {
                    self.pop()?;
                }
            }
        }
    }
}

fn arg_f64(args: &[Value], idx: usize, name: &str) -> Result<f64, ScriptError> {
    args.get(idx)
        .and_then(Value::as_f64)
        .ok_or_else(|| ScriptError::Runtime(format!("native '{name}' expects numeric arg {idx}")))
}

fn eval_native(
    native: NativeFn,
    args: &[Value],
    host: &mut dyn ScriptHost,
) -> Result<Value, ScriptError> {
    match native {
        NativeFn::Sin => Ok(Value::Float(arg_f64(args, 0, "sin")?.sin())),
        NativeFn::Cos => Ok(Value::Float(arg_f64(args, 0, "cos")?.cos())),
        NativeFn::Tan => Ok(Value::Float(arg_f64(args, 0, "tan")?.tan())),
        NativeFn::Abs => Ok(Value::Float(arg_f64(args, 0, "abs")?.abs())),
        NativeFn::Sqrt => Ok(Value::Float(arg_f64(args, 0, "sqrt")?.sqrt())),
        NativeFn::Floor => Ok(Value::Float(arg_f64(args, 0, "floor")?.floor())),
        NativeFn::Ceil => Ok(Value::Float(arg_f64(args, 0, "ceil")?.ceil())),
        NativeFn::Clamp => {
            let x = arg_f64(args, 0, "clamp")?;
            let min = arg_f64(args, 1, "clamp")?;
            let max = arg_f64(args, 2, "clamp")?;
            Ok(Value::Float(x.clamp(min, max)))
        }
        NativeFn::Lerp => {
            let a = arg_f64(args, 0, "lerp")?;
            let b = arg_f64(args, 1, "lerp")?;
            let t = arg_f64(args, 2, "lerp")?;
            Ok(Value::Float(a + (b - a) * t))
        }
        NativeFn::Min => {
            let a = arg_f64(args, 0, "min")?;
            let b = arg_f64(args, 1, "min")?;
            Ok(Value::Float(a.min(b)))
        }
        NativeFn::Max => {
            let a = arg_f64(args, 0, "max")?;
            let b = arg_f64(args, 1, "max")?;
            Ok(Value::Float(a.max(b)))
        }
        NativeFn::Pow => {
            let a = arg_f64(args, 0, "pow")?;
            let b = arg_f64(args, 1, "pow")?;
            Ok(Value::Float(a.powf(b)))
        }
        NativeFn::Atan2 => {
            let y = arg_f64(args, 0, "atan2")?;
            let x = arg_f64(args, 1, "atan2")?;
            Ok(Value::Float(y.atan2(x)))
        }
        NativeFn::Time => Ok(Value::Float(host.time())),
        NativeFn::Dt => Ok(Value::Float(host.dt())),
        NativeFn::EntityId => Ok(Value::Float(host.entity_id() as f64)),
        NativeFn::GetPosX => Ok(Value::Float(host.transform().translation.x as f64)),
        NativeFn::GetPosY => Ok(Value::Float(host.transform().translation.y as f64)),
        NativeFn::GetPosZ => Ok(Value::Float(host.transform().translation.z as f64)),
        NativeFn::SetPos => {
            let x = arg_f64(args, 0, "set_pos")? as f32;
            let y = arg_f64(args, 1, "set_pos")? as f32;
            let z = arg_f64(args, 2, "set_pos")? as f32;
            let mut tf = host.transform();
            tf.translation = Vec3::new(x, y, z);
            host.set_transform(tf);
            Ok(Value::Null)
        }
        NativeFn::SetRotY => {
            let rad = arg_f64(args, 0, "set_rot_y")? as f32;
            let mut tf = host.transform();
            tf.rotation = Quat::from_rotation_y(rad);
            host.set_transform(tf);
            Ok(Value::Null)
        }
        NativeFn::SetScale => {
            let mut tf = host.transform();
            if args.len() == 1 {
                let s = arg_f64(args, 0, "set_scale")? as f32;
                tf.scale = Vec3::splat(s);
            } else {
                let sx = arg_f64(args, 0, "set_scale")? as f32;
                let sy = arg_f64(args, 1, "set_scale")? as f32;
                let sz = arg_f64(args, 2, "set_scale")? as f32;
                tf.scale = Vec3::new(sx, sy, sz);
            }
            host.set_transform(tf);
            Ok(Value::Null)
        }
        NativeFn::Log => {
            let msg = args
                .first()
                .map(ToString::to_string)
                .unwrap_or_default();
            host.log(&msg);
            Ok(Value::Null)
        }
    }
}
