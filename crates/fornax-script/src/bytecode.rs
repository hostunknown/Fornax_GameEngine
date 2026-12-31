//! Compact bytecode representation for FornaxScript (`.fx`).

use core::fmt;

/// Runtime value stored in the constant pool, globals table, and VM operand stack.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Float(f64),
    Bool(bool),
    Str(String),
    Null,
}

impl Value {
    /// Returns the truthiness of a value (`false` and `null` and `0.0` are falsy? No — standard
    /// typed truthiness: `Bool(false)` and `Null` are falsy; numbers/strings are truthy unless
    /// explicitly compared).
    #[inline]
    pub fn is_truthy(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Null => false,
            Self::Float(_) | Self::Str(_) => true,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Float(v) => write!(f, "{v}"),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Str(s) => write!(f, "{s}"),
            Self::Null => write!(f, "null"),
        }
    }
}

/// Built-in native function identifiers resolved at compile time for O(1) dispatch.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum NativeFn {
    Sin,
    Cos,
    Tan,
    Abs,
    Sqrt,
    Floor,
    Ceil,
    Clamp,
    Lerp,
    Min,
    Max,
    Pow,
    Atan2,
    Time,
    Dt,
    EntityId,
    GetPosX,
    GetPosY,
    GetPosZ,
    SetPos,
    SetRotY,
    SetScale,
    Log,
}

impl NativeFn {
    /// Resolves a built-in native function name at compile time.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "tan" => Some(Self::Tan),
            "abs" => Some(Self::Abs),
            "sqrt" => Some(Self::Sqrt),
            "floor" => Some(Self::Floor),
            "ceil" => Some(Self::Ceil),
            "clamp" => Some(Self::Clamp),
            "lerp" => Some(Self::Lerp),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "pow" => Some(Self::Pow),
            "atan2" => Some(Self::Atan2),
            "time" | "get_time" => Some(Self::Time),
            "dt" | "get_dt" => Some(Self::Dt),
            "entity_id" | "get_entity_id" => Some(Self::EntityId),
            "get_pos_x" => Some(Self::GetPosX),
            "get_pos_y" => Some(Self::GetPosY),
            "get_pos_z" => Some(Self::GetPosZ),
            "set_pos" => Some(Self::SetPos),
            "set_rot_y" => Some(Self::SetRotY),
            "set_scale" => Some(Self::SetScale),
            "log" => Some(Self::Log),
            _ => None,
        }
    }

    /// Valid `(min_args, max_args)` arity range for compile-time validation.
    pub fn arity_range(self) -> (u8, u8) {
        match self {
            Self::Time
            | Self::Dt
            | Self::EntityId
            | Self::GetPosX
            | Self::GetPosY
            | Self::GetPosZ => (0, 0),
            Self::Sin
            | Self::Cos
            | Self::Tan
            | Self::Abs
            | Self::Sqrt
            | Self::Floor
            | Self::Ceil
            | Self::SetRotY
            | Self::Log => (1, 1),
            Self::Min | Self::Max | Self::Pow | Self::Atan2 => (2, 2),
            Self::Clamp | Self::Lerp | Self::SetPos => (3, 3),
            Self::SetScale => (1, 3),
        }
    }
}

/// Compact stack-machine bytecode instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OpCode {
    LoadConst(u16),
    LoadLocal(u16),
    StoreLocal(u16),
    LoadGlobal(u16),
    StoreGlobal(u16),
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Neg,
    Not,
    Eq,
    Lt,
    Gt,
    Jump(u32),
    JumpIfFalse(u32),
    Call { func_idx: u16, arg_count: u8 },
    CallNative { native: NativeFn, arg_count: u8 },
    Return,
    Pop,
}

/// Compiled bytecode chunk with its constant pool and local frame metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Chunk {
    pub code: Vec<OpCode>,
    pub constants: Vec<Value>,
    pub local_count: u16,
}

impl Chunk {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn emit(&mut self, op: OpCode) -> usize {
        let idx = self.code.len();
        self.code.push(op);
        idx
    }

    pub fn add_constant(&mut self, val: Value) -> u16 {
        if let Some(pos) = self.constants.iter().position(|c| c == &val) {
            return pos as u16;
        }
        let idx = self.constants.len() as u16;
        self.constants.push(val);
        idx
    }

    pub fn patch_jump(&mut self, jump_idx: usize, target: u32) {
        match &mut self.code[jump_idx] {
            OpCode::Jump(dest) | OpCode::JumpIfFalse(dest) => *dest = target,
            other => panic!("attempted to patch non-jump opcode: {other:?}"),
        }
    }
}

/// A compiled user-defined function inside a [`CompiledScript`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledFunction {
    pub name: String,
    pub arity: u8,
    pub chunk: Chunk,
}

/// Complete compiled FornaxScript module ready for execution on [`crate::ScriptVm`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledScript {
    pub main: Chunk,
    pub functions: Vec<CompiledFunction>,
    pub globals: Vec<String>,
}

impl CompiledScript {
    /// Finds a compiled function index by name.
    pub fn find_function(&self, name: &str) -> Option<u16> {
        self.functions
            .iter()
            .position(|f| f.name == name)
            .map(|i| i as u16)
    }

    /// Finds a global variable slot index by name.
    pub fn find_global(&self, name: &str) -> Option<u16> {
        self.globals
            .iter()
            .position(|g| g == name)
            .map(|i| i as u16)
    }
}
