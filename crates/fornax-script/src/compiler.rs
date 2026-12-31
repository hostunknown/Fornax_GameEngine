//! AST-to-bytecode compiler for FornaxScript (`.fx`).

use crate::bytecode::{Chunk, CompiledFunction, CompiledScript, NativeFn, OpCode, Value};
use crate::lexer::ScriptError;
use crate::parser::{BinaryOp, Expr, Literal, Program, Stmt, UnaryOp};
use std::collections::HashMap;

/// Reserved global slot indices synchronized from [`crate::ScriptHost`] before execution.
pub const GLOBAL_TIME: u16 = 0;
pub const GLOBAL_DT: u16 = 1;
pub const GLOBAL_ENTITY_ID: u16 = 2;

#[derive(Clone, Debug)]
struct LocalSlot {
    name: String,
    slot: u16,
    depth: u32,
}

#[derive(Copy, Clone, Debug)]
struct FnSignature {
    index: u16,
    arity: u8,
}

/// Compiles a parsed [`Program`] AST into a compact [`CompiledScript`].
pub struct Compiler {
    globals: Vec<String>,
    global_indices: HashMap<String, u16>,
    functions: HashMap<String, FnSignature>,
}

impl Compiler {
    pub fn compile(program: &Program) -> Result<CompiledScript, ScriptError> {
        let mut compiler = Self {
            globals: Vec::new(),
            global_indices: HashMap::new(),
            functions: HashMap::new(),
        };

        // Pre-register built-in host globals in fixed slots.
        compiler.register_global("time");
        compiler.register_global("dt");
        compiler.register_global("entity_id");

        // Pass 1: register all top-level function signatures and global `let` names
        // so forward calls and function-to-global references resolve in any order.
        let mut fn_decls: Vec<(&str, &[String], &[Stmt], usize)> = Vec::new();
        for stmt in &program.statements {
            match stmt {
                Stmt::FnDecl { name, params, body, line } => {
                    if compiler.functions.contains_key(name) {
                        return Err(ScriptError::Compile {
                            line: *line,
                            message: format!("duplicate function declaration '{name}'"),
                        });
                    }
                    if NativeFn::from_name(name).is_some() {
                        return Err(ScriptError::Compile {
                            line: *line,
                            message: format!("cannot redefine built-in native '{name}'"),
                        });
                    }
                    let arity = u8::try_from(params.len()).map_err(|_| ScriptError::Compile {
                        line: *line,
                        message: format!("function '{name}' has too many parameters"),
                    })?;
                    let index = u16::try_from(fn_decls.len()).map_err(|_| ScriptError::Compile {
                        line: *line,
                        message: "too many functions in script".into(),
                    })?;
                    compiler.functions.insert(name.clone(), FnSignature { index, arity });
                    fn_decls.push((name.as_str(), params.as_slice(), body.as_slice(), *line));
                }
                Stmt::Let { name, .. } => {
                    compiler.register_global(name);
                }
                _ => {}
            }
        }

        // Pass 2: compile all user-defined functions.
        let mut compiled_fns = Vec::with_capacity(fn_decls.len());
        for (name, params, body, line) in fn_decls {
            let mut fn_ctx = FnCompiler::new(&mut compiler, true);
            for param in params {
                fn_ctx.declare_local(param, line)?;
            }
            for stmt in body {
                fn_ctx.compile_stmt(stmt)?;
            }
            let null_idx = fn_ctx.chunk.add_constant(Value::Null);
            fn_ctx.chunk.emit(OpCode::LoadConst(null_idx));
            fn_ctx.chunk.emit(OpCode::Return);
            fn_ctx.chunk.local_count = fn_ctx.next_slot;
            compiled_fns.push(CompiledFunction {
                name: name.to_string(),
                arity: params.len() as u8,
                chunk: fn_ctx.chunk,
            });
        }

        // Pass 3: compile top-level statements into `main`.
        let mut main_ctx = FnCompiler::new(&mut compiler, false);
        for stmt in &program.statements {
            if !matches!(stmt, Stmt::FnDecl { .. }) {
                main_ctx.compile_stmt(stmt)?;
            }
        }
        let null_idx = main_ctx.chunk.add_constant(Value::Null);
        main_ctx.chunk.emit(OpCode::LoadConst(null_idx));
        main_ctx.chunk.emit(OpCode::Return);
        main_ctx.chunk.local_count = main_ctx.next_slot;

        Ok(CompiledScript {
            main: main_ctx.chunk,
            functions: compiled_fns,
            globals: compiler.globals,
        })
    }

    fn register_global(&mut self, name: &str) -> u16 {
        if let Some(&idx) = self.global_indices.get(name) {
            return idx;
        }
        let idx = self.globals.len() as u16;
        self.globals.push(name.to_string());
        self.global_indices.insert(name.to_string(), idx);
        idx
    }
}

struct FnCompiler<'a> {
    compiler: &'a mut Compiler,
    chunk: Chunk,
    locals: Vec<LocalSlot>,
    next_slot: u16,
    scope_depth: u32,
    is_function: bool,
}

impl<'a> FnCompiler<'a> {
    fn new(compiler: &'a mut Compiler, is_function: bool) -> Self {
        Self {
            compiler,
            chunk: Chunk::new(),
            locals: Vec::new(),
            next_slot: 0,
            scope_depth: if is_function { 1 } else { 0 },
            is_function,
        }
    }

    fn begin_scope(&mut self) {
        self.scope_depth += 1;
    }

    fn end_scope(&mut self) {
        while let Some(last) = self.locals.last() {
            if last.depth == self.scope_depth {
                self.locals.pop();
            } else {
                break;
            }
        }
        self.scope_depth -= 1;
    }

    fn declare_local(&mut self, name: &str, line: usize) -> Result<u16, ScriptError> {
        let slot = self.next_slot;
        self.next_slot = self.next_slot.checked_add(1).ok_or_else(|| ScriptError::Compile {
            line,
            message: "too many local variables in function".into(),
        })?;
        self.locals.push(LocalSlot {
            name: name.to_string(),
            slot,
            depth: self.scope_depth,
        });
        Ok(slot)
    }

    fn resolve_local(&self, name: &str) -> Option<u16> {
        self.locals.iter().rev().find(|l| l.name == name).map(|l| l.slot)
    }

    fn compile_stmt(&mut self, stmt: &Stmt) -> Result<(), ScriptError> {
        match stmt {
            Stmt::FnDecl { line, .. } => Err(ScriptError::Compile {
                line: *line,
                message: "nested function declarations are not supported".into(),
            }),
            Stmt::Let { name, init, line } => {
                self.compile_expr(init)?;
                if self.is_function || self.scope_depth > 0 {
                    let slot = self.declare_local(name, *line)?;
                    self.chunk.emit(OpCode::StoreLocal(slot));
                    self.chunk.emit(OpCode::Pop);
                } else {
                    let slot = self.compiler.register_global(name);
                    self.chunk.emit(OpCode::StoreGlobal(slot));
                    self.chunk.emit(OpCode::Pop);
                }
                Ok(())
            }
            Stmt::Block { statements, .. } => {
                self.begin_scope();
                for s in statements {
                    self.compile_stmt(s)?;
                }
                self.end_scope();
                Ok(())
            }
            Stmt::If { cond, then_branch, else_branch, .. } => {
                self.compile_expr(cond)?;
                let jump_to_else = self.chunk.emit(OpCode::JumpIfFalse(0));

                self.begin_scope();
                for s in then_branch {
                    self.compile_stmt(s)?;
                }
                self.end_scope();

                if let Some(else_stmts) = else_branch {
                    let jump_to_end = self.chunk.emit(OpCode::Jump(0));
                    let else_target = self.chunk.code.len() as u32;
                    self.chunk.patch_jump(jump_to_else, else_target);

                    self.begin_scope();
                    for s in else_stmts {
                        self.compile_stmt(s)?;
                    }
                    self.end_scope();

                    let end_target = self.chunk.code.len() as u32;
                    self.chunk.patch_jump(jump_to_end, end_target);
                } else {
                    let end_target = self.chunk.code.len() as u32;
                    self.chunk.patch_jump(jump_to_else, end_target);
                }
                Ok(())
            }
            Stmt::While { cond, body, .. } => {
                let loop_start = self.chunk.code.len() as u32;
                self.compile_expr(cond)?;
                let exit_jump = self.chunk.emit(OpCode::JumpIfFalse(0));

                self.begin_scope();
                for s in body {
                    self.compile_stmt(s)?;
                }
                self.end_scope();

                self.chunk.emit(OpCode::Jump(loop_start));
                let loop_end = self.chunk.code.len() as u32;
                self.chunk.patch_jump(exit_jump, loop_end);
                Ok(())
            }
            Stmt::Return { value, .. } => {
                if let Some(expr) = value {
                    self.compile_expr(expr)?;
                } else {
                    let null_idx = self.chunk.add_constant(Value::Null);
                    self.chunk.emit(OpCode::LoadConst(null_idx));
                }
                self.chunk.emit(OpCode::Return);
                Ok(())
            }
            Stmt::Expr { expr, .. } => {
                self.compile_expr(expr)?;
                self.chunk.emit(OpCode::Pop);
                Ok(())
            }
        }
    }

    fn compile_expr(&mut self, expr: &Expr) -> Result<(), ScriptError> {
        match expr {
            Expr::Literal { value, .. } => {
                let val = match value {
                    Literal::Float(v) => Value::Float(*v),
                    Literal::Bool(b) => Value::Bool(*b),
                    Literal::Str(s) => Value::Str(s.clone()),
                    Literal::Null => Value::Null,
                };
                let idx = self.chunk.add_constant(val);
                self.chunk.emit(OpCode::LoadConst(idx));
                Ok(())
            }
            Expr::Ident { name, line } => {
                if let Some(slot) = self.resolve_local(name) {
                    self.chunk.emit(OpCode::LoadLocal(slot));
                    Ok(())
                } else if let Some(&slot) = self.compiler.global_indices.get(name) {
                    self.chunk.emit(OpCode::LoadGlobal(slot));
                    Ok(())
                } else {
                    Err(ScriptError::Compile {
                        line: *line,
                        message: format!("undefined variable '{name}'"),
                    })
                }
            }
            Expr::Assign { name, value, line } => {
                self.compile_expr(value)?;
                if let Some(slot) = self.resolve_local(name) {
                    self.chunk.emit(OpCode::StoreLocal(slot));
                    Ok(())
                } else if let Some(&slot) = self.compiler.global_indices.get(name) {
                    self.chunk.emit(OpCode::StoreGlobal(slot));
                    Ok(())
                } else {
                    Err(ScriptError::Compile {
                        line: *line,
                        message: format!("cannot assign to undefined variable '{name}'"),
                    })
                }
            }
            Expr::Unary { op, operand, .. } => {
                self.compile_expr(operand)?;
                match op {
                    UnaryOp::Neg => {
                        self.chunk.emit(OpCode::Neg);
                    }
                    UnaryOp::Not => {
                        self.chunk.emit(OpCode::Not);
                    }
                }
                Ok(())
            }
            Expr::Binary { op: BinaryOp::And, left, right, .. } => {
                // Short-circuit logical AND
                self.compile_expr(left)?;
                let jump_false = self.chunk.emit(OpCode::JumpIfFalse(0));
                self.compile_expr(right)?;
                let jump_end = self.chunk.emit(OpCode::Jump(0));
                let false_label = self.chunk.code.len() as u32;
                self.chunk.patch_jump(jump_false, false_label);
                let false_const = self.chunk.add_constant(Value::Bool(false));
                self.chunk.emit(OpCode::LoadConst(false_const));
                let end_label = self.chunk.code.len() as u32;
                self.chunk.patch_jump(jump_end, end_label);
                Ok(())
            }
            Expr::Binary { op: BinaryOp::Or, left, right, .. } => {
                // Short-circuit logical OR
                self.compile_expr(left)?;
                self.chunk.emit(OpCode::Not);
                let jump_true = self.chunk.emit(OpCode::JumpIfFalse(0));
                self.compile_expr(right)?;
                let jump_end = self.chunk.emit(OpCode::Jump(0));
                let true_label = self.chunk.code.len() as u32;
                self.chunk.patch_jump(jump_true, true_label);
                let true_const = self.chunk.add_constant(Value::Bool(true));
                self.chunk.emit(OpCode::LoadConst(true_const));
                let end_label = self.chunk.code.len() as u32;
                self.chunk.patch_jump(jump_end, end_label);
                Ok(())
            }
            Expr::Binary { op, left, right, .. } => {
                self.compile_expr(left)?;
                self.compile_expr(right)?;
                match op {
                    BinaryOp::Add => {
                        self.chunk.emit(OpCode::Add);
                    }
                    BinaryOp::Sub => {
                        self.chunk.emit(OpCode::Sub);
                    }
                    BinaryOp::Mul => {
                        self.chunk.emit(OpCode::Mul);
                    }
                    BinaryOp::Div => {
                        self.chunk.emit(OpCode::Div);
                    }
                    BinaryOp::Mod => {
                        self.chunk.emit(OpCode::Mod);
                    }
                    BinaryOp::Eq => {
                        self.chunk.emit(OpCode::Eq);
                    }
                    BinaryOp::Ne => {
                        self.chunk.emit(OpCode::Eq);
                        self.chunk.emit(OpCode::Not);
                    }
                    BinaryOp::Lt => {
                        self.chunk.emit(OpCode::Lt);
                    }
                    BinaryOp::Le => {
                        self.chunk.emit(OpCode::Gt);
                        self.chunk.emit(OpCode::Not);
                    }
                    BinaryOp::Gt => {
                        self.chunk.emit(OpCode::Gt);
                    }
                    BinaryOp::Ge => {
                        self.chunk.emit(OpCode::Lt);
                        self.chunk.emit(OpCode::Not);
                    }
                    BinaryOp::And | BinaryOp::Or => unreachable!(),
                }
                Ok(())
            }
            Expr::Call { callee, args, line } => {
                let arg_count = u8::try_from(args.len()).map_err(|_| ScriptError::Compile {
                    line: *line,
                    message: format!("too many arguments in call to '{callee}'"),
                })?;

                if let Some(&sig) = self.compiler.functions.get(callee) {
                    if arg_count != sig.arity {
                        return Err(ScriptError::Compile {
                            line: *line,
                            message: format!(
                                "function '{callee}' expects {} arguments, got {arg_count}",
                                sig.arity
                            ),
                        });
                    }
                    for arg in args {
                        self.compile_expr(arg)?;
                    }
                    self.chunk.emit(OpCode::Call { func_idx: sig.index, arg_count });
                    Ok(())
                } else if let Some(native) = NativeFn::from_name(callee) {
                    let (min_a, max_a) = native.arity_range();
                    let valid = if native == NativeFn::SetScale {
                        arg_count == 1 || arg_count == 3
                    } else {
                        arg_count >= min_a && arg_count <= max_a
                    };
                    if !valid {
                        return Err(ScriptError::Compile {
                            line: *line,
                            message: format!(
                                "native '{callee}' expects {min_a}..={max_a} arguments, got {arg_count}"
                            ),
                        });
                    }
                    for arg in args {
                        self.compile_expr(arg)?;
                    }
                    self.chunk.emit(OpCode::CallNative { native, arg_count });
                    Ok(())
                } else {
                    Err(ScriptError::Compile {
                        line: *line,
                        message: format!("undefined function '{callee}'"),
                    })
                }
            }
        }
    }
}
