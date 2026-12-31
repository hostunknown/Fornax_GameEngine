//! # `fornax-script`
//!
//! Native **FornaxScript (`.fx`)** compiler and sandboxed bytecode virtual machine for
//! **Fornax Game Engine**, with zero external scripting VM dependencies.

pub mod bytecode;
pub mod compiler;
pub mod lexer;
pub mod parser;
pub mod vm;

pub use bytecode::{Chunk, CompiledFunction, CompiledScript, NativeFn, OpCode, Value};
pub use compiler::Compiler;
pub use lexer::{Lexer, ScriptError, Span, Token, TokenKind};
pub use parser::{BinaryOp, Expr, Literal, Parser, Program, Stmt, UnaryOp};
pub use vm::{EntityScriptHost, ScriptHost, ScriptVm};

use fornax_core::{LogLevel, LogRing};
use fornax_ecs::{Entity, LocalTransform, World};
use fornax_math::Transform;
use serde::{Deserialize, Serialize};

/// Compiles `.fx` source text into a [`CompiledScript`] (lex -> parse -> bytecode emit).
pub fn compile_script(source: &str) -> Result<CompiledScript, ScriptError> {
    let tokens = Lexer::new(source).tokenize()?;
    let program = Parser::new(tokens).parse_program()?;
    Compiler::compile(&program)
}

/// ECS component attaching a hot-reloadable FornaxScript (`.fx`) behavior to an entity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScriptComponent {
    pub source: String,
    #[serde(skip)]
    pub compiled: Option<CompiledScript>,
    pub enabled: bool,
}

impl ScriptComponent {
    /// Creates an enabled component and immediately compiles `source` when valid.
    pub fn new(source: impl Into<String>) -> Self {
        let source = source.into();
        let compiled = compile_script(&source).ok();
        Self { source, compiled, enabled: true }
    }

    /// Creates an enabled component, returning any compile error immediately.
    pub fn try_new(source: impl Into<String>) -> Result<Self, ScriptError> {
        let source = source.into();
        let compiled = Some(compile_script(&source)?);
        Ok(Self { source, compiled, enabled: true })
    }

    /// Hot-reloads the component with new `.fx` source code, preserving previous bytecode on error.
    pub fn reload(&mut self, new_source: impl Into<String>) -> Result<(), ScriptError> {
        let new_source = new_source.into();
        let compiled = compile_script(&new_source)?;
        self.source = new_source;
        self.compiled = Some(compiled);
        Ok(())
    }

    /// Ensures the script is compiled (useful after deserialization) and returns a reference.
    pub fn ensure_compiled(&mut self) -> Result<&CompiledScript, ScriptError> {
        if self.compiled.is_none() {
            self.compiled = Some(compile_script(&self.source)?);
        }
        Ok(self.compiled.as_ref().expect("just compiled"))
    }
}

struct WorldScriptHost<'a> {
    time: f64,
    dt: f64,
    entity_id: u64,
    transform: Transform,
    log_ring: Option<&'a LogRing>,
}

impl ScriptHost for WorldScriptHost<'_> {
    fn time(&self) -> f64 {
        self.time
    }

    fn dt(&self) -> f64 {
        self.dt
    }

    fn entity_id(&self) -> u64 {
        self.entity_id
    }

    fn transform(&self) -> Transform {
        self.transform
    }

    fn set_transform(&mut self, transform: Transform) {
        self.transform = transform;
    }

    fn log(&mut self, message: &str) {
        if let Some(ring) = self.log_ring {
            ring.push(LogLevel::Info, "script", message);
        }
    }
}

/// Executes all enabled [`ScriptComponent`]s attached to entities with [`LocalTransform`].
///
/// If a script defines an `on_update()` function, it is invoked; otherwise the top-level chunk runs.
pub fn step_world_scripts(
    world: &mut World,
    vm: &mut ScriptVm,
    time: f64,
    dt: f64,
    log_ring: Option<&LogRing>,
) -> Vec<(Entity, ScriptError)> {
    let mut work: Vec<(Entity, CompiledScript, Transform)> = Vec::new();
    let mut errors = Vec::new();

    for (entity, script) in world.query_1_mut::<ScriptComponent>() {
        if !script.enabled {
            continue;
        }
        if let Err(err) = script.ensure_compiled() {
            if let Some(ring) = log_ring {
                ring.push(LogLevel::Error, "script", format!("{entity}: {err}"));
            }
            errors.push((entity, err));
        }
    }

    for (entity, script, local_tf) in world.query_2::<ScriptComponent, LocalTransform>() {
        if script.enabled
            && let Some(compiled) = &script.compiled
        {
            work.push((entity, compiled.clone(), local_tf.0));
        }
    }

    for (entity, compiled, transform) in work {
        let mut host = WorldScriptHost {
            time,
            dt,
            entity_id: entity.to_bits(),
            transform,
            log_ring,
        };
        let result = if compiled.find_function("on_update").is_some() {
            vm.call(&compiled, "on_update", &[], &mut host)
        } else {
            vm.execute(&compiled, &mut host)
        };
        match result {
            Ok(_) => {
                if let Some(local_tf) = world.get_mut::<LocalTransform>(entity) {
                    local_tf.0 = host.transform;
                }
            }
            Err(err) => {
                if let Some(ring) = log_ring {
                    ring.push(LogLevel::Error, "script", format!("{entity}: {err}"));
                }
                errors.push((entity, err));
            }
        }
    }

    errors
}

#[cfg(test)]
mod tests {
    use super::*;
    use fornax_math::{Quat, Vec3};

    #[test]
    fn fibonacci_recursive_and_iterative_loops() {
        let src = r#"
            fn fib_rec(n) {
                if n <= 1 {
                    return n;
                }
                return fib_rec(n - 1) + fib_rec(n - 2);
            }

            fn fib_iter(n) {
                let a = 0;
                let b = 1;
                let i = 0;
                while i < n {
                    let next = a + b;
                    a = b;
                    b = next;
                    i = i + 1;
                }
                return a;
            }
        "#;
        let script = compile_script(src).expect("should compile");
        let mut vm = ScriptVm::new();
        let mut host = EntityScriptHost::default();

        let rec = vm.call(&script, "fib_rec", &[Value::Float(10.0)], &mut host).unwrap();
        let iter = vm.call(&script, "fib_iter", &[Value::Float(10.0)], &mut host).unwrap();
        assert_eq!(rec, Value::Float(55.0));
        assert_eq!(iter, Value::Float(55.0));
    }

    #[test]
    fn conditionals_boolean_short_circuit_and_precedence() {
        let src = r#"
            fn classify(x) {
                if x < 0 && x != -99 {
                    return -1;
                } else if x == 0 || x == -99 {
                    return 0;
                } else {
                    return 1 + 2 * 3;
                }
            }

            let guard_called = false;
            fn side_effect() {
                guard_called = true;
                return true;
            }

            let a = false && side_effect();
            let b = true || side_effect();
            return classify(5);
        "#;
        let script = compile_script(src).unwrap();
        let mut vm = ScriptVm::new();
        let mut host = EntityScriptHost::default();

        let top = vm.execute(&script, &mut host).unwrap();
        assert_eq!(top, Value::Float(7.0));
        assert_eq!(vm.get_global(&script, "guard_called"), Some(&Value::Bool(false)));
        assert_eq!(vm.get_global(&script, "a"), Some(&Value::Bool(false)));
        assert_eq!(vm.get_global(&script, "b"), Some(&Value::Bool(true)));

        assert_eq!(
            vm.call(&script, "classify", &[Value::Float(-5.0)], &mut host).unwrap(),
            Value::Float(-1.0)
        );
        assert_eq!(
            vm.call(&script, "classify", &[Value::Float(-99.0)], &mut host).unwrap(),
            Value::Float(0.0)
        );
    }

    #[test]
    fn math_natives_accuracy() {
        let src = r#"
            let s = sin(0.0) + cos(0.0);
            let a = abs(-12.5);
            let r = sqrt(81.0);
            let c = clamp(15.0, 0.0, 10.0);
            let l = lerp(2.0, 6.0, 0.25);
            let mn = min(9.0, 4.0);
            let mx = max(9.0, 4.0);
            return s + a + r + c + l + mn + mx;
        "#;
        let script = compile_script(src).unwrap();
        let mut vm = ScriptVm::new();
        let mut host = EntityScriptHost::default();

        let res = vm.execute(&script, &mut host).unwrap().as_f64().unwrap();
        // 1.0 + 12.5 + 9.0 + 10.0 + 3.0 + 4.0 + 9.0 = 48.5
        assert!((res - 48.5).abs() < 1e-9, "got {res}");
    }

    #[test]
    fn entity_transform_mutation_and_console_log() {
        let src = r#"
            let x = get_pos_x() + 2.0 * dt;
            let y = sin(time) * 3.0;
            let z = get_pos_z() - 1.5;
            set_pos(x, y, z);
            set_rot_y(1.5707963);
            set_scale(2.5);
            log("moved entity " + entity_id);
        "#;
        let mut comp = ScriptComponent::try_new(src).unwrap();
        let mut vm = ScriptVm::new();
        let mut host = EntityScriptHost::new(
            42,
            Transform::from_xyz(1.0, 0.0, 4.0),
            core::f64::consts::FRAC_PI_2,
            0.5,
        );

        vm.execute(comp.ensure_compiled().unwrap(), &mut host).unwrap();
        assert!((host.transform.translation.x - 2.0).abs() < 1e-5);
        assert!((host.transform.translation.y - 3.0).abs() < 1e-5);
        assert!((host.transform.translation.z - 2.5).abs() < 1e-5);
        assert!((host.transform.scale - Vec3::splat(2.5)).length() < 1e-5);
        let expected_rot = Quat::from_rotation_y(core::f32::consts::FRAC_PI_2);
        assert!(host.transform.rotation.dot(expected_rot).abs() > 0.9999);
        assert_eq!(host.logs, vec!["moved entity 42"]);

        // Hot-reload test
        comp.reload("set_pos(9.0, 8.0, 7.0);").unwrap();
        vm.execute(comp.compiled.as_ref().unwrap(), &mut host).unwrap();
        assert_eq!(host.transform.translation, Vec3::new(9.0, 8.0, 7.0));
    }

    #[test]
    fn infinite_loop_instruction_limit_guard() {
        let src = r#"
            let i = 0;
            while true {
                i = i + 1;
            }
        "#;
        let script = compile_script(src).unwrap();
        let mut vm = ScriptVm::with_max_instructions(500);
        let mut host = EntityScriptHost::default();

        let err = vm.execute(&script, &mut host).unwrap_err();
        assert_eq!(err, ScriptError::InstructionLimitExceeded(500));
    }

    #[test]
    fn world_script_system_updates_ecs_transforms() {
        let mut world = World::new();
        let e = world.spawn_2(
            LocalTransform(Transform::from_xyz(0.0, 0.0, 0.0)),
            ScriptComponent::try_new(
                r#"
                fn on_update() {
                    set_pos(get_pos_x() + 10.0 * dt, 1.0, 0.0);
                    log("tick");
                }
                "#,
            )
            .unwrap(),
        );

        let mut vm = ScriptVm::new();
        let ring = LogRing::new(16);
        let errs = step_world_scripts(&mut world, &mut vm, 0.1, 0.1, Some(&ring));
        assert!(errs.is_empty());
        let tf = world.get::<LocalTransform>(e).unwrap().0;
        assert!((tf.translation.x - 1.0).abs() < 1e-5);
        assert!((tf.translation.y - 1.0).abs() < 1e-5);
        assert_eq!(ring.snapshot(10).len(), 1);
    }
}
