// FornaxScript (.fx) — Live Orbital Sentinel Behavior
// Compiled to bytecode and executed per frame by fornax-script's sandboxed VM.

fn on_update() {
    let radius = 4.6;
    let speed = 0.85;
    let angle = time * speed;
    let x = cos(angle) * radius;
    let z = sin(angle) * radius;
    let y = 2.6 + sin(time * 2.2) * 0.45;
    set_pos(x, y, z);
    set_rot_y(-angle);
}
