//! Interactive first-person player controller and autonomous AI humanoid walker
//! grounded on the Radiance Mesh [`CollisionMesh`].
//!
//! Coordinate convention (COLMAP): `-Z` is up, `+Z` is gravity down.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::{Mat4, Quat, Vec3};
use rmesh_anim::GltfScene;
use rmesh_compositor::{CharShadowUniforms, ContactShadow, SceneLamp, SceneLightUniforms};
use rmesh_interact::{Primitive, PrimitiveKind, Transform};

use crate::flare::CollisionMesh;
use crate::hdri::{HdriPreset, HdriSettings};

/// Continuous player movement input for one frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct MoveInput {
    /// Forward/backward axis in `[-1, 1]` (`+1` = W).
    pub forward: f32,
    /// Right/left strafe axis in `[-1, 1]` (`+1` = D).
    pub right: f32,
    pub sprint: bool,
    pub jump: bool,
}

/// First-person grounded character controller with optional handheld flashlight.
#[derive(Debug, Clone)]
pub struct FirstPersonPlayer {
    pub feet_pos: Vec3,
    pub velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub grounded: bool,
    pub eye_height: f32,
    pub radius: f32,
    pub walk_speed: f32,
    pub sprint_multiplier: f32,
    pub jump_speed: f32,
    pub gravity: f32,
    pub bob_phase: f32,
    pub bob_amount: f32,
    pub flashlight_on: bool,
    pub flashlight_intensity: f32,
    pub flashlight_color: [f32; 3],
    pub flashlight_cone_cos: f32,
}

impl FirstPersonPlayer {
    /// Spawn a first-person player directly beneath `cam_pos`, auto-calibrating eye height
    /// and movement speeds to the scene's scale.
    pub fn spawn_from_camera(
        cam_pos: Vec3,
        cam_forward: Vec3,
        collision: Option<&CollisionMesh>,
    ) -> Self {
        let mut yaw = cam_forward.y.atan2(cam_forward.x);
        if !yaw.is_finite() {
            yaw = 0.0;
        }
        let pitch = (-cam_forward.z).clamp(-0.95, 0.95).asin();
        let pitch = if pitch.is_finite() { pitch } else { 0.0 };

        // Probe downward from camera to infer floor Z and standing eye height.
        let cam_ring = cam_pos.truncate().length();
        let ring_eye_hint = if cam_ring > 1.5 && cam_ring < 25.0 {
            1.48 * (cam_ring / 4.0).clamp(0.65, 1.25)
        } else {
            1.55
        };
        let (feet_pos, eye_height) = if let Some(mesh) = collision {
            if let Some((gz, _)) = mesh.ground_probe(cam_pos, 0.2, 12.0, 0.45) {
                let raw_h = (gz - cam_pos.z).clamp(0.45, 2.8);
                // Photographers often hold the capture camera below eye level (e.g. waist-high
                // framing a bench or bicycle). Lift crouched heights to natural human stature.
                let h = if raw_h < 1.25 {
                    raw_h.max(ring_eye_hint).clamp(1.15, 2.2)
                } else {
                    raw_h
                };
                (Vec3::new(cam_pos.x, cam_pos.y, gz), h)
            } else {
                // Fallback: search a small ring around camera for solid ground
                let mut found = None;
                for r in [0.5f32, 1.2, 2.5, 4.0] {
                    for k in 0..8 {
                        let a = k as f32 * (TAU / 8.0);
                        let p = Vec3::new(cam_pos.x + r * a.cos(), cam_pos.y + r * a.sin(), cam_pos.z);
                        if let Some((gz, _)) = mesh.ground_probe(p, 1.5, 12.0, 0.45) {
                            let raw_h = (gz - cam_pos.z).abs().clamp(0.6, 2.2);
                            let h = if raw_h < 1.25 {
                                raw_h.max(ring_eye_hint).clamp(1.15, 2.2)
                            } else {
                                raw_h
                            };
                            found = Some((Vec3::new(p.x, p.y, gz), h));
                            break;
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
                found.unwrap_or((Vec3::new(cam_pos.x, cam_pos.y, cam_pos.z + 1.6), 1.6))
            }
        } else {
            (Vec3::new(cam_pos.x, cam_pos.y, cam_pos.z + 1.6), 1.6)
        };

        let scale = eye_height / 1.6;
        Self {
            feet_pos,
            velocity: Vec3::ZERO,
            yaw,
            pitch,
            grounded: true,
            eye_height,
            radius: 0.28 * scale,
            walk_speed: 2.2 * scale,
            sprint_multiplier: 1.75,
            jump_speed: 4.2 * scale.sqrt(),
            gravity: 9.81 * scale,
            bob_phase: 0.0,
            bob_amount: 0.025 * scale,
            flashlight_on: false,
            flashlight_intensity: (2.2 * scale * scale).clamp(0.4, 8.0),
            flashlight_color: [1.0, 0.94, 0.84],
            flashlight_cone_cos: 0.86, // ~30 deg half-angle beam
        }
    }

    pub fn look_delta(&mut self, dx: f32, dy: f32) {
        let sens = 0.0025;
        self.yaw += dx * sens;
        self.pitch = (self.pitch - dy * sens).clamp(-FRAC_PI_2 + 0.03, FRAC_PI_2 - 0.03);
    }

    /// Unit forward look direction in COLMAP (`-Z` up).
    pub fn forward(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(
            cp * self.yaw.cos(),
            cp * self.yaw.sin(),
            -self.pitch.sin(),
        )
        .normalize()
    }

    /// Horizontal forward and right unit vectors in XY plane.
    pub fn basis_xy(&self) -> (Vec3, Vec3) {
        let fwd = Vec3::new(self.yaw.cos(), self.yaw.sin(), 0.0);
        let right = Vec3::new(-self.yaw.sin(), self.yaw.cos(), 0.0);
        (fwd, right)
    }

    /// Current eye position including gentle walking head-bob.
    pub fn eye_position(&self) -> Vec3 {
        let bob_z = if self.grounded {
            -self.bob_phase.sin().abs() * self.bob_amount
        } else {
            0.0
        };
        Vec3::new(
            self.feet_pos.x,
            self.feet_pos.y,
            self.feet_pos.z - self.eye_height + bob_z,
        )
    }

    /// Advance first-person physics, wall sliding, step-up, and ground locking.
    pub fn tick(&mut self, dt: f32, input: MoveInput, collision: Option<&CollisionMesh>) {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }
        let (fwd, right) = self.basis_xy();
        let mut wish = fwd * input.forward + right * input.right;
        if wish.length_squared() > 1.0 {
            wish = wish.normalize();
        }
        let target_speed = self.walk_speed * if input.sprint { self.sprint_multiplier } else { 1.0 };
        let target_v = wish * target_speed;

        // Smooth acceleration & crisp stopping
        let accel = if self.grounded { 14.0 } else { 4.5 };
        let blend = (accel * dt).min(1.0);
        self.velocity.x += (target_v.x - self.velocity.x) * blend;
        self.velocity.y += (target_v.y - self.velocity.y) * blend;

        if self.grounded && input.jump {
            self.velocity.z = -self.jump_speed;
            self.grounded = false;
        }
        self.velocity.z += self.gravity * dt;

        // Propose new feet position
        self.feet_pos += self.velocity * dt;

        if let Some(mesh) = collision {
            // Horizontal capsule wall sliding: test waist & chest spheres
            for h_frac in [0.45f32, 0.80] {
                let c = Vec3::new(
                    self.feet_pos.x,
                    self.feet_pos.y,
                    self.feet_pos.z - self.eye_height * h_frac,
                );
                let (resolved, push) = mesh.sphere_depentrate(c, self.radius);
                let dx = resolved.x - c.x;
                let dy = resolved.y - c.y;
                if dx * dx + dy * dy > 1e-10 {
                    self.feet_pos.x += dx;
                    self.feet_pos.y += dy;
                    let horiz_n = Vec3::new(push.x, push.y, 0.0).normalize_or_zero();
                    let vn = self.velocity.x * horiz_n.x + self.velocity.y * horiz_n.y;
                    if vn < 0.0 {
                        self.velocity.x -= vn * horiz_n.x;
                        self.velocity.y -= vn * horiz_n.y;
                    }
                }
            }

            // Ground probe (step-up up to 0.22 * eye_height so floaters don't lift the player)
            let step_up = self.eye_height * 0.22;
            let snap_down = if self.grounded {
                self.eye_height * 0.28
            } else {
                0.08 * self.eye_height
            };
            if let Some((gz, _normal)) = mesh.ground_probe(self.feet_pos, step_up, snap_down, 0.55) {
                if self.velocity.z >= 0.0 && gz <= self.feet_pos.z + snap_down {
                    self.feet_pos.z = gz;
                    self.velocity.z = 0.0;
                    self.grounded = true;
                } else {
                    self.grounded = false;
                }
            } else {
                self.grounded = false;
            }
        }

        // Update walking head-bob phase
        let horiz_speed = Vec3::new(self.velocity.x, self.velocity.y, 0.0).length();
        if self.grounded && horiz_speed > 0.05 * self.walk_speed {
            self.bob_phase = (self.bob_phase + dt * (horiz_speed / self.walk_speed) * 9.5) % TAU;
        }
    }

    /// Build a `SpotLight` primitive representing the player's handheld flashlight
    /// (compatible with `LightBake` and `primitive.wgsl`).
    pub fn flashlight_primitive(&self) -> Option<Primitive> {
        if !self.flashlight_on {
            return None;
        }
        let eye = self.eye_position();
        let fwd = self.forward();
        let (_, right) = self.basis_xy();
        // Slight right-hand / waist offset so shadows reveal depth around objects
        let hand_pos = eye + right * (0.14 * self.eye_height) + Vec3::new(0.0, 0.0, 0.12 * self.eye_height)
            + fwd * (0.08 * self.eye_height);
        let mut p = Primitive::new(PrimitiveKind::SpotLight, "Player.Flashlight");
        p.transform.position = hand_pos;
        p.transform.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, fwd);
        p.transform.scale = Vec3::splat(0.01);
        p.color = Some([
            self.flashlight_color[0],
            self.flashlight_color[1],
            self.flashlight_color[2],
            self.flashlight_intensity,
        ]);
        Some(p)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WalkerBehavior {
    Idle { remaining: f32 },
    Walking { target: Vec3, stuck_timer: f32 },
    Jogging { target: Vec3, stuck_timer: f32 },
}

/// Autonomous humanoid character walking on the Radiance Mesh collision surface.
pub struct AiWalker {
    pub enabled: bool,
    pub position: Vec3,
    pub yaw: f32,
    pub speed: f32,
    pub scale: f32,
    pub ground_normal: Vec3,
    pub home_center: Vec3,
    pub patrol_radius: f32,
    /// Offset added to `yaw` so the loaded glTF model's local front faces world `+X` at `yaw=0`.
    /// For Soldier.glb (Y-up `-Z` front -> COLMAP `-Y` front), this is `+FRAC_PI_2`.
    pub model_yaw_offset: f32,
    pub behavior: WalkerBehavior,
    pub carry_lantern: bool,
    pub lantern_intensity: f32,
    clip_idle: Option<usize>,
    clip_walk: Option<usize>,
    clip_run: Option<usize>,
    rng_state: u64,
    last_progress_pos: Vec3,
}

impl AiWalker {
    /// Spawn the AI walker on solid ground in front of `player_pos` along `player_fwd`.
    pub fn spawn(
        player_pos: Vec3,
        player_fwd: Vec3,
        eye_height: f32,
        collision: Option<&CollisionMesh>,
        model: Option<&GltfScene>,
    ) -> Self {
        let scale = (eye_height / 1.55).clamp(0.45, 2.4);
        let fwd_xy = Vec3::new(player_fwd.x, player_fwd.y, 0.0).normalize_or_zero();
        let fwd_xy = if fwd_xy.length_squared() > 0.1 {
            fwd_xy
        } else {
            Vec3::X
        };
        let desired_dist = 2.6 * scale;
        let mut spawn_pos = Vec3::new(
            player_pos.x + fwd_xy.x * desired_dist,
            player_pos.y + fwd_xy.y * desired_dist,
            player_pos.z,
        );
        let mut ground_normal = Vec3::NEG_Z;

        if let Some(mesh) = collision {
            // Try preferred point in front of player, then fan out in an arc
            let mut found = None;
            let angles = [0.0f32, 0.35, -0.35, 0.7, -0.7, 1.2, -1.2, PI];
            let dists = [desired_dist, 1.8 * scale, 3.6 * scale, 1.2 * scale];
            'search: for &d in &dists {
                for &da in &angles {
                    let c = da.cos();
                    let s = da.sin();
                    let dir = Vec3::new(fwd_xy.x * c - fwd_xy.y * s, fwd_xy.x * s + fwd_xy.y * c, 0.0);
                    let p = Vec3::new(player_pos.x + dir.x * d, player_pos.y + dir.y * d, player_pos.z);
                    if let Some((gz, n)) = mesh.ground_probe(p, 1.2 * scale, 3.5 * scale, 0.55) {
                        if (gz - player_pos.z).abs() < 1.8 * scale {
                            found = Some((Vec3::new(p.x, p.y, gz), n));
                            break 'search;
                        }
                    }
                }
            }
            if let Some((p, n)) = found {
                spawn_pos = p;
                ground_normal = n;
            }
        }

        let face_player = (player_pos - spawn_pos).truncate();
        let yaw = if face_player.length_squared() > 1e-4 {
            face_player.y.atan2(face_player.x)
        } else {
            0.0
        };

        let mut walker = Self {
            enabled: true,
            position: spawn_pos,
            yaw,
            speed: 0.0,
            scale,
            ground_normal,
            home_center: spawn_pos,
            patrol_radius: 4.5 * scale,
            model_yaw_offset: FRAC_PI_2,
            behavior: WalkerBehavior::Idle { remaining: 0.6 },
            carry_lantern: false,
            lantern_intensity: (0.45 * scale * scale).clamp(0.06, 2.5),
            clip_idle: None,
            clip_walk: None,
            clip_run: None,
            rng_state: 0x9E37_79B9_7F4A_7C15,
            last_progress_pos: spawn_pos,
        };
        if let Some(m) = model {
            walker.bind_clips(m);
        }
        walker
    }

    pub fn bind_clips(&mut self, model: &GltfScene) {
        self.clip_idle = model.scene.find_clip("idle");
        self.clip_walk = model.scene.find_clip("walk");
        self.clip_run = model.scene.find_clip("run");
    }

    /// Adjust the character's real-world stature multiplier live (e.g. via UI scale slider).
    pub fn set_scale(&mut self, scale: f32) {
        let s = scale.clamp(0.25, 3.5);
        self.scale = s;
        self.patrol_radius = 4.5 * s;
        self.lantern_intensity = (0.45 * s * s).clamp(0.06, 3.0);
    }

    fn next_rand(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Pick a new walkable waypoint on `collision` near `home_center` (or current position).
    fn pick_waypoint(&mut self, collision: Option<&CollisionMesh>, player_pos: Vec3) -> Vec3 {
        let min_r = 1.4 * self.scale;
        let max_r = self.patrol_radius.max(2.5 * self.scale);
        let player_clearance = 1.1 * self.scale;

        for _ in 0..24 {
            let angle = self.next_rand() * TAU;
            let dist = min_r + self.next_rand() * (max_r - min_r);
            let cand = Vec3::new(
                self.home_center.x + angle.cos() * dist,
                self.home_center.y + angle.sin() * dist,
                self.position.z,
            );
            if cand.truncate().distance(player_pos.truncate()) < player_clearance {
                continue;
            }
            if cand.truncate().distance(self.position.truncate()) < 0.9 * self.scale {
                continue;
            }
            if let Some(mesh) = collision {
                if let Some((gz, _)) = mesh.ground_probe(cand, 1.2 * self.scale, 2.2 * self.scale, 0.55) {
                    if (gz - self.position.z).abs() > 1.2 * self.scale {
                        continue;
                    }
                    let waist = Vec3::new(cand.x, cand.y, gz - 0.85 * self.scale);
                    let (_, push) = mesh.sphere_depentrate(waist, 0.35 * self.scale);
                    if push.length_squared() < 1e-4 {
                        return Vec3::new(cand.x, cand.y, gz);
                    }
                }
            } else {
                return cand;
            }
        }
        // Fallback: gently walk back toward home_center
        self.home_center
    }

    /// Command the walker to walk over to a specific world target.
    pub fn walk_to(&mut self, target: Vec3, jog: bool) {
        self.last_progress_pos = self.position;
        self.behavior = if jog {
            WalkerBehavior::Jogging {
                target,
                stuck_timer: 0.0,
            }
        } else {
            WalkerBehavior::Walking {
                target,
                stuck_timer: 0.0,
            }
        };
    }

    pub fn state_label(&self) -> &'static str {
        if !self.enabled {
            return "Hidden";
        }
        match self.behavior {
            WalkerBehavior::Idle { .. } => "Idle",
            WalkerBehavior::Walking { .. } => "Walking",
            WalkerBehavior::Jogging { .. } => "Running",
        }
    }

    /// Advance AI steering, collision avoidance, ground snapping, and skeletal animation.
    pub fn tick(
        &mut self,
        dt: f32,
        player_feet: Vec3,
        collision: Option<&CollisionMesh>,
        model: &mut GltfScene,
    ) {
        if !self.enabled {
            return;
        }
        let dt = dt.clamp(0.0, 0.05);
        if self.clip_walk.is_none() && !model.scene.clips.is_empty() {
            self.bind_clips(model);
        }

        let walk_speed = 1.15 * self.scale;
        let run_speed = 2.35 * self.scale;
        let arrive_dist = 0.45 * self.scale;
        let player_personal_space = 1.05 * self.scale;

        let mut desired_speed = 0.0f32;
        let mut desired_dir = Vec3::ZERO;
        let mut want_clip = self.clip_idle.or(self.clip_walk).unwrap_or(0);

        match self.behavior {
            WalkerBehavior::Idle { remaining } => {
                let rem = remaining - dt;
                // Gently turn to glance toward player while idling if nearby
                let to_player = player_feet - self.position;
                let dist_p = to_player.truncate().length();
                if dist_p < 5.0 * self.scale && dist_p > 0.2 {
                    let target_yaw = to_player.y.atan2(to_player.x);
                    self.yaw = turn_toward(self.yaw, target_yaw, 1.8 * dt);
                }
                if rem <= 0.0 {
                    let target = self.pick_waypoint(collision, player_feet);
                    let jog = self.next_rand() < 0.25 && self.clip_run.is_some();
                    self.walk_to(target, jog);
                } else {
                    self.behavior = WalkerBehavior::Idle { remaining: rem };
                }
            }
            WalkerBehavior::Walking { target, stuck_timer }
            | WalkerBehavior::Jogging { target, stuck_timer } => {
                let is_jog = matches!(self.behavior, WalkerBehavior::Jogging { .. });
                let to_target = Vec3::new(target.x - self.position.x, target.y - self.position.y, 0.0);
                let dist = to_target.length();
                let to_player = Vec3::new(
                    player_feet.x - self.position.x,
                    player_feet.y - self.position.y,
                    0.0,
                );
                let dist_player = to_player.length();

                if dist < arrive_dist {
                    let pause = 1.2 + self.next_rand() * 2.4;
                    self.behavior = WalkerBehavior::Idle { remaining: pause };
                } else if dist_player < player_personal_space
                    && to_target.normalize_or_zero().dot(to_player.normalize_or_zero()) > 0.35
                {
                    // Pause politely instead of walking into the player
                    self.behavior = WalkerBehavior::Idle { remaining: 1.0 };
                } else {
                    let mut dir = to_target / dist;

                    // Forward obstacle feeler rays at waist height
                    if let Some(mesh) = collision {
                        let waist = Vec3::new(
                            self.position.x,
                            self.position.y,
                            self.position.z - 0.85 * self.scale,
                        );
                        let feeler_len = 0.95 * self.scale;
                        let blocked_fwd = mesh.ray_intersect(waist, dir, feeler_len).is_some();
                        if blocked_fwd {
                            let left = rotate_xy(dir, -0.65);
                            let right = rotate_xy(dir, 0.65);
                            let hit_l = mesh.ray_intersect(waist, left, feeler_len * 1.1);
                            let hit_r = mesh.ray_intersect(waist, right, feeler_len * 1.1);
                            dir = match (hit_l, hit_r) {
                                (None, Some(_)) => left,
                                (Some(_), None) => right,
                                (Some(tl), Some(tr)) => {
                                    if tl > tr { left } else { right }
                                }
                                (None, None) => left,
                            };
                        }
                    }

                    // Gentle repulsion from player if passing close
                    if dist_player < 1.5 * self.scale && dist_player > 1e-3 {
                        let away = -to_player / dist_player;
                        dir = (dir + away * 0.6).normalize_or_zero();
                    }

                    desired_dir = dir;
                    desired_speed = if is_jog { run_speed } else { walk_speed };
                    want_clip = if is_jog {
                        self.clip_run.or(self.clip_walk).unwrap_or(0)
                    } else {
                        self.clip_walk.unwrap_or(0)
                    };

                    // Detect getting stuck against complex scanned geometry
                    let moved = self.position.truncate().distance(self.last_progress_pos.truncate());
                    let new_stuck = if moved > 0.25 * self.scale {
                        self.last_progress_pos = self.position;
                        0.0
                    } else {
                        stuck_timer + dt
                    };
                    if new_stuck > 1.3 {
                        let pause = 0.6 + self.next_rand() * 1.0;
                        self.behavior = WalkerBehavior::Idle { remaining: pause };
                    } else if is_jog {
                        self.behavior = WalkerBehavior::Jogging {
                            target,
                            stuck_timer: new_stuck,
                        };
                    } else {
                        self.behavior = WalkerBehavior::Walking {
                            target,
                            stuck_timer: new_stuck,
                        };
                    }
                }
            }
        }

        // Smooth acceleration & heading turn
        self.speed += (desired_speed - self.speed) * (8.0 * dt).min(1.0);
        if desired_dir.length_squared() > 1e-4 {
            let target_yaw = desired_dir.y.atan2(desired_dir.x);
            self.yaw = turn_toward(self.yaw, target_yaw, 4.8 * dt);
        }

        // Advance along current facing
        if self.speed > 0.02 * self.scale {
            let fwd = Vec3::new(self.yaw.cos(), self.yaw.sin(), 0.0);
            let next_xy = self.position + fwd * (self.speed * dt);
            if let Some(mesh) = collision {
                let mut p = next_xy;
                let waist = Vec3::new(p.x, p.y, p.z - 0.85 * self.scale);
                let (resolved, _) = mesh.sphere_depentrate(waist, 0.30 * self.scale);
                p.x = resolved.x;
                p.y = resolved.y;

                // Keep walker on solid ground; ankle-to-shin step-up handles uneven
                // scanned dirt/grass while preventing climbing onto overhead floaters.
                let max_step_up = 0.28 * self.scale;
                let max_step_down = 0.45 * self.scale;
                if let Some((gz, n)) = mesh.ground_probe(p, max_step_up, max_step_down, 0.55) {
                    if (gz - self.position.z).abs() <= max_step_down {
                        let follow = if gz < p.z {
                            (28.0 * dt).min(1.0)
                        } else {
                            (18.0 * dt).min(1.0)
                        };
                        p.z += (gz - p.z) * follow;
                        self.position = p;
                        self.ground_normal =
                            self.ground_normal.lerp(n, (10.0 * dt).min(1.0)).normalize_or_zero();
                    } else {
                        self.behavior = WalkerBehavior::Idle { remaining: 0.4 };
                        self.speed = 0.0;
                    }
                } else {
                    // Edge of scanned floor — turn around and pick a new point
                    self.behavior = WalkerBehavior::Idle { remaining: 0.4 };
                    self.speed = 0.0;
                }
            } else {
                self.position = next_xy;
            }
        }

        // Select and blend animation clip, matching playback speed to ground velocity
        if want_clip < model.scene.clips.len() {
            model.scene.transition_to_clip(want_clip, 0.22);
        }
        let anim_speed = match self.behavior {
            WalkerBehavior::Idle { .. } => 1.0,
            WalkerBehavior::Walking { .. } => (self.speed / walk_speed).clamp(0.55, 1.45),
            WalkerBehavior::Jogging { .. } => (self.speed / run_speed).clamp(0.65, 1.35),
        };
        model.scene.playback.speed = anim_speed;
        model.scene.playback.looping = true;

        // Place root node at walker's feet in COLMAP coordinates (+Z slight sole plant so
        // boots sit firmly into grass/dirt rather than hovering on uneven scanned slopes).
        if let Some(root) = model.scene.nodes.first_mut() {
            root.local_transform = Transform {
                position: self.position + Vec3::new(0.0, 0.0, 0.025 * self.scale),
                rotation: Quat::from_rotation_z(self.yaw + self.model_yaw_offset),
                scale: Vec3::splat(self.scale),
            };
            root.edit_transform = glam::Mat4::IDENTITY;
        }
        model.scene.update(dt);
    }

    /// World-space torso center (useful for evaluating per-lamp shadow rays onto the walker).
    pub fn torso_position(&self) -> Vec3 {
        Vec3::new(self.position.x, self.position.y, self.position.z - 0.95 * self.scale)
    }

    /// Soft ground contact shadow under the walker's feet.
    pub fn contact_shadow(&self) -> ContactShadow {
        ContactShadow {
            center: self.position,
            normal: self.ground_normal,
            radius: 0.68 * self.scale,
            opacity: 0.72,
            softness: 1.4,
        }
    }

    /// Optional warm lantern point light carried slightly ahead of the walker's hand so
    /// the 5 ms dynamic light baker lights the Radiance Mesh around them as they patrol.
    pub fn lantern_primitive(&self) -> Option<Primitive> {
        if !self.enabled || !self.carry_lantern {
            return None;
        }
        let fwd = Vec3::new(self.yaw.cos(), self.yaw.sin(), 0.0);
        let right = Vec3::new(-self.yaw.sin(), self.yaw.cos(), 0.0);
        let pos = self.position
            + Vec3::new(0.0, 0.0, -1.15 * self.scale)
            + fwd * (0.45 * self.scale)
            + right * (0.32 * self.scale);
        let mut p = Primitive::new(PrimitiveKind::PointLight, "Walker.Lantern");
        p.transform.position = pos;
        p.transform.scale = Vec3::splat(0.025 * self.scale);
        p.color = Some([1.0, 0.78, 0.48, self.lantern_intensity]);
        Some(p)
    }
}

/// Assemble [`SceneLightUniforms`] for PBR primitive shading from live HDRI settings,
/// explicit scene lamps (point/spot lights, torches, flashlight), and optional BVH
/// shadow occlusion sampled at `shadow_probe_pos` (e.g. the AI walker's torso).
pub fn build_primitive_scene_lighting(
    eye_pos: Vec3,
    hdri: Option<HdriSettings>,
    primitives: &[Primitive],
    collision: Option<&CollisionMesh>,
    shadow_probe_pos: Option<Vec3>,
) -> SceneLightUniforms {
    let mut out = SceneLightUniforms {
        eye_pos: [eye_pos.x, eye_pos.y, eye_pos.z, 0.0],
        ..Default::default()
    };
    if let Some(h) = hdri {
        let eu = h.to_uniform();
        out.env_params0 = eu.params0;
        out.env_params1 = [eu.params1[0], eu.params1[1], eu.params1[2], 0.0];
    } else {
        out.env_params0 = [0.0, 1.0, 0.0, 7.0];
        out.env_params1 = [1.0, 1.0, 1.0, 0.0];
    }

    let mut count = 0usize;
    for p in primitives {
        if count >= 16 {
            break;
        }
        let is_spot = match p.kind {
            PrimitiveKind::PointLight => false,
            PrimitiveKind::SpotLight => true,
            _ => continue,
        };
        let c = p.color.unwrap_or([1.0, 1.0, 1.0, 3.0]);
        let mut intensity = c[3].max(0.0);
        if intensity <= 1e-5 {
            continue;
        }
        // Soft scene-to-character shadow test using CollisionMesh BVH (skip self-carried lamps)
        if let (Some(mesh), Some(probe)) = (collision, shadow_probe_pos) {
            if p.transform.position.distance(probe) > 0.85
                && mesh.segment_occluded(probe, p.transform.position, 0.15)
            {
                intensity *= 0.12;
            }
        }
        let dir = (p.transform.rotation * Vec3::NEG_Z).normalize_or_zero();
        out.lamps[count] = SceneLamp {
            position: [
                p.transform.position.x,
                p.transform.position.y,
                p.transform.position.z,
                if is_spot { 1.0 } else { 0.0 },
            ],
            color: [c[0], c[1], c[2], intensity],
            direction: [dir.x, dir.y, dir.z, 0.85],
        };
        count += 1;
    }
    out.counts[0] = count as u32;
    // If neither HDRI nor explicit lamps are active, keep soft studio fallback readable
    if out.env_params0[0] <= 0.0 && count == 0 {
        out.env_params1[3] = 1.0;
    }
    out
}

/// Compute the light-space shadow matrix and receiver uniforms so an opaque character
/// standing at `feet_pos` (height `char_height`) casts a crisp real-time PCF shadow +
/// 3D boot contact AO onto the Radiance Mesh.
///
/// Automatically tracks:
/// - The live HDRI sun/key direction (rotating with `hdri.yaw_deg`) when HDRI is active.
/// - The dominant dynamic spotlight/point light (e.g. player flashlight or flare) at night.
pub fn compute_character_shadow_uniforms(
    feet_pos: Vec3,
    char_height: f32,
    hdri: Option<HdriSettings>,
    primitives: &[Primitive],
    shadow_resolution: u32,
) -> Option<(Mat4, CharShadowUniforms)> {
    let h = char_height.max(0.2);
    let torso = Vec3::new(feet_pos.x, feet_pos.y, feet_pos.z - 0.52 * h);
    let texel = 1.0 / shadow_resolution.max(64) as f32;

    // 1. Directional orthographic shadow from active HDRI sun / key light
    if let Some(env) = hdri {
        let inten = env.active_intensity();
        if inten > 0.12 && env.preset != HdriPreset::Off {
            let (base_dir, strength, pcf_r, sky_tint) = match env.preset {
                HdriPreset::Sunset => (
                    Vec3::new(0.88, 0.32, -0.35).normalize(),
                    0.78f32,
                    1.6f32,
                    1.0f32,
                ),
                HdriPreset::Studio => (
                    Vec3::new(0.74, 0.52, -0.42).normalize(),
                    0.66,
                    2.0,
                    0.35,
                ),
                HdriPreset::Overcast => (
                    Vec3::new(0.12, 0.10, -0.988).normalize(),
                    0.42,
                    2.8,
                    0.2,
                ),
                HdriPreset::Custom => (
                    Vec3::new(0.65, 0.35, -0.67).normalize(),
                    0.64,
                    1.8,
                    0.5,
                ),
                HdriPreset::Off => unreachable!(),
            };
            // Shader rotates sample dir by +yaw to look up cubemap, so world sun dir is at -yaw.
            let yaw = env.yaw_deg.to_radians();
            let (s, c) = yaw.sin_cos();
            let light_dir = Vec3::new(
                base_dir.x * c + base_dir.y * s,
                -base_dir.x * s + base_dir.y * c,
                base_dir.z,
            )
            .normalize();
            let up = if light_dir.z.abs() < 0.92 {
                Vec3::NEG_Z
            } else {
                Vec3::Y
            };
            let light_eye = torso + light_dir * (3.5 * h);
            let half = 1.05 * h;
            let near = 0.15 * h;
            let far = 9.5 * h;
            let view = Mat4::look_at_rh(light_eye, torso, up);
            let proj = Mat4::orthographic_rh(-half, half, -half, half, near, far);
            let shadow_vp = proj * view;
            let uniforms = CharShadowUniforms {
                shadow_vp: shadow_vp.to_cols_array_2d(),
                params: [strength, 0.00005, texel, 1.0],
                contact: [feet_pos.x, feet_pos.y, feet_pos.z, 0.25 * h],
                extra: [0.62, 0.0, pcf_r, sky_tint],
            };
            return Some((shadow_vp, uniforms));
        }
    }

    // 2. Perspective shadow from the strongest dynamic flashlight / point light at night
    let mut best_lamp: Option<(Vec3, f32)> = None;
    for p in primitives {
        let is_spot = match p.kind {
            PrimitiveKind::SpotLight => true,
            PrimitiveKind::PointLight => false,
            _ => continue,
        };
        let intensity = p.color.map_or(1.0, |c| c[3]).max(0.0);
        if intensity <= 1e-4 {
            continue;
        }
        let delta = torso - p.transform.position;
        let dist = delta.length();
        if dist < 0.35 * h {
            continue;
        }
        let mut score = intensity / (dist * dist + 0.15);
        if is_spot {
            let dir = (p.transform.rotation * Vec3::NEG_Z).normalize_or_zero();
            let align = (delta / dist).dot(dir);
            if align < 0.25 {
                continue;
            }
            score *= 1.5 * align;
        }
        if best_lamp.is_none_or(|(_, best)| score > best) {
            best_lamp = Some((p.transform.position, score));
        }
    }

    if let Some((lamp_pos, _)) = best_lamp {
        let dist = lamp_pos.distance(torso);
        let char_radius = 0.65 * h;
        let half_angle = (char_radius / dist.max(char_radius * 1.05))
            .asin()
            .clamp(0.18, 0.88);
        let fov_y = (half_angle * 2.5).clamp(0.42, 1.95);
        let near = (dist - 1.15 * char_radius).max(0.05);
        let far = (dist + 14.0 * h).max(near + 2.0);
        let fwd = (torso - lamp_pos).normalize_or_zero();
        let up = if fwd.z.abs() < 0.92 {
            Vec3::NEG_Z
        } else {
            Vec3::Y
        };
        let view = Mat4::look_at_rh(lamp_pos, torso, up);
        let proj = Mat4::perspective_rh(fov_y, 1.0, near, far);
        let shadow_vp = proj * view;
        let uniforms = CharShadowUniforms {
            shadow_vp: shadow_vp.to_cols_array_2d(),
            params: [0.55, 0.00015, texel, 1.0],
            contact: [feet_pos.x, feet_pos.y, feet_pos.z, 0.25 * h],
            extra: [0.48, 1.0, 1.8, 0.0],
        };
        return Some((shadow_vp, uniforms));
    }

    // 3. Fallback: still apply subtle 3D boot contact AO even with no dominant light
    let uniforms = CharShadowUniforms {
        shadow_vp: Mat4::IDENTITY.to_cols_array_2d(),
        params: [0.0, 0.001, texel, 1.0],
        contact: [feet_pos.x, feet_pos.y, feet_pos.z, 0.30 * h],
        extra: [0.42, 0.0, 1.5, 0.0],
    };
    Some((Mat4::IDENTITY, uniforms))
}

/// Active interactive play perspective.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayPerspective {
    ThirdPerson,
    FirstPerson,
}

/// Playable third-person character controller with a collision-aware spring-arm
/// over-the-shoulder camera, camera-relative WASD steering, sprint/jump, and
/// automatic Idle/Walk/Run skeletal clip blending.
pub struct ThirdPersonController {
    pub position: Vec3,
    pub velocity: Vec3,
    pub grounded: bool,
    pub facing_yaw: f32,
    pub cam_yaw: f32,
    pub cam_pitch: f32,
    pub cam_distance: f32,
    pub shoulder_offset: f32,
    pub current_cam_pos: Vec3,
    pub scale: f32,
    pub model_yaw_offset: f32,
    pub ground_normal: Vec3,
    pub walk_speed: f32,
    pub run_speed: f32,
    pub jump_speed: f32,
    pub gravity: f32,
    pub flashlight_on: bool,
    pub flashlight_intensity: f32,
    pub flashlight_color: [f32; 3],
    pub carry_lantern: bool,
    pub lantern_intensity: f32,
    clip_idle: Option<usize>,
    clip_walk: Option<usize>,
    clip_run: Option<usize>,
}

impl ThirdPersonController {
    /// Spawn the playable third-person character on solid ground in front of `cam_pos`
    /// with a trailing over-the-shoulder spring-arm camera.
    pub fn spawn_from_camera(
        cam_pos: Vec3,
        cam_forward: Vec3,
        collision: Option<&CollisionMesh>,
        model: Option<&GltfScene>,
    ) -> Self {
        let probe = FirstPersonPlayer::spawn_from_camera(cam_pos, cam_forward, collision);
        let scale = (probe.eye_height / 1.55).clamp(0.45, 2.4);
        let fwd_xy = Vec3::new(cam_forward.x, cam_forward.y, 0.0).normalize_or_zero();
        let fwd_xy = if fwd_xy.length_squared() > 0.1 {
            fwd_xy
        } else {
            Vec3::X
        };
        let cam_yaw = fwd_xy.y.atan2(fwd_xy.x);
        let cam_pitch = -0.20f32; // slight downward over-the-shoulder game angle

        // Place character ~2.1 * scale ahead of the orbit camera on solid ground so the
        // spring-arm starts naturally close to the user's current vantage point.
        let mut feet_pos = probe.feet_pos;
        let mut ground_normal = Vec3::NEG_Z;
        let cand_ahead = Vec3::new(
            probe.feet_pos.x + fwd_xy.x * (2.1 * scale),
            probe.feet_pos.y + fwd_xy.y * (2.1 * scale),
            probe.feet_pos.z,
        );
        if let Some(mesh) = collision {
            if let Some((gz, n)) = mesh.ground_probe(cand_ahead, 1.2 * scale, 3.0 * scale, 0.5) {
                if (gz - probe.feet_pos.z).abs() < 1.5 * scale {
                    feet_pos = Vec3::new(cand_ahead.x, cand_ahead.y, gz);
                    ground_normal = n;
                }
            }
        } else {
            feet_pos = cand_ahead;
        }

        let mut ctrl = Self {
            position: feet_pos,
            velocity: Vec3::ZERO,
            grounded: true,
            facing_yaw: cam_yaw,
            cam_yaw,
            cam_pitch,
            cam_distance: 2.85,
            shoulder_offset: 0.26,
            current_cam_pos: cam_pos,
            scale,
            model_yaw_offset: FRAC_PI_2,
            ground_normal,
            walk_speed: 1.45 * scale,
            run_speed: 3.15 * scale,
            jump_speed: 4.3 * scale.sqrt(),
            gravity: 9.81 * scale,
            flashlight_on: false,
            flashlight_intensity: (2.6 * scale * scale).clamp(0.5, 9.0),
            flashlight_color: [1.0, 0.94, 0.84],
            carry_lantern: false,
            lantern_intensity: (0.85 * scale * scale).clamp(0.1, 3.5),
            clip_idle: None,
            clip_walk: None,
            clip_run: None,
        };
        if let Some(m) = model {
            ctrl.bind_clips(m);
        }
        // Snap initial spring-arm camera cleanly behind shoulder
        let (eye, _) = ctrl.desired_camera_pose(collision);
        ctrl.current_cam_pos = eye;
        ctrl
    }

    pub fn bind_clips(&mut self, model: &GltfScene) {
        self.clip_idle = model.scene.find_clip("idle");
        self.clip_walk = model.scene.find_clip("walk");
        self.clip_run = model.scene.find_clip("run");
    }

    pub fn set_scale(&mut self, scale: f32) {
        let s = scale.clamp(0.25, 3.5);
        self.scale = s;
        self.walk_speed = 1.45 * s;
        self.run_speed = 3.15 * s;
        self.jump_speed = 4.3 * s.sqrt();
        self.gravity = 9.81 * s;
        self.flashlight_intensity = (2.6 * s * s).clamp(0.5, 9.0);
        self.lantern_intensity = (0.85 * s * s).clamp(0.1, 3.5);
    }

    pub fn look_delta(&mut self, dx: f32, dy: f32) {
        let sens = 0.0028;
        self.cam_yaw += dx * sens;
        self.cam_pitch = (self.cam_pitch - dy * sens).clamp(-1.15, 0.55);
    }

    pub fn zoom_delta(&mut self, delta: f32) {
        self.cam_distance = (self.cam_distance + delta * 0.003).clamp(1.4, 5.2);
    }

    pub fn cam_forward(&self) -> Vec3 {
        let cp = self.cam_pitch.cos();
        Vec3::new(
            cp * self.cam_yaw.cos(),
            cp * self.cam_yaw.sin(),
            -self.cam_pitch.sin(),
        )
        .normalize()
    }

    pub fn cam_basis_xy(&self) -> (Vec3, Vec3) {
        let fwd = Vec3::new(self.cam_yaw.cos(), self.cam_yaw.sin(), 0.0);
        let right = Vec3::new(-self.cam_yaw.sin(), self.cam_yaw.cos(), 0.0);
        (fwd, right)
    }

    pub fn torso_position(&self) -> Vec3 {
        Vec3::new(
            self.position.x,
            self.position.y,
            self.position.z - 0.95 * self.scale,
        )
    }

    /// Compute collision-resolved `(eye_pos, look_target)` for the over-the-shoulder spring arm.
    pub fn desired_camera_pose(&self, collision: Option<&CollisionMesh>) -> (Vec3, Vec3) {
        let (_, right_xy) = self.cam_basis_xy();
        let cam_fwd = self.cam_forward();
        let pivot = Vec3::new(
            self.position.x,
            self.position.y,
            self.position.z - 1.16 * self.scale,
        ) + right_xy * (self.shoulder_offset * self.scale);
        let arm_dist = self.cam_distance * self.scale;
        let mut eye = pivot - cam_fwd * arm_dist;

        if let Some(mesh) = collision {
            let arm = eye - pivot;
            let len = arm.length();
            if len > 1e-4 {
                let dir = arm / len;
                if let Some(hit_t) = mesh.ray_intersect(pivot, dir, len) {
                    let safe_t = (hit_t - 0.18 * self.scale).max(0.55 * self.scale);
                    eye = pivot + dir * safe_t;
                }
            }
            // Keep camera slightly above ground terrain
            if let Some((gz, _)) = mesh.ground_probe(eye, 0.3 * self.scale, 1.5 * self.scale, 0.5) {
                let max_eye_z = gz - 0.25 * self.scale;
                if eye.z > max_eye_z {
                    eye.z = max_eye_z;
                }
            }
        }
        let look_target = pivot + cam_fwd * (4.0 * self.scale);
        (eye, look_target)
    }

    /// Return `(eye_pos, yaw, pitch)` ready for `Camera::set_first_person`.
    pub fn camera_view_params(&self, collision: Option<&CollisionMesh>) -> (Vec3, f32, f32) {
        let (_, look_target) = self.desired_camera_pose(collision);
        let dir = (look_target - self.current_cam_pos).normalize_or_zero();
        let yaw = dir.y.atan2(dir.x);
        let pitch = (-dir.z).clamp(-0.98, 0.98).asin();
        (self.current_cam_pos, yaw, pitch)
    }

    /// Origin & unit throw direction for launching physics flares from the character's right hand.
    pub fn throw_origin_and_dir(&self) -> (Vec3, Vec3) {
        let (_, right_xy) = self.cam_basis_xy();
        let cam_fwd = self.cam_forward();
        let origin = Vec3::new(
            self.position.x,
            self.position.y,
            self.position.z - 1.30 * self.scale,
        ) + right_xy * (0.28 * self.scale)
            + cam_fwd * (0.35 * self.scale);
        (origin, cam_fwd)
    }

    pub fn state_label(&self) -> &'static str {
        let hs = Vec3::new(self.velocity.x, self.velocity.y, 0.0).length();
        if !self.grounded {
            "Jumping"
        } else if hs >= 2.05 * self.scale {
            "Running"
        } else if hs >= 0.18 * self.scale {
            "Walking"
        } else {
            "Idle"
        }
    }

    /// Advance third-person physics, camera-relative WASD steering, spring-arm damping,
    /// and skeletal animation (`Idle` / `Walk` / `Run`).
    pub fn tick(
        &mut self,
        dt: f32,
        input: MoveInput,
        collision: Option<&CollisionMesh>,
        model: Option<&mut GltfScene>,
    ) {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }
        let (fwd_xy, right_xy) = self.cam_basis_xy();
        let mut wish = fwd_xy * input.forward + right_xy * input.right;
        let wish_len = wish.length();
        if wish_len > 1.0 {
            wish /= wish_len;
        }

        let target_speed = if input.sprint {
            self.run_speed
        } else {
            self.walk_speed
        };
        let target_v = wish * target_speed;

        let accel = if self.grounded { 13.0 } else { 4.5 };
        let blend = (accel * dt).min(1.0);
        self.velocity.x += (target_v.x - self.velocity.x) * blend;
        self.velocity.y += (target_v.y - self.velocity.y) * blend;

        if wish_len > 0.05 {
            let target_yaw = wish.y.atan2(wish.x);
            self.facing_yaw = turn_toward(self.facing_yaw, target_yaw, 10.5 * dt);
        }

        if self.grounded && input.jump {
            self.velocity.z = -self.jump_speed;
            self.grounded = false;
        }
        self.velocity.z += self.gravity * dt;

        let mut next_pos = self.position + self.velocity * dt;

        if let Some(mesh) = collision {
            // Horizontal capsule wall sliding at waist & chest height
            let rad = 0.28 * self.scale;
            for h_frac in [0.45f32, 0.80] {
                let c = Vec3::new(
                    next_pos.x,
                    next_pos.y,
                    next_pos.z - 1.55 * self.scale * h_frac,
                );
                let (resolved, push) = mesh.sphere_depentrate(c, rad);
                let dx = resolved.x - c.x;
                let dy = resolved.y - c.y;
                if dx * dx + dy * dy > 1e-10 {
                    next_pos.x += dx;
                    next_pos.y += dy;
                    let horiz_n = Vec3::new(push.x, push.y, 0.0).normalize_or_zero();
                    let vn = self.velocity.x * horiz_n.x + self.velocity.y * horiz_n.y;
                    if vn < 0.0 {
                        self.velocity.x -= vn * horiz_n.x;
                        self.velocity.y -= vn * horiz_n.y;
                    }
                }
            }

            let step_up = 0.30 * self.scale;
            let snap_down = if self.grounded {
                0.42 * self.scale
            } else {
                0.12 * self.scale
            };
            if let Some((gz, n)) = mesh.ground_probe(next_pos, step_up, snap_down, 0.52) {
                if self.velocity.z >= 0.0 && gz <= next_pos.z + snap_down {
                    next_pos.z = gz;
                    self.velocity.z = 0.0;
                    self.grounded = true;
                    self.ground_normal =
                        self.ground_normal.lerp(n, (12.0 * dt).min(1.0)).normalize_or_zero();
                } else {
                    self.grounded = false;
                }
            } else {
                self.grounded = false;
            }
        }
        self.position = next_pos;

        // Smoothly damp spring-arm camera (fast pull-in on occlusion, smooth glide out)
        let (desired_eye, _) = self.desired_camera_pose(collision);
        let pivot = self.torso_position();
        let pulling_in = desired_eye.distance_squared(pivot) < self.current_cam_pos.distance_squared(pivot);
        let damp = if pulling_in { 22.0 } else { 11.0 };
        self.current_cam_pos = self
            .current_cam_pos
            .lerp(desired_eye, (damp * dt).min(1.0));

        // Drive skeletal animation clips & root placement
        if let Some(m) = model {
            if self.clip_walk.is_none() && !m.scene.clips.is_empty() {
                self.bind_clips(m);
            }
            let hs = Vec3::new(self.velocity.x, self.velocity.y, 0.0).length();
            let (want_clip, fade, speed) = if hs >= 2.05 * self.scale && self.clip_run.is_some() {
                (
                    self.clip_run.unwrap(),
                    0.14,
                    (hs / self.run_speed).clamp(0.75, 1.35),
                )
            } else if hs >= 0.18 * self.scale {
                (
                    self.clip_walk.unwrap_or(0),
                    0.16,
                    (hs / self.walk_speed).clamp(0.55, 1.45),
                )
            } else {
                (self.clip_idle.or(self.clip_walk).unwrap_or(0), 0.18, 1.0)
            };
            if want_clip < m.scene.clips.len() {
                m.scene.transition_to_clip(want_clip, fade);
            }
            m.scene.playback.speed = speed;
            m.scene.playback.looping = true;
            if let Some(root) = m.scene.nodes.first_mut() {
                root.local_transform = Transform {
                    position: self.position + Vec3::new(0.0, 0.0, 0.025 * self.scale),
                    rotation: Quat::from_rotation_z(self.facing_yaw + self.model_yaw_offset),
                    scale: Vec3::splat(self.scale),
                };
                root.edit_transform = Mat4::IDENTITY;
            }
            m.scene.update(dt);
        }
    }

    /// Tactical shoulder headlamp spotlight aimed along the camera view direction.
    pub fn flashlight_primitive(&self) -> Option<Primitive> {
        if !self.flashlight_on {
            return None;
        }
        let fwd = self.cam_forward();
        let (_, right_xy) = self.cam_basis_xy();
        let body_fwd = Vec3::new(self.facing_yaw.cos(), self.facing_yaw.sin(), 0.0);
        let pos = Vec3::new(
            self.position.x,
            self.position.y,
            self.position.z - 1.42 * self.scale,
        ) + right_xy * (0.18 * self.scale)
            + body_fwd * (0.28 * self.scale);
        let mut p = Primitive::new(PrimitiveKind::SpotLight, "Player.Headlamp");
        p.transform.position = pos;
        p.transform.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, fwd);
        p.transform.scale = Vec3::splat(0.01);
        p.color = Some([
            self.flashlight_color[0],
            self.flashlight_color[1],
            self.flashlight_color[2],
            self.flashlight_intensity,
        ]);
        Some(p)
    }

    /// Optional warm carried lantern illuminating the Radiance Mesh around the character.
    pub fn lantern_primitive(&self) -> Option<Primitive> {
        if !self.carry_lantern {
            return None;
        }
        let fwd = Vec3::new(self.facing_yaw.cos(), self.facing_yaw.sin(), 0.0);
        let right = Vec3::new(-self.facing_yaw.sin(), self.facing_yaw.cos(), 0.0);
        let pos = self.position
            + Vec3::new(0.0, 0.0, -1.15 * self.scale)
            + fwd * (0.45 * self.scale)
            + right * (0.30 * self.scale);
        let mut p = Primitive::new(PrimitiveKind::PointLight, "Player.Lantern");
        p.transform.position = pos;
        p.transform.scale = Vec3::splat(0.025 * self.scale);
        p.color = Some([1.0, 0.78, 0.48, self.lantern_intensity]);
        Some(p)
    }
}

fn rotate_xy(v: Vec3, angle: f32) -> Vec3 {
    let (s, c) = angle.sin_cos();
    Vec3::new(v.x * c - v.y * s, v.x * s + v.y * c, 0.0)
}

fn turn_toward(current: f32, target: f32, max_delta: f32) -> f32 {
    let mut diff = (target - current + PI).rem_euclid(TAU) - PI;
    diff = diff.clamp(-max_delta, max_delta);
    current + diff
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_floor_scene(z_floor: f32) -> rmesh_data::SceneData {
        // Large dense tet slab with top face at z = z_floor (COLMAP: -Z up, slab lies in z >= z_floor)
        let verts = vec![
            -20.0, -20.0, z_floor,
             20.0, -20.0, z_floor,
              0.0,  20.0, z_floor,
              0.0,   0.0, z_floor + 5.0,
        ];
        rmesh_util::test_util::build_test_scene(verts, vec![0, 1, 2, 3], vec![10.0], vec![0.0; 3])
    }

    #[test]
    fn ground_probe_and_player_walking_stay_grounded() {
        let scene = flat_floor_scene(2.0);
        let mesh = CollisionMesh::build(&scene, 0.05);
        let (gz, n) = mesh
            .ground_probe(Vec3::new(0.0, 0.0, 0.5), 0.5, 5.0, 0.5)
            .expect("should hit floor");
        assert!((gz - 2.0).abs() < 1e-4, "gz={gz}");
        assert!(n.z < -0.9, "expected upward -Z normal, got {n:?}");

        let mut player = FirstPersonPlayer::spawn_from_camera(
            Vec3::new(0.0, 0.0, 0.4),
            Vec3::X,
            Some(&mesh),
        );
        assert!((player.feet_pos.z - 2.0).abs() < 1e-3);
        assert!((player.eye_height - 1.6).abs() < 1e-3);

        // Walk forward for 1 second
        for _ in 0..60 {
            player.tick(
                1.0 / 60.0,
                MoveInput {
                    forward: 1.0,
                    right: 0.0,
                    sprint: false,
                    jump: false,
                },
                Some(&mesh),
            );
        }
        assert!(player.feet_pos.x > 1.0, "player should move +X: {:?}", player.feet_pos);
        assert!(player.grounded);
        assert!((player.feet_pos.z - 2.0).abs() < 1e-3);
    }

    #[test]
    fn ai_walker_patrols_and_transitions_clips_on_soldier() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/soldier/soldier.glb");
        let data = std::fs::read(&path).expect("soldier.glb");
        let mut model = rmesh_anim::gltf_loader::load_gltf_bytes(&data, "Soldier").unwrap();
        let scene = flat_floor_scene(2.0);
        let mesh = CollisionMesh::build(&scene, 0.05);

        let mut walker = AiWalker::spawn(
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::X,
            1.6,
            Some(&mesh),
            Some(&model),
        );
        let start = walker.position;
        walker.walk_to(Vec3::new(5.0, 0.0, 2.0), false);
        for _ in 0..90 {
            walker.tick(1.0 / 60.0, Vec3::new(-3.0, 0.0, 2.0), Some(&mesh), &mut model);
        }
        assert!(
            walker.position.distance(start) > 0.5,
            "walker should move along floor: start={start:?}, now={:?}",
            walker.position
        );
        assert!((walker.position.z - 2.0).abs() < 0.05);
        assert!(walker.contact_shadow().radius > 0.1);
    }

    #[test]
    fn third_person_controller_moves_camera_relative_and_blends_clips() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/soldier/soldier.glb");
        let data = std::fs::read(&path).expect("soldier.glb");
        let mut model = rmesh_anim::gltf_loader::load_gltf_bytes(&data, "Soldier").unwrap();
        let scene = flat_floor_scene(2.0);
        let mesh = CollisionMesh::build(&scene, 0.05);

        let mut tp = ThirdPersonController::spawn_from_camera(
            Vec3::new(0.0, 0.0, 0.4),
            Vec3::X,
            Some(&mesh),
            Some(&model),
        );
        let start = tp.position;
        assert!((start.z - 2.0).abs() < 1e-3);
        // Sprint forward (+X) for 1 second
        for _ in 0..60 {
            tp.tick(
                1.0 / 60.0,
                MoveInput {
                    forward: 1.0,
                    right: 0.0,
                    sprint: true,
                    jump: false,
                },
                Some(&mesh),
                Some(&mut model),
            );
        }
        assert!(tp.position.x > start.x + 1.5, "should sprint forward: {:?}", tp.position);
        assert!((tp.position.z - 2.0).abs() < 0.02);
        assert_eq!(tp.state_label(), "Running");
        let (eye, yaw, _pitch) = tp.camera_view_params(Some(&mesh));
        assert!(eye.x < tp.position.x, "spring-arm camera should trail behind player");
        assert!(yaw.abs() < 0.35, "camera should look roughly +X, got yaw={yaw}");
    }
}
