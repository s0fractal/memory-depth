use std::f64::consts::{LN_2, TAU};
/// Компактний 128-бітний FNV-1a для самодостатнього прототипу (zero-deps).
/// У продакшені (Warrant / Rust-WASM) замінюється на `blake3::hash` або `sha2::Sha256`.
fn fnv1a_128(data: &[u8]) -> u128 {
    let mut hash: u128 = 0x6c62272e07bb014262b821756295c58d;
    for &byte in data {
         hash ^= byte as u128;
         hash = hash.wrapping_mul(0x0000000001000000000000000000013b);
    }
    hash
}
/// Квантований фазовий інваріант — детермінований «відбиток» стану Курамото
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhaseInvariant {
    pub q_r: u32,         // r(t) * 10_000 (0..10_000)
    pub q_psi: i32,       // середня фаза ψ(t) у мілірадіанах
    pub q_tau: u32,       // ендогенна температура τ(t) * 10_000
    pub q_df: u32,        // D_f(t) * 10_000
    pub q_surprisal: u32, // EMA surprisal * 10_000
}
impl PhaseInvariant {
    pub fn from_state(r: f64, psi: f64, tau: f64, d_f: f64, surprisal: f64) -> Self {
        Self {
            q_r: (r.clamp(0.0, 1.0) * 10_000.0).round() as u32,
            q_psi: (psi * 1_000.0).round() as i32,
            q_tau: (tau.max(0.0) * 10_000.0).round() as u32,
            q_df: (d_f.max(0.0) * 10_000.0).round() as u32,
            q_surprisal: (surprisal.max(0.0) * 10_000.0).round() as u32,
        }
    }
}
/// Криптографічний доказ переходу між рівнями фрактальної пам'яті (Warrant)
#[derive(Debug, Clone)]
pub struct TransitionWarrant {
    pub seq: u64,
    pub from_level: usize,
    pub to_level: usize,
    pub invariant: PhaseInvariant,
    pub prev_hash: u128,
    pub hash: u128,
}
impl TransitionWarrant {
    pub fn mint(
        seq: u64,
        from_level: usize,
        to_level: usize,
        invariant: PhaseInvariant,
        prev_hash: u128,
    ) -> Self {
        let hash = Self::compute_hash(seq, from_level, to_level, &invariant, prev_hash);
             Self {
                 seq,
                 from_level,
                 to_level,
                 invariant,
                 prev_hash,
                 hash,
             }
      }
      fn compute_hash(
          seq: u64,
          from_level: usize,
          to_level: usize,
          inv: &PhaseInvariant,
          prev_hash: u128,
      ) -> u128 {
          let mut buf = Vec::with_capacity(64);
          buf.extend_from_slice(&seq.to_le_bytes());
          buf.extend_from_slice(&(from_level as u64).to_le_bytes());
          buf.extend_from_slice(&(to_level as u64).to_le_bytes());
          buf.extend_from_slice(&inv.q_r.to_le_bytes());
          buf.extend_from_slice(&inv.q_psi.to_le_bytes());
          buf.extend_from_slice(&inv.q_tau.to_le_bytes());
          buf.extend_from_slice(&inv.q_df.to_le_bytes());
          buf.extend_from_slice(&inv.q_surprisal.to_le_bytes());
          buf.extend_from_slice(&prev_hash.to_le_bytes());
          fnv1a_128(&buf)
      }
      /// Незалежна верифікація цілісності доказу та зв'язку з попереднім станом
      pub fn verify(&self, expected_prev_hash: u128) -> bool {
          if self.prev_hash != expected_prev_hash {
              return false;
          }
          let recomputed = Self::compute_hash(
              self.seq,
              self.from_level,
              self.to_level,
              &self.invariant,
              self.prev_hash,
          );
          self.hash == recomputed
      }
}
#[derive(Debug, Clone)]
pub struct ControllerConfig {
    pub lambda_scale: f64,
    pub alpha: f64,
    pub beta: f64,
    pub eta: f64,
    pub gamma_k: f64,
    pub coupling_k: f64,
    pub tau_0: f64,
    pub lambda_tau: f64,
    pub ema_lambda: f64,
    pub hysteresis: f64,
    pub d_min: f64,
    pub d_max: f64,
    pub noise_patience: usize,
}
impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            lambda_scale: 2.0,
            alpha: 1.5,
            beta: 1.1,
            eta: 2.0,
            gamma_k: 0.25,
            coupling_k: 2.2,
            tau_0: 0.5,
            lambda_tau: 0.35,
            ema_lambda: 0.3,
            hysteresis: 0.15,
            d_min: 0.0,
            d_max: 6.0,
            noise_patience: 4,
             }
      }
}
pub struct KuramotoLayer {
    phases: Vec<f64>,
    omegas: Vec<f64>,
    coupling_k: f64,
    tau_0: f64,
    lambda_tau: f64,
}
impl KuramotoLayer {
    pub fn new(max_nodes: usize, coupling_k: f64, tau_0: f64, lambda_tau: f64) -> Self {
        let mut phases = Vec::with_capacity(max_nodes);
        let mut omegas = Vec::with_capacity(max_nodes);
        for i in 0..max_nodes {
            let x = (i as f64 + 1.0) * 1.618_033_988_75;
            phases.push((x.fract()) * TAU);
            omegas.push(((i as f64 * 0.73).sin()) * 0.5);
        }
        Self { phases, omegas, coupling_k, tau_0, lambda_tau }
    }
      /// Повертає (r, psi, tau)
      pub fn step(&mut self, active_nodes: usize, surprisal_kick: f64, dt: f64) -> (f64, f64, f64) {
          let n = active_nodes.clamp(2, self.phases.len());
          let inv_n = 1.0 / (n as f64);
             let (mut sum_cos, mut sum_sin) = (0.0, 0.0);
             for &theta in &self.phases[..n] {
                 sum_cos += theta.cos();
                 sum_sin += theta.sin();
             }
             let re = sum_cos * inv_n;
             let im = sum_sin * inv_n;
             let r = (re * re + im * im).sqrt();
             let psi = im.atan2(re);
             let mut sum_vel_sq = 0.0;
             for i in 0..n {
                 let kick = surprisal_kick * 0.25 * ((i as f64 * 12.9898 + psi).sin());
                 let dtheta_dt = self.omegas[i]
                     + self.coupling_k * r * (psi - self.phases[i]).sin()
                     + kick;
                 sum_vel_sq += dtheta_dt * dtheta_dt;
                 self.phases[i] = (self.phases[i] + dtheta_dt * dt).rem_euclid(TAU);
             }
             let e_kin = 0.5 * sum_vel_sq * inv_n;
             let tau = self.tau_0 + self.lambda_tau * e_kin;
             (r, psi, tau)
      }
}
pub struct StepOutput {
    pub d_f: f64,
    pub active_levels: usize,
    pub coherence_r: f64,
    pub tau: f64,
    pub noise_throttled: bool,
    pub warrant: Option<TransitionWarrant>,
}
pub struct FractalMemoryController {
    cfg: ControllerConfig,
    kuramoto: KuramotoLayer,
    d_f: f64,
    active_levels: usize,
    ema_surprisal: f64,
    i_inf_est: f64,
    prev_d_f: f64,
    prev_ema_i: f64,
    stagnation_steps: usize,
    warrant_seq: u64,
    last_warrant_hash: u128,
}
impl FractalMemoryController {
      pub fn new(cfg: ControllerConfig, genesis_hash: u128) -> Self {
          let max_nodes = 1usize << (cfg.d_max.ceil() as usize + 2);
          let kuramoto = KuramotoLayer::new(max_nodes, cfg.coupling_k, cfg.tau_0, cfg.lambda_tau);
          Self {
              d_f: cfg.d_min,
              active_levels: cfg.d_min.round() as usize,
              ema_surprisal: 0.0,
              i_inf_est: 0.1,
              prev_d_f: cfg.d_min,
              prev_ema_i: 0.0,
              stagnation_steps: 0,
              warrant_seq: 0,
              last_warrant_hash: genesis_hash,
              kuramoto,
              cfg,
          }
      }
      pub fn step(&mut self, raw_surprisal: f64, dt: f64) -> StepOutput {
          let active_nodes = 1usize << (self.active_levels + 2);
          let (coherence_r, psi, tau) = self.kuramoto.step(active_nodes, raw_surprisal, dt);
             self.ema_surprisal = (1.0 - self.cfg.ema_lambda) * self.ema_surprisal
                 + self.cfg.ema_lambda * raw_surprisal;
             let expanded = self.d_f > self.prev_d_f + 1e-4;
             let no_improvement = self.ema_surprisal >= self.prev_ema_i - 1e-3;
             if expanded && no_improvement {
                 self.stagnation_steps += 1;
             } else if self.ema_surprisal < self.prev_ema_i - 1e-2 {
                 self.stagnation_steps = 0;
                 self.i_inf_est = self.i_inf_est.min(self.ema_surprisal);
             } else {
                 self.stagnation_steps = self.stagnation_steps.saturating_sub(1);
             }
             let noise_throttled = self.stagnation_steps >= self.cfg.noise_patience;
             let effective_alpha = if noise_throttled { 0.0 } else { self.cfg.alpha };
             let i_red = (self.ema_surprisal - self.i_inf_est).max(0.0);
             let f_exp = effective_alpha * tau * LN_2 * i_red;
             let r_clamped = coherence_r.clamp(0.0, 0.99);
             let phi_r = r_clamped / (1.05 - r_clamped);
             let f_prune = self.cfg.beta
                 * self.cfg.gamma_k
                 * phi_r
                 * self.cfg.lambda_scale.powf(self.cfg.beta * self.d_f);
             self.prev_d_f = self.d_f;
             self.prev_ema_i = self.ema_surprisal;
             let dd_f = (self.cfg.lambda_scale.ln() / self.cfg.eta) * (f_exp - f_prune) * dt;
             self.d_f = (self.d_f + dd_f).clamp(self.cfg.d_min, self.cfg.d_max);
             let prev_levels = self.active_levels;
             while self.d_f > (self.active_levels as f64) + 0.5 + self.cfg.hysteresis {
                 self.active_levels += 1;
             }
             while self.active_levels > 0
                 && self.d_f < (self.active_levels as f64) - 0.5 - self.cfg.hysteresis
             {
                 self.active_levels -= 1;
             }
             // Генерація Warrant лише при реальному переході рівня пам'яті L
             let warrant = if self.active_levels != prev_levels {
                 self.warrant_seq += 1;
                 let inv = PhaseInvariant::from_state(
                     coherence_r,
                     psi,
                     tau,
                     self.d_f,
                     self.ema_surprisal,
                 );
                 let w = TransitionWarrant::mint(
                     self.warrant_seq,
                     prev_levels,
                      self.active_levels,
                      inv,
                      self.last_warrant_hash,
                 );
                 self.last_warrant_hash = w.hash;
                 Some(w)
             } else {
                 None
             };
             StepOutput {
                 d_f: self.d_f,
                 active_levels: self.active_levels,
                 coherence_r,
                 tau,
                 noise_throttled,
                 warrant,
             }
      }
}
fn main() {
    let genesis = fnv1a_128(b"s0fractal:genesis:v1");
    let mut ctrl = FractalMemoryController::new(ControllerConfig::default(), genesis);
    let mut ledger: Vec<TransitionWarrant> = Vec::new();
    let dt = 0.25;
      for t in 0..24 {
          let surprisal = match t {
              0..=5 => 0.3,
              6..=13 => (4.5 - (ctrl.active_levels as f64) * 1.4).max(0.4),
              _ => 4.2,
          };
             let out = ctrl.step(surprisal, dt);
             if let Some(w) = out.warrant {
                 println!(
                     "t={:2} | WARRANT #{} | L: {} -> {} | r={:.2}, τ={:.2} | hash={:032x}",
                     t, w.seq, w.from_level, w.to_level, out.coherence_r, out.tau, w.hash
                 );
                 ledger.push(w);
             }
      }
      // Незалежний аудит усього ланцюжка переходів
      let mut expected_prev = genesis;
      let all_valid = ledger.iter().all(|w| {
          let ok = w.verify(expected_prev);
          expected_prev = w.hash;
          ok
      });
      println!("\nАудит ланцюжка ({} переходів): {}", ledger.len(), if all_valid { "VALID" } else { "CORRUPTED" });
}
