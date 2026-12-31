use std::f64::consts::LN_2;
#[derive(Debug, Clone)]
pub struct ControllerConfig {
    pub lambda_scale: f64, // Λ > 1: коефіцієнт масштабування
    pub alpha: f64,         // ефективність стиснення
    pub beta: f64,          // топологічна щільність (1.0 для дерева)
    pub eta: f64,           // структурна в'язкість (інерція)
    pub gamma_k: f64,       // базова ціна синхронізації (γ * K)
    pub ema_lambda: f64,    // коефіцієнт згладжування surprisal (0..1)
    pub hysteresis: f64,    // δ: зона нечутливості для перемикання рівнів
    pub d_min: f64,
    pub d_max: f64,
    pub noise_patience: usize, // скільки кроків росту без ефекту вважати шумом
}
impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            lambda_scale: 2.0,
            alpha: 1.5,
            beta: 1.1,
            eta: 2.0,
            gamma_k: 0.25,
            ema_lambda: 0.3,
            hysteresis: 0.15,
            d_min: 0.0,
            d_max: 6.0,
            noise_patience: 4,
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct StepOutput {
    pub d_f: f64,
    pub active_levels: usize,
    pub f_exp: f64,
    pub f_prune: f64,
    pub noise_throttled: bool,
}
pub struct FractalMemoryController {
    cfg: ControllerConfig,
    d_f: f64,
    active_levels: usize,
    ema_surprisal: f64,
    i_inf_est: f64,
    prev_d_f: f64,
    prev_ema_i: f64,
    stagnation_steps: usize,
}
impl FractalMemoryController {
    pub fn new(cfg: ControllerConfig) -> Self {
        Self {
            d_f: cfg.d_min,
            active_levels: cfg.d_min.round() as usize,
            ema_surprisal: 0.0,
            i_inf_est: 0.1,
            prev_d_f: cfg.d_min,
            prev_ema_i: 0.0,
            stagnation_steps: 0,
            cfg,
        }
    }
      /// Один крок оновлення контролера
      /// - `raw_surprisal`: поточне I(t) = -log2(p)
      /// - `tau`: ефективна температура вузла τ(t)
      /// - `coherence_r`: параметр порядку Курамото r ∈ [0, 1]
      /// - `dt`: крок часу
      pub fn step(&mut self, raw_surprisal: f64, tau: f64, coherence_r: f64, dt: f64) -> StepOutput {
          // 1. EMA-згладжування surprisal
          self.ema_surprisal = (1.0 - self.cfg.ema_lambda) * self.ema_surprisal
              + self.cfg.ema_lambda * raw_surprisal;
             // 2. Детектор білого шуму: пам'ять росте, але surprisal не падає
             let expanded = self.d_f > self.prev_d_f + 1e-4;
             let no_improvement = self.ema_surprisal >= self.prev_ema_i - 1e-3;
             if expanded && no_improvement {
                 self.stagnation_steps += 1;
             } else if self.ema_surprisal < self.prev_ema_i - 1e-2 {
                 self.stagnation_steps = 0;
                 // Оновлюємо оцінку мінімального фонового шуму I_∞
                 self.i_inf_est = self.i_inf_est.min(self.ema_surprisal);
             } else {
                 self.stagnation_steps = self.stagnation_steps.saturating_sub(1);
             }
             let noise_throttled = self.stagnation_steps >= self.cfg.noise_patience;
             let effective_alpha = if noise_throttled { 0.0 } else { self.cfg.alpha };
             // 3. Розрахунок сил розширення та згортання
             let i_red = (self.ema_surprisal - self.i_inf_est).max(0.0);
             let f_exp = effective_alpha * tau * LN_2 * i_red;
             // Монотонна функція ціни синхронізації Φ(r)
             let r_clamped = coherence_r.clamp(0.0, 0.99);
             let phi_r = r_clamped / (1.05 - r_clamped);
             let f_prune = self.cfg.beta
                 * self.cfg.gamma_k
                 * phi_r
                 * self.cfg.lambda_scale.powf(self.cfg.beta * self.d_f);
             // 4. Оновлення неперервної розмірності D_f(t)
             self.prev_d_f = self.d_f;
             self.prev_ema_i = self.ema_surprisal;
             let dd_f = (self.cfg.lambda_scale.ln() / self.cfg.eta) * (f_exp - f_prune) * dt;
             self.d_f = (self.d_f + dd_f).clamp(self.cfg.d_min, self.cfg.d_max);
             // 5. Гістерезис для дискретних рівнів пам'яті L
             while self.d_f > (self.active_levels as f64) + 0.5 + self.cfg.hysteresis {
                 self.active_levels += 1;
             }
             while self.active_levels > 0
                 && self.d_f < (self.active_levels as f64) - 0.5 - self.cfg.hysteresis
             {
                 self.active_levels -= 1;
             }
             StepOutput {
                 d_f: self.d_f,
                 active_levels: self.active_levels,
                 f_exp,
                 f_prune,
                 noise_throttled,
             }
      }
}
fn main() {
    let mut ctrl = FractalMemoryController::new(ControllerConfig::default());
    let (tau, r, dt) = (1.0, 0.65, 0.5);
      println!("t | Режим      | I(t) | D_f(t) | L | Throttled");
      println!("---+-----------+------+--------+---+----------");
      for t in 0..24 {
          let (mode, surprisal) = match t {
              0..=5 => ("Рутина", 0.3),
              // Новизна: surprisal падає, коли контролер піднімає активні рівні L
              6..=13 => ("Новизна", (4.5 - (ctrl.active_levels as f64) * 1.4).max(0.4)),
              // Білий шум: surprisal стабільно високий незалежно від L
              _ => ("Білий шум", 4.2),
          };
             let out = ctrl.step(surprisal, tau, r, dt);
             println!(
                 "{:2} | {:9} | {:4.1} | {:6.2} | {} | {}",
                 t, mode, surprisal, out.d_f, out.active_levels, out.noise_throttled
             );
      }
}
