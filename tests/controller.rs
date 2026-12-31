//! The controller that measures instead of assuming.
use memory_depth::{check, replay, Config, Controller, Kind, Refusal, Verdict};

const TOP: usize = 6;

/// The dialogue's price of depth in its own units (gamma*K = 0.25, r = 0.65, beta = 1.1, tau = 1), as millibits.
fn cost() -> Vec<u32> {
    let phi = 0.65 / (1.05 - 0.65);
    (0..=TOP)
        .map(|l| (1000.0 * 0.25 * phi * 2f64.powf(1.1 * l as f64) / std::f64::consts::LN_2).round() as u32)
        .collect()
}
fn cfg() -> Config {
    Config { cost: cost(), window: 16, margin: 100, shift: 500, max_rest: 16 }
}
struct Rng(u64);
impl Rng {
    /// xorshift64*: a factor in [1-spread, 1+spread)
    fn around_one(&mut self, spread: f64) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let u = (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64;
        1.0 + spread * (2.0 * u - 1.0)
    }
}
#[derive(Clone, Copy)]
struct Stream {
    floor: f64,
    learnable: f64,
    alpha: f64,
}
impl Stream {
    fn bits(&self, l: usize) -> f64 {
        self.floor + self.learnable * 2f64.powf(-self.alpha * l as f64)
    }
    fn total(&self, l: usize) -> f64 {
        self.bits(l) + f64::from(cost()[l]) / 1000.0
    }
    fn best(&self) -> usize {
        (0..=TOP).min_by(|&a, &b| self.total(a).total_cmp(&self.total(b))).unwrap()
    }
}
const ROUTINE: Stream = Stream { floor: 0.1, learnable: 0.2, alpha: 1.5 };
const NOVEL: Stream = Stream { floor: 0.1, learnable: 4.4, alpha: 1.5 };
const RICH: Stream = Stream { floor: 0.1, learnable: 20.0, alpha: 1.5 };
/// Memory helps, but slowly: not the alpha = 1.5 the dialogue's controller was given.
const SLOW: Stream = Stream { floor: 0.1, learnable: 20.0, alpha: 0.4 };
const NOISE: Stream = Stream { floor: 4.2, learnable: 0.0, alpha: 1.5 };

/// Mean cost above the best fixed depth, bits per step, over `steps` from a fresh start.
fn waste(s: Stream, steps: usize, spread: f64, seed: u64, mut next: impl FnMut(f64) -> usize) -> f64 {
    let (mut rng, mut level, mut sum) = (Rng(seed), 0, 0.0);
    for _ in 0..steps {
        sum += s.total(level.min(TOP)) - s.total(s.best());
        level = next(s.bits(level) * rng.around_one(spread));
    }
    sum / steps as f64
}
fn new_one() -> impl FnMut(f64) -> usize {
    let mut c = Controller::new(cfg()).unwrap();
    move |bits| {
        c.step((bits * 1000.0).round() as u32);
        c.level()
    }
}
fn old_one() -> impl FnMut(f64) -> usize {
    let mut c = dialogue::v1::FractalMemoryController::new(Default::default());
    move |bits| c.step(bits, 1.0, 0.65, 0.5).active_levels
}

/// C1: left alone on a steady stream it lives at the best depth, visiting neighbours in at most 2 windows of 17.
#[test]
fn c1_it_settles_at_the_best_depth() {
    for s in [ROUTINE, NOVEL, RICH, NOISE] {
        let mut c = Controller::new(cfg()).unwrap();
        let mut at_best = 0;
        for t in 0..20_000 {
            c.step((s.bits(c.level()) * 1000.0) as u32);
            at_best += usize::from(t >= 10_000 && c.level() == s.best());
        }
        assert!(at_best > 9_300, "best {} held {at_best}", s.best());
    }
    assert_eq!([ROUTINE, NOVEL, RICH, NOISE].map(|s| s.best()), [0, 1, 2, 0]);
}

/// C2: noise needs no detector. Whatever its level, no deeper level is ever kept.
#[test]
fn c2_noise_is_never_worth_a_level() {
    for bits in [0u32, 100, 4_200, 1_000_000, u32::MAX] {
        let d = replay(&cfg(), &vec![bits; 5_000]).unwrap();
        assert!(!d.is_empty() && d.iter().all(|d| d.kind != Kind::Keep));
    }
}

/// C3: adding the same amount of noise to every step changes no decision: the floor cancels.
#[test]
fn c3_the_noise_floor_cancels() {
    let run = |floor: u32| {
        let mut c = Controller::new(cfg()).unwrap();
        (0..3_000)
            .filter_map(|_| {
                let i = (RICH.learnable * 1000.0 * 2f64.powf(-1.5 * c.level() as f64)) as u32;
                c.step(i + floor)
            })
            .map(|d| (d.at, d.kind, d.from, d.to))
            .collect::<Vec<_>>()
    };
    assert!(run(0).iter().any(|d| d.1 == Kind::Keep));
    assert_eq!(run(0), run(9_000));
}

/// C4: when the stream changes it finds the new best depth again, also after a long calm.
#[test]
fn c4_it_follows_a_change() {
    let mut c = Controller::new(cfg()).unwrap();
    for s in [NOISE, RICH, ROUTINE, NOVEL, NOISE] {
        let mut held = 0;
        for t in 0..4_000 {
            c.step((s.bits(c.level()) * 1000.0) as u32);
            held += usize::from(t >= 2_000 && c.level() == s.best());
        }
        assert!(held > 1_700, "{held}");
    }
}

/// C5: against the dialogue's first controller (the one that moves), on its own prices, which it is told exactly.
/// Told the right alpha too, it wins on every stream that can be learnt. Given a stream with another alpha, or noise,
/// it loses, and time does not help it. The README's table is these rows, and the test holds it to them.
#[test]
fn c5_against_the_dialogues_controller() {
    let mean = |s: Stream, steps: usize, new: bool| {
        (1..=20u64)
            .map(|seed| {
                let seed = seed * 7919;
                if new { waste(s, steps, 0.2, seed, new_one()) } else { waste(s, steps, 0.2, seed, old_one()) }
            })
            .sum::<f64>()
            / 20.0
    };
    let mut row = vec![];
    for (name, s) in [("routine", ROUTINE), ("novel", NOVEL), ("rich", RICH), ("slow", SLOW), ("noise", NOISE)] {
        for steps in [100, 5_000] {
            let (old, new) = (mean(s, steps, false), mean(s, steps, true));
            row.push((name, steps, old, new));
        }
    }
    let readme = include_str!("../README.md");
    for (name, steps, old, new) in row {
        let line = format!("| `{name}` | {steps} | {old:.2} | {new:.2} |");
        assert!(readme.contains(&line), "README lacks: {line}");
        if name == "noise" || name == "slow" {
            assert!(new < old / 2.0);
        } else {
            assert!(old < new);
        }
    }
}

/// C6: decisions are checked by taking them again; an altered, added, dropped or reordered one is found, and where.
#[test]
fn c6_replay_finds_every_edit() {
    let mut c = Controller::new(cfg()).unwrap();
    let inputs: Vec<u32> = (0..600)
        .map(|t| {
            let i = if t < 300 { RICH.bits(c.level()) } else { 4.2 };
            let i = (i * 1000.0) as u32;
            c.step(i);
            i
        })
        .collect();
    let own = replay(&cfg(), &inputs).unwrap();
    assert!(own.len() > 10);
    assert_eq!(check(&cfg(), &inputs, &own), Verdict::Follows);
    for k in 0..own.len() {
        let mut edit = own.clone();
        edit[k].home += 1;
        assert_eq!(check(&cfg(), &inputs, &edit), Verdict::Differs(k));
        let mut edit = own.clone();
        edit.remove(k);
        assert_eq!(check(&cfg(), &inputs, &edit), Verdict::Differs(k));
    }
    assert_eq!(check(&cfg(), &inputs, &own[..own.len() - 1]), Verdict::Differs(own.len() - 1));
    let mut longer = own.clone();
    longer.push(own[0]);
    assert_eq!(check(&cfg(), &inputs, &longer), Verdict::Differs(own.len()));
    // The dialogue's trick, an empty history that says VALID: here it is an answer about these inputs, and false.
    assert_eq!(check(&cfg(), &inputs, &[]), Verdict::Differs(0));
}

/// C7: what replay cannot see. Invented inputs with the decisions that follow from them pass.
#[test]
fn c7_replay_does_not_vouch_for_the_inputs() {
    let invented = vec![1u32; 100];
    let own = replay(&cfg(), &invented).unwrap();
    assert_eq!(check(&cfg(), &invented, &own), Verdict::Follows);
}

/// C8: configurations that mean nothing are refused; the largest numbers do not overflow; one depth stays put.
#[test]
fn c8_edges() {
    let no = |c: Config| Controller::new(c).err();
    assert_eq!(no(Config { cost: vec![], ..cfg() }), Some(Refusal::NoDepths));
    assert_eq!(no(Config { window: 0, ..cfg() }), Some(Refusal::EmptyWindow));
    assert_eq!(no(Config { max_rest: 0, ..cfg() }), Some(Refusal::NoRest));
    assert_eq!(check(&Config { window: 0, ..cfg() }, &[], &[]), Verdict::Refused(Refusal::EmptyWindow));
    let big = Config { cost: vec![u32::MAX; 3], window: 2, margin: u32::MAX, shift: u32::MAX, max_rest: u32::MAX };
    assert!(replay(&big, &[u32::MAX; 500]).unwrap().iter().all(|d| d.kind != Kind::Keep));
    assert!(replay(&Config { cost: vec![5], ..cfg() }, &[9; 500]).unwrap().is_empty());
}

/// C9: a level is kept only for a saving above the margin, not for one equal to it.
#[test]
fn c9_the_margin_is_exact() {
    let keeps = |saving: u32| {
        let c = Config { cost: vec![0, 0], ..cfg() };
        let mut c = Controller::new(c).unwrap();
        (0..64).filter_map(|_| c.step(1_000 - saving * c.level() as u32)).any(|d| d.kind == Kind::Keep)
    };
    assert!(!keeps(100) && keeps(101));
}

/// C10: when every level pays, it climbs to the deepest and stays within the depths it has a price for.
#[test]
fn c10_it_can_live_at_the_top() {
    let mut c = Controller::new(Config { cost: vec![0; 4], ..cfg() }).unwrap();
    let mut top = 0;
    for t in 0..10_000 {
        c.step(10_000 >> (2 * c.level()));
        top += usize::from(t >= 5_000 && c.level() == 3);
    }
    assert!(top > 4_600, "{top}");
}
