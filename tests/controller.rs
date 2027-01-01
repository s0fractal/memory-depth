//! The controller that measures instead of assuming.
use memory_depth::{cheapest, check, replay, Config, Controller, Kind, Refusal, Verdict};

const TOP: usize = 6;

/// The dialogue's price of depth in its own units (gamma*K = 0.25, r = 0.65, beta = 1.1, tau = 1), as millibits.
fn cost() -> Vec<u32> {
    let phi = 0.65 / (1.05 - 0.65);
    (0..=TOP)
        .map(|l| (1000.0 * 0.25 * phi * 2f64.powf(1.1 * l as f64) / std::f64::consts::LN_2).round() as u32)
        .collect()
}
fn cfg() -> Config {
    Config::measured(cost())
}
/// The controller before q2: one neighbour, short windows.
fn before() -> Config {
    Config { window: 16, shift: 500, max_rest: 16, reach: 1, ..cfg() }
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
    new_with(cfg())
}
fn new_with(cfg: Config) -> impl FnMut(f64) -> usize {
    let mut c = Controller::new(cfg).unwrap();
    move |bits| {
        c.step((bits * 1000.0).round() as u32);
        c.level()
    }
}
fn old_one() -> impl FnMut(f64) -> usize {
    let mut c = dialogue::v1::FractalMemoryController::new(Default::default());
    move |bits| c.step(bits, 1.0, 0.65, 0.5).active_levels
}

/// C1: left alone on a steady stream it lives at the best depth, leaving it only for trials.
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

/// C5: against the dialogue's first controller (the one that moves), on its own prices, which it is told exactly, and
/// against this controller before q2. The README's table is these rows, and the test holds it to them. Told the right
/// alpha too, the dialogue's wins on every stream that can be learnt; given another alpha, or noise, it loses for good.
/// On these smooth curves one look ahead is enough, so what q2 changed shows here only as its price.
#[test]
fn c5_against_the_dialogues_controller() {
    let mean = |s: Stream, steps: usize, make: &dyn Fn() -> Box<dyn FnMut(f64) -> usize>| {
        (1..=20u64).map(|seed| waste(s, steps, 0.2, seed * 7919, make())).sum::<f64>() / 20.0
    };
    let readme = include_str!("../README.md");
    let (mut missing, mut wrong) = (vec![], vec![]);
    for (name, s) in [("routine", ROUTINE), ("novel", NOVEL), ("rich", RICH), ("slow", SLOW), ("noise", NOISE)] {
        for steps in [100, 5_000] {
            let old = mean(s, steps, &|| Box::new(old_one()));
            let was = mean(s, steps, &|| Box::new(new_with(before())));
            let new = mean(s, steps, &|| Box::new(new_one()));
            let line = format!("| `{name}` | {steps} | {old:.2} | {was:.2} | {new:.2} |");
            if !readme.contains(&line) {
                missing.push(line);
            }
            let holds = if name == "noise" || name == "slow" { steps == 100 || new < old / 2.0 } else { old < new };
            if !holds {
                wrong.push((name, steps));
            }
        }
    }
    assert!(missing.is_empty() && wrong.is_empty(), "README lacks:\n{}\n{wrong:?}", missing.join("\n"));
}

/// Steps after a change until the controller is at the new best depth and has kept it (None: not within 20000).
fn reaction(cfg: Config, was: Stream, now: Stream) -> Option<usize> {
    let mut c = Controller::new(cfg).unwrap();
    for _ in 0..30_000 {
        c.step((was.bits(c.level()) * 1000.0) as u32);
    }
    let mut kept = false;
    (0..20_000).find(|_| {
        let d = c.step((now.bits(c.level()) * 1000.0) as u32);
        kept |= d.is_some_and(|d| d.to == now.best() && d.kind != Kind::Try);
        kept && c.level() == now.best()
    })
}

/// C13: what calm costs. q2 measured steady streams only, so this is the other side: the controller notices a change
/// later than before: about twice as late when the change is large, and only at a later trial, after up to 64 windows of
/// rest, when what it sees at home moves by less than `shift`.
#[test]
fn c13_it_notices_changes_later() {
    let mut rows = vec![];
    let small = Stream { floor: 0.1, learnable: 1.9, alpha: 1.5 };
    for (name, a, b) in [("large", ROUTINE, RICH), ("back", RICH, ROUTINE), ("small", ROUTINE, small)] {
        rows.push((name, b.best(), reaction(before(), a, b), reaction(cfg(), a, b)));
    }
    for (name, _, was, now) in &rows {
        let (was, now) = (was.unwrap(), now.unwrap());
        assert!(was < 100, "{name}");
        assert!(if *name == "large" { now < 200 } else { now > 10 * was && now < 6_000 }, "{name} {now}");
    }
}

/// C6: decisions are checked by taking them again; an altered, added, dropped or reordered one is found, and where.
#[test]
fn c6_replay_finds_every_edit() {
    let mut c = Controller::new(cfg()).unwrap();
    let inputs: Vec<u32> = (0..2_400)
        .map(|t| {
            let i = if t < 1_200 { RICH.bits(c.level()) } else { 4.2 };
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
    assert_eq!(no(Config { reach: 0, ..cfg() }), Some(Refusal::NoReach));
    assert_eq!(check(&Config { window: 0, ..cfg() }, &[], &[]), Verdict::Refused(Refusal::EmptyWindow));
    let big = Config { cost: vec![u32::MAX; 3], window: 2, margin: u32::MAX, shift: u32::MAX, max_rest: u32::MAX, reach: 2 };
    assert!(replay(&big, &[u32::MAX; 500]).unwrap().iter().all(|d| d.kind != Kind::Keep));
    assert!(replay(&Config { cost: vec![5], ..cfg() }, &[9; 500]).unwrap().is_empty());
}

/// C9: a level is kept only for a saving above the margin, not for one equal to it.
#[test]
fn c9_the_margin_is_exact() {
    let keeps = |saving: u32| {
        let c = Config { cost: vec![0, 0], ..cfg() };
        let mut c = Controller::new(c).unwrap();
        (0..256).filter_map(|_| c.step(1_000 - saving * c.level() as u32)).any(|d| d.kind == Kind::Keep)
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

/// A stream whose whole gain lies two levels down: 9 bits at depths 0 and 1, 1 bit from depth 2.
fn cliff(level: usize) -> u32 {
    if level < 2 { 9_000 } else { 1_000 }
}

/// C11: the defect q1 found. Looking one level ahead never crosses a flat stretch; looking two ahead does.
#[test]
fn c11_it_crosses_a_flat_stretch() {
    let ends = |reach: u32, depths: usize| {
        let mut c = Controller::new(Config { reach, cost: cost()[..depths].to_vec(), ..cfg() }).unwrap();
        let mut kept = 0;
        for _ in 0..3_000 {
            if let Some(d) = c.step(cliff(c.level())) {
                if d.kind == Kind::Keep {
                    kept = d.to;
                }
            }
        }
        kept
    };
    assert_eq!((ends(1, 7), ends(2, 7)), (0, 2));
    assert_eq!(ends(2, 3), 2); // also when the far side is the deepest level there is
}

/// C12: what a longer trial leaves behind is a full record: both levels tried, then the way back, and replay follows it.
#[test]
fn c12_a_failed_trial_goes_two_levels_and_returns() {
    let inputs = vec![4_200; 4 * 64];
    let d = replay(&cfg(), &inputs).unwrap();
    let short: Vec<_> = d.iter().map(|d| (d.kind, d.from, d.to)).take(3).collect();
    assert_eq!(short, [(Kind::Try, 0, 1), (Kind::Try, 1, 2), (Kind::Return, 2, 0)]);
    assert!(d[0].away == 0 && d[1].away > 0 && d[2].away > d[1].away && d[1].home == d[0].home);
    assert_eq!(check(&cfg(), &inputs, &d), Verdict::Follows);
}

/// C14: the fixed depth of q3, from the curve frozen in q3-fixed-depth/analyze.py, at every price it was measured at.
#[test]
fn c14_the_cheapest_fixed_depth() {
    let curve = [7318, 6451, 5642, 5127, 4464, 3978, 3653, 3434, 3235, 3098];
    let tokens = |exp: f64| {
        let cost: Vec<u32> = (0..10).map(|k| (1000.0 * 10f64.powf(exp) * f64::from(16 << k)).round() as u32).collect();
        16 << cheapest(&curve, &cost).unwrap()
    };
    let picked: Vec<i32> = (5..15).map(|k| tokens(-6.0 + f64::from(k) / 3.0)).collect();
    assert_eq!(picked, [4096, 2048, 1024, 1024, 512, 256, 256, 64, 64, 32]);
    assert_eq!(cheapest(&[5, 4, 3], &[0, 1, 2]), Some(0));
    assert_eq!(cheapest(&[u32::MAX, 1], &[u32::MAX, 2]), Some(1));
    assert_eq!((cheapest(&[], &[]), cheapest(&[1], &[1, 2])), (None, None));
}
