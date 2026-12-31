//! What the code printed in the dialogue does, against what the dialogue says it does.
use dialogue::{v1, v3, wire};

fn demo(t: usize, level: usize) -> f64 {
    match t {
        0..=5 => 0.3,
        6..=13 => (4.5 - level as f64 * 1.4).max(0.4),
        _ => 4.2,
    }
}
fn v3_run(steps: usize, f: impl Fn(usize, usize) -> f64) -> (Vec<v3::StepOutput>, Vec<v3::TransitionWarrant>) {
    let mut c = v3::FractalMemoryController::new(v3::ControllerConfig::default(), 7);
    let (mut outs, mut chain, mut level) = (vec![], vec![], 0);
    for t in 0..steps {
        let mut o = c.step(f(t, level), 0.25);
        level = o.active_levels;
        chain.extend(o.warrant.take());
        outs.push(o);
    }
    (outs, chain)
}
fn valid(chain: &[v3::TransitionWarrant], genesis: u128) -> bool {
    let mut prev = genesis;
    chain.iter().all(|w| {
        let ok = w.verify(prev);
        prev = w.hash;
        ok
    })
}

/// D1: the final demo never changes depth. It mints no proof, and its audit of the empty chain says VALID.
#[test]
fn d1_the_demo_makes_no_transition() {
    let (outs, chain) = v3_run(24, demo);
    assert!(outs.iter().all(|o| o.active_levels == 0 && o.d_f == 0.0));
    assert!(chain.is_empty() && valid(&chain, 7));
    // Not a matter of patience: 2000 steps of the "white noise" level do not move it either.
    assert!(v3_run(2000, |_, _| 4.2).1.is_empty());
}

/// D2: "novelty raises tau and lowers r, which doubly speeds the unfolding". In the demo both go the other way: the
/// layer is still settling, and that outweighs the push. On a settled layer the claim is half right: r does fall, and
/// tau moves only under a push about twice the demo's.
#[test]
fn d2_novelty_moves_r_and_tau_the_other_way() {
    let settled = |push: f64| {
        let mut k = v3::KuramotoLayer::new(256, 2.2, 0.5, 0.35);
        for _ in 0..500 {
            k.step(16, 0.3, 0.25);
        }
        let (mut r, mut tau) = (0.0, 0.0);
        for _ in 0..200 {
            let o = k.step(16, push, 0.25);
            r += o.0 / 200.0;
            tau += o.2 / 200.0;
        }
        (r, tau)
    };
    let (calm, demo_push, hard) = (settled(0.3), settled(4.5), settled(9.0));
    assert!(demo_push.0 < calm.0 - 0.05 && (demo_push.1 - calm.1).abs() < 0.01);
    assert!(hard.1 > calm.1 + 0.3);
    let (o, _) = v3_run(24, demo);
    assert!(o[13].coherence_r > o[5].coherence_r + 0.1);
    assert!(o[13].tau < o[5].tau - 0.1);
}

/// D3: push harder (surprisal 6) and it runs to the ceiling: new nodes arrive out of phase, r falls, and Phi(r) -> 0
/// makes depth free exactly when the memory is incoherent.
#[test]
fn d3_incoherence_makes_depth_free() {
    let (o, chain) = v3_run(2000, |_, _| 6.0);
    assert_eq!(o.iter().map(|o| o.active_levels).max(), Some(6));
    let late = &o[1000..];
    assert!(late.iter().map(|o| o.coherence_r).sum::<f64>() / 1000.0 < 0.2);
    assert!(chain.len() > 50);
}

/// D4: E_kin does not measure disorder. A perfectly locked group turning together at speed w has E_kin = w^2/2.
#[test]
fn d4_a_locked_group_is_hot_if_it_turns() {
    let e = |v: &[f64]| 0.5 * v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64;
    assert_eq!(e(&[2.0; 8]), 2.0); // locked, turning
    assert_eq!(e(&[1.0, -1.0, 1.0, -1.0]), 0.5); // drifting apart
}

fn v1_run(cfg: v1::ControllerConfig, f: impl Fn(usize) -> f64) -> Vec<v1::StepOutput> {
    let mut c = v1::FractalMemoryController::new(cfg);
    let mut level = 0;
    (0..2000)
        .map(|_| {
            let o = c.step(f(level), 1.0, 0.65, 0.5);
            level = o.active_levels;
            o
        })
        .collect()
}
fn late_depth(o: &[v1::StepOutput]) -> f64 {
    o[1000..].iter().map(|o| o.d_f).sum::<f64>() / 1000.0
}

/// D5: the noise guard flickers: on endless noise it is on every second step, and the memory stays deeper than on a
/// stream that can be learnt.
#[test]
fn d5_the_noise_guard_flickers() {
    let noise = v1_run(Default::default(), |_| 4.2);
    let on = noise[1000..].iter().filter(|o| o.noise_throttled).count();
    assert_eq!(on, 500);
    let learnt = v1_run(Default::default(), |l| 0.1 + 4.1 * 2f64.powf(-1.5 * l as f64));
    assert!(late_depth(&noise) > late_depth(&learnt) + 0.3);
}

/// D6: the guard fires on real novelty: the smoothed surprisal is still rising while the memory grows, which the
/// guard takes for "growth without effect".
#[test]
fn d6_the_guard_fires_on_novelty() {
    let mut c = v1::FractalMemoryController::new(Default::default());
    let mut level = 0;
    let hit = (0..14).any(|t| {
        let o = c.step(demo(t, level), 1.0, 0.65, 0.5);
        level = o.active_levels;
        (6..=13).contains(&t) && o.noise_throttled
    });
    assert!(hit);
}

/// D7: the noise floor is never learnt: it starts at 0.1 and is only ever lowered. Seen from outside: with the guard
/// off, noise of 4.2 rests exactly where a floor of 0.1 puts it.
#[test]
fn d7_the_floor_estimate_cannot_rise() {
    let cfg = v1::ControllerConfig { noise_patience: usize::MAX, ..Default::default() };
    let last = *v1_run(cfg, |_| 4.2).last().unwrap();
    assert!((last.f_exp - 1.5 * std::f64::consts::LN_2 * (4.2 - 0.1)).abs() < 1e-9);
}

/// D8: `verify` accepts anything its author wrote. No secret, no inputs, not even levels that follow each other.
#[test]
fn d8_an_invented_history_verifies() {
    let inv = v3::PhaseInvariant { q_r: 4_000_000_000, q_psi: 0, q_tau: 0, q_df: 0, q_surprisal: 0 };
    let a = v3::TransitionWarrant::mint(9, 5, 0, inv, 7);
    let b = v3::TransitionWarrant::mint(2, 3, 100, inv, a.hash); // r = 400000, sequence backwards, 0 -> 3
    assert!(valid(&[a, b], 7));
}

/// D9: a chain cut short verifies as well as a whole one.
#[test]
fn d9_a_cut_tail_is_not_seen() {
    let (_, chain) = v3_run(400, |_, _| 6.0);
    assert!(chain.len() > 4 && valid(&chain, 7) && valid(&chain[..chain.len() - 3], 7));
}

/// D10: rounding before hashing makes a mismatch rarer, never impossible: two neighbouring f64 can round apart.
#[test]
fn d10_quantising_does_not_remove_the_boundary() {
    let q = |r: f64| v3::PhaseInvariant::from_state(r, 0.0, 0.0, 0.0, 0.0).q_r;
    let split = (0..10_000).filter(|k| {
        let edge = (*k as f64 + 0.5) / 10_000.0;
        q(f64::from_bits(edge.to_bits() - 2)) != q(f64::from_bits(edge.to_bits() + 2))
    });
    assert_eq!(split.count(), 10_000);
}

fn sample() -> wire::TransitionWarrant {
    wire::TransitionWarrant {
        seq: 1,
        from_level: 0,
        to_level: 1,
        invariant: wire::PhaseInvariant { q_r: 6412, q_psi: -418, q_tau: 11850, q_df: 6820, q_surprisal: 19500 },
        prev_hash: u128::MAX / 3,
        hash: u128::MAX / 5,
    }
}

/// D11: the wire format round-trips; the sizes are the dialogue's own example, measured.
#[test]
fn d11_wire_sizes() {
    let w = sample();
    let mut cbor = vec![];
    ciborium::into_writer(&w, &mut cbor).unwrap();
    let back: wire::TransitionWarrant = ciborium::from_reader(&cbor[..]).unwrap();
    assert_eq!((back.hash, back.prev_hash, back.invariant), (w.hash, w.prev_hash, w.invariant));
    let json = serde_json::to_string(&w).unwrap();
    let back: wire::TransitionWarrant = serde_json::from_str(&json).unwrap();
    assert_eq!(back.hash, w.hash);
    assert_eq!((cbor.len(), json.len()), (79, 153)); // said: ~70 and ~155
}
