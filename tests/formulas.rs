//! The formulas of the dialogue: which hold, where, and which do not.
use std::f64::consts::LN_2;

#[derive(Clone, Copy)]
struct P {
    lam: f64,
    alpha: f64,
    beta: f64,
    /// k_B * tau * ln 2 * I_0
    gain: f64,
    /// gamma * K * Phi(r)
    price: f64,
}

fn energy(p: P, d: f64) -> f64 {
    p.gain * p.lam.powf(-p.alpha * d) + p.price * p.lam.powf(p.beta * d)
}
fn best(p: P) -> f64 {
    (p.alpha * p.gain / (p.beta * p.price)).ln() / ((p.alpha + p.beta) * p.lam.ln())
}
fn grid() -> Vec<P> {
    let mut v = vec![];
    for lam in [1.3, 2.0, 5.0] {
        for alpha in [0.3, 1.0, 1.5] {
            for beta in [1.0, 1.1, 2.0] {
                for gain in [0.1, 1.0, 30.0, 1e4] {
                    for price in [0.05, 1.0, 7.0] {
                        v.push(P { lam, alpha, beta, gain, price });
                    }
                }
            }
        }
    }
    v
}

/// F1 holds: the closed form is the minimum, found here without it (ternary search on a convex function).
#[test]
fn f1_the_closed_form_is_the_minimum() {
    for p in grid() {
        let (mut a, mut b) = (-60.0, 60.0);
        for _ in 0..300 {
            let (x, y) = (a + (b - a) / 3.0, b - (b - a) / 3.0);
            if energy(p, x) < energy(p, y) { b = y } else { a = x }
        }
        assert!((a - best(p)).abs() < 1e-5, "{a} {}", best(p));
    }
}

/// F2 holds: depth pays (D* > 0) exactly when alpha*gain > beta*price.
#[test]
fn f2_the_threshold() {
    for p in grid() {
        let x = p.alpha * p.gain / (p.beta * p.price);
        if (x - 1.0).abs() > 1e-9 {
            assert_eq!(best(p) > 0.0, x > 1.0);
        }
    }
}

/// F3 holds in direction, not in size: fewer links do allow more depth, but when depth pays well the gain tends to
/// (alpha+2)/(alpha+1), which is below 2 for every alpha. "Radically" is not in the formula. (Near the threshold the
/// ratio can be anything, because the denominator passes zero.)
#[test]
fn f3_a_tree_beats_all_to_all_by_less_than_twice() {
    for p in grid() {
        let (tree, all) = (best(P { beta: 1.0, ..p }), best(P { beta: 2.0, ..p }));
        if all > 0.0 {
            assert!(tree > all);
        }
        let rich = P { gain: 1e250, ..p };
        let ratio = best(P { beta: 1.0, ..rich }) / best(P { beta: 2.0, ..rich });
        let limit = (p.alpha + 2.0) / (p.alpha + 1.0);
        assert!((ratio - limit).abs() < 0.01 && limit < 2.0, "{ratio} {limit}");
    }
}

/// Growth rate of a small synchronous perturbation of the incoherent state, for a Lorentzian spread of width `delta`
/// and phase noise `noise`, solved from 1 = (K/2) * integral g(w) (s+noise) / ((s+noise)^2 + w^2) dw. Positive: synchrony grows.
fn onset_coupling(noise: f64, delta: f64) -> f64 {
    // At onset s = 0. Substituting w = delta*tan(u) makes the integral a plain mean over u in (-pi/2, pi/2).
    let n = 200_000;
    let mean = (0..n)
        .map(|k| {
            let u = std::f64::consts::PI * ((k as f64 + 0.5) / n as f64 - 0.5);
            let w = delta * u.tan();
            noise / (noise * noise + w * w)
        })
        .sum::<f64>()
        / n as f64;
    2.0 / mean
}

/// F4 holds only for identical oscillators: K_c = 2*noise there, but 2*(noise+delta) with a spread of frequencies, so
/// "K_c is proportional to temperature" fails as soon as nodes differ, and tau no longer cancels out of D*.
#[test]
fn f4_critical_coupling_is_not_proportional_to_temperature() {
    for (noise, delta) in [(1.0, 0.0), (0.5, 0.5), (1.0, 0.5), (2.0, 0.5)] {
        let k = onset_coupling(noise, delta);
        assert!((k - 2.0 * (noise + delta)).abs() < 1e-3, "{k}");
    }
    let depth = |tau: f64, delta: f64| {
        best(P { lam: 2.0, alpha: 1.5, beta: 1.1, gain: tau * LN_2 * 4.5, price: 0.1 * onset_coupling(tau, delta) })
    };
    assert!((depth(1.0, 0.0) - depth(4.0, 0.0)).abs() < 1e-6);
    assert!(depth(4.0, 0.5) - depth(1.0, 0.5) > 0.1);
}

/// F5 fails: "on the edge of the transition" is the one place where the invariant cannot be read. There r -> 0, so
/// Phi(r) -> 0, the price of depth vanishes and D* has no finite value.
#[test]
fn f5_at_the_transition_the_best_depth_diverges() {
    let phi = |r: f64| r / (1.05 - r);
    let d = |r: f64| best(P { lam: 2.0, alpha: 1.5, beta: 1.1, gain: LN_2 * 4.5, price: 0.25 * phi(r) });
    assert!(d(0.5) < 2.0);
    assert!(d(1e-3) > d(1e-1) + 2.0 && d(1e-9) > d(1e-3) + 6.0);
}

/// F6: the two sides of the balance have different units. One is energy per decision; holding phases together is
/// power. The missing time between decisions moves D*: slow agents should keep less depth.
#[test]
fn f6_the_balance_is_missing_the_time_between_decisions() {
    let p = P { lam: 2.0, alpha: 1.5, beta: 1.1, gain: 30.0, price: 1.0 };
    for t in [0.1, 10.0, 1000.0] {
        let shift = best(P { price: p.price * t, ..p }) - best(p);
        assert!((shift + t.ln() / ((p.alpha + p.beta) * p.lam.ln())).abs() < 1e-9);
    }
}

/// F7 fails: "coherent, so I -> 0 and dissipation -> 0; energy goes only to the error, not to holding the memory".
/// By the dialogue's own next formula, holding is what remains when I = 0, and it is dearest at full coherence.
#[test]
fn f7_holding_the_memory_is_not_free_in_its_own_model() {
    let hold = |r: f64| energy(P { lam: 2.0, alpha: 1.5, beta: 1.1, gain: 0.0, price: 0.25 * r / (1.05 - r) }, 2.0);
    assert!(hold(0.99) > 18.0 && hold(0.99) > 15.0 * hold(0.5));
}

/// F8: on noise that never shrinks, the dialogue's rule settles DEEPER than on a stream it can learn, by exactly
/// 1 + alpha/beta. The exponential bounds the waste; it does not prevent it.
#[test]
fn f8_noise_gets_more_depth_than_signal() {
    for p in grid().into_iter().filter(|&p| best(p) > 0.0) {
        // the resting point of dD/dt when I stays I_0: alpha*gain = beta*price*lam^(beta*D)
        let noise = (p.alpha * p.gain / (p.beta * p.price)).ln() / (p.beta * p.lam.ln());
        assert!((noise / best(p) - (1.0 + p.alpha / p.beta)).abs() < 1e-9);
    }
}

/// F9: Landauer's floor is real and says nothing about today's machines. A 0.24 Wh prompt (arXiv 2508.15734, median,
/// May 2025) against a generous million bits erased at room temperature.
#[test]
fn f9_the_floor_is_far_below_the_machine() {
    let bit = 1.380649e-23 * 300.0 * LN_2;
    let prompt = 0.24 * 3600.0;
    let orders = (prompt / (bit * 1e6)).log10();
    assert!((17.0..18.0).contains(&orders), "{orders}");
}

/// F10: surprisal prices a decision only on average. Landauer bounds the erasure of a record by its entropy, and the
/// mean of I(v) is that entropy; the dialogue writes the bound for each single outcome. Checked here is only the
/// arithmetic: the mean is H, and single values lie on both sides of it.
#[test]
fn f10_surprisal_is_an_entropy_only_on_average() {
    let p = [0.5f64, 0.25, 0.125, 0.125];
    let i: Vec<f64> = p.iter().map(|x| -x.log2()).collect();
    let mean: f64 = p.iter().zip(&i).map(|(a, b)| a * b).sum();
    assert_eq!(mean, 1.75);
    assert!(i[0] < mean && i[3] > mean);
}
