//! "Lambda calculus and protocols rest on associativity; carry the associator over from physics to measure context."

#[derive(Clone, PartialEq, Debug)]
enum T {
    S,
    K,
    I,
    A(Box<T>, Box<T>),
}
use T::*;
fn a(x: T, y: T) -> T {
    A(Box::new(x), Box::new(y))
}
fn step(t: &T) -> Option<T> {
    let A(f, x) = t else { return None };
    if **f == I {
        return Some((**x).clone());
    }
    if let A(g, y) = &**f {
        if **g == K {
            return Some((**y).clone());
        }
        if let A(h, z) = &**g {
            if **h == S {
                return Some(a(a((**z).clone(), (**x).clone()), a((**y).clone(), (**x).clone())));
            }
        }
    }
    step(f).map(|f| a(f, (**x).clone())).or_else(|| step(x).map(|x| a((**f).clone(), x)))
}
fn normal(mut t: T) -> T {
    for _ in 0..1000 {
        match step(&t) {
            Some(n) => t = n,
            None => return t,
        }
    }
    panic!("no normal form in 1000 steps")
}

/// G1 fails: application is not associative and never was. (K I) K = I, but K (I K) = K K.
#[test]
fn g1_application_is_already_nonassociative() {
    assert_eq!(normal(a(a(K, I), K)), I);
    assert_eq!(normal(a(K, a(I, K))), a(K, K));
}

/// G2: the dialogue's own smoothing is a non-associative operation, and its associator can be written down:
/// x*y = (1-l)x + l*y gives (a*b)*c - a*(b*c) = l(1-l)(c - a). It is zero when the ends agree, whatever is between.
/// In exact integers, with l = m/n and everything multiplied by n^2.
#[test]
fn g2_the_associator_of_smoothing() {
    for n in 1i64..8 {
        for m in 0..=n {
            for x in -4i64..5 {
                for y in -4i64..5 {
                    for z in -4i64..5 {
                        let left = (n - m) * ((n - m) * x + m * y) + n * m * z;
                        let right = n * (n - m) * x + m * ((n - m) * y + m * z);
                        assert_eq!(left - right, m * (n - m) * (z - x));
                    }
                }
            }
        }
    }
}

/// G3: so the associator measures grouping, not context or order. Joining texts has none and still depends on order.
#[test]
fn g3_no_associator_does_not_mean_no_history() {
    let j = |x: &str, y: &str| format!("{x}{y}");
    assert_eq!(j(&j("a", "b"), "c"), j("a", &j("b", "c")));
    assert_ne!(j("a", "b"), j("b", "a"));
}

/// G4: identity by a preserved invariant is too weak: it is kept under change, and shared by strangers. Here the
/// invariant is the winding number of a closed ring of phases.
#[test]
fn g4_an_invariant_is_not_an_identity() {
    use std::f64::consts::{PI, TAU};
    let wind = |f: &dyn Fn(f64) -> f64| {
        let n = 64;
        let at = |k: i32| f(TAU * f64::from(k % n) / f64::from(n));
        ((0..n).map(|k| (at(k + 1) - at(k) + PI).rem_euclid(TAU) - PI).sum::<f64>() / TAU).round() as i32
    };
    let me = |x: f64| x;
    let me_later = |x: f64| x + 0.4 * (3.0 * x).sin();
    let stranger = |x: f64| x + 1.0 + 0.2 * x.cos();
    assert_eq!(wind(&me), 1);
    assert_eq!(wind(&me_later), 1);
    assert_eq!(wind(&stranger), 1);
    assert_eq!(wind(&|x| 2.0 * x), 2);
}
