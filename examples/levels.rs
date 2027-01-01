//! Reads `max_rest;shift;reach;cost,...;row|row|...` (millibits; a row is one window, one number per level) and prints the level used
//! in each window. For q2-two-ahead/crosscheck.py.
use memory_depth::{Config, Controller};
use std::io::BufRead;

fn main() {
    let nums = |s: &str| s.split(',').map(|x| x.parse().unwrap()).collect::<Vec<u32>>();
    for line in std::io::stdin().lock().lines().map(Result::unwrap) {
        let part: Vec<&str> = line.split(';').collect();
        let n = |i: usize| part[i].parse::<u32>().unwrap();
        let cfg = Config { cost: nums(part[3]), window: 4, margin: 100, shift: n(1), max_rest: n(0), reach: n(2) };
        let mut c = Controller::new(cfg).unwrap();
        let used: Vec<String> = part[4]
            .split('|')
            .map(|row| {
                let (level, row) = (c.level(), nums(row));
                (0..4).for_each(|_| drop(c.step(row[level])));
                level.to_string()
            })
            .collect();
        println!("{}", used.join(","));
    }
}
