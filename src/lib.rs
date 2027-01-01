//! How many levels of memory should an agent keep?
//!
//! The dialogue answers with a formula for the best depth, and the formula needs two numbers nobody has: how well
//! memory compresses the stream (alpha) and how much of the stream is noise (I_inf). A choice between two depths
//! needs neither. Keep a level when the surprisal it removes is worth more than the level costs:
//!
//! ```text
//! I(L) + cost(L)  <  I(L-1) + cost(L-1)
//! ```
//!
//! The noise floor stands on both sides and cancels. So this controller spends one window at a neighbouring depth,
//! compares the two totals, and stays where the total is smaller. On noise a deeper level removes nothing and costs
//! more, so it is not kept: there is no noise detector because there is nothing left for it to detect.
//!
//! Ask first whether you need it. On continuous real text one fixed depth, picked once from the mean curve of other texts
//! ([`cheapest`]), cost less than this controller, even when the controller started at that depth: what it gains by
//! adapting is less than what its trials cost (q3-fixed-depth). Measure a curve, fix the depth, and keep the controller
//! for a stream whose curve you cannot measure.
//!
//! On real text the gain from depth comes in steps, so one neighbour is not always enough to see it: a trial may go on to
//! the level after (`reach`). Trials are paid for, and a longer one only pays when windows are long enough to be quiet;
//! both were measured before this was written (q2-two-ahead). [`Config::measured`] holds the settings that were.
//!
//! Everything is an integer. The same configuration and the same inputs give the same decisions on any machine, so a
//! decision is checked by running it again ([`check`]), not by trusting a hash of numbers its author chose.
//!
//! What a passed check does not say: that the inputs were what the agent really saw. That is for whoever signs them.
#![forbid(unsafe_code)]

/// The depth with the smallest total, given the mean surprisal measured at each depth and the price of each, in millibits
/// per step; the shallowest of equals. None when there are no depths or the lists differ in length.
pub fn cheapest(bits: &[u32], cost: &[u32]) -> Option<usize> {
    if bits.len() != cost.len() {
        return None;
    }
    (0..bits.len()).min_by_key(|&l| u64::from(bits[l]) + u64::from(cost[l]))
}

/// Costs and surprisals are in millibits per step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// `cost[L]` is the price of one step with `L` levels in use. Its length is the number of depths.
    pub cost: Vec<u32>,
    /// Steps spent at a depth before its total is read.
    pub window: u32,
    /// A move must save more than this per step.
    pub margin: u32,
    /// A mean at home that moves by more than this per step is a new regime: trials start again at once. Keep it well
    /// above the jitter of a window's mean, or the jitter keeps the controller restless.
    pub shift: u32,
    /// The longest rest between trials, in windows. A trial that fails doubles the rest up to this.
    pub max_rest: u32,
    /// How many levels deeper one trial may look before it gives up. Going shallower always looks one level away.
    pub reach: u32,
}

impl Config {
    /// The settings measured in q2-two-ahead ("calm", looking two ahead).
    /// They pay on steady streams of several thousand steps; on shorter ones a window of 16 loses less.
    pub fn measured(cost: Vec<u32>) -> Self {
        Self { cost, window: 64, margin: 100, shift: 2000, max_rest: 64, reach: 2 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    NoDepths,
    EmptyWindow,
    NoRest,
    NoReach,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Went one level on to measure it: from home, or from a trial that has not paid yet.
    Try,
    /// The depth tried was cheaper than home: stayed there.
    Keep,
    /// Nothing tried was cheaper: went back.
    Return,
}

/// One decision with the two totals it was taken from (sums over a window, in millibits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decision {
    /// Index of the input after which it was taken.
    pub at: u64,
    pub kind: Kind,
    pub from: usize,
    pub to: usize,
    /// Total at the depth the trial started from.
    pub home: u64,
    /// Total at the depth just tried; zero for a `Try` from home, which has tried none yet.
    pub away: u64,
}

#[derive(Debug, Clone, Copy)]
enum Phase {
    Home,
    Away { from: usize, home: u64, looked: u32 },
}

#[derive(Debug, Clone)]
pub struct Controller {
    cfg: Config,
    level: usize,
    phase: Phase,
    sum: u64,
    seen: u32,
    at: u64,
    last_home: Option<u64>,
    rest: u32,
    next_rest: u32,
    deeper: bool,
}

impl Controller {
    pub fn new(cfg: Config) -> Result<Self, Refusal> {
        if cfg.cost.is_empty() {
            return Err(Refusal::NoDepths);
        }
        if cfg.window == 0 {
            return Err(Refusal::EmptyWindow);
        }
        if cfg.max_rest == 0 {
            return Err(Refusal::NoRest);
        }
        if cfg.reach == 0 {
            return Err(Refusal::NoReach);
        }
        Ok(Self {
            cfg,
            level: 0,
            phase: Phase::Home,
            sum: 0,
            seen: 0,
            at: 0,
            last_home: None,
            rest: 0,
            next_rest: 1,
            deeper: true,
        })
    }

    /// The depth to use for the next step.
    pub fn level(&self) -> usize {
        self.level
    }

    /// Takes the surprisal met at the current depth; returns a decision when a window ends in one.
    pub fn step(&mut self, surprisal: u32) -> Option<Decision> {
        let at = self.at;
        self.at += 1;
        // Both terms and the window fit in 32 bits, so a window's total is below 2^65; saturation keeps the last bit safe.
        self.sum = self
            .sum
            .saturating_add(u64::from(surprisal) + u64::from(self.cfg.cost[self.level]));
        self.seen += 1;
        if self.seen < self.cfg.window {
            return None;
        }
        let total = std::mem::take(&mut self.sum);
        self.seen = 0;
        let margin = u64::from(self.cfg.margin) * u64::from(self.cfg.window);
        match self.phase {
            Phase::Home => self.at_home(at, total),
            Phase::Away { from, home, looked } => {
                let to = self.level;
                let pays = total.saturating_add(margin) < home;
                if !pays && self.deeper && looked < self.cfg.reach && to + 1 < self.cfg.cost.len() {
                    self.level = to + 1;
                    self.phase = Phase::Away { from, home, looked: looked + 1 };
                    return Some(Decision { at, kind: Kind::Try, from: to, to: to + 1, home, away: total });
                }
                self.phase = Phase::Home;
                if pays {
                    self.rest = 0;
                    self.next_rest = 1;
                    Some(Decision { at, kind: Kind::Keep, from, to, home, away: total })
                } else {
                    self.level = from;
                    self.deeper = !self.deeper;
                    self.rest = self.next_rest;
                    self.next_rest = self.next_rest.saturating_mul(2).min(self.cfg.max_rest);
                    Some(Decision { at, kind: Kind::Return, from: to, to: from, home, away: total })
                }
            }
        }
    }

    fn at_home(&mut self, at: u64, total: u64) -> Option<Decision> {
        let shift = u64::from(self.cfg.shift) * u64::from(self.cfg.window);
        if self.last_home.is_some_and(|before| before.abs_diff(total) > shift) {
            self.rest = 0;
            self.next_rest = 1;
        }
        self.last_home = Some(total);
        if self.rest > 0 {
            self.rest -= 1;
            return None;
        }
        let from = self.level;
        let last = self.cfg.cost.len() - 1;
        if last == 0 {
            return None;
        }
        if from == 0 {
            self.deeper = true;
        } else if from == last {
            self.deeper = false;
        }
        let to = if self.deeper { from + 1 } else { from - 1 };
        self.level = to;
        self.phase = Phase::Away { from, home: total, looked: 1 };
        Some(Decision { at, kind: Kind::Try, from, to, home: total, away: 0 })
    }
}

/// Every decision the configuration takes on these inputs.
pub fn replay(cfg: &Config, inputs: &[u32]) -> Result<Vec<Decision>, Refusal> {
    let mut c = Controller::new(cfg.clone())?;
    Ok(inputs.iter().filter_map(|&i| c.step(i)).collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The claimed decisions are exactly those the configuration takes on these inputs.
    Follows,
    /// The first place where they differ: an altered, added or missing decision.
    Differs(usize),
    /// The configuration itself is not one.
    Refused(Refusal),
}

/// Checks claimed decisions by taking them again.
pub fn check(cfg: &Config, inputs: &[u32], claimed: &[Decision]) -> Verdict {
    let own = match replay(cfg, inputs) {
        Ok(own) => own,
        Err(why) => return Verdict::Refused(why),
    };
    if own == claimed {
        return Verdict::Follows;
    }
    let same = own.iter().zip(claimed).take_while(|(a, b)| a == b).count();
    Verdict::Differs(same)
}
