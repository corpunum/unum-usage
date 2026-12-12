//! In-memory provider forecasts. Percentages are percentage points of each
//! provider's own quota. Planning uses exact integer ticks (0.0001 points).
//! A wave is an instantaneous charge. No duration or concurrency is inferred.

use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const HOUR_MS: u64 = 3_600_000;
pub const FIVE_HOURS_MS: u64 = 5 * HOUR_MS;
pub const WEEK_MS: u64 = 168 * HOUR_MS;
const FULL: u32 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForecastError {
    InvalidPercentage,
    InvalidTime,
    InvalidCost,
    InvalidCalibration,
    InsufficientHistory,
    SearchLimit,
}

use ForecastError::*;
type Result<T> = std::result::Result<T, ForecastError>;

fn percentage(x: f64) -> Result<()> {
    if (0.0..=100.0).contains(&x) {
        Ok(())
    } else {
        Err(InvalidPercentage)
    }
}

fn pct(ticks: u32) -> f64 {
    f64::from(ticks) / 10_000.0
}

fn ticks(x: f64) -> Result<u32> {
    percentage(x)?;
    let n = (x * 10_000.0).round() as u32;
    if pct(n) == x {
        Ok(n)
    } else {
        Err(InvalidPercentage)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BurnSample {
    pub timestamp_ms: u64,
    pub five_hour_left_pct: f64,
    pub weekly_left_pct: f64,
    /// Work since the preceding reading. The baseline may have zero cost.
    pub wave_cost_units: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rate {
    pub pct_per_wave: f64,
    pub pct_per_unit: f64,
    pub pct_per_hour: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnForecast {
    pub five_hour: Rate,
    pub weekly: Rate,
}

// Trim 10% at each end, seed the EWMA with the retained median, then
// update in time order with weight 1/4. Ties at cutoffs have equal value.
fn robust(values: Vec<f64>) -> f64 {
    let mut sorted = values.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let trim = sorted.len() / 10;
    let kept = &sorted[trim..sorted.len() - trim];
    let mid = kept.len() / 2;
    let median = kept[mid] / 2.0 + kept[(kept.len() - 1) / 2] / 2.0;
    values
        .into_iter()
        .filter(|x| *x >= kept[0] && *x <= kept[kept.len() - 1])
        .fold(median, |avg, x| avg * 0.75 + x * 0.25)
}

/// Estimate observable net consumption. A refill masks consumption, so
/// discard rising intervals independently for each quota. A flat interval
/// is evidence of zero net burn. Each post-baseline reading represents one wave.
pub fn forecast(samples: &[BurnSample]) -> Result<BurnForecast> {
    for s in samples {
        percentage(s.five_hour_left_pct)?;
        percentage(s.weekly_left_pct)?;
        if !s.wave_cost_units.is_finite() || s.wave_cost_units < 0.0 {
            return Err(InvalidCost);
        }
    }
    let mut rates = [Vec::new(), Vec::new()];
    for pair in samples.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if b.timestamp_ms <= a.timestamp_ms {
            return Err(InvalidTime);
        }
        if b.wave_cost_units == 0.0 {
            return Err(InvalidCost);
        }
        let elapsed = (b.timestamp_ms - a.timestamp_ms) as f64;
        for (out, drop) in rates.iter_mut().zip([
            a.five_hour_left_pct - b.five_hour_left_pct,
            a.weekly_left_pct - b.weekly_left_pct,
        ]) {
            if drop < 0.0 {
                continue;
            }
            let unit = drop / b.wave_cost_units;
            if !unit.is_finite() {
                return Err(InvalidCost);
            }
            out.push([drop, unit, drop * HOUR_MS as f64 / elapsed]);
        }
    }
    let summarize = |rows: &Vec<[f64; 3]>| {
        if rows.is_empty() {
            return Err(InsufficientHistory);
        }
        let rate = |i: usize| robust(rows.iter().map(|r| r[i]).collect());
        Ok(Rate {
            pct_per_wave: rate(0),
            pct_per_unit: rate(1),
            pct_per_hour: rate(2),
        })
    };
    Ok(BurnForecast {
        five_hour: summarize(&rates[0])?,
        weekly: summarize(&rates[1])?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub lower_pct: f64,
    pub upper_pct: f64,
}

/// Symmetric split-conformal interval for exchangeable held-out signed
/// residuals (actual minus prediction in points). If the requested rank
/// exceeds n, return the whole physical support to preserve coverage.
pub fn conformal(prediction: f64, residuals: &[f64], alpha: f64) -> Result<Interval> {
    percentage(prediction)?;
    if residuals.is_empty() || !(alpha > 0.0 && alpha < 1.0) {
        return Err(InvalidCalibration);
    }
    let mut scores = Vec::with_capacity(residuals.len());
    for r in residuals {
        percentage(r.abs())?;
        scores.push(r.abs());
    }
    let n = scores.len();
    let rank = ((n + 1) as f64 * (1.0 - alpha)).ceil() as usize;
    let radius = if rank > n {
        100.0
    } else {
        *scores
            .select_nth_unstable_by(rank.clamp(1, n) - 1, f64::total_cmp)
            .1
    };
    Ok(Interval {
        lower_pct: (prediction - radius).max(0.0),
        upper_pct: (prediction + radius).min(100.0),
    })
}

#[derive(Debug, Clone, Copy)]
pub struct Wave {
    pub units: u32,
    pub five_hour_cost_pct: f64,
    pub weekly_cost_pct: f64,
}

#[derive(Debug, Clone)]
pub struct DrainRequest {
    pub now_ms: u64,
    pub five_hour_left_pct: f64,
    /// Absolute release time of the outstanding short-window balance.
    pub five_hour_reset_ms: u64,
    pub weekly_left_pct: f64,
    /// None means the outstanding weekly balance ages out one week from now.
    pub weekly_reset_ms: Option<u64>,
    pub target_weekly_left_pct: f64,
    /// Without a voucher, plan one week ahead and omit the reset alert.
    pub voucher_expires_at_ms: Option<u64>,
    pub safety_margin_ms: u64,
    pub reserve_floor_pct: f64,
    pub candidate_wave_sizes: Vec<Wave>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    pub at_ms: u64,
    /// Indices into candidate_wave_sizes, preserving distinct cost profiles.
    pub wave_indices: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DrainPlan {
    pub waves_by_window: Vec<Window>,
    pub useful_units: u64,
    pub projected_final_weekly_left_pct: f64,
    pub trigger_reset_alert_at_ms: Option<u64>,
    pub feasible: bool,
    pub shortfall_pct: f64,
}

impl DrainPlan {
    pub fn to_json(&self) -> Value {
        let windows: Vec<_> = self
            .waves_by_window
            .iter()
            .map(|w| json!({"at_ms":w.at_ms,"wave_indices":w.wave_indices}))
            .collect();
        json!({"waves_by_window":windows,"useful_units":self.useful_units,
            "projected_final_weekly_left_pct":self.projected_final_weekly_left_pct,
            "trigger_reset_alert_at_ms":self.trigger_reset_alert_at_ms,
            "feasible":self.feasible,"shortfall_pct":self.shortfall_pct})
    }
}

// Ordered first by time and then by consumption. Every transition moves
// strictly forward in this order, so each state needs processing only once.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct State {
    at: u64,
    short: u32,
    long: u32,
    releases: BTreeMap<u64, (u32, u32)>,
}

impl State {
    fn release(&mut self, delay: u64, deadline: u64, short: u32, long: u32) {
        if delay < deadline.saturating_sub(self.at) && (short, long) != (0, 0) {
            let entry = self.releases.entry(self.at + delay).or_default();
            entry.0 += short;
            entry.1 += long;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Path {
    work: u64,
    tail: Option<usize>,
}

// For a fixed wave order, the earliest finish follows a chain of releases
// from now or an initial reset, adding 5h or 168h per link. To keep the
// final weekly suffix active, its first wave may have to wait until
// finish - 168h + 1ms. This cannot push the finish later for a feasible
// suffix (all its internal spacing constraints span less than a week).
// Enumerate these extra decision times lazily. Five weekly increments
// are a multiple of 5h, so only five residue classes are needed per base.
fn next_suffix_start(bases: &[u64], at: u64, deadline: u64) -> Option<u64> {
    if deadline.saturating_sub(at) <= WEEK_MS {
        return None;
    }
    let earliest = u128::from(at) + u128::from(WEEK_MS);
    let step = u128::from(FIVE_HOURS_MS);
    let mut next = u128::from(deadline);
    for &base in bases {
        for weeks in 0..5u128 {
            let origin = u128::from(base) + weeks * u128::from(WEEK_MS);
            let finish = origin + earliest.saturating_sub(origin).div_ceil(step) * step;
            next = next.min(finish);
        }
    }
    (next < u128::from(deadline)).then(|| next as u64 - WEEK_MS + 1)
}

/// Reusable, indivisible wave choices. Prefer meeting the target, then maximum
/// work and earliest completion. If impossible, minimize the remaining gap.
/// Stop immediately if already at target. The deadline is exclusive.
///
/// Between releases, charges can move earlier without losing capacity.
/// Beyond one week we also consider the first millisecond of each possible
/// final weekly window, so charges can be retained toward the target.
/// Both counters expire independently, including waves run before the first
/// reported reset. A search exceeding the state budget returns an error
/// instead of silently substituting an approximate schedule.
pub fn plan_drain(req: &DrainRequest) -> Result<DrainPlan> {
    let now = req.now_ms;
    let horizon = req
        .voucher_expires_at_ms
        .unwrap_or_else(|| now.saturating_add(WEEK_MS));
    let deadline = horizon.saturating_sub(req.safety_margin_ms);
    let short_delay = req.five_hour_reset_ms.checked_sub(now).ok_or(InvalidTime)?;
    let long_delay = match req.weekly_reset_ms {
        Some(t) => t.checked_sub(now).ok_or(InvalidTime)?,
        None => WEEK_MS,
    };
    if short_delay > FIVE_HOURS_MS || long_delay > WEEK_MS {
        return Err(InvalidTime);
    }
    let limit = FULL - ticks(req.reserve_floor_pct)?;
    let target = FULL - ticks(req.target_weekly_left_pct)?;
    let mut start = State {
        at: now,
        short: FULL - ticks(req.five_hour_left_pct)?,
        long: FULL - ticks(req.weekly_left_pct)?,
        releases: BTreeMap::new(),
    };
    if short_delay == 0 {
        start.short = 0;
    }
    if long_delay == 0 {
        start.long = 0;
    }
    start.release(short_delay, deadline, start.short, 0);
    start.release(long_delay, deadline, 0, start.long);
    let mut choices = Vec::new();
    for w in &req.candidate_wave_sizes {
        let short = ticks(w.five_hour_cost_pct)?;
        let long = ticks(w.weekly_cost_pct)?;
        if w.units == 0 || (short == 0 && long == 0) {
            return Err(InvalidCost);
        }
        choices.push((short, long, u64::from(w.units)));
    }

    let mut best = (
        target.saturating_sub(start.long),
        std::cmp::Reverse(0u64),
        now,
    );
    let mut final_long = start.long;
    let mut winner = Path::default();
    let mut bases = vec![now];
    bases.extend(start.releases.keys().copied());
    let mut pending = BTreeMap::new();
    if now < deadline && start.long < target {
        pending.insert(start, winner);
    }
    // Backpointers avoid copying entire schedules at each transition.
    let mut nodes = Vec::new();
    const MAX_STATES: usize = 250_000;
    let mut visited = 0;
    while let Some((state, path)) = pending.pop_first() {
        visited += 1;
        if visited > MAX_STATES {
            return Err(SearchLimit);
        }
        let score = (
            target.saturating_sub(state.long),
            std::cmp::Reverse(path.work),
            state.at,
        );
        if score < best {
            best = score;
            winner = path;
            final_long = state.long;
        }
        for (index, &(short, long, units)) in choices.iter().enumerate() {
            if state.short + short > limit || state.long + long > FULL {
                continue;
            }
            let mut next = state.clone();
            next.short += short;
            next.long += long;
            next.release(FIVE_HOURS_MS, deadline, short, 0);
            next.release(WEEK_MS, deadline, 0, long);
            let work = path.work + units;
            let slot = pending.entry(next).or_default();
            if work > slot.work {
                if nodes.len() >= MAX_STATES {
                    return Err(SearchLimit);
                }
                *slot = Path {
                    work,
                    tail: Some(nodes.len()),
                };
                nodes.push((path.tail, state.at, index));
            }
        }
        let mut next = state;
        let release = next.releases.keys().next().copied();
        let boundary = next_suffix_start(&bases, next.at, deadline);
        if let Some(at) = release.into_iter().chain(boundary).min() {
            let (short, long) = next.releases.remove(&at).unwrap_or_default();
            next.at = at;
            next.short -= short;
            next.long -= long;
            let slot = pending.entry(next).or_default();
            if path.work >= slot.work {
                *slot = path;
            }
        }
    }
    let mut windows: Vec<Window> = Vec::new();
    let mut cursor = winner.tail;
    while let Some(id) = cursor {
        let (prev, at, index) = nodes[id];
        if windows.last().is_none_or(|w| w.at_ms != at) {
            windows.push(Window {
                at_ms: at,
                wave_indices: Vec::new(),
            });
        }
        windows.last_mut().unwrap().wave_indices.push(index);
        cursor = prev;
    }
    windows.reverse();
    for window in &mut windows {
        window.wave_indices.reverse();
    }
    let feasible = best.0 == 0 && now < deadline;
    Ok(DrainPlan {
        waves_by_window: windows,
        useful_units: winner.work,
        projected_final_weekly_left_pct: pct(FULL - final_long),
        trigger_reset_alert_at_ms: (feasible && req.voucher_expires_at_ms.is_some())
            .then_some(best.2),
        feasible,
        shortfall_pct: pct(best.0),
    })
}

/// Providers have separate budgets and can run concurrently.
pub fn plan_providers(
    requests: &BTreeMap<String, DrainRequest>,
) -> Result<BTreeMap<String, DrainPlan>> {
    requests
        .iter()
        .map(|(name, req)| Ok((name.clone(), plan_drain(req)?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    const H: u64 = HOUR_MS;
    fn sample(hour: u64, left: f64) -> BurnSample {
        BurnSample {
            timestamp_ms: hour * H,
            five_hour_left_pct: left,
            weekly_left_pct: left,
            wave_cost_units: 2.0,
        }
    }
    fn wave(units: u32, short: f64, long: f64) -> Wave {
        Wave {
            units,
            five_hour_cost_pct: short,
            weekly_cost_pct: long,
        }
    }
    fn request() -> DrainRequest {
        DrainRequest {
            now_ms: H,
            five_hour_left_pct: 100.,
            five_hour_reset_ms: 6 * H,
            weekly_left_pct: 60.,
            weekly_reset_ms: None,
            target_weekly_left_pct: 40.,
            voucher_expires_at_ms: Some(6 * H + 100),
            safety_margin_ms: 100,
            reserve_floor_pct: 10.,
            candidate_wave_sizes: vec![wave(5, 45., 10.)],
        }
    }

    #[test]
    fn rates_have_distinct_denominators() {
        let mut b = sample(2, 80.);
        b.weekly_left_pct = 94.;
        let f = forecast(&[sample(0, 100.), b]).unwrap();
        assert_eq!(
            f.five_hour,
            Rate {
                pct_per_wave: 20.,
                pct_per_unit: 10.,
                pct_per_hour: 10.
            }
        );
        assert_eq!(f.weekly.pct_per_hour, 3.);
    }
    #[test]
    fn flat_history() {
        let f = forecast(&[sample(0, 80.), sample(1, 80.)]).unwrap();
        assert_eq!(f.weekly.pct_per_wave, 0.);
        assert_eq!(f.five_hour.pct_per_hour, 0.);
    }
    #[test]
    fn resets_are_independent() {
        let mut b = sample(1, 100.);
        b.weekly_left_pct = 78.;
        let f = forecast(&[sample(0, 80.), b, sample(2, 76.)]).unwrap();
        assert_eq!(f.five_hour.pct_per_wave, 24.);
        assert_eq!(f.weekly.pct_per_wave, 2.);
    }
    #[test]
    fn trimmed_spike() {
        let mut s: Vec<_> = (0..10).map(|i| sample(i, 100. - i as f64)).collect();
        s.push(sample(10, 1.));
        assert_eq!(forecast(&s).unwrap().weekly.pct_per_wave, 1.);
    }
    #[test]
    fn ewma_favors_recent_burn() {
        assert_eq!(robust(vec![1., 2., 3.]), 2.109375);
    }
    #[test]
    fn strict_order() {
        for t in [0, 1] {
            assert_eq!(
                forecast(&[sample(1, 90.), sample(t, 80.)]),
                Err(InvalidTime)
            );
        }
    }
    #[test]
    fn no_observations() {
        assert_eq!(forecast(&[]), Err(InsufficientHistory));
        assert_eq!(
            forecast(&[sample(1, 1.), sample(2, 2.)]),
            Err(InsufficientHistory)
        );
    }
    #[test]
    fn invalid_readings() {
        for x in [f64::NAN, f64::INFINITY, -1., 101.] {
            assert_eq!(
                forecast(&[sample(0, x), sample(1, 0.)]),
                Err(InvalidPercentage)
            );
        }
    }
    #[test]
    fn invalid_units() {
        for x in [0., -1., f64::NAN, f64::INFINITY] {
            let mut s = sample(1, 90.);
            s.wave_cost_units = x;
            assert_eq!(forecast(&[sample(0, 100.), s]), Err(InvalidCost));
        }
    }
    #[test]
    fn exact_conformal_rank() {
        assert_eq!(
            conformal(10., &[-8., 1., -3., 2.], 0.5).unwrap(),
            Interval {
                lower_pct: 7.,
                upper_pct: 13.
            }
        );
    }
    #[test]
    fn small_sample_support() {
        assert_eq!(
            conformal(2., &[1.], 0.05).unwrap(),
            Interval {
                lower_pct: 0.,
                upper_pct: 100.
            }
        );
    }
    #[test]
    fn bad_calibration() {
        for a in [0., 1., f64::NAN, -0.1] {
            assert!(conformal(1., &[1.], a).is_err());
        }
        assert!(conformal(1., &[], 0.1).is_err());
        assert!(conformal(1., &[f64::NAN], 0.1).is_err());
    }
    #[test]
    fn skewed_holdout_coverage() {
        let mut seed = 42u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((seed >> 32) as f64 + 1.) / 4294967296.;
            u.powf(-0.8).min(100.)
        };
        let calibration: Vec<_> = (0..999).map(|_| draw() - 2.).collect();
        let interval = conformal(2., &calibration, 0.1).unwrap();
        let covered = (0..500)
            .filter(|_| (interval.lower_pct..=interval.upper_pct).contains(&draw()))
            .count();
        assert!((425..=475).contains(&covered), "{covered}");
    }
    #[test]
    fn one_window_exact_floor() {
        let p = plan_drain(&request()).unwrap();
        assert!(p.feasible);
        assert_eq!(p.useful_units, 10);
        assert_eq!(p.projected_final_weekly_left_pct, 40.);
        assert_eq!(
            p.to_json()["waves_by_window"][0]["wave_indices"],
            json!([0, 0])
        );
    }
    #[test]
    fn three_consecutive_windows() {
        let mut r = request();
        r.voucher_expires_at_ms = Some(16 * H + 100);
        r.target_weekly_left_pct = 0.;
        let p = plan_drain(&r).unwrap();
        assert_eq!(
            p.waves_by_window
                .iter()
                .map(|w| w.at_ms)
                .collect::<Vec<_>>(),
            [H, 6 * H, 11 * H]
        );
        assert_eq!(p.trigger_reset_alert_at_ms, Some(11 * H));
        assert_eq!(p.useful_units, 30);
        assert_eq!(p.projected_final_weekly_left_pct, 0.);
    }
    #[test]
    fn initial_release_does_not_clear_new_charges() {
        let mut r = request();
        r.five_hour_left_pct = 55.;
        r.five_hour_reset_ms = 2 * H;
        r.target_weekly_left_pct = 30.;
        let p = plan_drain(&r).unwrap();
        assert_eq!(p.useful_units, 10);
        assert!(!p.feasible);
        assert_eq!(p.shortfall_pct, 10.);
    }
    #[test]
    fn strict_safety_cutoff() {
        let mut r = request();
        r.five_hour_left_pct = 10.;
        let p = plan_drain(&r).unwrap();
        assert_eq!(p.shortfall_pct, 20.);
        assert!(!p.feasible);
        assert_eq!(p.trigger_reset_alert_at_ms, None);
        r.safety_margin_ms -= 1;
        assert_eq!(
            plan_drain(&r).unwrap().trigger_reset_alert_at_ms,
            Some(6 * H)
        );
    }
    #[test]
    fn already_below_target() {
        let mut r = request();
        r.weekly_left_pct = 39.;
        let p = plan_drain(&r).unwrap();
        assert!(p.waves_by_window.is_empty());
        assert_eq!(p.trigger_reset_alert_at_ms, Some(H));
    }
    #[test]
    fn expired_voucher() {
        let mut r = request();
        r.voucher_expires_at_ms = Some(0);
        let p = plan_drain(&r).unwrap();
        assert!(!p.feasible);
        assert_eq!(p.shortfall_pct, 20.);
    }
    #[test]
    fn knapsack_beats_largest_first() {
        let mut r = request();
        r.candidate_wave_sizes.push(wave(9, 60., 20.));
        assert_eq!(plan_drain(&r).unwrap().useful_units, 10);
    }
    #[test]
    fn target_precedes_work() {
        let mut r = request();
        r.candidate_wave_sizes.push(wave(99, 90., 1.));
        assert_eq!(plan_drain(&r).unwrap().useful_units, 10);
    }
    #[test]
    fn decimal_floor() {
        let mut r = request();
        r.five_hour_left_pct = 10.3;
        r.candidate_wave_sizes = vec![wave(1, 0.1, 0.1)];
        assert_eq!(plan_drain(&r).unwrap().shortfall_pct, 19.7);
    }
    #[test]
    fn weekly_cap() {
        let mut r = request();
        r.candidate_wave_sizes = vec![wave(1, 1., 31.)];
        assert_eq!(plan_drain(&r).unwrap().useful_units, 1);
    }
    #[test]
    fn weekly_expiration() {
        let mut r = request();
        r.weekly_reset_ms = Some(2 * H);
        r.candidate_wave_sizes = vec![wave(1, 1., 50.)];
        let p = plan_drain(&r).unwrap();
        assert_eq!(p.useful_units, 2);
        assert_eq!(p.trigger_reset_alert_at_ms, Some(2 * H));
    }
    #[test]
    fn wave_itself_expires_after_week() {
        let mut r = request();
        r.voucher_expires_at_ms = Some(H + WEEK_MS + 101);
        r.candidate_wave_sizes = vec![wave(1, 90., 60.)];
        let p = plan_drain(&r).unwrap();
        assert_eq!(p.useful_units, 2);
        assert_eq!(p.projected_final_weekly_left_pct, 40.);
    }
    #[test]
    fn final_week_start_is_inclusive() {
        assert_eq!(next_suffix_start(&[H], H, H + WEEK_MS + 1), Some(H + 1));
        assert_eq!(next_suffix_start(&[H], H + 1, H + WEEK_MS + 1), None);
        assert_eq!(
            next_suffix_start(&[H], H + 1, H + 170 * H + 1),
            Some(3 * H + 1)
        );
    }
    #[test]
    fn no_voucher() {
        let mut r = request();
        r.voucher_expires_at_ms = None;
        let p = plan_drain(&r).unwrap();
        assert!(p.feasible);
        assert_eq!(p.trigger_reset_alert_at_ms, None);
    }
    #[test]
    fn reject_invalid_candidates_and_times() {
        let mut r = request();
        for x in [f64::NAN, -0.1, 101., 0.00001, 0.] {
            r.candidate_wave_sizes = vec![wave(1, x, 0.)];
            assert!(plan_drain(&r).is_err());
        }
        r.five_hour_reset_ms = 0;
        assert_eq!(plan_drain(&r), Err(InvalidTime));
    }
    #[test]
    fn independent_providers() {
        let mut r = request();
        r.candidate_wave_sizes.clear();
        let plans =
            plan_providers(&BTreeMap::from([("a".into(), request()), ("b".into(), r)])).unwrap();
        assert!(plans["a"].feasible);
        assert!(!plans["b"].feasible);
    }
}
