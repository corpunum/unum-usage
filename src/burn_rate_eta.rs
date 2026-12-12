//! Deterministic forecasts from paired measurements of the same token stream.
//! Times are milliseconds, rates are tokens per second. No clock or I/O.
//! Holt drives cliff selection and utilization. EWMA is a separate baseline.

pub use crate::quota_forecast::{FIVE_HOURS_MS, HOUR_MS, WEEK_MS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BurnEtaError {
    InvalidConfig,
    InvalidCapacity,
    InvalidRemaining,
    NonMonotonicTimestamp,
    InsufficientHistory,
    Overflow,
}
use BurnEtaError::*;
type Result<T> = std::result::Result<T, BurnEtaError>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuotaWindowState {
    pub capacity_tokens: f64,
    pub remaining_tokens: f64,
    pub reset_at_ms: u64,
}

impl QuotaWindowState {
    pub fn validate(self) -> Result<()> {
        if !self.capacity_tokens.is_finite() || self.capacity_tokens <= 0.0 {
            return Err(InvalidCapacity);
        }
        if !(0.0..=self.capacity_tokens).contains(&self.remaining_tokens) {
            return Err(InvalidRemaining);
        }
        Ok(())
    }

    fn rolled(self, prev: Self) -> bool {
        self.reset_at_ms > prev.reset_at_ms || self.remaining_tokens > prev.remaining_tokens
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnObservation {
    pub ts_ms: u64,
    pub five_hour_remaining_tokens: f64,
    pub weekly_remaining_tokens: f64,
    pub five_hour_reset_at_ms: u64,
    pub weekly_reset_at_ms: u64,
}

impl BurnObservation {
    fn windows(self, short: f64, long: f64) -> Result<[QuotaWindowState; 2]> {
        let five = QuotaWindowState {
            capacity_tokens: short,
            remaining_tokens: self.five_hour_remaining_tokens,
            reset_at_ms: self.five_hour_reset_at_ms,
        };
        let week = QuotaWindowState {
            capacity_tokens: long,
            remaining_tokens: self.weekly_remaining_tokens,
            reset_at_ms: self.weekly_reset_at_ms,
        };
        five.validate()?;
        week.validate()?;
        Ok([five, week])
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForecasterConfig {
    pub ewma_half_life_ms: f64,
    pub holt_alpha: f64,
    pub holt_beta: f64,
    pub trend_damping_phi: f64,
    pub step_ms: f64,
    pub burst_z_threshold: f64,
    pub elevated_z_threshold: f64,
    pub idle_gap_ms: u64,
    /// Lower edge of the preferred end utilization band, in percent (upper edge 100).
    pub target_utilization_pct: f64,
    pub waste_weight: f64,
    pub early_cliff_weight: f64,
}

impl Default for ForecasterConfig {
    fn default() -> Self {
        Self {
            ewma_half_life_ms: HOUR_MS as f64 / 4.0,
            holt_alpha: 0.5,
            holt_beta: 0.25,
            trend_damping_phi: 0.95,
            step_ms: 60_000.0,
            burst_z_threshold: 3.0,
            elevated_z_threshold: 1.5,
            idle_gap_ms: HOUR_MS / 2,
            target_utilization_pct: 95.0,
            waste_weight: 1.0,
            early_cliff_weight: 1.0,
        }
    }
}

impl ForecasterConfig {
    pub fn validate(self) -> Result<()> {
        let positive = [
            self.ewma_half_life_ms,
            self.holt_alpha,
            self.holt_beta,
            self.trend_damping_phi,
            self.step_ms,
            self.burst_z_threshold,
            self.elevated_z_threshold,
            self.target_utilization_pct,
            self.waste_weight,
            self.early_cliff_weight,
        ];
        if positive.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || self.holt_alpha > 1.0
            || self.holt_beta > 1.0
            || self.trend_damping_phi > 1.0
            || self.target_utilization_pct > 100.0
            || self.elevated_z_threshold >= self.burst_z_threshold
            || self.idle_gap_ms == 0
        {
            return Err(InvalidConfig);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingCliff {
    FiveHour,
    Weekly,
    NeitherSafe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnomalyTier {
    Normal,
    Elevated,
    BurstAnomaly,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowEfficiency {
    pub current_utilization_pct: f64,
    pub projected_end_utilization_pct: f64,
    pub wasted_headroom_pct: f64,
    pub early_cliff_fraction: f64,
    pub efficiency_score: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowForecast {
    pub state: QuotaWindowState,
    /// Durations round up to the first whole millisecond at or after exhaustion.
    pub ewma_eta_ms: Option<u64>,
    pub holt_eta_ms: Option<u64>,
    /// Absolute Holt projection ignoring future replenishments, if representable.
    pub cliff_at_ms: Option<u64>,
    pub exhausts_before_reset: bool,
    pub efficiency: WindowEfficiency,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnEtaForecast {
    pub five_hour: WindowForecast,
    pub weekly: WindowForecast,
    pub five_hour_rollovers: usize,
    pub weekly_rollovers: usize,
    pub instantaneous_rate_tps: f64,
    pub ewma_rate_tps: f64,
    pub holt_level_tps: f64,
    pub holt_trend_tps_per_step: f64,
    pub burst_z_score: f64,
    pub anomaly_tier: AnomalyTier,
    pub is_burst_anomaly: bool,
    pub binding_window: BindingCliff,
    pub time_to_binding_cliff_ms: Option<u64>,
    /// Arithmetic mean of the two window scores.
    pub combined_efficiency_score: f64,
}

#[derive(Default)]
struct Baseline {
    count: usize,
    mean: f64,
    m2: f64,
}

impl Baseline {
    // Score before inserting this sample. Use population variance.
    fn observe(&mut self, rate: f64) -> Result<f64> {
        let delta = rate - self.mean;
        let z = if self.count == 0 || delta == 0.0 {
            0.0
        } else if self.m2 <= 0.0 {
            f64::MAX.copysign(delta)
        } else {
            (delta / (self.m2 / self.count as f64).sqrt()).clamp(-f64::MAX, f64::MAX)
        };
        self.count += 1;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (rate - self.mean);
        if !self.m2.is_finite() {
            return Err(Overflow);
        }
        Ok(z)
    }
}

#[derive(Clone, Copy)]
struct Holt {
    level: f64,
    trend: f64,
    phi: f64,
    step: f64,
}

impl Holt {
    // Continuous extension of phi + phi^2 + ... + phi^x.
    fn damping(self, x: f64) -> f64 {
        if self.phi == 1.0 {
            x
        } else {
            -self.phi * (self.phi.ln() * x).exp_m1() / (1.0 - self.phi)
        }
    }

    fn update(&mut self, rate: f64, dt: f64, cfg: ForecasterConfig) -> Result<()> {
        let x = dt / self.step;
        if !x.is_finite() || x == 0.0 {
            return Err(Overflow);
        }
        let predicted = (self.level + self.trend * self.damping(x)).max(0.0);
        let next = predicted + cfg.holt_alpha * (rate - predicted);
        let slope = (next - self.level) / x;
        let carried = self.trend * self.phi.powf(x);
        self.trend = carried + cfg.holt_beta * (slope - carried);
        self.level = next;
        if !next.is_finite() || !self.trend.is_finite() {
            return Err(Overflow);
        }
        Ok(())
    }

    // First zero of a declining forecast. Integrating past it adds no tokens.
    fn stop_ms(self) -> f64 {
        if self.trend >= 0.0 {
            return f64::INFINITY;
        }
        let x = self.level / -self.trend;
        if self.phi == 1.0 {
            return x * self.step;
        }
        let ratio = x * (1.0 - self.phi) / self.phi;
        if ratio >= 1.0 {
            f64::INFINITY
        } else {
            (-ratio).ln_1p() / self.phi.ln() * self.step
        }
    }

    fn burn(self, ms: f64) -> f64 {
        let t = ms.min(self.stop_ms());
        if t == 0.0 || self.trend == 0.0 {
            return self.level * (t / 1000.0);
        }
        let x = t / self.step;
        if self.phi == 1.0 {
            return (self.level + self.trend * (0.5 * x)) * (t / 1000.0);
        }
        // Integral of 1-exp(-y), divided by y. Avoid cancellation near phi=1.
        let y = -self.phi.ln() * x;
        let amplitude = self.trend * self.phi / (1.0 - self.phi);
        if y < 0.001 {
            let avg = y * (0.5 + y * (-1.0 / 6.0 + y * (1.0 / 24.0 - y / 120.0)));
            (self.level + amplitude * avg) * (t / 1000.0)
        } else {
            let transient = self.step / -self.phi.ln() * -(-y).exp_m1();
            ((self.level + amplitude) * t - amplitude * transient) / 1000.0
        }
    }

    fn eta(self, tokens: f64) -> Option<f64> {
        if tokens == 0.0 || self.trend == 0.0 {
            return constant_eta(tokens, self.level);
        }
        if self.phi == 1.0 {
            // Rationalized smaller root avoids subtracting nearly equal rates.
            let disc = self.level * self.level + 2.0 * self.trend * (1000.0 / self.step) * tokens;
            if disc < 0.0 {
                return None;
            }
            return Some(2000.0 * tokens / (self.level + disc.sqrt()));
        }
        // If the limiting rate is exactly zero, total burn approaches a
        // finite bound without reaching it. Bisection alone can mistake
        // floating-point saturation of exp for a finite exhaustion time.
        if self.level + self.trend * self.phi / (1.0 - self.phi) == 0.0 {
            let limit = self.level * (self.step / 1000.0) / -self.phi.ln();
            if tokens >= limit {
                return None;
            }
        }
        let mut lo = 0.0;
        let mut hi = self.stop_ms().min(u64::MAX as f64);
        if self.burn(hi) < tokens {
            return None;
        }
        // Stop at adjacent representable floats, keeping hi on the exhausted side.
        for _ in 0..128 {
            let mid = lo + (hi - lo) * 0.5;
            if mid == lo || mid == hi {
                break;
            }
            if self.burn(mid) >= tokens {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Some(hi)
    }
}

fn constant_eta(tokens: f64, rate: f64) -> Option<f64> {
    if tokens == 0.0 {
        Some(0.0)
    } else if rate > 0.0 {
        let scaled = tokens * 1000.0;
        Some(if scaled.is_finite() {
            scaled / rate
        } else {
            tokens / rate * 1000.0
        })
    } else {
        None
    }
}

fn millis(eta: Option<f64>) -> Option<u64> {
    eta.filter(|&t| t < u64::MAX as f64)
        .map(|t| t.ceil() as u64)
}

fn project(
    state: QuotaWindowState,
    now: u64,
    ewma: f64,
    holt: Holt,
    cfg: ForecasterConfig,
) -> Result<(WindowForecast, Option<f64>)> {
    let remaining = state.remaining_tokens;
    let horizon = state.reset_at_ms.saturating_sub(now) as f64;
    let eta = holt.eta(remaining);
    let holt_eta_ms = millis(eta);
    let early = eta.filter(|&t| t < horizon);
    let early_cliff_fraction = early.map_or(0.0, |t| (horizon - t) / horizon);
    let used = state.capacity_tokens - remaining;
    let burn = holt.burn(horizon);
    if !burn.is_finite() || eta.is_some_and(f64::is_nan) {
        return Err(Overflow);
    }
    let waste = (remaining - burn).max(0.0) / state.capacity_tokens;
    // A continuous extra penalty below the preferred band.
    let below = (cfg.target_utilization_pct / 100.0 - (1.0 - waste)).max(0.0);
    let penalty =
        cfg.waste_weight * (waste + below * below) + cfg.early_cliff_weight * early_cliff_fraction;
    let efficiency = WindowEfficiency {
        current_utilization_pct: used / state.capacity_tokens * 100.0,
        projected_end_utilization_pct: (1.0 - waste) * 100.0,
        wasted_headroom_pct: waste * 100.0,
        early_cliff_fraction,
        efficiency_score: (1.0 - penalty).clamp(0.0, 1.0),
    };
    Ok((
        WindowForecast {
            state,
            ewma_eta_ms: millis(constant_eta(remaining, ewma)),
            holt_eta_ms,
            cliff_at_ms: holt_eta_ms.and_then(|t| now.checked_add(t)),
            exhausts_before_reset: early.is_some(),
            efficiency,
        },
        early,
    ))
}

/// Replay paired observations in timestamp order, using constant capacities.
/// A single reset is bridged by the uninterrupted counter. If both reset,
/// the larger observed spend since replenishment is a lower bound on burn.
/// Otherwise use the larger counter delta to tolerate a depleted counter.
/// Reset timestamps at or before the last sample leave no future horizon.
/// Cliff comparisons use unrounded durations, with five hours winning ties.
pub fn forecast(
    history: &[BurnObservation],
    five_hour_capacity_tokens: f64,
    weekly_capacity_tokens: f64,
    config: ForecasterConfig,
) -> Result<BurnEtaForecast> {
    config.validate()?;
    let (first, rest) = history.split_first().ok_or(InsufficientHistory)?;
    let mut prev = first.windows(five_hour_capacity_tokens, weekly_capacity_tokens)?;
    if rest.is_empty() {
        return Err(InsufficientHistory);
    }
    let mut now = first.ts_ms;
    let mut five_hour_rollovers = 0;
    let mut weekly_rollovers = 0;
    let mut baseline = Baseline::default();
    let mut holt = Holt {
        level: 0.0,
        trend: 0.0,
        phi: config.trend_damping_phi,
        step: config.step_ms,
    };
    let (mut rate, mut ewma, mut z) = (0.0, 0.0, 0.0);
    for obs in rest {
        if obs.ts_ms <= now {
            return Err(NonMonotonicTimestamp);
        }
        let dt_ms = obs.ts_ms - now;
        let dt = dt_ms as f64;
        let curr = obs.windows(five_hour_capacity_tokens, weekly_capacity_tokens)?;
        let five = curr[0].rolled(prev[0]);
        let week = curr[1].rolled(prev[1]);
        five_hour_rollovers += usize::from(five);
        weekly_rollovers += usize::from(week);
        let short = prev[0].remaining_tokens - curr[0].remaining_tokens;
        let long = prev[1].remaining_tokens - curr[1].remaining_tokens;
        let tokens = match (five, week) {
            (false, false) => short.max(long),
            (false, true) => short,
            (true, false) => long,
            (true, true) => (five_hour_capacity_tokens - curr[0].remaining_tokens)
                .max(weekly_capacity_tokens - curr[1].remaining_tokens),
        };
        rate = tokens / (dt / 1000.0);
        if !rate.is_finite() {
            return Err(Overflow);
        }
        if baseline.count == 0 {
            ewma = rate;
            holt.level = rate;
        } else {
            let exponent = -dt / config.ewma_half_life_ms;
            // Equivalent EWMA forms preserve both tiny updates and long idle tails.
            if dt_ms > config.idle_gap_ms && rate <= ewma {
                ewma = rate + exponent.exp() * (ewma - rate);
            } else {
                ewma += -exponent.exp_m1() * (rate - ewma);
            }
            holt.update(rate, dt, config)?;
        }
        z = baseline.observe(rate)?;
        prev = curr;
        now = obs.ts_ms;
    }
    let anomaly_tier = if z >= config.burst_z_threshold {
        AnomalyTier::BurstAnomaly
    } else if z >= config.elevated_z_threshold {
        AnomalyTier::Elevated
    } else {
        AnomalyTier::Normal
    };
    let (five_hour, short) = project(prev[0], now, ewma, holt, config)?;
    let (weekly, long) = project(prev[1], now, ewma, holt, config)?;
    let (binding_window, time_to_binding_cliff_ms) = match (short, long) {
        (None, None) => (BindingCliff::NeitherSafe, None),
        (Some(a), Some(b)) if b < a => (BindingCliff::Weekly, weekly.holt_eta_ms),
        (Some(_), _) => (BindingCliff::FiveHour, five_hour.holt_eta_ms),
        (None, Some(_)) => (BindingCliff::Weekly, weekly.holt_eta_ms),
    };
    Ok(BurnEtaForecast {
        five_hour,
        weekly,
        five_hour_rollovers,
        weekly_rollovers,
        instantaneous_rate_tps: rate,
        ewma_rate_tps: ewma,
        holt_level_tps: holt.level,
        holt_trend_tps_per_step: holt.trend,
        burst_z_score: z,
        anomaly_tier,
        is_burst_anomaly: anomaly_tier == AnomalyTier::BurstAnomaly,
        binding_window,
        time_to_binding_cliff_ms,
        combined_efficiency_score: (five_hour.efficiency.efficiency_score
            + weekly.efficiency.efficiency_score)
            / 2.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(ts_ms: u64, short: f64, long: f64) -> BurnObservation {
        BurnObservation {
            ts_ms,
            five_hour_remaining_tokens: short,
            weekly_remaining_tokens: long,
            five_hour_reset_at_ms: FIVE_HOURS_MS,
            weekly_reset_at_ms: WEEK_MS,
        }
    }

    fn run(history: &[BurnObservation]) -> BurnEtaForecast {
        forecast(history, 1000.0, 5000.0, ForecasterConfig::default()).unwrap()
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-8, "{a} vs {b}");
    }

    #[test]
    fn steady_irregular_samples_hit_reset_exactly() {
        let series = [0, 500, 3000, 7500].map(|t| BurnObservation {
            five_hour_reset_at_ms: 100_000,
            weekly_reset_at_ms: 500_000,
            ..obs(t, 1000.0 - t as f64 / 100.0, 5000.0 - t as f64 / 100.0)
        });
        let f = run(&series);
        assert_eq!(
            (f.ewma_rate_tps, f.holt_level_tps, f.holt_trend_tps_per_step),
            (10.0, 10.0, 0.0)
        );
        assert_eq!(f.burst_z_score, 0.0);
        assert_eq!(f.anomaly_tier, AnomalyTier::Normal);
        for (window, eta) in [(f.five_hour, 92_500), (f.weekly, 492_500)] {
            assert_eq!(window.ewma_eta_ms, Some(eta));
            assert_eq!(window.holt_eta_ms, Some(eta));
            assert_eq!(window.cliff_at_ms, Some(window.state.reset_at_ms));
            assert!(!window.exhausts_before_reset);
            assert_eq!(window.efficiency.projected_end_utilization_pct, 100.0);
            assert_eq!(window.efficiency.efficiency_score, 1.0);
        }
        assert_eq!(f.combined_efficiency_score, 1.0);
        assert_eq!(f.binding_window, BindingCliff::NeitherSafe);
        assert_eq!(f.time_to_binding_cliff_ms, None);
    }

    #[test]
    fn efficiency_penalizes_both_sides() {
        let f = run(&[0, 1000].map(|t| BurnObservation {
            five_hour_reset_at_ms: 51_000,
            weekly_reset_at_ms: 999_000,
            ..obs(t, 1000.0 - t as f64 / 100.0, 5000.0 - t as f64 / 100.0)
        }));
        let short = f.five_hour.efficiency;
        close(short.current_utilization_pct, 1.0);
        close(short.projected_end_utilization_pct, 51.0);
        close(short.wasted_headroom_pct, 49.0);
        assert_eq!(short.early_cliff_fraction, 0.0);
        assert!((0.0..1.0).contains(&short.efficiency_score));
        let long = f.weekly.efficiency;
        close(long.early_cliff_fraction, 0.5);
        assert_eq!(long.wasted_headroom_pct, 0.0);
        close(long.efficiency_score, 0.5);
        assert_eq!(f.binding_window, BindingCliff::Weekly);
    }

    #[test]
    fn burst_is_finite_and_replay_is_identical() {
        let history = [0, 10, 20, 30, 230].map(|n| {
            obs(
                if n == 230 { 4000 } else { n * 100 },
                1000.0 - n as f64,
                5000.0 - n as f64,
            )
        });
        let f = run(&history);
        assert!(f.is_burst_anomaly);
        assert_eq!(f.anomaly_tier, AnomalyTier::BurstAnomaly);
        assert_eq!(f.burst_z_score, f64::MAX);
        assert!(f.holt_trend_tps_per_step > 0.0);
        assert!(f.five_hour.holt_eta_ms.unwrap() < f.five_hour.ewma_eta_ms.unwrap());
        let again = run(&history);
        assert_eq!(f, again);
        assert_eq!(f.ewma_rate_tps.to_bits(), again.ewma_rate_tps.to_bits());
        assert_eq!(
            f.holt_trend_tps_per_step.to_bits(),
            again.holt_trend_tps_per_step.to_bits()
        );
    }

    #[test]
    fn elevated_uses_only_prior_population() {
        let f = run(&[
            obs(0, 100.0, 100.0),
            obs(1000, 92.0, 92.0),
            obs(2000, 80.0, 80.0),
            obs(3000, 66.0, 66.0),
        ]);
        assert_eq!(f.burst_z_score, 2.0);
        assert_eq!(f.anomaly_tier, AnomalyTier::Elevated);
        assert!(!f.is_burst_anomaly);
    }

    #[test]
    fn idle_decay_and_no_activity() {
        let history = [
            obs(0, 1000.0, 5000.0),
            obs(1000, 990.0, 4990.0),
            obs(HOUR_MS + 1000, 990.0, 4990.0),
        ];
        let f = run(&history);
        close(f.ewma_rate_tps, 10.0 * (-4.0_f64).exp());
        assert!(
            f.five_hour.ewma_eta_ms.unwrap() > run(&history[..2]).five_hour.ewma_eta_ms.unwrap()
        );
        assert!(f.burst_z_score.is_finite());
        let idle = run(&history[1..]);
        assert_eq!(idle.binding_window, BindingCliff::NeitherSafe);
        for w in [idle.five_hour, idle.weekly] {
            assert_eq!(w.holt_eta_ms, None);
            assert_eq!(w.ewma_eta_ms, None);
            assert_eq!(w.cliff_at_ms, None);
        }
    }

    #[test]
    fn short_rollover_bridged_by_week() {
        let f = run(&[
            obs(FIVE_HOURS_MS - 1500, 15.0, 1000.0),
            obs(FIVE_HOURS_MS - 500, 5.0, 990.0),
            BurnObservation {
                five_hour_reset_at_ms: 2 * FIVE_HOURS_MS,
                ..obs(FIVE_HOURS_MS + 500, 995.0, 980.0)
            },
        ]);
        assert_eq!((f.five_hour_rollovers, f.weekly_rollovers), (1, 0));
        assert_eq!(
            (f.instantaneous_rate_tps, f.ewma_rate_tps, f.holt_level_tps),
            (10.0, 10.0, 10.0)
        );
        assert_eq!(f.burst_z_score, 0.0);
        assert_eq!(f.five_hour.holt_eta_ms, Some(99_500));
        close(f.five_hour.efficiency.current_utilization_pct, 0.5);
    }

    #[test]
    fn jump_alone_and_reset_advance_alone_each_segment_epochs() {
        let first = obs(0, 100.0, 50.0);
        let second = obs(1000, 90.0, 4999.0);
        let f = run(&[first, second]);
        assert_eq!((f.weekly_rollovers, f.five_hour_rollovers), (1, 0));
        assert_eq!(f.instantaneous_rate_tps, 10.0);
        assert_eq!(f.weekly.holt_eta_ms, Some(499_900));
        let third = BurnObservation {
            weekly_reset_at_ms: 2 * WEEK_MS,
            ..obs(2000, 80.0, 4500.0)
        };
        let f = run(&[first, second, third]);
        assert_eq!(f.weekly_rollovers, 2);
        assert_eq!(f.instantaneous_rate_tps, 10.0);
        assert_eq!(f.weekly.holt_eta_ms, Some(450_000));
    }

    #[test]
    fn simultaneous_rollover_counts_visible_spend_once() {
        let f = run(&[
            BurnObservation {
                five_hour_reset_at_ms: WEEK_MS,
                ..obs(WEEK_MS - 500, 5.0, 5.0)
            },
            BurnObservation {
                five_hour_reset_at_ms: WEEK_MS + FIVE_HOURS_MS,
                weekly_reset_at_ms: 2 * WEEK_MS,
                ..obs(WEEK_MS + 500, 990.0, 4990.0)
            },
        ]);
        assert_eq!((f.five_hour_rollovers, f.weekly_rollovers), (1, 1));
        assert_eq!(f.instantaneous_rate_tps, 10.0);
    }

    #[test]
    fn earliest_binding_and_empty_counter() {
        for (a, b, expected) in [
            (10.0, 20.0, BindingCliff::FiveHour),
            (20.0, 10.0, BindingCliff::Weekly),
            (10.0, 10.0, BindingCliff::FiveHour),
        ] {
            let f = run(&[obs(0, a + 10.0, b + 10.0), obs(1000, a, b)]);
            assert_eq!(f.binding_window, expected);
            assert_eq!(f.time_to_binding_cliff_ms, Some(1000));
        }
        let f = run(&[obs(0, 0.0, 100.0), obs(1000, 0.0, 100.0)]);
        assert_eq!(f.five_hour.ewma_eta_ms, Some(0));
        assert_eq!(f.five_hour.holt_eta_ms, Some(0));
        assert_eq!(f.time_to_binding_cliff_ms, Some(0));
        assert_eq!(f.five_hour.cliff_at_ms, Some(1000));
        assert_eq!(f.five_hour.efficiency.early_cliff_fraction, 1.0);
    }

    #[test]
    fn quadratic_and_declining_rate_stop() {
        let mut h = Holt {
            level: 10.0,
            trend: 2.0,
            step: 1000.0,
            phi: 1.0,
        };
        assert_eq!(h.eta(24.0), Some(2000.0));
        h.trend = -2.0;
        assert_eq!(h.eta(16.0), Some(2000.0));
        assert_eq!(h.eta(25.0), Some(5000.0));
        assert_eq!(h.burn(9000.0), 25.0);
        assert_eq!(h.eta(26.0), None);
    }

    #[test]
    fn damped_integral_inverse_and_fractional_steps() {
        let mut h = Holt {
            level: 10.0,
            trend: 2.0,
            step: 1000.0,
            phi: 0.5,
        };
        close(h.damping(2.0), 0.75);
        close(h.damping(0.5), 1.0 - 0.5_f64.sqrt());
        let seconds = 2.34567;
        let tokens = 12.0 * seconds - 2.0 * (1.0 - 0.5_f64.powf(seconds)) / 2.0_f64.ln();
        close(h.eta(tokens).unwrap(), 2345.67);
        assert_eq!(millis(h.eta(tokens)), Some(2346));
        h.trend = -20.0;
        close(h.stop_ms(), 1000.0);
        close(h.burn(5000.0), h.burn(1000.0));
        assert_eq!(h.eta(10.0), None);
        h.phi = 1.0 - f64::EPSILON;
        close(h.burn(250.0), 1.875);
    }

    #[test]
    fn asymptotic_burn_never_reaches_limit() {
        let h = Holt {
            level: 1.0,
            trend: -1.0,
            step: 1000.0,
            phi: 0.5,
        };
        let limit = 1.0 / 2.0_f64.ln();
        assert_eq!(h.eta(limit), None);
        close(h.eta(limit / 2.0).unwrap(), 1000.0);
    }

    #[test]
    fn millisecond_boundary_and_submillisecond_cliff() {
        assert_eq!(millis(constant_eta(2007.0, 1000.0)), Some(2007));
        let f = run(&[
            BurnObservation {
                five_hour_reset_at_ms: 1001,
                ..obs(0, 1000.0, 5000.0)
            },
            BurnObservation {
                five_hour_reset_at_ms: 1001,
                ..obs(1000, 0.5, 4000.5)
            },
        ]);
        assert_eq!(f.five_hour.cliff_at_ms, Some(1001));
        assert!(f.five_hour.exhausts_before_reset);
        assert_eq!(f.binding_window, BindingCliff::FiveHour);
    }

    #[test]
    fn invalid_history_and_config_are_rejected() {
        let a = obs(1, 1.0, 1.0);
        let b = obs(2, 0.0, 0.0);
        let cfg = ForecasterConfig::default();
        let check = |samples: &[BurnObservation]| forecast(samples, 1.0, 1.0, cfg);
        assert_eq!(check(&[]), Err(InsufficientHistory));
        assert_eq!(check(&[a]), Err(InsufficientHistory));
        assert_eq!(check(&[a, a]), Err(NonMonotonicTimestamp));
        assert_eq!(check(&[b, a]), Err(NonMonotonicTimestamp));
        for v in [f64::NAN, f64::INFINITY, -1.0, 2.0] {
            assert_eq!(check(&[a, obs(2, v, 0.0)]), Err(InvalidRemaining));
            assert_eq!(check(&[obs(1, 1.0, v), b]), Err(InvalidRemaining));
        }
        for v in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
            assert_eq!(forecast(&[a, b], v, 1.0, cfg), Err(InvalidCapacity));
            assert_eq!(
                ForecasterConfig { step_ms: v, ..cfg }.validate(),
                Err(InvalidConfig)
            );
            assert_eq!(
                ForecasterConfig {
                    ewma_half_life_ms: v,
                    ..cfg
                }
                .validate(),
                Err(InvalidConfig)
            );
        }
        for v in [f64::NAN, f64::INFINITY, -1.0, 0.0, 1.01] {
            for bad in [
                ForecasterConfig {
                    holt_alpha: v,
                    ..cfg
                },
                ForecasterConfig {
                    holt_beta: v,
                    ..cfg
                },
                ForecasterConfig {
                    trend_damping_phi: v,
                    ..cfg
                },
            ] {
                assert_eq!(forecast(&[a, b], 1.0, 1.0, bad), Err(InvalidConfig));
            }
        }
    }
}
