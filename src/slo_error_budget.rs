//! Request-weighted rolling SLOs. Buckets are point observations in
//! (now - window, now]. Partial windows use only observed requests.
//! Decimal inputs use their shortest round-trip spelling so, for example,
//! 0.999 allows exactly one error per thousand. Only display values use
//! floating-point arithmetic. Unrepresentable calculations return Overflow.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SloError {
    InvalidTarget,
    InvalidWindow,
    InvalidThreshold,
    InvalidBucket,
    InvalidFloor,
    Overflow,
}
use SloError::*;
type Result<T> = std::result::Result<T, SloError>;

#[derive(Clone, Copy, Debug)]
struct Ratio(u128, u128);

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Ratio {
    fn decimal(value: f64) -> Result<Self> {
        let s = value.abs().to_string();
        let places = s.split_once('.').map_or(0, |(_, tail)| tail.len());
        let n = s.replace('.', "").parse::<u128>().map_err(|_| Overflow)?;
        let d = 10u128.checked_pow(places as u32).ok_or(Overflow)?;
        Ok(Self::new(n, d))
    }

    fn new(n: u128, d: u128) -> Self {
        let g = gcd(n, d);
        Self(n / g, d / g)
    }

    fn multiply(self, Self(n, d): Self) -> Result<Self> {
        let a = gcd(self.0, d);
        let b = gcd(self.1, n);
        Ok(Self(
            (self.0 / a).checked_mul(n / b).ok_or(Overflow)?,
            (self.1 / b).checked_mul(d / a).ok_or(Overflow)?,
        ))
    }

    fn value(self) -> f64 {
        self.0 as f64 / self.1 as f64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bucket {
    pub timestamp_ms: u64,
    pub total_requests: u64,
    pub bad_requests: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    CriticalPage,
    HighPage,
    Ticket,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gate {
    pub severity: Severity,
    pub long_ms: u64,
    pub short_ms: u64,
    pub threshold: f64,
}

pub const MINUTE_MS: u64 = 60_000;
pub const HOUR_MS: u64 = 60 * MINUTE_MS;
pub const DAY_MS: u64 = 24 * HOUR_MS;
pub const STANDARD_GATES: [Gate; 3] = [
    Gate {
        severity: Severity::CriticalPage,
        long_ms: HOUR_MS,
        short_ms: 5 * MINUTE_MS,
        threshold: 14.4,
    },
    Gate {
        severity: Severity::HighPage,
        long_ms: 6 * HOUR_MS,
        short_ms: 30 * MINUTE_MS,
        threshold: 6.0,
    },
    Gate {
        severity: Severity::Ticket,
        long_ms: 3 * DAY_MS,
        short_ms: 6 * HOUR_MS,
        threshold: 1.0,
    },
];

#[derive(Debug, Clone)]
pub struct Slo {
    allowance: Ratio,
    window_ms: u64,
    gates: Vec<(Gate, Ratio)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Alert {
    pub gate: Gate,
    pub long_burn: f64,
    pub short_burn: f64,
    pub long_exceeded: bool,
    pub short_exceeded: bool,
}

impl Alert {
    pub fn firing(&self) -> bool {
        self.long_exceeded && self.short_exceeded
    }
}

#[derive(Debug, Clone)]
pub struct Snapshot {
    pub timestamp_ms: u64,
    pub total_requests: u128,
    pub bad_requests: u128,
    pub cumulative_burn: f64,
    /// Signed remaining share. Negative values measure overspend.
    pub budget_fraction: f64,
    pub alerts: Vec<Alert>,
}

#[derive(Default, Clone, Copy)]
struct Counts {
    total: u128,
    bad: u128,
}

// Prefix sums let every replay step query arbitrary overlapping windows.
#[derive(Default)]
struct History(Vec<(u64, Counts)>);

impl History {
    fn push(&mut self, bucket: Bucket) -> Result<()> {
        let mut counts = Counts::default();
        if let Some(&(time, previous)) = self.0.last() {
            if time > bucket.timestamp_ms {
                return Err(InvalidBucket);
            }
            counts = previous;
        }
        if bucket.bad_requests > bucket.total_requests {
            return Err(InvalidBucket);
        }
        counts.total += u128::from(bucket.total_requests);
        counts.bad += u128::from(bucket.bad_requests);
        self.0.push((bucket.timestamp_ms, counts));
        Ok(())
    }

    fn window(&self, now: u64, width: u64) -> Counts {
        let Some(&(_, end)) = self.0.last() else {
            return Counts::default();
        };
        let start = self.0.partition_point(|&(time, _)| now - time >= width);
        if start == 0 {
            return end;
        }
        let before = self.0[start - 1].1;
        Counts {
            total: end.total - before.total,
            bad: end.bad - before.bad,
        }
    }
}

fn history(now: u64, buckets: &[Bucket]) -> Result<History> {
    let mut data = History::default();
    for &bucket in buckets {
        if bucket.timestamp_ms > now {
            return Err(InvalidBucket);
        }
        data.push(bucket)?;
    }
    Ok(data)
}

impl Slo {
    pub fn new(target: f64, window_ms: u64, gates: &[Gate]) -> Result<Self> {
        if !(target > 0.0 && target < 1.0) {
            return Err(InvalidTarget);
        }
        if window_ms == 0 {
            return Err(InvalidWindow);
        }
        let Ratio(n, d) = Ratio::decimal(target)?;
        let mut validated = Vec::new();
        for &gate in gates {
            if gate.short_ms == 0 || gate.short_ms > gate.long_ms || gate.long_ms > window_ms {
                return Err(InvalidWindow);
            }
            if !gate.threshold.is_finite() || gate.threshold <= 0.0 {
                return Err(InvalidThreshold);
            }
            validated.push((gate, Ratio::decimal(gate.threshold)?));
        }
        Ok(Self {
            allowance: Ratio(d - n, d),
            window_ms,
            gates: validated,
        })
    }

    fn burn(&self, counts: Counts) -> Result<Ratio> {
        if counts.bad == 0 {
            return Ok(Ratio(0, 1));
        }
        Ratio::new(counts.bad, counts.total).multiply(Ratio(self.allowance.1, self.allowance.0))
    }

    /// Input must be chronological. Equal timestamps are aggregated.
    pub fn evaluate(&self, now: u64, buckets: &[Bucket]) -> Result<Snapshot> {
        self.snapshot(now, &history(now, buckets)?)
    }

    fn snapshot(&self, now: u64, data: &History) -> Result<Snapshot> {
        let counts = data.window(now, self.window_ms);
        let burn = self.burn(counts)?;
        let mut alerts = Vec::new();
        for &(gate, threshold) in &self.gates {
            let exceeds = |rate: Ratio| -> Result<bool> {
                let Ratio(n, d) = rate.multiply(Ratio(threshold.1, threshold.0))?;
                Ok(n >= d)
            };
            let long = self.burn(data.window(now, gate.long_ms))?;
            let short = self.burn(data.window(now, gate.short_ms))?;
            alerts.push(Alert {
                gate,
                long_burn: long.value(),
                short_burn: short.value(),
                long_exceeded: exceeds(long)?,
                short_exceeded: exceeds(short)?,
            });
        }
        let remaining = burn.1.abs_diff(burn.0) as f64 / burn.1 as f64;
        Ok(Snapshot {
            timestamp_ms: now,
            total_requests: counts.total,
            bad_requests: counts.bad,
            cumulative_burn: burn.value(),
            budget_fraction: if burn.0 > burn.1 {
                -remaining
            } else {
                remaining
            },
            alerts,
        })
    }

    /// Linear projection at the observed current-window burn, assuming a
    /// fixed budget and no expiry or replenishment during the projection.
    /// Recovery assumes only good requests are appended before any expire.
    pub fn forecast(
        &self,
        now: u64,
        buckets: &[Bucket],
        current_ms: u64,
        floor: f64,
    ) -> Result<Forecast> {
        if current_ms == 0 || current_ms > self.window_ms {
            return Err(InvalidWindow);
        }
        if !(0.0..1.0).contains(&floor) {
            return Err(InvalidFloor);
        }
        let data = history(now, buckets)?;
        let counts = data.window(now, self.window_ms);
        let spent = self.burn(counts)?;
        let current = self.burn(data.window(now, current_ms))?;
        let exhaustion_ms = if spent.0 >= spent.1 {
            Some(now)
        } else if current.0 == 0 {
            None
        } else {
            let delay = Ratio(spent.1 - spent.0, spent.1)
                .multiply(Ratio(current.1, current.0))?
                .multiply(Ratio(self.window_ms.into(), 1))?;
            let ms = u64::try_from(delay.0.div_ceil(delay.1)).map_err(|_| Overflow)?;
            Some(now.checked_add(ms).ok_or(Overflow)?)
        };
        // bad / ((total + good) * allowance) < 1 - floor
        let Ratio(n, d) = Ratio::decimal(floor)?;
        let limit = self.allowance.multiply(Ratio(d - n, d))?;
        let required = Ratio(counts.bad, 1).multiply(Ratio(limit.1, limit.0))?;
        let good_requests = if counts.bad == 0 {
            0
        } else {
            (required.0 / required.1)
                .checked_add(1)
                .ok_or(Overflow)?
                .saturating_sub(counts.total)
        };
        Ok(Forecast {
            current_burn: current.value(),
            exhaustion_ms,
            good_requests,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Forecast {
    pub current_burn: f64,
    /// First whole millisecond at or beyond exhaustion, or None at zero
    /// burn with budget left. Already exhausted budgets report now.
    pub exhaustion_ms: Option<u64>,
    /// Minimum consecutive successes to get strictly above the floor.
    pub good_requests: u128,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transition {
    pub timestamp_ms: u64,
    pub alert: Alert,
}

impl Slo {
    /// Record every change in either condition, including long-only alerts
    /// suppressed by the short window. Supply zero-count ticks to evaluate
    /// expiry during silence. Each distinct timestamp is evaluated once.
    pub fn replay(&self, buckets: &[Bucket]) -> Result<Vec<Transition>> {
        let mut data = History::default();
        let mut changes = Vec::new();
        let mut previous = vec![(false, false); self.gates.len()];
        for group in buckets.chunk_by(|a, b| a.timestamp_ms == b.timestamp_ms) {
            for &bucket in group {
                data.push(bucket)?;
            }
            let timestamp_ms = group[0].timestamp_ms;
            let snapshot = self.snapshot(timestamp_ms, &data)?;
            for (state, alert) in previous.iter_mut().zip(snapshot.alerts) {
                let next = (alert.long_exceeded, alert.short_exceeded);
                if *state != next {
                    changes.push(Transition {
                        timestamp_ms,
                        alert,
                    });
                    *state = next;
                }
            }
        }
        Ok(changes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Incident {
    HardOutage,
    TwoMinuteSpike,
    ChronicBrownout,
}

/// One thousand requests per minute, with three healthy days of history.
/// The first affected minute ends at incident_start_ms + MINUTE_MS.
/// At 99% the 1.5% brownout burns 1.5x. At 99.9% it burns 15x and pages.
pub fn simulate(incident: Incident) -> Result<Vec<Transition>> {
    let (target, minutes) = match incident {
        Incident::HardOutage => (0.999, 60),
        Incident::TwoMinuteSpike => (0.999, 65),
        Incident::ChronicBrownout => (0.99, 3 * 24 * 60),
    };
    let slo = Slo::new(target, 30 * DAY_MS, &STANDARD_GATES)?;
    let history_minutes = INCIDENT_START_MS / MINUTE_MS;
    let buckets: Vec<_> = (1..=history_minutes + minutes)
        .map(|i| {
            let elapsed = i.saturating_sub(history_minutes);
            let bad_requests = match (elapsed, incident) {
                (0, _) => 0,
                (_, Incident::HardOutage) | (1..=2, Incident::TwoMinuteSpike) => 1000,
                (_, Incident::TwoMinuteSpike) => 0,
                (_, Incident::ChronicBrownout) => 15,
            };
            Bucket {
                timestamp_ms: i * MINUTE_MS,
                total_requests: 1000,
                bad_requests,
            }
        })
        .collect();
    slo.replay(&buckets)
}

pub const INCIDENT_START_MS: u64 = 3 * DAY_MS;

#[cfg(test)]
mod tests {
    use super::*;
    use Severity::*;

    fn bucket(timestamp_ms: u64, total_requests: u64, bad_requests: u64) -> Bucket {
        Bucket {
            timestamp_ms,
            total_requests,
            bad_requests,
        }
    }
    fn standard() -> Slo {
        Slo::new(0.999, 30 * DAY_MS, &STANDARD_GATES).unwrap()
    }
    fn critical(data: &[Bucket]) -> Alert {
        standard().evaluate(HOUR_MS, data).unwrap().alerts[0]
    }

    #[test]
    fn request_weighted_budget() {
        let s = standard()
            .evaluate(2, &[bucket(1, 1, 1), bucket(2, 3999, 0)])
            .unwrap();
        assert_eq!(s.cumulative_burn, 0.25);
        assert_eq!(s.budget_fraction, 0.75);
        assert_eq!(s.alerts[0].short_burn, 0.25);
    }

    #[test]
    fn overspend_is_signed() {
        let s = standard().evaluate(0, &[bucket(0, 1000, 3)]).unwrap();
        assert_eq!(s.budget_fraction, -2.0);
    }

    #[test]
    fn no_traffic() {
        for data in [vec![], vec![bucket(0, 0, 0)]] {
            let s = standard().evaluate(0, &data).unwrap();
            assert_eq!(s.budget_fraction, 1.0);
            assert_eq!(s.cumulative_burn, 0.0);
            assert!(s
                .alerts
                .iter()
                .all(|a| !a.firing() && a.short_burn == 0.0 && a.long_burn == 0.0));
            let f = standard().forecast(0, &data, 1, 0.9).unwrap();
            assert_eq!(f.exhaustion_ms, None);
            assert_eq!(f.good_requests, 0);
        }
    }

    #[test]
    fn rolling_boundaries_exclude_left_endpoint() {
        let now = 30 * DAY_MS;
        let s = standard()
            .evaluate(
                now,
                &[
                    bucket(0, 1, 1),
                    bucket(now - HOUR_MS, 1, 1),
                    bucket(now - 5 * MINUTE_MS, 100, 1),
                    bucket(now, 100, 0),
                ],
            )
            .unwrap();
        assert_eq!((s.total_requests, s.bad_requests), (201, 2));
        assert_eq!(s.alerts[0].long_burn, 5.0);
        assert_eq!(s.alerts[0].short_burn, 0.0);
    }

    #[test]
    fn inclusive_decimal_threshold() {
        let a = critical(&[bucket(HOUR_MS, 10000, 144)]);
        assert_eq!(a.long_burn, 14.4);
        assert!(a.firing());
        assert!(!critical(&[bucket(HOUR_MS, 10000, 143)]).firing());
    }

    #[test]
    fn exact_above_float_precision() {
        let total = 10_000_000_000_000_000_000;
        let bad = 144_000_000_000_000_000;
        assert!(critical(&[bucket(HOUR_MS, total, bad)]).firing());
        assert!(!critical(&[bucket(HOUR_MS, total, bad - 1)]).firing());
    }

    #[test]
    fn short_only_suppressed() {
        let a = critical(&[bucket(1, 999, 0), bucket(HOUR_MS, 1, 1)]);
        assert!(!a.long_exceeded && a.short_exceeded && !a.firing());
    }

    #[test]
    fn long_only_suppressed() {
        let a = critical(&[bucket(1, 100, 100), bucket(HOUR_MS, 1, 0)]);
        assert!(a.long_exceeded && !a.short_exceeded && !a.firing());
    }

    #[test]
    fn exhaustion_timestamp() {
        let now = HOUR_MS;
        let f = standard()
            .forecast(
                now,
                &[bucket(0, 9000, 3), bucket(now, 1000, 2)],
                MINUTE_MS,
                0.0,
            )
            .unwrap();
        assert_eq!(f.current_burn, 2.0);
        assert_eq!(f.exhaustion_ms, Some(now + 30 * DAY_MS / 4));
    }

    #[test]
    fn fractional_ms_rounds_up() {
        let slo = Slo::new(0.9, 10, &[]).unwrap();
        let f = slo.forecast(5, &[bucket(5, 13, 1)], 1, 0.0).unwrap();
        assert_eq!(f.exhaustion_ms, Some(8));
    }

    #[test]
    fn recovered_current_window() {
        let f = standard()
            .forecast(2, &[bucket(0, 2000, 1), bucket(2, 1, 0)], 1, 0.0)
            .unwrap();
        assert_eq!(f.exhaustion_ms, None);
    }

    #[test]
    fn strictly_above_floor_is_minimal() {
        let f = standard()
            .forecast(10, &[bucket(10, 1000, 2)], 1, 0.2)
            .unwrap();
        assert_eq!(f.exhaustion_ms, Some(10));
        assert_eq!(f.good_requests, 1501);
        for (total, remaining) in [(2500, 1), (2501, 0)] {
            assert_eq!(
                standard()
                    .forecast(10, &[bucket(10, total, 2)], 1, 0.2)
                    .unwrap()
                    .good_requests,
                remaining
            );
        }
    }

    #[test]
    fn invalid_targets() {
        for target in [0.0, -0.1, 1.0, 1.1, f64::NAN, f64::INFINITY] {
            assert_eq!(Slo::new(target, 1, &[]).unwrap_err(), InvalidTarget);
        }
    }

    #[test]
    fn invalid_windows_and_thresholds() {
        assert_eq!(Slo::new(0.99, 0, &[]).unwrap_err(), InvalidWindow);
        for short_ms in [0, HOUR_MS + 1] {
            let gate = Gate {
                short_ms,
                ..STANDARD_GATES[0]
            };
            assert_eq!(Slo::new(0.99, DAY_MS, &[gate]).unwrap_err(), InvalidWindow);
        }
        for threshold in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let gate = Gate {
                threshold,
                ..STANDARD_GATES[0]
            };
            assert_eq!(
                Slo::new(0.99, DAY_MS, &[gate]).unwrap_err(),
                InvalidThreshold
            );
        }
    }

    #[test]
    fn invalid_buckets() {
        for data in [
            vec![bucket(0, 1, 2)],
            vec![bucket(2, 1, 0)],
            vec![bucket(1, 0, 0), bucket(0, 1, 0)],
        ] {
            assert_eq!(standard().evaluate(1, &data).unwrap_err(), InvalidBucket);
        }
    }

    #[test]
    fn invalid_forecast() {
        for floor in [-0.1, 1.0, f64::NAN] {
            assert_eq!(standard().forecast(0, &[], 1, floor), Err(InvalidFloor));
        }
        assert_eq!(standard().forecast(0, &[], 0, 0.1), Err(InvalidWindow));
        assert_eq!(
            standard().forecast(u64::MAX, &[bucket(u64::MAX, 2000, 1)], 1, 0.0),
            Err(Overflow)
        );
    }

    #[test]
    fn simultaneous_counts_do_not_false_page() {
        let changes = standard()
            .replay(&[bucket(1, 1, 1), bucket(1, 2000, 0)])
            .unwrap();
        assert!(changes.is_empty());
    }

    fn changes(incident: Incident, severity: Severity) -> Vec<(u64, bool, bool)> {
        simulate(incident)
            .unwrap()
            .into_iter()
            .filter(|t| t.alert.gate.severity == severity)
            .map(|t| {
                (
                    (t.timestamp_ms - INCIDENT_START_MS) / MINUTE_MS,
                    t.alert.long_exceeded,
                    t.alert.firing(),
                )
            })
            .collect()
    }

    #[test]
    fn outage_pages_after_first_minute() {
        assert_eq!(
            changes(Incident::HardOutage, CriticalPage),
            [(1, true, true)]
        );
    }

    #[test]
    fn spike_resets_five_minutes_after_last_bad_bucket() {
        assert_eq!(
            changes(Incident::TwoMinuteSpike, CriticalPage),
            [(1, true, true), (7, true, false), (62, false, false)]
        );
    }

    #[test]
    fn chronic_brownout_tickets_without_pages() {
        let events = simulate(Incident::ChronicBrownout).unwrap();
        assert!(events.iter().all(|t| t.alert.gate.severity == Ticket));
        let first = events.iter().find(|t| t.alert.firing()).unwrap();
        assert_eq!(first.timestamp_ms, INCIDENT_START_MS + 2 * DAY_MS);
    }

    #[test]
    fn same_brownout_pages_for_stricter_target() {
        let a = critical(&[bucket(HOUR_MS, 1000, 15)]);
        assert_eq!(a.long_burn, 15.0);
        assert!(a.firing());
    }
}
