//! Offline queueing, token latency and concurrency planning. Rates are per second,
//! times in seconds and SCVs are squared coefficients of variation. No device
//! access, wall clock, network or external randomness.
//!
//! * [`erlang_c`] gives the stationary FCFS M/M/c distribution including the
//!   atom at zero wait. [`pollaczek_khinchine`], priority and processor sharing
//!   give exact M/G/1 means under their respective service disciplines.
//! * [`whitt`] and [`TokenWorkload::plan`] give moment-based approximations.
//!   The simulator can check stationary predictions against seeded samples.
//! * [`optimize_hybrid`] reserves independent class pools with a shared tier
//!   concurrency limit and shared provider quotas.
//! * [`verify_autoscaler`] replays a monthly demand trace with hard rolling
//!   hourly and monthly spending limits.

use std::collections::{BinaryHeap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueError {
    InvalidInput,
    Unstable,
    Overflow,
}

use QueueError::*;
type Result<T> = std::result::Result<T, QueueError>;

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

fn finite(x: f64) -> Result<f64> {
    x.is_finite().then_some(x).ok_or(Overflow)
}

fn check_percentile(p: f64) -> Result<()> {
    (0.0..1.0).contains(&p).then_some(()).ok_or(InvalidInput)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Percentiles {
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
}

impl Percentiles {
    pub fn from_fn(mut f: impl FnMut(f64) -> Result<f64>) -> Result<Self> {
        Ok(Self {
            p50: f(0.5)?,
            p90: f(0.9)?,
            p95: f(0.95)?,
            p99: f(0.99)?,
        })
    }
}

/// Largest representable feasible point in [0, upper] for a monotone test
/// that passes at zero. Positive IEEE 754 bit patterns have numeric order.
fn last_feasible(upper: f64, mut feasible: impl FnMut(f64) -> Result<bool>) -> Result<f64> {
    if feasible(upper)? {
        return Ok(upper);
    }
    let (mut lo, mut hi) = (0, upper.to_bits());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if feasible(f64::from_bits(mid))? {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(f64::from_bits(lo))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErlangC {
    pub arrival_rate: f64,
    pub service_rate: f64,
    pub servers: usize,
    pub rho: f64,
    pub p_wait: f64,
    pub mean_wait: f64,
    pub mean_sojourn: f64,
    pub mean_queue: f64,
    pub mean_number: f64,
    slack: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LittleLaw {
    /// Lq - λ Wq
    pub queue_residual: f64,
    /// L - λ W
    pub system_residual: f64,
    pub verified: bool,
}

fn check_rates(arrival: f64, service: f64, servers: usize) -> Result<()> {
    if !nonnegative(arrival) || !positive(service) || servers == 0 {
        return Err(InvalidInput);
    }
    if arrival >= finite(service * servers as f64)? {
        return Err(Unstable);
    }
    Ok(())
}

// Erlang B(c) = a B(c-1) / (c + a B(c-1)). Once it underflows,
// all subsequent probabilities round to zero.
fn blocking_probabilities(load: f64) -> impl Iterator<Item = (usize, f64)> {
    let mut b = 1.0;
    (1..=usize::MAX).map(move |c| {
        let product = load * b;
        b = product / (c as f64 + product);
        (c, b)
    })
}

/// M/M/c with per-server service rate μ. Zero demand is allowed as a limit.
/// For quantiles, supply a probability in [0, 1). The CDF methods accept
/// finite nonnegative durations.
pub fn erlang_c(arrival_rate: f64, service_rate: f64, servers: usize) -> Result<ErlangC> {
    check_rates(arrival_rate, service_rate, servers)?;
    let load = arrival_rate / service_rate;
    let (_, b) = blocking_probabilities(load)
        .find(|&(c, b)| c == servers || b == 0.0)
        .ok_or(Overflow)?;
    ErlangC::from_blocking(arrival_rate, service_rate, servers, b)
}

impl ErlangC {
    fn from_blocking(arrival_rate: f64, service_rate: f64, servers: usize, b: f64) -> Result<Self> {
        let slack = service_rate.mul_add(servers as f64, -arrival_rate);
        let load = arrival_rate / service_rate;
        let rho = arrival_rate / (service_rate * servers as f64);
        // Write c - a(1 - B) as slack / μ + a B for nearly saturated queues.
        let p_wait = if servers == 1 {
            rho
        } else {
            (servers as f64 * b / (slack / service_rate + load * b)).min(1.0)
        };
        let mean_wait = finite(p_wait / slack)?;
        let mean_queue = finite(p_wait * (arrival_rate / slack))?;
        Ok(Self {
            arrival_rate,
            service_rate,
            servers,
            rho,
            p_wait,
            mean_wait,
            mean_queue,
            slack,
            mean_sojourn: finite(mean_wait + service_rate.recip())?,
            mean_number: finite(mean_queue + load)?,
        })
    }

    pub fn little_law(&self, tolerance: f64) -> Result<LittleLaw> {
        if !nonnegative(tolerance) {
            return Err(InvalidInput);
        }
        let queue_residual = (-self.arrival_rate).mul_add(self.mean_wait, self.mean_queue);
        let system_residual = (-self.arrival_rate).mul_add(self.mean_sojourn, self.mean_number);
        Ok(LittleLaw {
            queue_residual,
            system_residual,
            verified: queue_residual.abs() <= tolerance * self.mean_queue.max(1.0)
                && system_residual.abs() <= tolerance * self.mean_number.max(1.0),
        })
    }

    pub fn wait_cdf(&self, t: f64) -> Result<f64> {
        if !nonnegative(t) {
            return Err(InvalidInput);
        }
        Ok((1.0 - self.p_wait) - self.p_wait * (-self.slack * t).exp_m1())
    }

    pub fn wait_quantile(&self, p: f64) -> Result<f64> {
        check_percentile(p)?;
        let atom = 1.0 - self.p_wait;
        if p <= atom {
            return Ok(0.0);
        }
        finite(((p - atom) / (1.0 - p)).ln_1p() / self.slack)
    }

    pub fn wait_percentiles(&self) -> Result<Percentiles> {
        Percentiles::from_fn(|p| self.wait_quantile(p))
    }

    // The convolution adds C μ (exp(-slack t) - exp(-μt))/(μ - slack)
    // to the survival of the service time. Factor out the slower exponential
    // and use exp_m1 to preserve precision when the two rates nearly match.
    fn convolution_term(&self, t: f64) -> f64 {
        let mu = self.service_rate;
        let gap = (mu - self.slack).abs();
        let decay = (-mu.min(self.slack) * t).exp();
        if decay == 0.0 || self.p_wait == 0.0 {
            return 0.0;
        }
        let z = gap * t;
        let factor = if z == 0.0 {
            mu * t // coincident rates
        } else if z < 1.0 {
            mu * t * (-(-z).exp_m1() / z)
        } else {
            (mu / gap) * -(-z).exp_m1()
        };
        self.p_wait * decay * factor
    }

    pub fn sojourn_cdf(&self, t: f64) -> Result<f64> {
        if !nonnegative(t) {
            return Err(InvalidInput);
        }
        if self.servers == 1 {
            return Ok(-(-self.slack * t).exp_m1());
        }
        Ok((-(-self.service_rate * t).exp_m1() - self.convolution_term(t)).clamp(0.0, 1.0))
    }

    fn sojourn_tail(&self, t: f64) -> f64 {
        if self.servers == 1 {
            (-self.slack * t).exp()
        } else {
            (-self.service_rate * t).exp() + self.convolution_term(t)
        }
    }

    /// Generalized inverse on 0 <= p < 1. Invert the survival directly in
    /// the upper tail to avoid rounding very high percentiles to one.
    pub fn sojourn_quantile(&self, p: f64) -> Result<f64> {
        check_percentile(p)?;
        if self.servers == 1 || p == 0.0 {
            return finite(-(-p).ln_1p() / self.slack);
        }
        let below = |t| {
            if p < 0.5 {
                self.sojourn_cdf(t).map(|cdf| cdf < p)
            } else {
                Ok(self.sojourn_tail(t) > 1.0 - p)
            }
        };
        finite(last_feasible(f64::MAX, below)?.next_up())
    }

    pub fn sojourn_percentiles(&self) -> Result<Percentiles> {
        Percentiles::from_fn(|p| self.sojourn_quantile(p))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WaitSlo {
    Mean(f64),
    Quantile { p: f64, seconds: f64 },
}

/// One O(max_servers) pass. `None` means even the largest allowed pool
/// cannot meet the bound. Unstable smaller pools are skipped.
pub fn min_servers_for_slo(
    arrival_rate: f64,
    service_rate: f64,
    target: WaitSlo,
    max_servers: usize,
) -> Result<Option<usize>> {
    let limit = match target {
        WaitSlo::Mean(seconds) => seconds,
        WaitSlo::Quantile { p, seconds } => {
            check_percentile(p)?;
            seconds
        }
    };
    if !nonnegative(limit) {
        return Err(InvalidInput);
    }
    match check_rates(arrival_rate, service_rate, max_servers) {
        Err(Unstable) => return Ok(None),
        other => other?,
    }
    if arrival_rate > 0.0 && target == WaitSlo::Mean(0.0) {
        return Ok(None);
    }
    for (c, b) in blocking_probabilities(arrival_rate / service_rate).take(max_servers) {
        if service_rate * c as f64 <= arrival_rate {
            continue;
        }
        let m = ErlangC::from_blocking(arrival_rate, service_rate, c, b)?;
        let delay = match target {
            WaitSlo::Mean(_) => m.mean_wait,
            WaitSlo::Quantile { p, .. } => m.wait_quantile(p)?,
        };
        if delay <= limit {
            return Ok(Some(c));
        }
    }
    Ok(None)
}

/// First two raw moments of service time. SCV denotes variance / mean².
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ServiceMoments {
    pub mean: f64,
    pub second: f64,
}

impl ServiceMoments {
    pub fn new(mean: f64, second: f64) -> Result<Self> {
        let moments = Self { mean, second };
        moments.validate()?;
        Ok(moments)
    }

    pub fn validate(self) -> Result<()> {
        if !positive(self.mean) || !positive(self.second) || self.second < self.mean * self.mean {
            return Err(InvalidInput);
        }
        finite(self.scv())?;
        Ok(())
    }

    pub fn scv(self) -> f64 {
        let square = self.mean * self.mean;
        (self.second - square) / square
    }

    pub fn from_scv(mean: f64, scv: f64) -> Result<Self> {
        if !positive(mean) || !nonnegative(scv) {
            return Err(InvalidInput);
        }
        Self::new(mean, finite(mean * mean * (1.0 + scv))?)
    }

    pub fn deterministic(mean: f64) -> Result<Self> {
        Self::from_scv(mean, 0.0)
    }

    pub fn exponential(mean: f64) -> Result<Self> {
        Self::from_scv(mean, 1.0)
    }

    /// The mean is for the sum of all stages.
    pub fn erlang(mean: f64, stages: usize) -> Result<Self> {
        if stages == 0 {
            return Err(InvalidInput);
        }
        Self::from_scv(mean, 1.0 / stages as f64)
    }

    /// Two exponential branches with respective means m1 and m2.
    pub fn hyperexponential(probability: f64, m1: f64, m2: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&probability) || !positive(m1) || !positive(m2) {
            return Err(InvalidInput);
        }
        let a = probability * m1;
        let b = (1.0 - probability) * m2;
        Self::new(finite(a + b)?, finite(2.0 * (a * m1 + b * m2))?)
    }

    /// Pareto type I. The unbounded second moment exists only for shape > 2.
    pub fn pareto(minimum: f64, shape: f64) -> Result<Self> {
        if !positive(minimum) || !shape.is_finite() || shape <= 2.0 {
            return Err(InvalidInput);
        }
        let mean = finite(minimum + minimum / (shape - 1.0))?;
        Self::from_scv(mean, (1.0 / shape) / (shape - 2.0))
    }

    /// Pareto type I conditioned on service <= maximum. Integrate in log space
    /// with the logarithmic limit when the moment order equals the shape.
    pub fn bounded_pareto(minimum: f64, maximum: f64, shape: f64) -> Result<Self> {
        if !positive(minimum) || !positive(maximum) || maximum <= minimum || !positive(shape) {
            return Err(InvalidInput);
        }
        let width = if maximum < 2.0 * minimum {
            ((maximum - minimum) / minimum).ln_1p()
        } else {
            maximum.ln() - minimum.ln()
        };
        let mass = -(-shape * width).exp_m1();
        let moment = |order: f64| {
            let d = order - shape;
            let integral = if d == 0.0 {
                width
            } else {
                -(-d.abs() * width).exp_m1() / d.abs()
            };
            // Factor out the larger endpoint of exp(d * t).
            let scale = (order * minimum.ln() + d.max(0.0) * width).exp();
            finite(scale * (shape * integral / mass))
        };
        let mean = moment(1.0)?.clamp(minimum, maximum);
        // Rounding can invert the inequality for an almost point mass.
        Self::new(mean, moment(2.0)?.max(mean * mean))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrafficClass {
    pub arrival_rate: f64,
    pub service: ServiceMoments,
}

fn single_server_load(classes: &[TrafficClass]) -> Result<f64> {
    if classes.is_empty() {
        return Err(InvalidInput);
    }
    let mut rho = 0.0;
    for class in classes {
        if !nonnegative(class.arrival_rate) {
            return Err(InvalidInput);
        }
        class.service.validate()?;
        rho += class.arrival_rate * class.service.mean;
    }
    if rho >= 1.0 {
        return Err(Unstable);
    }
    Ok(rho)
}

fn residual_work(classes: &[TrafficClass]) -> Result<f64> {
    finite(
        classes
            .iter()
            .map(|c| c.arrival_rate * c.service.second * 0.5)
            .sum(),
    )
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mg1 {
    pub rho: f64,
    pub mean_wait: f64,
    pub mean_sojourn: f64,
    pub mean_queue: f64,
    pub mean_number: f64,
}

/// Exact FCFS M/G/1 means from the first two service moments.
pub fn pollaczek_khinchine(arrival_rate: f64, service: ServiceMoments) -> Result<Mg1> {
    let classes = [TrafficClass {
        arrival_rate,
        service,
    }];
    let rho = single_server_load(&classes)?;
    let mean_wait = finite(residual_work(&classes)? / (1.0 - rho))?;
    let mean_sojourn = finite(mean_wait + service.mean)?;
    Ok(Mg1 {
        rho,
        mean_wait,
        mean_sojourn,
        mean_queue: finite(arrival_rate * mean_wait)?,
        mean_number: finite(arrival_rate * mean_sojourn)?,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct PriorityReport {
    pub rho: f64,
    pub mean_wait: Vec<f64>,
    pub mean_sojourn: Vec<f64>,
    pub conservation_target: f64,
}

/// Cobham's non-preemptive M/G/1. Independent Poisson classes, highest
/// priority first, FCFS within each class. All classes contribute residual work.
pub fn non_preemptive_priority(classes: &[TrafficClass]) -> Result<PriorityReport> {
    let rho = single_server_load(classes)?;
    let residual = residual_work(classes)?;
    let mut report = PriorityReport {
        rho,
        mean_wait: Vec::with_capacity(classes.len()),
        mean_sojourn: Vec::with_capacity(classes.len()),
        conservation_target: finite(rho * residual / (1.0 - rho))?,
    };
    let mut load = 0.0;
    for class in classes {
        let available = 1.0 - load;
        load += class.arrival_rate * class.service.mean;
        let wait = finite(residual / (available * (1.0 - load)))?;
        report.mean_wait.push(wait);
        report.mean_sojourn.push(finite(wait + class.service.mean)?);
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreemptivePriorityReport {
    pub rho: f64,
    /// Time until service first starts.
    pub mean_initial_wait: Vec<f64>,
    /// Total time off the server, including interruptions.
    pub mean_wait: Vec<f64>,
    pub mean_sojourn: Vec<f64>,
}

/// Preemptive resume with zero switching cost, highest priority first.
/// Only classes up through the tagged priority contribute residual work.
/// Higher priorities also stretch the tagged job's service residence time.
pub fn preemptive_resume_priority(classes: &[TrafficClass]) -> Result<PreemptivePriorityReport> {
    let mut report = PreemptivePriorityReport {
        rho: single_server_load(classes)?,
        mean_initial_wait: Vec::with_capacity(classes.len()),
        mean_wait: Vec::with_capacity(classes.len()),
        mean_sojourn: Vec::with_capacity(classes.len()),
    };
    let mut load = 0.0;
    let mut residual = 0.0;
    for class in classes {
        let higher = load;
        load += class.arrival_rate * class.service.mean;
        residual += class.arrival_rate * class.service.second * 0.5;
        let initial = finite(residual / ((1.0 - higher) * (1.0 - load)))?;
        let residence = class.service.mean / (1.0 - higher);
        report.mean_initial_wait.push(initial);
        report.mean_wait.push(finite(initial + residence * higher)?);
        report.mean_sojourn.push(finite(initial + residence)?);
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KleinrockCertificate {
    pub weighted_wait: f64,
    pub target: f64,
    pub relative_error: f64,
    pub passed: bool,
}

/// Verify non-preemptive work conservation using analytical or measured waits.
pub fn verify_kleinrock(
    classes: &[TrafficClass],
    observed_wait: &[f64],
    tolerance: f64,
) -> Result<KleinrockCertificate> {
    if !nonnegative(tolerance)
        || observed_wait.len() != classes.len()
        || observed_wait.iter().any(|&w| !nonnegative(w))
    {
        return Err(InvalidInput);
    }
    let rho = single_server_load(classes)?;
    let weighted_wait = finite(
        classes
            .iter()
            .zip(observed_wait)
            .map(|(class, wait)| class.arrival_rate * class.service.mean * wait)
            .sum(),
    )?;
    let target = finite(rho * residual_work(classes)? / (1.0 - rho))?;
    let relative_error = if weighted_wait == target {
        0.0
    } else {
        finite((weighted_wait - target).abs() / target)?
    };
    Ok(KleinrockCertificate {
        weighted_wait,
        target,
        relative_error,
        passed: relative_error <= tolerance,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProcessorSharing {
    pub rho: f64,
    pub mean_number: f64,
    pub mean_sojourn: Vec<f64>,
    /// Per-class reciprocal of mean sojourn, in jobs per unit time.
    pub effective_service_rate: Vec<f64>,
}

impl ProcessorSharing {
    /// Conditional E[T | S = work] under ideal egalitarian sharing.
    pub fn conditional_sojourn(&self, work: f64) -> Result<f64> {
        if !nonnegative(work) {
            return Err(InvalidInput);
        }
        finite(work / (1.0 - self.rho))
    }

    /// Effective streaming rates given each class's solo tokens per second.
    pub fn token_rates(&self, solo_tokens_per_second: &[f64]) -> Result<Vec<f64>> {
        if solo_tokens_per_second.len() != self.mean_sojourn.len() {
            return Err(InvalidInput);
        }
        solo_tokens_per_second
            .iter()
            .map(|&rate| {
                if !positive(rate) {
                    return Err(InvalidInput);
                }
                finite(rate * (1.0 - self.rho))
            })
            .collect()
    }
}

/// Exact M/G/1-PS. Only mean service requirements enter the load and slowdown.
pub fn processor_sharing(classes: &[TrafficClass]) -> Result<ProcessorSharing> {
    let rho = single_server_load(classes)?;
    let mut report = ProcessorSharing {
        rho,
        mean_number: finite(rho / (1.0 - rho))?,
        mean_sojourn: Vec::with_capacity(classes.len()),
        effective_service_rate: Vec::with_capacity(classes.len()),
    };
    for class in classes {
        report
            .mean_sojourn
            .push(report.conditional_sojourn(class.service.mean)?);
        report
            .effective_service_rate
            .push(finite((1.0 - rho) / class.service.mean)?);
    }
    Ok(report)
}

/// Kingman's G/G/1 heavy-traffic estimate. Equals P-K for Poisson input.
pub fn kingman(arrival_rate: f64, arrival_scv: f64, service: ServiceMoments) -> Result<f64> {
    if !nonnegative(arrival_scv) {
        return Err(InvalidInput);
    }
    let rho = single_server_load(&[TrafficClass {
        arrival_rate,
        service,
    }])?;
    finite((rho / (1.0 - rho)) * (0.5 * arrival_scv + 0.5 * service.scv()) * service.mean)
}

/// Whitt / Allen-Cunneen G/G/c estimate, scaling the M/M/c mean wait.
pub fn whitt(
    arrival_rate: f64,
    arrival_scv: f64,
    service: ServiceMoments,
    servers: usize,
) -> Result<f64> {
    if servers == 1 {
        return kingman(arrival_rate, arrival_scv, service);
    }
    if !nonnegative(arrival_scv) {
        return Err(InvalidInput);
    }
    service.validate()?;
    let mmc = erlang_c(arrival_rate, service.mean.recip(), servers)?;
    finite(mmc.mean_wait * (0.5 * arrival_scv + 0.5 * service.scv()))
}

/// Heavy-traffic exponential approximation, with no atom at zero.
pub fn kingman_tail(mean_wait: f64, p: f64) -> Result<f64> {
    if !nonnegative(mean_wait) {
        return Err(InvalidInput);
    }
    check_percentile(p)?;
    finite(-mean_wait * (-p).ln_1p())
}

#[derive(Debug, Clone, PartialEq)]
pub struct MultiClassMgc {
    pub pooled_service: ServiceMoments,
    pub rho: f64,
    pub mean_wait: f64,
    pub mean_sojourn: Vec<f64>,
    pub mean_number: f64,
    pub wait: Percentiles,
}

/// Shared FCFS pool with independent Poisson classes. Mix raw moments
/// (including between-class variance). The mean is exact for c = 1.
/// With more servers the wait uses Whitt, and tails use Kingman's model.
pub fn multi_class_mgc(classes: &[TrafficClass], servers: usize) -> Result<MultiClassMgc> {
    let mut total = 0.0;
    for class in classes {
        if !nonnegative(class.arrival_rate) {
            return Err(InvalidInput);
        }
        class.service.validate()?;
        total += class.arrival_rate;
    }
    if !positive(total) || servers == 0 {
        return Err(InvalidInput);
    }
    let mix = |f: fn(ServiceMoments) -> f64| {
        classes
            .iter()
            .map(|c| (c.arrival_rate / total) * f(c.service))
            .sum::<f64>()
    };
    let mean = mix(|s| s.mean);
    let pooled_service = ServiceMoments::new(mean, mix(|s| s.second).max(mean * mean))?;
    let mean_wait = whitt(total, 1.0, pooled_service, servers)?;
    Ok(MultiClassMgc {
        pooled_service,
        rho: total * mean / servers as f64,
        mean_wait,
        mean_sojourn: classes
            .iter()
            .map(|c| finite(mean_wait + c.service.mean))
            .collect::<Result<_>>()?,
        mean_number: finite(total * (mean_wait + mean))?,
        wait: Percentiles::from_fn(|p| kingman_tail(mean_wait, p))?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenWorkload {
    pub arrival_rate: f64,
    pub arrival_scv: f64,
    pub prompt_tokens: f64,
    pub mean_output_tokens: f64,
    pub output_scv: f64,
    pub prefill_tps: f64,
    /// Single-stream decode tokens per second.
    pub decode_tps: f64,
    pub concurrency: usize,
    /// Per-stream rate at batch size b is solo / (1 + contention * (b-1)).
    /// Zero models ideal parallelism and one models a fixed total token rate.
    pub contention: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenLatency {
    pub effective_decode_tps: f64,
    pub rho: f64,
    pub mean_wait: f64,
    pub mean_ttft: f64,
    pub mean_response: f64,
    pub ttft: Percentiles,
    pub decode: Percentiles,
    pub response: Percentiles,
}

impl TokenWorkload {
    /// Steady full-batch efficiency, fixed prefill and moment-matched
    /// lognormal output lengths. TTFT adds prefill to the Whitt/Kingman wait.
    /// For two random stages, split the tail probability equally between
    /// them (union bound). This upper envelope requires no independence
    /// assumption between stages. The underlying marginals are estimates.
    pub fn plan(self) -> Result<TokenLatency> {
        if !nonnegative(self.prompt_tokens)
            || !positive(self.mean_output_tokens)
            || !nonnegative(self.output_scv)
            || !positive(self.prefill_tps)
            || !positive(self.decode_tps)
            || self.concurrency == 0
            || !(0.0..=1.0).contains(&self.contention)
        {
            return Err(InvalidInput);
        }
        let effective_decode_tps =
            self.decode_tps / (1.0 + self.contention * (self.concurrency - 1) as f64);
        let prefill = finite(self.prompt_tokens / self.prefill_tps)?;
        let decode = finite(self.mean_output_tokens / effective_decode_tps)?;
        let mean = finite(prefill + decode)?;
        let service = ServiceMoments::from_scv(mean, self.output_scv * (decode / mean).powi(2))?;
        let mean_wait = whitt(
            self.arrival_rate,
            self.arrival_scv,
            service,
            self.concurrency,
        )?;
        let sigma = self.output_scv.ln_1p().sqrt();
        let decode_at = |z: f64| finite(decode * (sigma * (z - 0.5 * sigma)).exp());
        // Standard normal quantiles for p and (1 + p) / 2 respectively.
        let z90 = 1.2815515655446004;
        let z95 = 1.6448536269514722;
        let z99 = 2.3263478740408408;
        let marginal = Percentiles {
            p50: decode_at(0.0)?,
            p90: decode_at(z90)?,
            p95: decode_at(z95)?,
            p99: decode_at(z99)?,
        };
        let ttft_at = |p| finite(prefill + kingman_tail(mean_wait, p)?);
        let full = |p: f64, duration: f64, upper_z: f64| {
            if mean_wait == 0.0 || sigma == 0.0 {
                finite(ttft_at(p)? + duration)
            } else {
                finite(ttft_at((1.0 + p) * 0.5)? + decode_at(upper_z)?)
            }
        };
        Ok(TokenLatency {
            effective_decode_tps,
            rho: self.arrival_rate * mean / self.concurrency as f64,
            mean_wait,
            mean_ttft: finite(mean_wait + prefill)?,
            mean_response: finite(mean_wait + mean)?,
            ttft: Percentiles::from_fn(ttft_at)?,
            decode: marginal,
            response: Percentiles {
                p50: full(0.5, marginal.p50, 0.6744897501960817)?,
                p90: full(0.9, marginal.p90, z95)?,
                p95: full(0.95, marginal.p95, 1.959963984540054)?,
                p99: full(0.99, marginal.p99, 2.5758293035489004)?,
            },
        })
    }
}

/// Per-server billing in millionths of a dollar, at integer intervals that
/// divide an hour. Each trace starts with an unused monthly and hourly budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoscalerPolicy {
    pub interval_seconds: u32,
    pub service_rate: f64,
    pub min_servers: usize,
    pub max_servers: usize,
    pub scale_down_utilization: f64,
    pub scale_up_utilization: f64,
    /// Number of complete intervals to hold after each change.
    pub cooldown_intervals: usize,
    pub p99_target_seconds: f64,
    pub server_interval_microusd: u64,
    pub hourly_budget_microusd: u64,
    pub monthly_budget_microusd: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaleInterval {
    pub requested_servers: usize,
    pub servers: usize,
    pub spent_microusd: u64,
    /// Absent for an idle interval or when no stable queue exists.
    pub p99_seconds: Option<f64>,
    pub slo_met: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AutoscalerReport {
    pub intervals: Vec<ScaleInterval>,
    pub peak_servers: usize,
    pub scale_events: usize,
    /// Direction reversals between successive changes, ignoring holds.
    pub oscillations: usize,
    pub budget_limited_intervals: usize,
    pub total_spent_microusd: u64,
    pub peak_hourly_spend_microusd: u64,
    pub budget_overruns: usize,
    /// Fraction of nonempty intervals meeting the target, 1 for an idle trace.
    pub slo_compliance_fraction: f64,
}

/// Replay one billing month's arrival rates (requests/second). Start at the
/// minimum. Outside the utilization band, resize to the smallest pool meeting
/// the upper threshold. Hard monthly and rolling one-hour caps override both
/// cooldown and the minimum. The floor is restored as soon as affordable.
///
/// SLOs use steady-state M/M/c sojourn P99 independently in each interval.
/// An overloaded interval fails the SLO. No backlog carries into the next one.
pub fn verify_autoscaler(policy: AutoscalerPolicy, arrivals: &[f64]) -> Result<AutoscalerReport> {
    if arrivals.is_empty()
        || !arrivals.iter().copied().all(nonnegative)
        || policy.interval_seconds == 0
        || !3600_u32.is_multiple_of(policy.interval_seconds)
        || !positive(policy.service_rate)
        || !positive(policy.p99_target_seconds)
        || policy.max_servers == 0
        || policy.min_servers > policy.max_servers
        || !positive(policy.scale_down_utilization)
        || !positive(policy.scale_up_utilization)
        || policy.scale_down_utilization >= policy.scale_up_utilization
        || policy.scale_up_utilization >= 1.0
    {
        return Err(InvalidInput);
    }

    let per_hour = (3600 / policy.interval_seconds) as usize;
    let mut report = AutoscalerReport {
        intervals: Vec::with_capacity(arrivals.len()),
        peak_servers: 0,
        scale_events: 0,
        oscillations: 0,
        budget_limited_intervals: 0,
        total_spent_microusd: 0,
        peak_hourly_spend_microusd: 0,
        budget_overruns: 0,
        slo_compliance_fraction: 1.0,
    };
    let mut previous = policy.min_servers;
    let mut last_direction = None;
    let mut cooldown = 0;
    let mut hourly_spend = 0;
    let mut busy = 0usize;
    let mut compliant = 0;
    for (i, &arrival) in arrivals.iter().enumerate() {
        let load = finite(arrival / policy.service_rate)?;
        let mut requested_servers = previous.max(policy.min_servers);
        if cooldown > 0 {
            cooldown -= 1;
        } else if load > previous as f64 * policy.scale_up_utilization
            || load < previous as f64 * policy.scale_down_utilization
        {
            requested_servers = ((load / policy.scale_up_utilization).ceil() as usize)
                .clamp(policy.min_servers, policy.max_servers);
        }

        if i >= per_hour {
            hourly_spend -= report.intervals[i - per_hour].spent_microusd;
        }
        let remaining = (policy.hourly_budget_microusd - hourly_spend)
            .min(policy.monthly_budget_microusd - report.total_spent_microusd);
        // Integer division reserves the full interval before provisioning.
        let affordable = remaining
            .checked_div(policy.server_interval_microusd)
            .unwrap_or(u64::MAX);
        let servers = requested_servers.min(usize::try_from(affordable).unwrap_or(usize::MAX));
        let spent_microusd = servers as u64 * policy.server_interval_microusd;
        hourly_spend += spent_microusd;
        report.total_spent_microusd += spent_microusd;
        report.peak_hourly_spend_microusd = report.peak_hourly_spend_microusd.max(hourly_spend);
        report.budget_overruns += usize::from(
            hourly_spend > policy.hourly_budget_microusd
                || report.total_spent_microusd > policy.monthly_budget_microusd,
        );
        report.budget_limited_intervals += usize::from(servers < requested_servers);
        report.peak_servers = report.peak_servers.max(servers);
        if servers != previous {
            let up = servers > previous;
            report.oscillations += usize::from(last_direction.is_some_and(|last| last != up));
            last_direction = Some(up);
            report.scale_events += 1;
            cooldown = policy.cooldown_intervals;
            previous = servers;
        }

        let p99_seconds = if arrival == 0.0 || servers == 0 {
            None
        } else {
            match erlang_c(arrival, policy.service_rate, servers) {
                Ok(queue) => Some(queue.sojourn_quantile(0.99)?),
                Err(Unstable) => None,
                Err(error) => return Err(error),
            }
        };
        let slo_met = arrival == 0.0 || p99_seconds.is_some_and(|t| t <= policy.p99_target_seconds);
        if arrival > 0.0 {
            busy += 1;
            compliant += usize::from(slo_met);
        }
        report.intervals.push(ScaleInterval {
            requested_servers,
            servers,
            spent_microusd,
            p99_seconds,
            slo_met,
        });
    }
    if busy > 0 {
        report.slo_compliance_fraction = compliant as f64 / busy as f64;
    }
    Ok(report)
}

/// A duration distribution, parameterized by means (seconds), including for
/// the two branches of the hyperexponential mixture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Distribution {
    Deterministic(f64),
    Exponential(f64),
    Erlang {
        mean: f64,
        stages: usize,
    },
    Gamma {
        mean: f64,
        shape: f64,
    },
    Hyperexponential {
        probability: f64,
        mean1: f64,
        mean2: f64,
    },
}

impl Distribution {
    pub fn moments(self) -> Result<ServiceMoments> {
        match self {
            Self::Deterministic(m) => ServiceMoments::deterministic(m),
            Self::Exponential(m) => ServiceMoments::exponential(m),
            Self::Erlang { mean, stages } => ServiceMoments::erlang(mean, stages),
            Self::Gamma { mean, shape } if positive(shape) => {
                ServiceMoments::from_scv(mean, 1.0 / shape)
            }
            Self::Gamma { .. } => Err(InvalidInput),
            Self::Hyperexponential {
                probability,
                mean1,
                mean2,
            } => ServiceMoments::hyperexponential(probability, mean1, mean2),
        }
    }

    fn draw(self, rng: &mut SplitMix64) -> Result<f64> {
        let duration = match self {
            Self::Deterministic(m) => m,
            Self::Exponential(m) => -m * rng.uniform().ln(),
            Self::Erlang { mean, stages } => mean * rng.gamma(stages as f64),
            Self::Gamma { mean, shape } => mean * rng.gamma(shape),
            Self::Hyperexponential {
                probability,
                mean1,
                mean2,
            } => {
                let m = if rng.uniform() < probability {
                    mean1
                } else {
                    mean2
                };
                -m * rng.uniform().ln()
            }
        };
        positive(duration).then_some(duration).ok_or(Overflow)
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        // Midpoints of 2^52 bins avoid both endpoints and log(0).
        ((z >> 12) as f64 + 0.5) / ((1_u64 << 52) as f64)
    }

    // Marsaglia-Tsang gamma sampler normalized to mean one. For shape < 1
    // use Gamma(k) = Gamma(k + 1) * U^(1/k) before normalizing.
    fn gamma(&mut self, shape: f64) -> f64 {
        let d = if shape < 1.0 { shape + 1.0 } else { shape } - 1.0 / 3.0;
        let c = (1.0 / 3.0) / d.sqrt();
        loop {
            let x = (-2.0 * self.uniform().ln()).sqrt()
                * (std::f64::consts::TAU * self.uniform()).cos();
            let v = (1.0 + c * x).powi(3);
            if v > 0.0 && self.uniform().ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                let boost = if shape < 1.0 {
                    self.uniform().powf(1.0 / shape)
                } else {
                    1.0
                };
                return v * boost * (d / shape);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimClass {
    pub arrival_rate: f64,
    pub service: Distribution,
}

#[derive(Debug, Clone, PartialEq)]
pub enum QueueModel {
    Fcfs {
        interarrival: Distribution,
        service: Distribution,
        servers: usize,
    },
    /// Independent Poisson streams, highest priority first, FIFO within class.
    NonPreemptivePriority(Vec<SimClass>),
    /// Independent Poisson streams sharing one unit of service per second.
    ProcessorSharing(Vec<SimClass>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimulationConfig {
    pub seed: u64,
    /// Number of initial arrivals excluded from the sample.
    pub warmup: usize,
    pub samples: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ClassSample {
    pub count: usize,
    /// Time until service first starts. Zero for processor sharing.
    pub mean_wait: f64,
    pub mean_sojourn: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SimulationReport {
    pub arrival_rate: f64,
    pub mean_wait: f64,
    pub mean_sojourn: f64,
    /// Time averages measured by integrating occupancy between events.
    pub mean_number: f64,
    pub mean_queue: f64,
    pub wait_quantiles: Percentiles,
    pub sojourn_quantiles: Percentiles,
    /// A class absent from the sample has count zero and no measured means.
    pub classes: Vec<ClassSample>,
}

impl QueueModel {
    fn streams(&self) -> Result<(Distribution, Vec<SimClass>, usize)> {
        let (interarrival, classes, servers) = match self {
            Self::Fcfs {
                interarrival,
                service,
                servers,
            } => {
                let arrival_rate = 1.0 / interarrival.moments()?.mean;
                (
                    *interarrival,
                    vec![SimClass {
                        arrival_rate,
                        service: *service,
                    }],
                    *servers,
                )
            }
            Self::NonPreemptivePriority(classes) | Self::ProcessorSharing(classes) => {
                let rate = classes.iter().map(|c| c.arrival_rate).sum::<f64>();
                (Distribution::Exponential(1.0 / rate), classes.clone(), 1)
            }
        };
        if servers == 0 || classes.is_empty() || classes.iter().any(|c| !positive(c.arrival_rate)) {
            return Err(InvalidInput);
        }
        let mut load = 0.0;
        for class in &classes {
            load += class.arrival_rate * class.service.moments()?.mean;
        }
        if load >= servers as f64 {
            return Err(Unstable);
        }
        interarrival.moments()?;
        Ok((interarrival, classes, servers))
    }
}

#[derive(Debug, Clone)]
struct Job {
    class: usize,
    arrival: f64,
    service: f64,
    sampled: bool,
}

struct Departure {
    deadline: f64,
    wait: f64,
    job: Job,
}

// Reverse order for the earliest completion at the root of BinaryHeap.
impl Ord for Departure {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.deadline.total_cmp(&self.deadline)
    }
}

impl PartialOrd for Departure {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Departure {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Departure {}

fn empirical(values: &mut [f64]) -> Result<Percentiles> {
    values.sort_unstable_by(f64::total_cmp);
    Percentiles::from_fn(|p| Ok(values[(p * values.len() as f64).ceil() as usize - 1]))
}

/// Collect a cohort by arrival index. Later arrivals continue until the
/// whole cohort has departed, since they can delay priority or PS customers.
/// Occupancy uses just the observation window, from the last warmup arrival
/// (or time zero) to the last sampled arrival, excluding any drain period.
pub fn simulate(model: &QueueModel, config: SimulationConfig) -> Result<SimulationReport> {
    let end = config.samples.checked_add(config.warmup).ok_or(Overflow)?;
    if config.samples == 0 {
        return Err(InvalidInput);
    }
    let (interarrival, streams, servers) = model.streams()?;
    let sharing = matches!(model, QueueModel::ProcessorSharing(_));
    let rate = streams.iter().map(|s| s.arrival_rate).sum::<f64>();
    let mut rng = SplitMix64(config.seed);
    let mut classes = vec![ClassSample::default(); streams.len()];
    let mut queues = vec![VecDeque::new(); streams.len()];
    let mut busy = BinaryHeap::<Departure>::new();
    let mut waits = Vec::new();
    let mut sojourns = Vec::new();
    let (mut arrived, mut queued) = (0usize, 0usize);
    let (mut now, mut virtual_time) = (0.0, 0.0);
    let (mut elapsed, mut area, mut queue_area) = (0.0, 0.0, 0.0);
    let mut next = interarrival.draw(&mut rng)?;
    while waits.len() < config.samples {
        // PS virtual time advances by dt / n so each job's virtual deadline
        // stays fixed when other jobs enter or leave. Each event costs O(log n).
        let departure = busy.peek().map_or(f64::INFINITY, |event| {
            if sharing {
                now + (event.deadline - virtual_time).max(0.0) * busy.len() as f64
            } else {
                event.deadline
            }
        });
        let dt = next.min(departure) - now;
        now = next.min(departure);
        if (config.warmup..end).contains(&arrived) {
            elapsed += dt;
            area += dt * (queued + busy.len()) as f64;
            queue_area += dt * queued as f64;
        }
        if departure <= next {
            let Departure {
                deadline,
                wait,
                job,
            } = busy.pop().expect("finite departure");
            virtual_time = deadline;
            if job.sampled {
                let sojourn = now - job.arrival;
                waits.push(wait);
                sojourns.push(sojourn);
                let class = &mut classes[job.class];
                class.count += 1;
                class.mean_wait += (wait - class.mean_wait) / class.count as f64;
                class.mean_sojourn += (sojourn - class.mean_sojourn) / class.count as f64;
            }
        } else {
            if sharing {
                if busy.is_empty() {
                    virtual_time = 0.0;
                } else {
                    virtual_time += dt / busy.len() as f64;
                }
            }
            // Mark a superposed Poisson arrival in proportion to each rate.
            let mut class = 0;
            if streams.len() > 1 {
                let mut draw = rng.uniform() * rate;
                while class + 1 < streams.len() && draw >= streams[class].arrival_rate {
                    draw -= streams[class].arrival_rate;
                    class += 1;
                }
            }
            queues[class].push_back(Job {
                class,
                arrival: now,
                service: streams[class].service.draw(&mut rng)?,
                sampled: (config.warmup..end).contains(&arrived),
            });
            queued += 1;
            arrived = arrived.checked_add(1).ok_or(Overflow)?;
            next = finite(now + interarrival.draw(&mut rng)?)?;
            if next <= now {
                return Err(Overflow);
            }
        }
        // One arrival or departure can open at most one service slot.
        if queued > 0 && (sharing || busy.len() < servers) {
            let job = queues
                .iter_mut()
                .find_map(VecDeque::pop_front)
                .expect("queued job");
            queued -= 1;
            let clock = if sharing { virtual_time } else { now };
            let deadline = finite(clock + job.service)?;
            if deadline <= clock {
                return Err(Overflow);
            }
            busy.push(Departure {
                deadline,
                wait: now - job.arrival,
                job,
            });
        }
    }
    let n = config.samples as f64;
    Ok(SimulationReport {
        arrival_rate: finite(n / elapsed)?,
        mean_wait: finite(waits.iter().sum::<f64>() / n)?,
        mean_sojourn: finite(sojourns.iter().sum::<f64>() / n)?,
        mean_number: finite(area / elapsed)?,
        mean_queue: finite(queue_area / elapsed)?,
        wait_quantiles: empirical(&mut waits)?,
        sojourn_quantiles: empirical(&mut sojourns)?,
        classes,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimulationCheck {
    pub predicted: f64,
    pub measured: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CrossVerification {
    pub simulation: SimulationReport,
    /// True for Kingman or Whitt mean predictions.
    pub approximate: bool,
    pub class_wait: Vec<SimulationCheck>,
    pub class_sojourn: Vec<SimulationCheck>,
    /// Analytical occupancy versus event-time integration.
    pub mean_queue: SimulationCheck,
    pub mean_number: SimulationCheck,
    /// Sample rate times sample delay versus event-time integration.
    pub little_queue: SimulationCheck,
    pub little_number: SimulationCheck,
    pub conservation: Option<KleinrockCertificate>,
    /// Exact M/M/c comparisons ordered P50, P90, P95, P99. Two moments
    /// alone do not identify the quantiles of general service distributions.
    pub wait_quantiles: Option<[SimulationCheck; 4]>,
    pub sojourn_quantiles: Option<[SimulationCheck; 4]>,
}

impl CrossVerification {
    pub fn passed(&self) -> bool {
        self.mean_queue.passed
            && self.mean_number.passed
            && self.little_queue.passed
            && self.little_number.passed
            && self.conservation.is_none_or(|v| v.passed)
            && self
                .class_wait
                .iter()
                .chain(&self.class_sojourn)
                .chain(self.wait_quantiles.iter().flatten())
                .chain(self.sojourn_quantiles.iter().flatten())
                .all(|v| v.passed)
    }
}

/// Compare predictions against one independent seeded sample. The tolerance
/// is relative to each prediction. Zero predictions require exact agreement.
/// An unsampled class fails its checks even if the prediction is zero.
pub fn cross_verify(
    model: &QueueModel,
    config: SimulationConfig,
    tolerance: f64,
) -> Result<CrossVerification> {
    if !nonnegative(tolerance) {
        return Err(InvalidInput);
    }
    let simulation = simulate(model, config)?;
    let (interarrival, streams, servers) = model.streams()?;
    let classes = streams
        .iter()
        .map(|s| {
            Ok(TrafficClass {
                arrival_rate: s.arrival_rate,
                service: s.service.moments()?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let check = |predicted: f64, measured: f64| SimulationCheck {
        predicted,
        measured,
        passed: (predicted - measured).abs() <= tolerance * predicted,
    };
    let compare = |p: Percentiles, s: Percentiles| {
        [
            check(p.p50, s.p50),
            check(p.p90, s.p90),
            check(p.p95, s.p95),
            check(p.p99, s.p99),
        ]
    };
    let mut approximate = false;
    let mut conservation = None;
    let mut wait_quantiles = None;
    let mut sojourn_quantiles = None;
    let (waits, sojourns) = match model {
        QueueModel::Fcfs { service, .. } => {
            let arrival = classes[0].arrival_rate;
            let moments = classes[0].service;
            let arrival_scv = interarrival.moments()?.scv();
            let poisson = matches!(interarrival, Distribution::Exponential(_));
            let wait = if poisson && matches!(service, Distribution::Exponential(_)) {
                let queue = erlang_c(arrival, 1.0 / moments.mean, servers)?;
                wait_quantiles = Some(compare(
                    queue.wait_percentiles()?,
                    simulation.wait_quantiles,
                ));
                sojourn_quantiles = Some(compare(
                    queue.sojourn_percentiles()?,
                    simulation.sojourn_quantiles,
                ));
                queue.mean_wait
            } else if poisson && servers == 1 {
                pollaczek_khinchine(arrival, moments)?.mean_wait
            } else {
                approximate = true;
                whitt(arrival, arrival_scv, moments, servers)?
            };
            (vec![wait], vec![finite(moments.mean + wait)?])
        }
        QueueModel::NonPreemptivePriority(_) => {
            let priority = non_preemptive_priority(&classes)?;
            let observed: Vec<_> = simulation.classes.iter().map(|s| s.mean_wait).collect();
            conservation = Some(verify_kleinrock(&classes, &observed, tolerance)?);
            (priority.mean_wait, priority.mean_sojourn)
        }
        QueueModel::ProcessorSharing(_) => (
            vec![0.0; classes.len()],
            processor_sharing(&classes)?.mean_sojourn,
        ),
    };
    let occupancy = |times: &[f64]| {
        finite(
            classes
                .iter()
                .zip(times)
                .map(|(c, t)| c.arrival_rate * t)
                .sum(),
        )
    };
    let mut class_wait = Vec::with_capacity(classes.len());
    let mut class_sojourn = Vec::with_capacity(classes.len());
    for ((&wait, &sojourn), s) in waits.iter().zip(&sojourns).zip(&simulation.classes) {
        let mut w = check(wait, s.mean_wait);
        let mut t = check(sojourn, s.mean_sojourn);
        w.passed &= s.count > 0;
        t.passed &= s.count > 0;
        class_wait.push(w);
        class_sojourn.push(t);
    }
    Ok(CrossVerification {
        mean_queue: check(occupancy(&waits)?, simulation.mean_queue),
        mean_number: check(occupancy(&sojourns)?, simulation.mean_number),
        little_queue: check(
            finite(simulation.arrival_rate * simulation.mean_wait)?,
            simulation.mean_queue,
        ),
        little_number: check(
            finite(simulation.arrival_rate * simulation.mean_sojourn)?,
            simulation.mean_number,
        ),
        simulation,
        approximate,
        class_wait,
        class_sojourn,
        conservation,
        wait_quantiles,
        sojourn_quantiles,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapacityClass {
    pub arrival_rate: f64,
    /// Blended input and output tokens for pricing and the TPM quota.
    pub tokens_per_request: f64,
    pub p99_seconds: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TierCost {
    /// Fixed cost of keeping the local machine available for the month.
    StrixHalo {
        amortization_usd: f64,
        energy_usd: f64,
    },
    Cloud {
        usd_per_million_tokens: f64,
        rpm: f64,
        tpm: f64,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct HybridTier {
    pub cost: TierCost,
    pub max_servers: usize,
    /// Per-server exponential service rates in input class order.
    pub service_rates: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Route {
    pub tier_index: usize,
    pub class_index: usize,
    pub servers: usize,
    pub arrival_rate: f64,
    /// Fraction of this class sent to this tier.
    pub fraction: f64,
    pub p99_seconds: f64,
    pub token_cost_usd: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HybridPlan {
    pub routes: Vec<Route>,
    /// Fractions of total requests, across all classes.
    pub alpha_local: f64,
    pub alpha_cloud: f64,
    pub monthly_usd: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HybridOutcome {
    Feasible(HybridPlan),
    Budget {
        minimum: HybridPlan,
        shortfall_usd: f64,
    },
    /// Maximum SLO-compliant throughput falls short even without a budget.
    Capacity {
        shortfall_rps: f64,
        /// One minimum-shortfall allocation, in input class order.
        unmet_rps: Vec<f64>,
        /// Positive when even unloaded service on the fastest tier is too slow.
        p99_floor_excess_seconds: Vec<f64>,
    },
}

#[derive(Clone, Copy)]
struct Pool {
    class: CapacityClass,
    mu: f64,
    usd_per_rps: f64,
}

impl Pool {
    fn meets(self, rate: f64, c: usize) -> Result<bool> {
        if c == 0 || rate >= self.mu * c as f64 {
            return Ok(false);
        }
        let queue = erlang_c(rate, self.mu, c)?;
        if c == 1 {
            Ok(queue.sojourn_quantile(0.99)? <= self.class.p99_seconds)
        } else {
            Ok(queue.sojourn_tail(self.class.p99_seconds) <= 1.0 - 0.99)
        }
    }

    fn capacity(self, c: usize) -> Result<f64> {
        if c == 0 || self.class.p99_seconds <= -(-0.99_f64).ln_1p() / self.mu {
            return Ok(0.0);
        }
        last_feasible(self.class.arrival_rate, |rate| self.meets(rate, c))
    }

    fn servers(self, rate: f64, mut hi: usize) -> Result<usize> {
        if rate == 0.0 {
            return Ok(0);
        }
        let mut lo = 0;
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if self.meets(rate, mid)? {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Ok(hi)
    }
}

// Continuous routing LP for one set of pool bounds. All constraints are
// upper bounds, so zero traffic gives a feasible initial slack basis.
// Two objective rows give lexicographic optimization without a big-M price:
// maximize admitted requests, then minimize monthly fees at that throughput.
struct RoutingLp {
    rows: Vec<Vec<f64>>,
    basis: Vec<usize>,
    variables: usize,
}

impl RoutingLp {
    fn new(pools: &[Pool], constraints: usize) -> Self {
        let variables = pools.len();
        let width = variables + constraints + 1;
        let mut rows = vec![vec![0.0; width]; constraints + 2];
        for (i, pool) in pools.iter().enumerate() {
            rows[constraints][i] = -1.0;
            rows[constraints + 1][i] = pool.usd_per_rps;
        }
        Self {
            rows,
            basis: Vec::with_capacity(constraints),
            variables,
        }
    }

    fn bound(&mut self, rhs: f64) -> &mut [f64] {
        let slack = self.variables + self.basis.len();
        let row = &mut self.rows[self.basis.len()];
        self.basis.push(slack);
        row[slack] = 1.;
        *row.last_mut().unwrap() = rhs;
        &mut row[..self.variables]
    }

    fn solve(mut self) -> Result<Vec<f64>> {
        let m = self.basis.len();
        let rhs = self.variables + m;
        // Bland's entering/leaving order resolves degenerate quota ties.
        while let Some(col) = (0..rhs)
            .find(|&j| self.rows[m][j] < 0. || (self.rows[m][j] == 0. && self.rows[m + 1][j] < 0.))
        {
            let ratio = |i: usize| self.rows[i][rhs] / self.rows[i][col];
            let pivot = (0..m)
                .filter(|&i| self.rows[i][col] > 0.)
                .min_by(|&i, &j| {
                    ratio(i)
                        .total_cmp(&ratio(j))
                        .then(self.basis[i].cmp(&self.basis[j]))
                })
                .ok_or(Overflow)?;
            self.basis[pivot] = col;
            let divisor = self.rows[pivot][col];
            for v in &mut self.rows[pivot] {
                *v = finite(*v / divisor)?;
            }
            let normalized = self.rows[pivot].clone();
            for (i, row) in self.rows.iter_mut().enumerate() {
                let k = row[col];
                if i == pivot || k == 0.0 {
                    continue;
                }
                for (j, (v, &x)) in row.iter_mut().zip(&normalized).enumerate() {
                    // Cancel roundoff in coefficients. Preserve small positive
                    // RHS values: even a tiny spill can incur a token charge.
                    let difference = finite((-k).mul_add(x, *v))?;
                    *v = if j != rhs && difference.abs() <= 16.0 * f64::EPSILON * v.abs() {
                        0.
                    } else {
                        difference
                    };
                }
            }
        }
        let mut values = vec![0.; rhs];
        for (i, j) in self.basis.iter().enumerate() {
            values[*j] = self.rows[i][rhs].max(0.);
        }
        Ok(values)
    }
}

struct RoutingProblem<'a> {
    classes: &'a [CapacityClass],
    tiers: &'a [HybridTier],
    // Tier-major, then class. Each pool is a possible routing edge.
    pools: Vec<Pool>,
    fixed_usd: f64,
}

struct Allocation {
    rates: Vec<f64>,
    servers: Vec<usize>,
    unmet: Vec<f64>,
    shortfall: f64,
    cost: f64,
}

impl<'a> RoutingProblem<'a> {
    fn new(classes: &'a [CapacityClass], tiers: &'a [HybridTier], seconds: f64) -> Result<Self> {
        if classes.is_empty()
            || tiers.is_empty()
            || !positive(seconds)
            || classes.iter().any(|c| {
                !positive(c.arrival_rate)
                    || !positive(c.tokens_per_request)
                    || !positive(c.p99_seconds)
            })
        {
            return Err(InvalidInput);
        }
        finite(classes.iter().map(|c| c.arrival_rate).sum())?;
        let mut fixed_usd = 0.;
        let mut pools = Vec::new();
        for (i, tier) in tiers.iter().enumerate() {
            if tier.max_servers == 0
                || tier.service_rates.len() != classes.len()
                || !tier.service_rates.iter().copied().all(positive)
            {
                return Err(InvalidInput);
            }
            let price = match tier.cost {
                TierCost::StrixHalo {
                    amortization_usd,
                    energy_usd,
                } if i == 0 && nonnegative(amortization_usd) && nonnegative(energy_usd) => {
                    fixed_usd = finite(amortization_usd + energy_usd)?;
                    0.
                }
                TierCost::Cloud {
                    usd_per_million_tokens,
                    rpm,
                    tpm,
                } if i > 0
                    && nonnegative(usd_per_million_tokens)
                    && nonnegative(rpm)
                    && nonnegative(tpm) =>
                {
                    usd_per_million_tokens
                }
                _ => return Err(InvalidInput),
            };
            for (&class, &mu) in classes.iter().zip(&tier.service_rates) {
                pools.push(Pool {
                    class,
                    mu,
                    usd_per_rps: finite(price * (seconds / 1e6) * class.tokens_per_request)?,
                });
            }
        }
        Ok(Self {
            classes,
            tiers,
            pools,
            fixed_usd,
        })
    }

    fn relax(&self, upper: &[usize]) -> Result<Allocation> {
        let n = self.classes.len();
        let edges = self.pools.len();
        let mut lp = RoutingLp::new(&self.pools, n + 2 * (self.tiers.len() - 1) + edges);
        for (k, class) in self.classes.iter().enumerate() {
            let row = lp.bound(class.arrival_rate);
            for j in (k..edges).step_by(n) {
                row[j] = 1.;
            }
        }
        for (t, tier) in self.tiers.iter().enumerate() {
            if let TierCost::Cloud { rpm, tpm, .. } = tier.cost {
                lp.bound(rpm / 60.)[t * n..(t + 1) * n].fill(1.);
                let row = lp.bound(tpm / 60.);
                for (k, class) in self.classes.iter().enumerate() {
                    row[t * n + k] = class.tokens_per_request;
                }
            }
        }
        let mut capacities = Vec::with_capacity(edges);
        for (j, pool) in self.pools.iter().enumerate() {
            let cap = pool.capacity(upper[j])?;
            capacities.push(cap);
            lp.bound(cap)[j] = 1.;
        }
        let solution = lp.solve()?;
        // The first n slacks are the class demand left unrouted.
        let unmet = solution[edges..edges + n].to_vec();
        let mut rates = Vec::with_capacity(edges);
        let mut servers = Vec::with_capacity(edges);
        let mut cost = 0.;
        for (j, pool) in self.pools.iter().enumerate() {
            let rate = solution[j].min(capacities[j]);
            cost += pool.usd_per_rps * rate;
            rates.push(rate);
            servers.push(pool.servers(rate, upper[j])?);
        }
        Ok(Allocation {
            rates,
            servers,
            shortfall: finite(unmet.iter().sum())?,
            unmet,
            cost: finite(self.fixed_usd + cost)?,
        })
    }

    // A relaxed solution may reserve more servers across a tier than it has.
    // Split a conflicting pool's integer domain in two and tighten its siblings
    // using the new minimum reservation. Both branches retain every possible
    // feasible allocation. The relaxed objective bounds all descendants.
    fn optimize(&self) -> Result<Allocation> {
        let n = self.classes.len();
        let upper: Vec<_> = self
            .tiers
            .iter()
            .flat_map(|t| std::iter::repeat_n(t.max_servers, n))
            .collect();
        let mut pending = vec![(vec![0usize; upper.len()], upper)];
        let mut best: Option<Allocation> = None;
        while let Some((lower, mut upper)) = pending.pop() {
            for (t, tier) in self.tiers.iter().enumerate() {
                let range = t * n..(t + 1) * n;
                let spare = tier.max_servers - lower[range.clone()].iter().sum::<usize>();
                for j in range {
                    upper[j] = upper[j].min(spare + lower[j]);
                }
            }
            let current = self.relax(&upper)?;
            if best
                .as_ref()
                .is_some_and(|b| (b.shortfall, b.cost) <= (current.shortfall, current.cost))
            {
                continue;
            }
            let mut conflict = None;
            for (t, tier) in self.tiers.iter().enumerate() {
                let range = t * n..(t + 1) * n;
                let used: u128 = range
                    .clone()
                    .map(|j| current.servers[j].max(lower[j]) as u128)
                    .sum();
                if used > tier.max_servers as u128 {
                    conflict = range.max_by_key(|&j| current.servers[j].saturating_sub(lower[j]));
                    break;
                }
            }
            if let Some(j) = conflict {
                let split = lower[j] + (current.servers[j] - lower[j]).div_ceil(2);
                let mut smaller = upper.clone();
                smaller[j] = split - 1;
                let mut larger = lower.clone();
                larger[j] = split;
                pending.push((lower, smaller));
                pending.push((larger, upper));
            } else {
                best = Some(current);
            }
        }
        best.ok_or(Overflow)
    }
}

/// Minimum cost under stationary, independently thinned Poisson arrivals.
/// Put the local tier first, followed by any number of cloud tiers. Each
/// nonempty route reserves an integer M/M/c pool and must meet its class's
/// sojourn P99. RPM and TPM constrain the sum of rates on a cloud tier.
///
/// Branch-and-bound over concurrency with continuous simplex subproblems
/// solves this model without a grid of traffic fractions. Like other mixed
/// integer programs it can be exponential in the number of conflicting pools.
/// Arithmetic and inversion of the exact Erlang tails use f64 precision.
/// The fixed local charge applies even if the machine sits idle.
pub fn optimize_hybrid(
    classes: &[CapacityClass],
    tiers: &[HybridTier],
    seconds_per_month: f64,
    budget_usd: f64,
) -> Result<HybridOutcome> {
    if !nonnegative(budget_usd) {
        return Err(InvalidInput);
    }
    let problem = RoutingProblem::new(classes, tiers, seconds_per_month)?;
    let allocation = problem.optimize()?;
    if allocation.shortfall > 0. {
        let p99_floor_excess_seconds = classes
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let fastest = tiers.iter().map(|t| t.service_rates[i]).fold(0., f64::max);
                finite((-(-0.99_f64).ln_1p() / fastest - c.p99_seconds).max(0.))
            })
            .collect::<Result<_>>()?;
        return Ok(HybridOutcome::Capacity {
            shortfall_rps: allocation.shortfall,
            unmet_rps: allocation.unmet,
            p99_floor_excess_seconds,
        });
    }
    let mut routes = Vec::new();
    let mut local = 0.;
    let mut cloud = 0.;
    for (j, &rate) in allocation.rates.iter().enumerate() {
        if rate == 0. {
            continue;
        }
        let tier_index = j / classes.len();
        let pool = problem.pools[j];
        let servers = allocation.servers[j];
        let p99_seconds = erlang_c(rate, pool.mu, servers)?.sojourn_quantile(0.99)?;
        if tier_index == 0 {
            local += rate;
        } else {
            cloud += rate;
        }
        routes.push(Route {
            tier_index,
            class_index: j % classes.len(),
            servers,
            arrival_rate: rate,
            fraction: rate / pool.class.arrival_rate,
            p99_seconds,
            token_cost_usd: rate * pool.usd_per_rps,
        });
    }
    let plan = HybridPlan {
        routes,
        alpha_local: local / (local + cloud),
        alpha_cloud: cloud / (local + cloud),
        monthly_usd: allocation.cost,
    };
    if allocation.cost > budget_usd {
        Ok(HybridOutcome::Budget {
            minimum: plan,
            shortfall_usd: allocation.cost - budget_usd,
        })
    } else {
        Ok(HybridOutcome::Feasible(plan))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0), "{a} vs {b}");
    }

    #[test]
    fn mm1_exact_reduction() {
        let q = erlang_c(2., 3., 1).unwrap();
        close(q.rho, 2. / 3.);
        close(q.p_wait, q.rho);
        close(q.mean_wait, 2. / 3.);
        close(q.mean_sojourn, 1.);
        close(q.mean_number, 2.);
        close(q.mean_queue, 4. / 3.);
        close(q.sojourn_quantile(0.99).unwrap(), 100_f64.ln());
        close(q.sojourn_cdf(2.).unwrap(), 1. - (-2_f64).exp());
    }

    #[test]
    fn two_server_known_solution_and_equal_rate_convolution() {
        let q = erlang_c(1., 1., 2).unwrap();
        close(q.p_wait, 1. / 3.);
        close(q.mean_wait, 1. / 3.);
        close(q.wait_cdf(0.).unwrap(), 2. / 3.);
        for t in [0., 0.25, 1., 2., 5., 100.] {
            close(q.sojourn_cdf(t).unwrap(), 1. - (-t).exp() * (1. + t / 3.));
        }
    }

    #[test]
    fn erlang_c_stable_at_five_hundred_servers() {
        let low = erlang_c(350., 1., 500).unwrap();
        let high = erlang_c(499., 1., 500).unwrap();
        assert!(low.p_wait > 0. && low.p_wait < 1e-10);
        assert!(high.p_wait > 0.94 && high.p_wait < 0.96);
        close(high.mean_wait, high.p_wait);
        assert!(high.little_law(1e-14).unwrap().verified);
    }

    #[test]
    fn waiting_quantiles_respect_atom_and_round_trip() {
        let q = erlang_c(3.8, 1., 4).unwrap();
        let atom = q.wait_cdf(0.).unwrap();
        close(q.wait_quantile(atom).unwrap(), 0.);
        let x = q.wait_percentiles().unwrap();
        for (p, t) in [(0.5, x.p50), (0.9, x.p90), (0.95, x.p95), (0.99, x.p99)] {
            close(q.wait_cdf(t).unwrap(), p);
        }
    }

    #[test]
    fn first_probability_above_atom_gives_positive_wait() {
        let q = erlang_c(0.75, 1., 1).unwrap();
        let p = q.wait_cdf(0.).unwrap().next_up();
        let t = q.wait_quantile(p).unwrap();
        assert!(t > 0.);
        assert_eq!(q.wait_cdf(t).unwrap(), p);
    }

    #[test]
    fn unequal_rate_sojourn_matches_direct_density_integration() {
        for rate in [0.5, 1.8] {
            let q = erlang_c(rate, 1., 2).unwrap();
            let t = 2_f64;
            let step = t / 100_000.;
            let mut cdf = (1. - q.p_wait) * (1. - (-t).exp());
            for i in 0..100_000 {
                let wait = step * (i as f64 + 0.5);
                let density = q.p_wait * q.slack * (-q.slack * wait).exp();
                cdf += density * (1. - (wait - t).exp()) * step;
            }
            close(q.sojourn_cdf(t).unwrap(), cdf);
        }
    }

    #[test]
    fn sojourn_inversion_handles_both_rate_orders_and_near_equality() {
        for rate in [0.1, 2. - 1e-13, 2., 2. + 1e-13, 2.9] {
            let q = erlang_c(rate, 1., 3).unwrap();
            let x = q.sojourn_percentiles().unwrap();
            for (p, t) in [(0.5, x.p50), (0.9, x.p90), (0.95, x.p95), (0.99, x.p99)] {
                close(q.sojourn_cdf(t).unwrap(), p);
                assert!(t > q.wait_quantile(p).unwrap());
            }
            close(q.sojourn_cdf(0.).unwrap(), 0.);
            close(q.sojourn_cdf(f64::MAX).unwrap(), 1.);
        }
    }

    #[test]
    fn extreme_tail_inversion_preserves_survival() {
        let q = erlang_c(19.99999, 2., 10).unwrap();
        let p = 1.0 - f64::EPSILON;
        let t = q.sojourn_quantile(p).unwrap();
        close(q.sojourn_tail(t) / (1. - p), 1.);
    }

    #[test]
    fn zero_demand_waits_vanish_and_service_remains() {
        for servers in [1, 2, 500] {
            let q = erlang_c(0., 2., servers).unwrap();
            close(q.p_wait, 0.);
            close(q.wait_quantile(0.999).unwrap(), 0.);
            close(q.sojourn_quantile(0.9).unwrap(), 10_f64.ln() / 2.);
            close(q.mean_number, 0.);
        }
        assert_eq!(
            min_servers_for_slo(0., 2., WaitSlo::Mean(0.), 5),
            Ok(Some(1))
        );
    }

    #[test]
    fn little_law_detects_inconsistent_measurements() {
        let mut q = erlang_c(1.3, 1., 2).unwrap();
        assert!(q.little_law(1e-12).unwrap().verified);
        q.mean_number += 0.1;
        let bad = q.little_law(1e-12).unwrap();
        assert!(!bad.verified);
        close(bad.system_residual, 0.1);
        assert!(q.little_law(-1.).is_err());
    }

    #[test]
    fn server_solver_finds_first_passing_mean_even_at_equality() {
        let limit = erlang_c(15., 2., 11).unwrap().mean_wait;
        assert_eq!(
            min_servers_for_slo(15., 2., WaitSlo::Mean(limit), 500),
            Ok(Some(11))
        );
        assert_eq!(
            min_servers_for_slo(15., 2., WaitSlo::Mean(limit), 10),
            Ok(None)
        );
    }

    #[test]
    fn server_solver_zero_quantile_requires_enough_idle_capacity() {
        let target = WaitSlo::Quantile {
            p: 0.99,
            seconds: 0.,
        };
        let c = min_servers_for_slo(450., 1., target, 600).unwrap().unwrap();
        assert!(erlang_c(450., 1., c).unwrap().p_wait <= 0.01);
        assert!(erlang_c(450., 1., c - 1).unwrap().p_wait > 0.01);
        assert_eq!(
            min_servers_for_slo(1., 1., WaitSlo::Mean(0.), 500),
            Ok(None)
        );
        assert_eq!(min_servers_for_slo(2., 1., target, 2), Ok(None));
    }

    #[test]
    fn server_solver_p99_meets_bound_and_predecessor_misses() {
        let target = WaitSlo::Quantile {
            p: 0.99,
            seconds: 0.5,
        };
        let c = min_servers_for_slo(10., 2., target, 50).unwrap().unwrap();
        let latency = |size| {
            erlang_c(10., 2., size)
                .unwrap()
                .wait_quantile(0.99)
                .unwrap()
        };
        assert!(latency(c) <= 0.5 && latency(c - 1) > 0.5);
    }

    #[test]
    fn rejects_unstable_rates_servers_and_nonfinite_values() {
        assert_eq!(erlang_c(2., 1., 2), Err(Unstable));
        assert_eq!(erlang_c(2.1, 1., 2), Err(Unstable));
        assert_eq!(erlang_c(1., 2., 0), Err(InvalidInput));
        assert_eq!(erlang_c(1., 0., 1), Err(InvalidInput));
        for v in [-1., f64::NAN, f64::INFINITY] {
            assert!(erlang_c(v, 1., 2).is_err());
            assert!(erlang_c(1., v, 2).is_err());
            assert!(min_servers_for_slo(1., 1., WaitSlo::Mean(v), 3).is_err());
            let q = erlang_c(0.1, 1., 1).unwrap();
            assert!(q.wait_cdf(v).is_err());
            assert!(q.sojourn_cdf(v).is_err());
            assert!(q.wait_quantile(v).is_err());
            assert!(q.sojourn_quantile(v).is_err());
        }
        assert!(erlang_c(1., 2., 1).unwrap().wait_quantile(1.).is_err());
    }

    #[test]
    fn kingman_poisson_matches_pk() {
        for v in [0., 0.25, 1., 4., 100.] {
            let service = ServiceMoments::from_scv(1.25, v).unwrap();
            close(
                kingman(0.6, 1., service).unwrap(),
                pollaczek_khinchine(0.6, service).unwrap().mean_wait,
            );
        }
    }

    #[test]
    fn whitt_markovian_matches_erlang_c() {
        let service = ServiceMoments::exponential(0.5).unwrap();
        for c in [1, 2, 8, 500] {
            let arrival = 1.95 * c as f64;
            close(
                whitt(arrival, 1., service, c).unwrap(),
                erlang_c(arrival, 2., c).unwrap().mean_wait,
            );
        }
    }

    #[test]
    fn variability_scaling_and_kingman_tail() {
        let service = ServiceMoments::deterministic(1.).unwrap();
        close(whitt(1.5, 0., service, 2).unwrap(), 0.);
        close(
            whitt(1.5, 4., service, 2).unwrap(),
            2. * erlang_c(1.5, 1., 2).unwrap().mean_wait,
        );
        close(kingman_tail(2., 0.95).unwrap(), 2. * 20_f64.ln());
        close(kingman_tail(2., 0.99).unwrap(), 2. * 100_f64.ln());
        assert!(kingman_tail(1., 1.).is_err());
        assert!(whitt(1., f64::NAN, service, 2).is_err());
        assert_eq!(whitt(2., 1., service, 2), Err(Unstable));
    }

    #[test]
    fn pooled_mgc_mixes_second_moments_and_class_service_times() {
        let classes = [
            TrafficClass {
                arrival_rate: 0.2,
                service: ServiceMoments::deterministic(1.).unwrap(),
            },
            TrafficClass {
                arrival_rate: 0.2,
                service: ServiceMoments::deterministic(3.).unwrap(),
            },
        ];
        let one = multi_class_mgc(&classes, 1).unwrap();
        close(one.pooled_service.scv(), 0.25);
        close(one.mean_wait, 5.);
        close(one.mean_sojourn[0], 6.);
        close(one.mean_sojourn[1], 8.);
        close(one.mean_number, 2.8);
        let two = multi_class_mgc(&classes, 2).unwrap();
        close(two.rho, 0.4);
        assert!(two.wait.p99 < one.wait.p99);
        assert!(multi_class_mgc(&[], 1).is_err());
    }

    fn token_workload() -> TokenWorkload {
        TokenWorkload {
            arrival_rate: 0.5,
            arrival_scv: 1.,
            prompt_tokens: 1000.,
            mean_output_tokens: 100.,
            output_scv: 0.,
            prefill_tps: 2000.,
            decode_tps: 100.,
            concurrency: 2,
            contention: 0.25,
        }
    }

    #[test]
    fn token_prefill_decode_and_deterministic_shift() {
        let t = token_workload().plan().unwrap();
        close(t.effective_decode_tps, 80.);
        close(t.mean_ttft, 0.5 + t.mean_wait);
        close(t.mean_response, t.mean_ttft + 1.25);
        close(t.response.p99, t.ttft.p99 + 1.25);
        close(t.response.p50, t.ttft.p50 + 1.25);
    }

    #[test]
    fn token_bursts_and_heavy_tails_increase_p99() {
        let mut w = token_workload();
        let base = w.plan().unwrap();
        w.arrival_scv = 3.;
        let burst = w.plan().unwrap();
        assert!(burst.ttft.p99 > base.ttft.p99);
        w.output_scv = 4.;
        let heavy = w.plan().unwrap();
        assert!(heavy.ttft.p99 > burst.ttft.p99);
        assert!(heavy.decode.p99 > burst.decode.p99);
        assert!(heavy.response.p99 > burst.response.p99);
        assert!(heavy.response.p99 > heavy.response.p95 && heavy.response.p95 > heavy.response.p50);
        close(heavy.rho, base.rho);
    }

    #[test]
    fn token_batch_slowdown_and_load_increase_tails() {
        let mut w = token_workload();
        w.output_scv = 2.;
        let fast = w.plan().unwrap();
        w.contention = 0.8;
        let slow = w.plan().unwrap();
        assert!(slow.decode.p99 > fast.decode.p99 && slow.ttft.p99 > fast.ttft.p99);
        w.arrival_rate = 0.8;
        assert!(w.plan().unwrap().response.p99 > slow.response.p99);
    }

    #[test]
    fn token_idle_uses_exact_marginal_percentiles() {
        let mut w = token_workload();
        w.arrival_rate = 0.;
        w.output_scv = 3.;
        let m = w.plan().unwrap();
        close(m.decode.p50, 1.25 / 2.);
        close(m.ttft.p99, 0.5);
        close(m.response.p99, m.ttft.p99 + m.decode.p99);
    }

    #[test]
    fn token_model_rejects_bad_inputs_and_saturation() {
        let w = token_workload();
        assert_eq!(
            TokenWorkload {
                arrival_rate: 3.,
                ..w
            }
            .plan(),
            Err(Unstable)
        );
        for invalid in [
            TokenWorkload {
                concurrency: 0,
                ..w
            },
            TokenWorkload {
                contention: 1.1,
                ..w
            },
            TokenWorkload {
                decode_tps: 0.,
                ..w
            },
            TokenWorkload {
                prefill_tps: f64::NAN,
                ..w
            },
            TokenWorkload {
                output_scv: -1.,
                ..w
            },
            TokenWorkload {
                arrival_rate: f64::INFINITY,
                ..w
            },
        ] {
            assert!(invalid.plan().is_err());
        }
    }

    #[test]
    fn raw_moments_and_scv_round_trip() {
        let service = ServiceMoments::new(1.5, 6.0).unwrap();
        close(service.scv(), 5.0 / 3.0);
        let restored = ServiceMoments::from_scv(1.5, service.scv()).unwrap();
        close(restored.mean, service.mean);
        close(restored.second, service.second);
    }

    #[test]
    fn invalid_moments_cannot_reach_the_queue() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(ServiceMoments::new(bad, 1.0).is_err());
            assert!(ServiceMoments::new(1.0, bad).is_err());
        }
        assert!(ServiceMoments::from_scv(1.0, -0.5).is_err());
        assert!(ServiceMoments::from_scv(1.0, f64::NAN).is_err());
        assert_eq!(ServiceMoments::exponential(f64::MAX), Err(Overflow));
        let impossible = ServiceMoments {
            mean: 2.0,
            second: 3.0,
        };
        assert_eq!(pollaczek_khinchine(0.1, impossible), Err(InvalidInput));
    }

    #[test]
    fn md1_wait_is_half_mm1_wait() {
        let md = pollaczek_khinchine(0.4, ServiceMoments::deterministic(1.25).unwrap()).unwrap();
        let mm = pollaczek_khinchine(0.4, ServiceMoments::exponential(1.25).unwrap()).unwrap();
        close(md.rho, 0.5);
        close(md.mean_wait, 0.625);
        close(mm.mean_wait, 2.0 * md.mean_wait);
        close(mm.mean_sojourn, 2.5);
        close(mm.mean_number, 1.0);
        close(md.mean_queue, 0.25);
    }

    #[test]
    fn erlang_stages_reduce_queue_delay() {
        let service = ServiceMoments::erlang(1.0, 4).unwrap();
        close(service.scv(), 0.25);
        close(pollaczek_khinchine(0.5, service).unwrap().mean_wait, 0.625);
        assert_eq!(
            ServiceMoments::erlang(1.0, 1),
            ServiceMoments::exponential(1.0)
        );
        assert!(ServiceMoments::erlang(1.0, 0).is_err());
    }

    #[test]
    fn h2_uses_mixture_of_second_moments() {
        let service = ServiceMoments::hyperexponential(0.25, 3.0, 1.0).unwrap();
        close(service.mean, 1.5);
        close(service.second, 6.0);
        assert!(service.scv() > 1.0);
        close(pollaczek_khinchine(0.25, service).unwrap().mean_wait, 1.2);
        for p in [-0.1, 1.1, f64::NAN] {
            assert!(ServiceMoments::hyperexponential(p, 3.0, 1.0).is_err());
        }
    }

    #[test]
    fn pareto_requires_finite_second_moment() {
        let service = ServiceMoments::pareto(2.0, 3.0).unwrap();
        close(service.mean, 3.0);
        close(service.second, 12.0);
        close(pollaczek_khinchine(0.25, service).unwrap().mean_wait, 6.0);
        assert!(ServiceMoments::pareto(1.0, 2.0).is_err());
        assert!(ServiceMoments::pareto(1.0, f64::INFINITY).is_err());
    }

    #[test]
    fn bounded_pareto_logarithmic_limits() {
        let one = ServiceMoments::bounded_pareto(1.0, 2.0, 1.0).unwrap();
        let two = ServiceMoments::bounded_pareto(1.0, 2.0, 2.0).unwrap();
        close(one.mean, 2.0 * 2.0_f64.ln());
        close(one.second, 2.0);
        close(two.mean, 4.0 / 3.0);
        close(two.second, 8.0 * 2.0_f64.ln() / 3.0);
        let near = ServiceMoments::bounded_pareto(1.0, 2.0, 2.0 + 1e-12).unwrap();
        close(near.second, two.second);
        assert!(ServiceMoments::bounded_pareto(2.0, 1.0, 1.0).is_err());
    }

    #[test]
    fn bounded_pareto_heavy_tail_and_narrow_support() {
        let heavy = ServiceMoments::bounded_pareto(1.0, 100.0, 0.5).unwrap();
        close(heavy.mean, 10.0);
        close(heavy.second, 370.0);
        assert!(heavy.scv() > 1.0);
        let narrow = ServiceMoments::bounded_pareto(2.0, 2.0 + 1e-9, 0.5).unwrap();
        close(narrow.mean, 2.0 + 5e-10);
        close(narrow.scv(), 0.0);
    }

    #[test]
    fn mg1_idle_and_unstable_boundaries() {
        let service = ServiceMoments::deterministic(2.0).unwrap();
        let idle = pollaczek_khinchine(0.0, service).unwrap();
        close(idle.mean_wait, 0.0);
        close(idle.mean_sojourn, 2.0);
        for rate in [0.5, 0.51] {
            assert_eq!(pollaczek_khinchine(rate, service), Err(Unstable));
        }
        for rate in [-0.1, f64::NAN, f64::INFINITY] {
            assert_eq!(pollaczek_khinchine(rate, service), Err(InvalidInput));
        }
    }

    fn priority_pair() -> [TrafficClass; 2] {
        [
            TrafficClass {
                arrival_rate: 0.2,
                service: ServiceMoments::deterministic(1.0).unwrap(),
            },
            TrafficClass {
                arrival_rate: 0.1,
                service: ServiceMoments::exponential(2.0).unwrap(),
            },
        ]
    }

    #[test]
    fn cobham_includes_residual_service_from_lower_priorities() {
        let report = non_preemptive_priority(&priority_pair()).unwrap();
        close(report.rho, 0.4);
        close(report.mean_wait[0], 0.5 / 0.8);
        close(report.mean_wait[1], 0.5 / (0.8 * 0.6));
        close(report.mean_sojourn[1], 2.0 + report.mean_wait[1]);
    }

    #[test]
    fn kleinrock_conservation_survives_priority_reordering() {
        let mut classes = priority_pair().to_vec();
        classes.push(TrafficClass {
            arrival_rate: 0.2,
            service: ServiceMoments::erlang(0.5, 2).unwrap(),
        });
        for _ in 0..3 {
            let report = non_preemptive_priority(&classes).unwrap();
            let certificate = verify_kleinrock(&classes, &report.mean_wait, 1e-12).unwrap();
            assert!(certificate.passed);
            close(certificate.weighted_wait, 0.5375);
            close(certificate.target, report.conservation_target);
            classes.rotate_left(1);
        }
    }

    #[test]
    fn kleinrock_detects_inconsistent_or_invalid_measurements() {
        let classes = priority_pair();
        let certificate = verify_kleinrock(&classes, &[0.0, 0.0], 0.01).unwrap();
        assert!(!certificate.passed);
        close(certificate.relative_error, 1.0);
        assert!(verify_kleinrock(&classes, &[0.5], 0.01).is_err());
        assert!(verify_kleinrock(&classes, &[0.5, f64::NAN], 0.01).is_err());
        assert!(verify_kleinrock(&classes, &[0.5, 1.0], -0.01).is_err());
    }

    #[test]
    fn preemptive_resume_protects_high_priority_and_stretches_lower_service() {
        let classes = priority_pair();
        let np = non_preemptive_priority(&classes).unwrap();
        let pr = preemptive_resume_priority(&classes).unwrap();
        close(pr.mean_wait[0], 0.1 / 0.8);
        assert!(pr.mean_wait[0] < np.mean_wait[0]);
        close(pr.mean_initial_wait[1], np.mean_wait[1]);
        close(pr.mean_sojourn[1], pr.mean_initial_wait[1] + 2.0 / 0.8);
        close(pr.mean_wait[1], pr.mean_sojourn[1] - 2.0);
        assert!(pr.mean_wait[1] > np.mean_wait[1]);
    }

    #[test]
    fn single_class_priority_reduces_to_pk() {
        let classes = [priority_pair()[1]];
        let ordinary = pollaczek_khinchine(classes[0].arrival_rate, classes[0].service).unwrap();
        close(
            non_preemptive_priority(&classes).unwrap().mean_wait[0],
            ordinary.mean_wait,
        );
        close(
            preemptive_resume_priority(&classes).unwrap().mean_sojourn[0],
            ordinary.mean_sojourn,
        );
    }

    #[test]
    fn aggregate_overload_and_empty_classes_rejected() {
        let mut classes = priority_pair();
        classes[1].arrival_rate = 0.4;
        assert_eq!(processor_sharing(&classes), Err(Unstable));
        assert_eq!(non_preemptive_priority(&classes), Err(Unstable));
        assert_eq!(preemptive_resume_priority(&classes), Err(Unstable));
        assert_eq!(processor_sharing(&[]), Err(InvalidInput));
        assert_eq!(non_preemptive_priority(&[]), Err(InvalidInput));
    }

    #[test]
    fn processor_sharing_is_insensitive_to_service_variance() {
        let mut classes = priority_pair();
        let baseline = processor_sharing(&classes).unwrap();
        classes[0].service = ServiceMoments::exponential(1.0).unwrap();
        classes[1].service = ServiceMoments::hyperexponential(0.5, 3.5, 0.5).unwrap();
        assert_eq!(baseline, processor_sharing(&classes).unwrap());
        close(baseline.conditional_sojourn(3.0).unwrap(), 5.0);
        close(baseline.mean_number, 2.0 / 3.0);
        let jobs: f64 = classes
            .iter()
            .zip(baseline.mean_sojourn)
            .map(|(c, t)| c.arrival_rate * t)
            .sum();
        close(jobs, baseline.mean_number);
    }

    #[test]
    fn processor_sharing_streams_scale_with_spare_capacity() {
        let ps = processor_sharing(&priority_pair()).unwrap();
        let rates = ps.token_rates(&[100.0, 50.0]).unwrap();
        close(rates[0], 60.0);
        close(rates[1], 30.0);
        close(ps.effective_service_rate[1], 0.3);
        assert!(ps.token_rates(&[1.0]).is_err());
        assert!(ps.token_rates(&[1.0, f64::INFINITY]).is_err());
        assert!(ps.conditional_sojourn(-1.0).is_err());
    }

    fn scale_policy() -> AutoscalerPolicy {
        AutoscalerPolicy {
            interval_seconds: 900,
            service_rate: 10.0,
            min_servers: 1,
            max_servers: 6,
            scale_down_utilization: 0.25,
            scale_up_utilization: 0.75,
            cooldown_intervals: 0,
            p99_target_seconds: 2.0,
            server_interval_microusd: 100,
            hourly_budget_microusd: 2400,
            monthly_budget_microusd: 1_000_000,
        }
    }

    fn server_trace(report: &AutoscalerReport) -> Vec<usize> {
        report.intervals.iter().map(|step| step.servers).collect()
    }

    #[test]
    fn autoscaler_diurnal_fivefold_burst_respects_both_caps() {
        let mut policy = scale_policy();
        policy.hourly_budget_microusd = 850;
        policy.monthly_budget_microusd = 7500;
        let mut trace = [6.0; 96];
        trace[32..64].fill(30.0);
        let report = verify_autoscaler(policy, &trace).unwrap();
        assert_eq!(report.budget_overruns, 0);
        assert_eq!(report.total_spent_microusd, 7500);
        assert_eq!(report.peak_servers, 4);
        assert!(report.budget_limited_intervals > 0);
        let hourly_peak = report
            .intervals
            .windows(4)
            .map(|w| w.iter().map(|s| s.servers as u64 * 100).sum::<u64>())
            .max()
            .unwrap();
        assert_eq!(report.peak_hourly_spend_microusd, hourly_peak);
        assert!(hourly_peak <= policy.hourly_budget_microusd);
    }

    #[test]
    fn autoscaler_rolling_cap_spans_clock_hour_boundaries() {
        let mut policy = scale_policy();
        policy.min_servers = 0;
        policy.hourly_budget_microusd = 400;
        let report = verify_autoscaler(policy, &[0., 0., 0., 30., 30., 30., 30., 30.]).unwrap();
        assert_eq!(server_trace(&report), [0, 0, 0, 4, 0, 0, 0, 4]);
        assert_eq!(report.budget_limited_intervals, 3);
        close(report.slo_compliance_fraction, 2. / 5.);
    }

    #[test]
    fn autoscaler_cannot_buy_fraction_of_a_server() {
        let mut policy = scale_policy();
        policy.server_interval_microusd = 333;
        policy.monthly_budget_microusd = 1331;
        let report = verify_autoscaler(policy, &[30., 1.]).unwrap();
        assert_eq!(server_trace(&report), [3, 0]);
        assert_eq!(report.total_spent_microusd, 999);
        close(report.slo_compliance_fraction, 0.);
    }

    #[test]
    fn autoscaler_zero_price_preserves_free_capacity() {
        let mut policy = scale_policy();
        policy.server_interval_microusd = 0;
        policy.hourly_budget_microusd = 0;
        policy.monthly_budget_microusd = 0;
        let report = verify_autoscaler(policy, &[30., 2.]).unwrap();
        assert_eq!(server_trace(&report), [4, 1]);
        assert_eq!(report.total_spent_microusd, 0);
        close(report.slo_compliance_fraction, 1.);
    }

    #[test]
    fn autoscaler_cooldown_reduces_reversals() {
        let mut policy = scale_policy();
        let trace = [20., 1., 20., 1., 20., 1.];
        let eager = verify_autoscaler(policy, &trace).unwrap();
        policy.cooldown_intervals = 2;
        let held = verify_autoscaler(policy, &trace).unwrap();
        assert_eq!(eager.oscillations, 5);
        assert_eq!(held.oscillations, 1);
        assert_eq!(held.scale_events, 2);
        assert_eq!(server_trace(&held), [3, 3, 3, 1, 1, 1]);
    }

    #[test]
    fn autoscaler_hysteresis_holds_at_both_thresholds() {
        let report = verify_autoscaler(scale_policy(), &[15., 5., 8., 15., 4.]).unwrap();
        assert_eq!(server_trace(&report), [2, 2, 2, 2, 1]);
    }

    #[test]
    fn autoscaler_idle_trace_can_scale_to_zero() {
        let mut policy = scale_policy();
        policy.min_servers = 0;
        let report = verify_autoscaler(policy, &[0.; 4]).unwrap();
        assert_eq!(report.peak_servers, 0);
        assert_eq!(report.total_spent_microusd, 0);
        close(report.slo_compliance_fraction, 1.);
    }

    #[test]
    fn autoscaler_budget_overrides_minimum_and_cooldown() {
        let mut policy = scale_policy();
        policy.cooldown_intervals = 10;
        policy.hourly_budget_microusd = 300;
        let report = verify_autoscaler(policy, &[20., 1., 1., 1., 1.]).unwrap();
        assert_eq!(server_trace(&report), [3, 0, 0, 0, 1]);
        assert_eq!(report.budget_overruns, 0);
        assert_eq!(report.peak_hourly_spend_microusd, 300);
    }

    #[test]
    fn autoscaler_separates_slow_and_unstable_intervals_from_idle() {
        let mut policy = scale_policy();
        policy.max_servers = 1;
        policy.p99_target_seconds = 1.0;
        let report = verify_autoscaler(policy, &[1., 6., 10., 20., 0.]).unwrap();
        close(report.intervals[1].p99_seconds.unwrap(), 100_f64.ln() / 4.);
        assert!(!report.intervals[1].slo_met);
        assert_eq!(report.intervals[2].p99_seconds, None);
        assert!(!report.intervals[2].slo_met);
        assert!(report.intervals[4].slo_met);
        close(report.slo_compliance_fraction, 0.25);
    }

    #[test]
    fn autoscaler_extreme_prices_are_capped_before_multiplication() {
        let mut policy = scale_policy();
        policy.server_interval_microusd = u64::MAX;
        policy.hourly_budget_microusd = u64::MAX;
        policy.monthly_budget_microusd = u64::MAX;
        let report = verify_autoscaler(policy, &[30.; 6]).unwrap();
        assert_eq!(server_trace(&report), [1, 0, 0, 0, 0, 0]);
        assert_eq!(report.total_spent_microusd, u64::MAX);
    }

    #[test]
    fn autoscaler_rejects_bad_arrival_traces() {
        assert_eq!(verify_autoscaler(scale_policy(), &[]), Err(InvalidInput));
        for rate in [-1., f64::NAN, f64::INFINITY] {
            assert_eq!(
                verify_autoscaler(scale_policy(), &[1., rate]),
                Err(InvalidInput)
            );
        }
    }

    #[test]
    fn autoscaler_validates_thresholds_rates_and_intervals() {
        let p = scale_policy();
        for policy in [
            AutoscalerPolicy {
                interval_seconds: 0,
                ..p
            },
            AutoscalerPolicy {
                interval_seconds: 301,
                ..p
            },
            AutoscalerPolicy {
                scale_up_utilization: 1.,
                ..p
            },
            AutoscalerPolicy {
                scale_down_utilization: 0.75,
                ..p
            },
            AutoscalerPolicy {
                max_servers: 0,
                ..p
            },
            AutoscalerPolicy {
                min_servers: 7,
                ..p
            },
            AutoscalerPolicy {
                p99_target_seconds: f64::INFINITY,
                ..p
            },
            AutoscalerPolicy {
                service_rate: f64::NAN,
                ..p
            },
            AutoscalerPolicy {
                service_rate: 0.,
                ..p
            },
        ] {
            assert_eq!(verify_autoscaler(policy, &[1.]), Err(InvalidInput));
        }
    }

    fn sim_config(samples: usize) -> SimulationConfig {
        SimulationConfig {
            seed: 8128,
            warmup: 4_000,
            samples,
        }
    }

    fn fcfs(interarrival: Distribution, service: Distribution, servers: usize) -> QueueModel {
        QueueModel::Fcfs {
            interarrival,
            service,
            servers,
        }
    }

    fn sim_h2() -> Distribution {
        Distribution::Hyperexponential {
            probability: 0.8,
            mean1: 0.5,
            mean2: 3.0,
        }
    }

    fn verify_sample(model: QueueModel, tolerance: f64) -> CrossVerification {
        let v = cross_verify(&model, sim_config(150_000), tolerance).unwrap();
        assert!(v.passed(), "{v:#?}");
        assert!(!v.approximate);
        v
    }

    #[test]
    fn des_mm3_matches_means_and_both_quantile_curves() {
        let v = verify_sample(
            fcfs(
                Distribution::Exponential(1.0 / 2.4),
                Distribution::Exponential(1.0),
                3,
            ),
            0.08,
        );
        assert!(v.wait_quantiles.unwrap().iter().all(|q| q.passed));
        assert!(v.sojourn_quantiles.unwrap().iter().all(|q| q.passed));
        close(
            v.class_wait[0].predicted,
            erlang_c(2.4, 1.0, 3).unwrap().mean_wait,
        );
    }

    #[test]
    fn des_mm1_captures_zero_wait_atom() {
        let v = verify_sample(
            fcfs(
                Distribution::Exponential(2.5),
                Distribution::Exponential(1.0),
                1,
            ),
            0.055,
        );
        assert_eq!(v.simulation.wait_quantiles.p50, 0.0);
        assert!(v.simulation.wait_quantiles.p90 > 0.0);
    }

    #[test]
    fn des_md1_matches_pollaczek_khinchine() {
        let v = verify_sample(
            fcfs(
                Distribution::Exponential(2.0),
                Distribution::Deterministic(1.0),
                1,
            ),
            0.04,
        );
        close(v.class_wait[0].predicted, 0.5);
        assert!(v.wait_quantiles.is_none());
    }

    #[test]
    fn des_mh2_matches_high_variance_wait() {
        let v = verify_sample(fcfs(Distribution::Exponential(2.0), sim_h2(), 1), 0.07);
        close(v.class_wait[0].predicted, 2.0);
        assert!(v.simulation.wait_quantiles.p99 > 10.0);
    }

    #[test]
    fn des_erlang_service_reduces_wait_at_fixed_load() {
        let service = Distribution::Erlang {
            mean: 1.0,
            stages: 4,
        };
        let v = verify_sample(fcfs(Distribution::Exponential(2.0), service, 1), 0.05);
        close(v.class_wait[0].predicted, 0.625);
    }

    fn sim_streams() -> Vec<SimClass> {
        vec![
            SimClass {
                arrival_rate: 0.3,
                service: Distribution::Deterministic(0.5),
            },
            SimClass {
                arrival_rate: 0.2,
                service: Distribution::Exponential(1.5),
            },
            SimClass {
                arrival_rate: 0.15,
                service: Distribution::Erlang {
                    mean: 1.0,
                    stages: 3,
                },
            },
        ]
    }

    #[test]
    fn des_priority_matches_cobham_and_kleinrock() {
        let v = verify_sample(QueueModel::NonPreemptivePriority(sim_streams()), 0.07);
        assert!(v.conservation.unwrap().relative_error < 0.05);
        assert!(v
            .class_wait
            .windows(2)
            .all(|pair| pair[0].measured < pair[1].measured));
    }

    #[test]
    fn des_ps_class_slowdowns_agree_across_service_laws() {
        let v = verify_sample(QueueModel::ProcessorSharing(sim_streams()), 0.06);
        assert_eq!(v.simulation.mean_wait, 0.0);
        assert_eq!(v.simulation.mean_queue, 0.0);
        assert!((v.simulation.mean_number - 1.5).abs() < 0.08);
        for (s, class) in v.class_sojourn.iter().zip(sim_streams()) {
            assert!((s.measured / class.service.moments().unwrap().mean - 2.5).abs() < 0.15);
        }
    }

    #[test]
    fn des_ps_accounts_for_arrivals_after_sample_cutoff() {
        let model = QueueModel::ProcessorSharing(vec![SimClass {
            arrival_rate: 0.5,
            service: Distribution::Deterministic(1.0),
        }]);
        // Seed 5 gives a second arrival after d = 0.56922... and then
        // 2.91593... seconds without arrivals. Both jobs take d + 2(1-d).
        for warmup in [0, 1] {
            let one = simulate(
                &model,
                SimulationConfig {
                    seed: 5,
                    warmup,
                    samples: 1,
                },
            )
            .unwrap();
            close(one.mean_sojourn, 2.0 - 0.5692215452155196);
            close(one.mean_wait, 0.0);
        }
    }

    #[test]
    fn des_little_law_uses_independent_time_integrals() {
        let model = fcfs(
            Distribution::Deterministic(4.0),
            Distribution::Deterministic(1.0),
            1,
        );
        let cold = cross_verify(
            &model,
            SimulationConfig {
                seed: 0,
                warmup: 0,
                samples: 1,
            },
            0.0,
        )
        .unwrap();
        assert!(!cold.little_number.passed);
        close(cold.little_number.measured, 0.0);
        let warm = cross_verify(&model, sim_config(20), 0.0).unwrap();
        assert!(warm.passed());
        close(warm.little_number.measured, 0.25);
        assert_eq!(warm.simulation.classes[0].count, 20);
    }

    #[test]
    fn des_gg1_rng_reproducibility_and_approximation_flag() {
        let model = fcfs(
            Distribution::Gamma {
                mean: 2.0,
                shape: 0.75,
            },
            Distribution::Gamma {
                mean: 1.0,
                shape: 1.5,
            },
            1,
        );
        let config = sim_config(15_000);
        let a = cross_verify(&model, config, 0.0).unwrap();
        assert!(a.approximate);
        assert!(!a.passed());
        assert_eq!(a.simulation, simulate(&model, config).unwrap());
        assert_ne!(
            a.simulation,
            simulate(&model, SimulationConfig { seed: 3, ..config }).unwrap()
        );
        close(a.class_wait[0].predicted, 1.0);
        assert!((a.simulation.arrival_rate - 0.5).abs() < 0.02);
        assert!((a.simulation.mean_sojourn - a.simulation.mean_wait - 1.0).abs() < 0.025);
    }

    #[test]
    fn des_bursty_arrivals_outwait_regular_arrivals() {
        let run = |arrivals| {
            simulate(
                &fcfs(arrivals, Distribution::Deterministic(0.6), 1),
                sim_config(20_000),
            )
            .unwrap()
        };
        let regular = run(Distribution::Erlang {
            mean: 1.0,
            stages: 4,
        });
        let bursty = run(sim_h2());
        assert!(bursty.mean_wait > regular.mean_wait * 4.0);
        assert!(bursty.wait_quantiles.p95 > regular.wait_quantiles.p95);
    }

    #[test]
    fn des_rejects_bad_durations_and_unstable_models() {
        for law in [
            Distribution::Gamma {
                mean: 1.0,
                shape: f64::NAN,
            },
            Distribution::Erlang {
                mean: 1.0,
                stages: 0,
            },
            Distribution::Exponential(f64::INFINITY),
            Distribution::Deterministic(-1.0),
        ] {
            assert!(simulate(&fcfs(law, sim_h2(), 1), sim_config(10)).is_err());
        }
        assert_eq!(
            simulate(&fcfs(sim_h2(), sim_h2(), 1), sim_config(10)),
            Err(Unstable)
        );
        assert_eq!(
            simulate(&fcfs(sim_h2(), sim_h2(), 0), sim_config(10)),
            Err(InvalidInput)
        );
        assert_eq!(
            simulate(&QueueModel::ProcessorSharing(vec![]), sim_config(10)),
            Err(InvalidInput)
        );
    }

    #[test]
    fn des_rejects_invalid_sample_counts_and_tolerances() {
        let model = QueueModel::NonPreemptivePriority(sim_streams());
        assert_eq!(simulate(&model, sim_config(0)), Err(InvalidInput));
        assert_eq!(simulate(&model, sim_config(usize::MAX)), Err(Overflow));
        for tol in [-0.1, f64::INFINITY, f64::NAN] {
            assert_eq!(cross_verify(&model, sim_config(1), tol), Err(InvalidInput));
        }
    }

    #[test]
    fn des_unsampled_class_cannot_be_certified() {
        let model = QueueModel::ProcessorSharing(sim_streams());
        let v = cross_verify(&model, sim_config(1), 100.0).unwrap();
        assert!(!v.passed());
        assert_eq!(v.class_sojourn.iter().filter(|c| !c.passed).count(), 2);
    }

    fn capacity_class(rate: f64, tokens: f64) -> CapacityClass {
        CapacityClass {
            arrival_rate: rate,
            tokens_per_request: tokens,
            p99_seconds: 100_f64.ln(),
        }
    }

    fn halo(max_servers: usize, service_rates: &[f64]) -> HybridTier {
        HybridTier {
            cost: TierCost::StrixHalo {
                amortization_usd: 6.,
                energy_usd: 4.,
            },
            max_servers,
            service_rates: service_rates.to_vec(),
        }
    }

    fn cloud(price: f64, rpm: f64, tpm: f64, service_rates: &[f64]) -> HybridTier {
        HybridTier {
            cost: TierCost::Cloud {
                usd_per_million_tokens: price,
                rpm,
                tpm,
            },
            max_servers: service_rates.len() * 2,
            service_rates: service_rates.to_vec(),
        }
    }

    fn routing(classes: &[CapacityClass], tiers: &[HybridTier]) -> HybridPlan {
        let outcome = optimize_hybrid(classes, tiers, 1e6, 1e9).unwrap();
        let HybridOutcome::Feasible(plan) = outcome else {
            panic!("expected feasible, got {outcome:?}")
        };
        for (i, c) in classes.iter().enumerate() {
            let routes = plan.routes.iter().filter(|r| r.class_index == i);
            close(routes.clone().map(|r| r.fraction).sum(), 1.);
            close(routes.clone().map(|r| r.arrival_rate).sum(), c.arrival_rate);
            for r in routes {
                assert!(r.p99_seconds <= c.p99_seconds);
                let q = erlang_c(
                    r.arrival_rate,
                    tiers[r.tier_index].service_rates[i],
                    r.servers,
                )
                .unwrap();
                close(q.sojourn_quantile(0.99).unwrap(), r.p99_seconds);
            }
        }
        for (i, t) in tiers.iter().enumerate() {
            let routes = plan.routes.iter().filter(|r| r.tier_index == i);
            assert!(routes.clone().map(|r| r.servers).sum::<usize>() <= t.max_servers);
            if let TierCost::Cloud { rpm, tpm, .. } = t.cost {
                assert!(routes.clone().map(|r| r.arrival_rate * 60.).sum::<f64>() <= rpm + 1e-8);
                assert!(
                    routes
                        .map(|r| r.arrival_rate * 60. * classes[r.class_index].tokens_per_request)
                        .sum::<f64>()
                        <= tpm + 1e-8
                );
            }
        }
        close(plan.alpha_local + plan.alpha_cloud, 1.);
        close(
            plan.monthly_usd,
            10. + plan.routes.iter().map(|r| r.token_cost_usd).sum::<f64>(),
        );
        plan
    }

    #[test]
    fn hybrid_free_local_to_continuous_slo_knee() {
        // At P99 = ln(100), an M/M/1 pool can accept μ - 1 jobs per second.
        let plan = routing(
            &[capacity_class(5., 10.)],
            &[halo(1, &[3.375]), cloud(2., 600., 6000., &[10.])],
        );
        close(plan.alpha_local, 2.375 / 5.);
        close(plan.routes[0].p99_seconds, 100_f64.ln());
        close(plan.monthly_usd, 10. + 2.625 * 10. * 2.);
    }

    #[test]
    fn hybrid_spills_to_cheapest_tier_then_next_under_rpm() {
        let plan = routing(
            &[capacity_class(5., 10.)],
            &[
                halo(1, &[2.]),
                cloud(3., 600., 6000., &[10.]),
                cloud(1., 90., 6000., &[10.]),
            ],
        );
        close(plan.routes[0].arrival_rate, 1.);
        close(plan.routes[1].arrival_rate, 2.5);
        close(plan.routes[2].arrival_rate, 1.5);
        close(plan.monthly_usd, 100.);
    }

    #[test]
    fn hybrid_uses_tpm_across_all_classes() {
        let plan = routing(
            &[capacity_class(4., 10.), capacity_class(4., 100.)],
            &[
                halo(1, &[0.1, 0.1]),
                cloud(0.25, 180., 12600., &[10., 10.]),
                cloud(1., 600., 60000., &[10., 10.]),
            ],
        );
        close(plan.alpha_local, 0.);
        // The cheaper tier handles exactly 210 of the 440 tokens/s.
        close(plan.monthly_usd, 10. + 0.25 * 210. + 230.);
    }

    #[test]
    fn hybrid_reserves_local_for_class_with_highest_avoided_spend() {
        let plan = routing(
            &[capacity_class(1., 10.), capacity_class(1., 500.)],
            &[halo(1, &[3., 3.]), cloud(2., 600., 60000., &[5., 5.])],
        );
        assert_eq!(plan.routes[0].class_index, 1);
        assert_eq!(plan.routes[0].tier_index, 0);
        close(plan.monthly_usd, 30.);
    }

    #[test]
    fn hybrid_reassigns_cheap_quota_to_only_eligible_class() {
        let plan = routing(
            &[capacity_class(1., 100.), capacity_class(1., 10.)],
            &[
                halo(1, &[0.1, 0.1]),
                cloud(0.1, 60., 60000., &[4., 4.]),
                cloud(5., 60., 60000., &[4., 0.1]),
            ],
        );
        close(plan.monthly_usd, 511.);
        assert_eq!(plan.routes[0].class_index, 1);
        assert_eq!(plan.routes[1].class_index, 0);
    }

    #[test]
    fn hybrid_shared_ceiling_uses_minimal_servers_per_route() {
        let plan = routing(
            &[capacity_class(2.5, 50.), capacity_class(0.5, 50.)],
            &[halo(3, &[2., 2.])],
        );
        assert_eq!(plan.routes[0].servers, 2);
        assert_eq!(plan.routes[1].servers, 1);
        close(plan.alpha_local, 1.);
        close(plan.monthly_usd, 10.);
    }

    #[test]
    fn hybrid_strict_budget_and_exact_shortfall() {
        let classes = [capacity_class(1., 100.)];
        let tiers = [halo(1, &[0.5]), cloud(1., 120., 12000., &[4.])];
        let plan = routing(&classes, &tiers);
        close(plan.monthly_usd, 110.);
        let at_cap = optimize_hybrid(&classes, &tiers, 1e6, plan.monthly_usd).unwrap();
        assert_eq!(at_cap, HybridOutcome::Feasible(plan.clone()));
        let over = optimize_hybrid(&classes, &tiers, 1e6, plan.monthly_usd.next_down()).unwrap();
        assert!(matches!(over,HybridOutcome::Budget{shortfall_usd,..} if shortfall_usd > 0.));
        let HybridOutcome::Budget {
            shortfall_usd,
            minimum,
        } = optimize_hybrid(&classes, &tiers, 1e6, 90.).unwrap()
        else {
            panic!()
        };
        close(shortfall_usd, 20.);
        assert_eq!(minimum, plan);
    }

    #[test]
    fn hybrid_charges_even_one_ulp_of_spill_above_quota() {
        let classes = [capacity_class(1_f64.next_up(), 1.)];
        let tiers = [
            halo(1, &[0.1]),
            cloud(0., 60., 1000., &[5.]),
            cloud(1e12, 1000., 1000., &[5.]),
        ];
        let HybridOutcome::Budget { shortfall_usd, .. } =
            optimize_hybrid(&classes, &tiers, 1e6, 10.).unwrap()
        else {
            panic!()
        };
        close(shortfall_usd, f64::EPSILON * 1e12);
    }

    #[test]
    fn hybrid_keeps_strict_class_off_slow_tier() {
        let classes = [
            CapacityClass {
                p99_seconds: 1.,
                ..capacity_class(1., 100.)
            },
            capacity_class(1., 20.),
        ];
        let tiers = [halo(3, &[3., 3.]), cloud(1., 120., 12000., &[10., 10.])];
        let plan = routing(&classes, &tiers);
        assert_eq!(plan.routes.len(), 2);
        assert_eq!(plan.routes[0].class_index, 1);
        assert_eq!(plan.routes[1].class_index, 0);
        close(plan.monthly_usd, 110.);
    }

    #[test]
    fn hybrid_shared_quotas_match_two_class_closed_form_in_either_tier_order() {
        let mut rng = SplitMix64(305);
        for _ in 0..64 {
            let big = capacity_class(1. + rng.uniform(), 500. + rng.uniform() * 500.);
            let small = capacity_class(1. + rng.uniform(), 50. + rng.uniform() * 50.);
            let demand = big.arrival_rate * big.tokens_per_request
                + small.arrival_rate * small.tokens_per_request;
            let requests = (big.arrival_rate + small.arrival_rate) * rng.uniform();
            let tokens = demand * rng.uniform();
            // The token discount is maximized by spending cheap requests
            // on the longer jobs first, up to the shared token quota.
            let max_discount = tokens.min(
                requests.min(big.arrival_rate) * big.tokens_per_request
                    + (requests - big.arrival_rate).max(0.) * small.tokens_per_request,
            );
            let mut tiers = [
                halo(1, &[0.1, 0.1]),
                cloud(0.5, 60. * requests, 60. * tokens, &[5., 5.]),
                cloud(1., 600., 600000., &[5., 5.]),
            ];
            for _ in 0..2 {
                let plan = routing(&[big, small], &tiers);
                close(plan.monthly_usd, 10. + demand - 0.5 * max_discount);
                tiers.swap(1, 2);
            }
        }
    }

    #[test]
    fn hybrid_slo_service_floor_reports_seconds_and_unmet_rate() {
        let classes = [capacity_class(2., 20.)];
        let outcome = optimize_hybrid(&classes, &[halo(10, &[0.5])], 1e6, 100.).unwrap();
        let HybridOutcome::Capacity {
            shortfall_rps,
            unmet_rps,
            p99_floor_excess_seconds,
        } = outcome
        else {
            panic!()
        };
        close(shortfall_rps, 2.);
        close(unmet_rps[0], 2.);
        close(p99_floor_excess_seconds[0], 100_f64.ln());
    }

    #[test]
    fn hybrid_contention_shortfall_chooses_maximum_admission() {
        let classes = [capacity_class(1., 20.), capacity_class(3., 10.)];
        let tiers = [halo(1, &[10., 10.]), cloud(1., 15., 1000., &[10., 10.])];
        let outcome = optimize_hybrid(&classes, &tiers, 1e6, 1e9).unwrap();
        let HybridOutcome::Capacity {
            shortfall_rps,
            unmet_rps,
            ..
        } = outcome
        else {
            panic!()
        };
        close(shortfall_rps, 0.75);
        close(unmet_rps[0], 0.75);
        close(unmet_rps[1], 0.);
    }

    #[test]
    fn hybrid_multi_server_knee_agrees_with_exact_tail() {
        let classes = [capacity_class(9., 10.)];
        let plan = routing(&classes, &[halo(3, &[2.]), cloud(1., 600., 6000., &[10.])]);
        let local = plan.routes[0];
        assert_eq!(local.servers, 3);
        close(local.p99_seconds, classes[0].p99_seconds);
        let extra = erlang_c(local.arrival_rate + 1e-7, 2., 3).unwrap();
        assert!(extra.sojourn_quantile(0.99).unwrap() > classes[0].p99_seconds);
    }

    #[test]
    fn hybrid_branch_and_bound_matches_exhaustive_local_partitions() {
        // Independent enumeration for two classes, with unbounded cloud fallback.
        for total in 1..=6 {
            let classes = [capacity_class(5.5, 20.), capacity_class(4., 75.)];
            let tiers = [
                halo(total, &[2., 1.75]),
                cloud(1., 6000., 600000., &[10., 10.]),
            ];
            let plan = routing(&classes, &tiers);
            let mut expected = f64::INFINITY;
            for a in 0..=total {
                let mut cost = 10.;
                for (i, c) in [a, total - a].into_iter().enumerate() {
                    let class = classes[i];
                    let mut low = 0.;
                    let mut high = class.arrival_rate;
                    for _ in 0..60 {
                        let rate = (low + high) * 0.5;
                        if erlang_c(rate, tiers[0].service_rates[i], c)
                            .is_ok_and(|q| q.sojourn_quantile(0.99).unwrap() <= class.p99_seconds)
                        {
                            low = rate;
                        } else {
                            high = rate;
                        }
                    }
                    cost += (class.arrival_rate - low) * class.tokens_per_request;
                }
                expected = expected.min(cost);
            }
            close(plan.monthly_usd, expected);
        }
    }

    #[test]
    fn hybrid_invalid_rates_prices_quotas_and_layout() {
        let classes = [capacity_class(2., 20.)];
        for tiers in [
            vec![],
            vec![halo(0, &[2.])],
            vec![halo(1, &[])],
            vec![halo(1, &[f64::NAN])],
            vec![halo(1, &[2.]), cloud(-1., 1., 1., &[2.])],
            vec![halo(1, &[2.]), cloud(1., 1., f64::INFINITY, &[2.])],
            vec![cloud(1., 1., 1., &[2.])],
        ] {
            assert_eq!(
                optimize_hybrid(&classes, &tiers, 1e6, 100.),
                Err(InvalidInput)
            );
        }
        assert!(optimize_hybrid(&classes, &[halo(1, &[2.])], 1e6, -1.).is_err());
        assert!(
            optimize_hybrid(&[capacity_class(-2., 20.)], &[halo(1, &[2.])], 1e6, 100.).is_err()
        );
    }
}
