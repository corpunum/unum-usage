//! Offline change-point detection, local energy accounting and tier comparisons.
//! Observations are equally spaced. Boundaries are zero-based, end-exclusive.
//! All prices are USD unless marked otherwise. No clock, device access or I/O.

use std::collections::BTreeSet;
use std::f64::consts::TAU;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EfficiencyError {
    EmptyInput,
    InsufficientHistory,
    InvalidConfig,
    InvalidSample,
    InvalidRange,
    InvalidTimestamps,
    InvalidProfile,
    InvalidWorkload,
    InvalidCost,
    InvalidTier,
    InvalidId,
    DuplicateId,
    Overflow,
}

use EfficiencyError::*;
type Result<T> = std::result::Result<T, EfficiencyError>;

fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn finite(x: f64) -> Result<f64> {
    x.is_finite().then_some(x).ok_or(Overflow)
}

fn unique_ids<'a>(ids: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if id.trim().is_empty() {
            return Err(InvalidId);
        }
        if !seen.insert(id) {
            return Err(DuplicateId);
        }
    }
    Ok(())
}

// Keep the low component through prefix subtraction, even when two adjacent
// high components are identical. TwoSum also works for opposite signs.
#[derive(Debug, Clone, Copy, Default)]
struct Compensated {
    hi: f64,
    lo: f64,
}

impl Compensated {
    fn add(&mut self, value: f64) {
        let sum = self.hi + value;
        let part = sum - self.hi;
        let error = (self.hi - (sum - part)) + (value - part);
        let tail = self.lo + error;
        self.hi = sum + tail;
        self.lo = tail - (self.hi - sum);
    }

    fn add_product(&mut self, x: f64, y: f64) {
        let product = x * y;
        self.add(product);
        self.add(x.mul_add(y, -product));
    }

    fn minus(mut self, other: Self) -> Self {
        self.add(-other.hi);
        self.add(-other.lo);
        self
    }

    fn value(self) -> f64 {
        self.hi + self.lo
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CostModel {
    /// SSE divided by a fixed positive variance. Use 1 for ordinary L2.
    GaussianMean { variance: f64 },
    /// Gaussian negative twice log likelihood with positive variance regularizer.
    GaussianMeanVariance { epsilon: f64 },
    /// Integer counts, omitting the partition-independent log factorials.
    Poisson,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Penalty {
    /// p ln(n) per change, with p = 2 for unknown variance and 1 otherwise.
    Bic,
    /// BIC plus ln(segment length) for every segment, including the first.
    Mbic,
    /// 2p per change.
    Aic,
    Custom(f64),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeltConfig {
    pub model: CostModel,
    pub penalty: Penalty,
    pub min_segment_len: usize,
}

impl Default for PeltConfig {
    fn default() -> Self {
        Self {
            model: CostModel::GaussianMean { variance: 1.0 },
            penalty: Penalty::Bic,
            min_segment_len: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Prefix {
    sum: Compensated,
    squares: Compensated,
    run_start: usize,
}

// Sterbenz's lemma makes subtraction exact for like-signed samples within
// a factor two. Avoid shifting tiny values by an unrelated first sample.
fn center(data: &[f64]) -> f64 {
    let first = data[0];
    if data.iter().all(|&y| {
        y.signum() == first.signum() && y.abs() >= first.abs() * 0.5 && y.abs() <= first.abs() * 2.0
    }) {
        first
    } else {
        0.0
    }
}

// Two-pass, locally centered moments. Keeping the center separate from its
// offset also preserves means halfway between adjacent floating-point values.
#[derive(Debug, Clone, Copy)]
struct Moments {
    count: usize,
    center: f64,
    offset: f64,
    sse: f64,
}

impl Moments {
    fn from_slice(values: &[f64]) -> Self {
        let center = center(values);
        let count = values.len();
        let mut sum = Compensated::default();
        for &v in values {
            sum.add(v - center);
        }
        let offset = sum.value() / count as f64;
        let mut sse = Compensated::default();
        for &v in values {
            let d = (v - center) - offset;
            sse.add_product(d, d);
        }
        Self {
            count,
            center,
            offset,
            sse: sse.value(),
        }
    }

    // Pooled SSE is a sum of nonnegative terms. No prefix subtraction.
    fn merge(self, other: Self) -> Self {
        let delta = (other.center - self.center) + (other.offset - self.offset);
        let count = self.count + other.count;
        let weight = other.count as f64 / count as f64;
        Self {
            count,
            center: self.center,
            offset: self.offset + delta * weight,
            sse: self.sse + other.sse + (delta * weight) * (delta * self.count as f64),
        }
    }
}

// For extreme dynamic ranges even a compensated global prefix can lose
// the entire variance of a quiet interval following a spike. Use disjoint
// prefixes and suffixes of blocks, with at most two short edge scans.
// One row per index bit, one summary per word-sized block per row, so
// the table never contains more than n summaries.
#[derive(Debug)]
struct LocalRanges {
    data: Vec<f64>,
    rows: Vec<Vec<Moments>>,
}

impl LocalRanges {
    const BLOCK: usize = usize::BITS as usize;

    fn new(data: &[f64]) -> Self {
        let blocks: Vec<_> = data
            .as_chunks::<{ Self::BLOCK }>()
            .0
            .iter()
            .map(|chunk| Moments::from_slice(chunk))
            .collect();
        let mut rows = vec![blocks];
        // At level k, store suffixes left of each 2^k midpoint and
        // prefixes to its right. At level zero these are single blocks.
        let mut half = 2;
        while half < rows[0].len() {
            let mut row = rows[0].clone();
            for chunk in row.chunks_mut(half * 2) {
                if chunk.len() <= half {
                    continue;
                }
                for i in (0..half - 1).rev() {
                    chunk[i] = chunk[i].merge(chunk[i + 1]);
                }
                for i in half + 1..chunk.len() {
                    chunk[i] = chunk[i - 1].merge(chunk[i]);
                }
            }
            rows.push(row);
            half *= 2;
        }
        Self {
            data: data.to_vec(),
            rows,
        }
    }

    fn sse(&self, a: usize, b: usize) -> f64 {
        let start = a.div_ceil(Self::BLOCK);
        let stop = b / Self::BLOCK;
        if start >= stop {
            return Moments::from_slice(&self.data[a..b]).sse;
        }
        let last = stop - 1;
        let mut summary = if start == last {
            self.rows[0][start]
        } else {
            // The highest differing bit identifies the separating midpoint.
            let row = &self.rows[(start ^ last).ilog2() as usize];
            row[start].merge(row[last])
        };
        if a < start * Self::BLOCK {
            summary = Moments::from_slice(&self.data[a..start * Self::BLOCK]).merge(summary);
        }
        if b > stop * Self::BLOCK {
            summary = summary.merge(Moments::from_slice(&self.data[stop * Self::BLOCK..b]));
        }
        summary.sse
    }
}

/// O(n) construction and storage, O(1) cost queries on nonempty ranges.
/// Centering before squaring preserves small changes on a large DC offset.
#[derive(Debug)]
pub struct SegmentCosts {
    model: CostModel,
    prefix: Vec<Prefix>,
    local: Option<LocalRanges>,
}

impl SegmentCosts {
    pub fn new(data: &[f64], model: CostModel) -> Result<Self> {
        if data.is_empty() {
            return Err(EmptyInput);
        }
        match model {
            CostModel::GaussianMean { variance } if !positive(variance) => {
                return Err(InvalidConfig)
            }
            CostModel::GaussianMeanVariance { epsilon } if !positive(epsilon) => {
                return Err(InvalidConfig)
            }
            _ => {}
        }
        let poisson = model == CostModel::Poisson;
        let origin = if poisson { 0.0 } else { center(data) };
        let mut min_step = f64::INFINITY;
        let mut p = Prefix::default();
        let mut prefix = Vec::with_capacity(data.len() + 1);
        prefix.push(p);
        for (i, &y) in data.iter().enumerate() {
            if !y.is_finite() || (poisson && (y < 0.0 || y.fract() != 0.0)) {
                return Err(InvalidSample);
            }
            if i > 0 && y != data[i - 1] {
                p.run_start = i;
                min_step = min_step.min((y - data[i - 1]).abs());
            }
            let x = y - origin;
            p.sum.add(x);
            finite(p.sum.value())?;
            if !poisson {
                p.squares.add_product(x, x);
                finite(p.squares.value())?;
            }
            prefix.push(p);
        }
        // Every nonconstant range includes at least one adjacent step.
        // If a step can be lost at the scale of the low prefix component,
        // construct the local summaries before any cost queries.
        let local = (!poisson && min_step <= f64::EPSILON.sqrt() * p.squares.value().sqrt())
            .then(|| LocalRanges::new(data));
        Ok(Self {
            model,
            prefix,
            local,
        })
    }

    // Use the rounded segment mean r only as a new center. Expanding
    // sum((x-r)^2) avoids multiplying the mean's rounding error by sum(x).
    fn sse(&self, a: usize, b: usize) -> Result<f64> {
        let (left, right) = (self.prefix[a], self.prefix[b]);
        if right.run_start <= a {
            return Ok(0.0);
        }
        if let Some(local) = &self.local {
            return finite(local.sse(a, b));
        }
        let m = (b - a) as f64;
        let sum = right.sum.minus(left.sum);
        let r = sum.value() / m;
        let mut residual = sum;
        residual.add_product(-m, r);
        let mut sse = right.squares.minus(left.squares);
        sse.add_product(-r, sum.hi);
        sse.add_product(-r, sum.lo);
        sse.add_product(-r, residual.value());
        // The exact mean may lie halfway between representable floats.
        // Remove the residual sum of squares due to rounding that center.
        sse.add_product(-residual.value(), residual.value() / m);
        Ok(finite(sse.value())?.max(0.0))
    }

    /// Base cost on `[start, end)`, before penalties or MBIC length terms.
    pub fn cost(&self, start: usize, end: usize) -> Result<f64> {
        if start >= end || end >= self.prefix.len() {
            return Err(InvalidRange);
        }
        let m = (end - start) as f64;
        finite(match self.model {
            CostModel::GaussianMean { variance } => self.sse(start, end)? / variance,
            CostModel::GaussianMeanVariance { epsilon } => {
                let v = self.sse(start, end)? / m;
                m * (TAU.ln() + (v + epsilon).ln() + 1.0)
            }
            CostModel::Poisson => {
                let sum = self.prefix[end].sum.minus(self.prefix[start].sum).value();
                if sum == 0.0 {
                    0.0
                } else {
                    2.0 * sum * (1.0 - (sum / m).ln())
                }
            }
        })
    }

    // Remove only partition-independent terms when comparing paths. Always
    // restore the raw costs for reporting.
    fn objective(&self, a: usize, b: usize) -> Result<f64> {
        let m = (b - a) as f64;
        match self.model {
            CostModel::GaussianMean { .. } => return self.cost(a, b),
            CostModel::GaussianMeanVariance { epsilon } => {
                // Remove the cost of a zero-variance segment of the same size.
                let v = self.sse(a, b)? / m;
                let ratio = v / epsilon;
                let increase = if ratio.is_finite() {
                    ratio.ln_1p()
                } else {
                    v.ln() - epsilon.ln()
                };
                return finite(m * increase);
            }
            CostModel::Poisson => {}
        }
        // At high count rates the raw likelihood can dwarf a penalty.
        // Subtract the tangent 2*(m*r - sum*ln(r)) at the full-series rate r.
        let n = self.prefix.len() - 1;
        let r = self.prefix[n].sum.value() / n as f64;
        if r == 0.0 {
            return Ok(0.0);
        }
        let mut sum = self.prefix[b].sum.minus(self.prefix[a].sum);
        let rate = sum.value() / m;
        sum.add_product(-m, r);
        let delta = sum.value() / m;
        let x = delta / r;
        // x - (1+x) ln(1+x), expanded to avoid cancellation near zero.
        let centered = if x.abs() < 0.01 {
            // Coefficients (-1)^(j-1) / (j * (j-1)), j = 2..=9.
            let kernel = (2..=9)
                .rev()
                .fold(0.0, |acc, j| -1.0 / (j * (j - 1)) as f64 - x * acc);
            delta * x * kernel
        } else if rate == 0.0 {
            -r
        } else if x.abs() < 0.5 {
            delta - rate * x.ln_1p()
        } else {
            delta - rate * (rate / r).ln()
        };
        finite(2.0 * m * centered)
    }

    // Subadditivity bounds any partition cost below by the singleton sum
    // and above by the unsplit cost. Extend shorter prefixes by singletons.
    // Include the scale of future segments to protect the tie order even
    // when a late, large cost can swallow an earlier difference.
    fn cost_scale(&self) -> Result<f64> {
        let n = self.prefix.len() - 1;
        let singles = match self.model {
            CostModel::GaussianMean { .. } | CostModel::GaussianMeanVariance { .. } => 0.0,
            CostModel::Poisson => {
                let mut sum = Compensated::default();
                for i in 0..n {
                    sum.add(self.objective(i, i + 1)?.abs());
                }
                sum.value()
            }
        };
        Ok(self.objective(0, n)?.abs() + singles)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
    pub mean: f64,
    /// Population variance, including for the known-variance detector.
    pub variance: f64,
    /// Base cost plus the MBIC length term if applicable. Excludes beta.
    pub cost: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub segments: Vec<Segment>,
    /// Starts of all segments except the first. Never includes n.
    pub changepoints: Vec<usize>,
    /// Sum of segment costs plus beta for each change.
    pub total_cost: f64,
    pub beta: f64,
    pub candidates_evaluated: u64,
    /// Number of distinct starts retired before the final evaluation.
    pub candidates_pruned: usize,
    /// Fraction of feasible DP transitions skipped, not the fraction of starts.
    pub pruning_ratio: f64,
}

/// Exact optimal partitioning with all admissible last segments. O(n²) time,
/// O(n) space. Both solvers prefer the earliest last start on exact ties.
pub fn detect_changepoints_exact_dp(data: &[f64], config: PeltConfig) -> Result<Detection> {
    solve(data, config, false)
}

/// Pruned Exact Linear Time (Killick, Fearnhead & Eckley, 2012).
/// Expected linear time under the PELT assumptions, quadratic worst case.
///
/// Splitting cannot increase SSE. For the other costs apply concavity of
/// ln(variance + epsilon) and x(1 - ln x), respectively, with the pooled
/// variance at least the weighted mean of the within-segment variances.
/// Thus C(a,t) + C(t,b) + K <= C(a,b) with K = 0. For MBIC, splitting
/// lengths x,y adds ln(xy/(x+y)) <= ln(n), so K = -ln(n) is safe.
pub fn detect_changepoints_pelt(data: &[f64], config: PeltConfig) -> Result<Detection> {
    solve(data, config, true)
}

struct Candidate {
    start: usize,
    expires: usize,
    score: f64,
}

fn solve(data: &[f64], config: PeltConfig, prune: bool) -> Result<Detection> {
    let n = data.len();
    let min = config.min_segment_len;
    if n == 0 {
        return Err(EmptyInput);
    }
    if min == 0 || min > n {
        return Err(InvalidConfig);
    }
    let p = if matches!(config.model, CostModel::GaussianMeanVariance { .. }) {
        2.0
    } else {
        1.0
    };
    let log_n = (n as f64).ln();
    let beta = match config.penalty {
        Penalty::Bic | Penalty::Mbic => p * log_n,
        Penalty::Aic => 2.0 * p,
        Penalty::Custom(x) if positive(x) => x,
        Penalty::Custom(_) => return Err(InvalidConfig),
    };
    let mbic = config.penalty == Penalty::Mbic;
    let k = if mbic { -log_n } else { 0.0 };
    let length_cost = |len: usize| if mbic { (len as f64).ln() } else { 0.0 };
    let costs = SegmentCosts::new(data, config.model)?;
    let guard = if prune {
        64.0 * f64::EPSILON * n as f64 * (costs.cost_scale()? + beta + k.abs())
    } else {
        0.0
    };
    let mut best = vec![0.0; n + 1];
    let mut previous = vec![0; n + 1];
    let mut active = Vec::new();
    let mut evaluated = 0_u64;
    let mut pruned = 0;

    // F(0) = 0. Charge beta only for a > 0 to avoid subtracting and then
    // re-adding a possibly enormous penalty for the first segment.
    for t in min..=n {
        let start = t - min;
        if start == 0 || start >= min {
            active.push(Candidate {
                start,
                expires: n + 1,
                score: 0.0,
            });
        }
        if prune {
            active.retain(|c| c.expires > t);
        }
        evaluated = evaluated.checked_add(active.len() as u64).ok_or(Overflow)?;
        best[t] = f64::INFINITY;
        for c in &mut active {
            let a = c.start;
            let cost = costs.objective(a, t)? + length_cost(t - a);
            c.score = finite(best[a] + cost + if a == 0 { 0.0 } else { beta })?;
            if c.score < best[t] {
                best[t] = c.score;
                previous[t] = a;
            }
        }

        if prune && t + min <= n {
            for c in &mut active {
                // Prune when score(a,t) + K >= F(t) + beta. Keep ties and
                // near ties conservatively to preserve the DP's tie order.
                // The replacement [t,b) is legal only once b >= t + min.
                if c.expires > n && c.score + k > best[t] + beta + guard {
                    c.expires = t + min;
                    pruned += 1;
                }
            }
        }
    }

    let mut segments = Vec::new();
    let mut end = n;
    while end != 0 {
        let start = previous[end];
        let stats = Moments::from_slice(&data[start..end]);
        let mean = finite(stats.center + stats.offset)?;
        let variance = finite(stats.sse / stats.count as f64)?;
        segments.push(Segment {
            start,
            end,
            mean,
            variance,
            cost: finite(costs.cost(start, end)? + length_cost(end - start))?,
        });
        end = start;
    }
    segments.reverse();
    let mut total = Compensated::default();
    for segment in &segments {
        total.add(segment.cost);
        if segment.start != 0 {
            total.add(beta);
        }
    }
    // Starts at 0 contribute n-min+1 transitions. All other legal starts
    // contribute a triangular number (including the case 2*min > n).
    let q = (n + 1).saturating_sub(2 * min) as u128;
    let possible = (n - min + 1) as u128 + q * (q + 1) / 2;
    Ok(Detection {
        changepoints: segments.iter().skip(1).map(|s| s.start).collect(),
        segments,
        total_cost: finite(total.value())?,
        beta,
        candidates_evaluated: evaluated,
        candidates_pruned: pruned,
        pruning_ratio: 1.0 - evaluated as f64 / possible as f64,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Low,
    Moderate,
    High,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegimeShift {
    pub before: Segment,
    pub after: Segment,
    pub mean_change: f64,
    pub shift_magnitude: f64,
    /// Signed mean change in standard errors of the difference. None for
    /// distinct constant regimes, where the standard error is zero.
    pub z_score: Option<f64>,
    /// Descriptive mean-shift bands at absolute z = 2, 3 and 5.
    /// These are not post-selection significance tests.
    pub severity: Severity,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeriesReport {
    pub detection: Detection,
    pub shifts: Vec<RegimeShift>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TelemetryReport {
    pub token_burn: SeriesReport,
    pub latency: SeriesReport,
}

fn analyze_series(data: &[f64], config: PeltConfig) -> Result<SeriesReport> {
    if !data.iter().copied().all(nonnegative) {
        return Err(InvalidSample);
    }
    let detection = detect_changepoints_pelt(data, config)?;
    let mut shifts = Vec::with_capacity(detection.changepoints.len());
    for pair in detection.segments.windows(2) {
        let (before, after) = (pair[0], pair[1]);
        let change = finite(after.mean - before.mean)?;
        let error = |s: Segment| (s.variance / (s.end - s.start) as f64).sqrt();
        let se = error(before).hypot(error(after));
        let z_score = if change == 0.0 {
            Some(0.0)
        } else if se == 0.0 {
            None
        } else {
            Some(finite(change / se)?)
        };
        let severity = match z_score.map(f64::abs) {
            Some(z) if z < 2.0 => Severity::Low,
            Some(z) if z < 3.0 => Severity::Moderate,
            Some(z) if z < 5.0 => Severity::High,
            _ => Severity::Critical,
        };
        shifts.push(RegimeShift {
            before,
            after,
            mean_change: change,
            shift_magnitude: change.abs(),
            z_score,
            severity,
        });
    }
    Ok(SeriesReport { detection, shifts })
}

/// Analyze nonnegative token burn and latency streams independently. Use
/// Poisson for counts in fixed windows and a Gaussian model for fractional rates.
pub fn analyze_telemetry(
    token_burn: &[f64],
    latency: &[f64],
    burn_config: PeltConfig,
    latency_config: PeltConfig,
) -> Result<TelemetryReport> {
    Ok(TelemetryReport {
        token_burn: analyze_series(token_burn, burn_config)?,
        latency: analyze_series(latency, latency_config)?,
    })
}

/// System-side power, including the package, memory and other DC loads.
/// Use an efficiency of 1 for samples and idle power measured at the wall.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerProfile {
    pub idle_watts: f64,
    pub active_watts: f64,
    /// DC output divided by AC input, in (0, 1].
    pub psu_efficiency: f64,
    pub grid_gco2_per_kwh: f64,
    pub tariff_usd_per_kwh: f64,
    pub capex_usd_per_hour: Option<f64>,
}

impl Default for PowerProfile {
    /// Illustrative Bosgame BeyondMax / Ryzen AI MAX+ 395 Strix Halo 128 GB
    /// assumptions. Calibrate with the rig's measured power and local rates.
    fn default() -> Self {
        Self {
            idle_watts: 20.0,
            active_watts: 140.0,
            psu_efficiency: 0.90,
            grid_gco2_per_kwh: 400.0,
            tariff_usd_per_kwh: 0.20,
            capex_usd_per_hour: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrationMode {
    /// Linear interpolation between samples.
    Trapezoidal,
    /// Hold the left endpoint until the next sample.
    Step,
}

/// Joules, Wh and kWh are on the input sample basis. Electricity and carbon
/// use wall kWh. All carbon figures are grams of CO2 equivalent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Energy {
    pub joules: f64,
    pub wh: f64,
    pub kwh: f64,
    pub wall_kwh: f64,
    /// Retains fractional micro-USD until the caller chooses a rounding rule.
    pub electricity_micro_usd: f64,
    pub electricity_usd: f64,
    pub gco2: f64,
    pub capex_usd: f64,
    /// Electricity plus time-based hardware amortization.
    pub total_usd: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyReport {
    pub duration_s: f64,
    pub total: Energy,
    /// Only power above idle. Both views charge the same elapsed capex.
    pub incremental: Energy,
}

impl PowerProfile {
    fn validate(self) -> Result<()> {
        if !nonnegative(self.idle_watts)
            || !self.active_watts.is_finite()
            || self.active_watts < self.idle_watts
            || !(self.psu_efficiency > 0.0 && self.psu_efficiency <= 1.0)
            || !nonnegative(self.grid_gco2_per_kwh)
            || !nonnegative(self.tariff_usd_per_kwh)
            || self.capex_usd_per_hour.is_some_and(|x| !nonnegative(x))
        {
            return Err(InvalidProfile);
        }
        Ok(())
    }

    /// Estimate a constant active load when there are no measured samples.
    pub fn estimate_active(self, duration_s: f64) -> Result<EnergyReport> {
        integrate_power(
            &[(0.0, self.active_watts), (duration_s, self.active_watts)],
            self,
            IntegrationMode::Step,
        )
    }

    fn energy(self, joules: f64, duration_s: f64) -> Result<Energy> {
        let kwh = finite(joules)? / 3_600_000.0;
        let wall_kwh = finite(kwh / self.psu_efficiency)?;
        let electricity_usd = wall_kwh * self.tariff_usd_per_kwh;
        let capex_usd = duration_s / 3600.0 * self.capex_usd_per_hour.unwrap_or(0.0);
        Ok(Energy {
            joules,
            wh: joules / 3600.0,
            kwh,
            wall_kwh,
            electricity_micro_usd: finite(electricity_usd * 1e6)?,
            electricity_usd,
            gco2: finite(wall_kwh * self.grid_gco2_per_kwh)?,
            capex_usd,
            total_usd: finite(electricity_usd + capex_usd)?,
        })
    }
}

/// Integrate strictly increasing (timestamp in seconds, watts) pairs over
/// exactly the sampled interval. In linear mode, when power crosses idle,
/// only the triangle on the positive side contributes to incremental joules.
pub fn integrate_power(
    samples: &[(f64, f64)],
    profile: PowerProfile,
    mode: IntegrationMode,
) -> Result<EnergyReport> {
    profile.validate()?;
    if samples.len() < 2 {
        return Err(InsufficientHistory);
    }
    if samples
        .iter()
        .any(|&(t, w)| !t.is_finite() || !nonnegative(w))
    {
        return Err(InvalidSample);
    }

    let mut total = Compensated::default();
    let mut incremental = Compensated::default();
    for pair in samples.windows(2) {
        let (start, left) = pair[0];
        let (end, right) = pair[1];
        if end <= start {
            return Err(InvalidTimestamps);
        }
        let dt = finite(end - start)?;
        let idle = profile.idle_watts;
        let (watts, excess) = match mode {
            IntegrationMode::Step => (left, (left - idle).max(0.0)),
            IntegrationMode::Trapezoidal => {
                let low = left.min(right) - idle;
                let high = left.max(right) - idle;
                let excess = if low < 0.0 && high > 0.0 {
                    0.5 * high * (high / (high - low))
                } else {
                    low.midpoint(high).max(0.0)
                };
                (left.midpoint(right), excess)
            }
        };
        total.add(finite(dt * watts)?);
        incremental.add(finite(dt * excess)?);
    }
    let duration_s = finite(samples[samples.len() - 1].0 - samples[0].0)?;
    Ok(EnergyReport {
        duration_s,
        total: profile.energy(total.value(), duration_s)?,
        incremental: profile.energy(incremental.value(), duration_s)?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyAttribution {
    pub per_task: Energy,
    pub per_million_tokens: Option<Energy>,
    pub per_verified_commit: Option<Energy>,
    pub per_passing_test: Option<Energy>,
}

impl Energy {
    fn validate(self) -> Result<()> {
        if ![
            self.joules,
            self.wh,
            self.kwh,
            self.wall_kwh,
            self.electricity_micro_usd,
            self.electricity_usd,
            self.gco2,
            self.capex_usd,
            self.total_usd,
        ]
        .into_iter()
        .all(nonnegative)
        {
            return Err(InvalidSample);
        }
        Ok(())
    }

    fn scaled(self, factor: f64) -> Result<Self> {
        Ok(Self {
            joules: finite(self.joules * factor)?,
            wh: finite(self.wh * factor)?,
            kwh: finite(self.kwh * factor)?,
            wall_kwh: finite(self.wall_kwh * factor)?,
            electricity_micro_usd: finite(self.electricity_micro_usd * factor)?,
            electricity_usd: finite(self.electricity_usd * factor)?,
            gco2: finite(self.gco2 * factor)?,
            capex_usd: finite(self.capex_usd * factor)?,
            total_usd: finite(self.total_usd * factor)?,
        })
    }

    /// Average attribution across the observation window. A zero denominator
    /// leaves the corresponding per-unit measure undefined.
    pub fn attribute(self, work: Workload) -> Result<EnergyAttribution> {
        self.validate()?;
        work.validate()?;
        let per = |count: u64, units: f64| {
            (count > 0)
                .then(|| self.scaled(units / count as f64))
                .transpose()
        };
        Ok(EnergyAttribution {
            per_task: self.scaled(1.0 / work.tasks as f64)?,
            per_million_tokens: per(work.tokens, 1e6)?,
            per_verified_commit: per(work.verified_commits, 1.0)?,
            per_passing_test: per(work.passing_tests, 1.0)?,
        })
    }
}

/// Observations from a single lane and billing window. Tokens and costs include
/// unsuccessful attempts. A task may need multiple attempts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Workload {
    pub tasks: u64,
    pub tokens: u64,
    pub verified_commits: u64,
    pub passing_tests: u64,
    pub total_attempts: u64,
}

impl Workload {
    fn validate(self) -> Result<()> {
        if self.tasks == 0 || self.verified_commits > self.total_attempts {
            return Err(InvalidWorkload);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Billing {
    /// Electricity and hardware amortization in the selected energy view.
    Local {
        electricity_usd: f64,
        capex_usd: f64,
    },
    /// Use 1 for a monthly comparison or the charged fraction of a month.
    Subscription {
        monthly_usd: f64,
        window_months: f64,
    },
    /// Blended input/output price for this workload.
    Api { usd_per_million_tokens: f64 },
    /// An actual bill, e.g. for a mix of token prices or cache discounts.
    Measured { usd: f64 },
}

impl Billing {
    fn cost(self, tokens: u64) -> Result<f64> {
        finite(match self {
            Self::Local {
                electricity_usd,
                capex_usd,
            } if nonnegative(electricity_usd) && nonnegative(capex_usd) => {
                electricity_usd + capex_usd
            }
            Self::Subscription {
                monthly_usd,
                window_months,
            } if nonnegative(monthly_usd) && positive(window_months) => monthly_usd * window_months,
            Self::Api {
                usd_per_million_tokens,
            } if nonnegative(usd_per_million_tokens) => {
                tokens as f64 / 1e6 * usd_per_million_tokens
            }
            Self::Measured { usd } if nonnegative(usd) => usd,
            _ => return Err(InvalidCost),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionLane {
    pub id: String,
    pub workload: Workload,
    pub billing: Billing,
    pub elapsed_s: f64,
    /// Mean task latency. May differ from elapsed_s / tasks for concurrent work.
    pub wall_clock_latency_s: f64,
    pub quality_score: f64,
    /// None means unknown, particularly for a hosted provider.
    pub wall_kwh: Option<f64>,
    pub gco2: Option<f64>,
}

impl ExecutionLane {
    /// Use either the total or the incremental view of an energy report.
    /// Assumes serial tasks. Override the mean latency for concurrent work.
    pub fn local(
        id: impl Into<String>,
        workload: Workload,
        quality_score: f64,
        elapsed_s: f64,
        energy: Energy,
    ) -> Result<Self> {
        workload.validate()?;
        energy.validate()?;
        let lane = Self {
            id: id.into(),
            workload,
            billing: Billing::Local {
                electricity_usd: energy.electricity_usd,
                capex_usd: energy.capex_usd,
            },
            elapsed_s,
            wall_clock_latency_s: elapsed_s / workload.tasks as f64,
            quality_score,
            wall_kwh: Some(energy.wall_kwh),
            gco2: Some(energy.gco2),
        };
        lane.validate()?;
        Ok(lane)
    }

    fn validate(&self) -> Result<()> {
        self.workload.validate()?;
        if self.id.trim().is_empty() {
            return Err(InvalidId);
        }
        if !positive(self.elapsed_s)
            || !nonnegative(self.wall_clock_latency_s)
            || !(0.0..=1.0).contains(&self.quality_score)
            || !self.wall_kwh.is_none_or(nonnegative)
            || !self.gco2.is_none_or(nonnegative)
        {
            return Err(InvalidTier);
        }
        Ok(())
    }

    /// Divide the full window cost by verified outputs, including the cost
    /// of failed attempts. Unknown energy and zero denominators yield None.
    pub fn metrics(&self) -> Result<LaneMetrics> {
        self.validate()?;
        let w = self.workload;
        let usd = self.billing.cost(w.tokens)?;
        let per = |total: f64, count: u64| (count > 0).then(|| total / count as f64);
        let commits = w.verified_commits;
        let joules_per_1k_tokens = self
            .wall_kwh
            .and_then(|kwh| per(kwh, w.tokens))
            .map(|x| finite(x * 3.6e9))
            .transpose()?;
        Ok(LaneMetrics {
            tier: Tier {
                id: self.id.clone(),
                quality_score: self.quality_score,
                usd_per_task: usd / w.tasks as f64,
                wall_clock_latency_s: self.wall_clock_latency_s,
                gco2_per_task: self.gco2.map(|x| x / w.tasks as f64),
            },
            total_usd: usd,
            usd_per_verified_commit: per(usd, commits),
            usd_per_passing_test: per(usd, w.passing_tests),
            kwh_per_verified_commit: self.wall_kwh.and_then(|x| per(x, commits)),
            gco2_per_verified_commit: self.gco2.and_then(|x| per(x, commits)),
            joules_per_1k_tokens,
            verification_yield: per(commits as f64, w.total_attempts),
            verified_commits_per_hour: finite(commits as f64 * 3600.0 / self.elapsed_s)?,
        })
    }
}

/// Energy metrics use wall power for comparability across lanes.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneMetrics {
    pub tier: Tier,
    pub total_usd: f64,
    pub usd_per_verified_commit: Option<f64>,
    pub usd_per_passing_test: Option<f64>,
    pub kwh_per_verified_commit: Option<f64>,
    pub gco2_per_verified_commit: Option<f64>,
    pub joules_per_1k_tokens: Option<f64>,
    pub verification_yield: Option<f64>,
    pub verified_commits_per_hour: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EfficiencyReport {
    pub lanes: Vec<LaneMetrics>,
    pub analysis: TierAnalysis,
}

/// Compare identical or independently measured workloads, preserving lane order.
pub fn compare_lanes(lanes: &[ExecutionLane], weights: TierWeights) -> Result<EfficiencyReport> {
    let lanes = lanes
        .iter()
        .map(ExecutionLane::metrics)
        .collect::<Result<Vec<_>>>()?;
    let tiers: Vec<_> = lanes.iter().map(|m| m.tier.clone()).collect();
    Ok(EfficiencyReport {
        lanes,
        analysis: analyze_tiers(&tiers, weights)?,
    })
}

/// Integer micro-USD inputs keep the strict break-even boundary exact.
/// The local marginal cost excludes hardware, which is charged separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreakEvenInput {
    pub hardware_micro_usd: u64,
    pub amortization_months: u32,
    pub electricity_micro_usd_per_commit: u64,
    pub api_micro_usd_per_commit: u64,
    pub commits_per_month: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreakEven {
    pub amortized_usd_per_month: f64,
    pub savings_usd_per_commit: f64,
    /// Continuous intersection with the API cost, for positive marginal savings.
    pub equal_cost_commits_per_month: Option<f64>,
    /// First integer volume at which local execution is strictly cheaper.
    pub first_cheaper_commits_per_month: Option<u128>,
    /// Cash payback at the stated volume. None without positive monthly savings.
    pub payback_months: Option<f64>,
}

/// Solve hardware / months + commits * electricity < commits * API.
/// Cash payback divides the up-front purchase by monthly operating savings.
/// Subtracting amortization there would count the purchase twice.
pub fn break_even(input: BreakEvenInput) -> Result<BreakEven> {
    if input.amortization_months == 0 {
        return Err(InvalidConfig);
    }
    let hardware = u128::from(input.hardware_micro_usd);
    let months = u128::from(input.amortization_months);
    let margin = i128::from(input.api_micro_usd_per_commit)
        - i128::from(input.electricity_micro_usd_per_commit);
    let savings = margin.max(0) as u128;
    let denominator = months * savings;
    let cash_flow = u128::from(input.commits_per_month) * savings;
    Ok(BreakEven {
        amortized_usd_per_month: hardware as f64 / months as f64 / 1e6,
        savings_usd_per_commit: margin as f64 / 1e6,
        equal_cost_commits_per_month: (denominator > 0)
            .then(|| hardware as f64 / denominator as f64),
        first_cheaper_commits_per_month: (denominator > 0).then(|| hardware / denominator + 1),
        payback_months: (cash_flow > 0).then(|| hardware as f64 / cash_flow as f64),
    })
}

/// Comparable task-level measurements for one execution tier.
#[derive(Debug, Clone, PartialEq)]
pub struct Tier {
    pub id: String,
    /// Fraction in `0..=1`, higher is better.
    pub quality_score: f64,
    pub usd_per_task: f64,
    pub wall_clock_latency_s: f64,
    pub gco2_per_task: Option<f64>,
}

/// Nonnegative weights on normalized losses. At least one must be positive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TierWeights {
    pub quality: f64,
    pub cost: f64,
    pub latency: f64,
    /// `Some` enables four-dimensional dominance and requires carbon for every tier.
    pub carbon: Option<f64>,
}

impl Default for TierWeights {
    fn default() -> Self {
        Self {
            quality: 1.0,
            cost: 1.0,
            latency: 1.0,
            carbon: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RankedTier {
    pub tier: Tier,
    /// Zero for the frontier. Removing each front exposes the next rank.
    pub rank: usize,
    /// ID of a strict dominator from the preceding front, if any.
    pub dominated_by: Option<String>,
    /// Largest weighted distance from the ideal along any single objective.
    pub tchebycheff: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TierAnalysis {
    /// All tiers in input order.
    pub tiers: Vec<RankedTier>,
    /// IDs of all non-dominated tiers in input order.
    pub frontier: Vec<String>,
    /// Frontier ID with minimum weighted Tchebycheff distance, then smallest ID.
    pub recommended: String,
}

/// Exact non-dominated sorting in O(n²) time and O(n) auxiliary space.
/// A dominator is at least as good in every enabled dimension and strictly
/// better in one. Weights only affect the compromise recommendation.
/// Each loss runs from zero (best observed) to one (worst observed) over
/// the supplied tiers. Constant dimensions contribute zero.
pub fn analyze_tiers(tiers: &[Tier], weights: TierWeights) -> Result<TierAnalysis> {
    if tiers.is_empty() {
        return Err(EmptyInput);
    }
    unique_ids(tiers.iter().map(|t| t.id.as_str()))?;
    let w = [
        weights.quality,
        weights.cost,
        weights.latency,
        weights.carbon.unwrap_or_default(),
    ];
    if !w.into_iter().all(nonnegative) || w == [0.0; 4] {
        return Err(InvalidConfig);
    }
    let mut points = Vec::with_capacity(tiers.len());
    let mut best = [f64::INFINITY; 4];
    let mut worst = [f64::NEG_INFINITY; 4];
    for tier in tiers {
        if !(0.0..=1.0).contains(&tier.quality_score)
            || !nonnegative(tier.usd_per_task)
            || !nonnegative(tier.wall_clock_latency_s)
            || !tier.gco2_per_task.is_none_or(nonnegative)
        {
            return Err(InvalidTier);
        }
        let carbon = match weights.carbon {
            Some(_) => tier.gco2_per_task.ok_or(InvalidTier)?,
            None => 0.0,
        };
        // Minimize each coordinate. Negation preserves even tiny quality differences.
        let point = [
            -tier.quality_score,
            tier.usd_per_task,
            tier.wall_clock_latency_s,
            carbon,
        ];
        for d in 0..4 {
            best[d] = best[d].min(point[d]);
            worst[d] = worst[d].max(point[d]);
        }
        points.push(point);
    }

    // Every strict dominator precedes its target in lexicographic order.
    // The rank is the length of the longest chain ending at the target.
    let mut order: Vec<_> = (0..tiers.len()).collect();
    order.sort_unstable_by(|&i, &j| {
        points[i]
            .partial_cmp(&points[j])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| tiers[i].id.cmp(&tiers[j].id))
    });
    let mut ranks = vec![0; tiers.len()];
    let mut witnesses = vec![None; tiers.len()];
    for (pos, &i) in order.iter().enumerate() {
        for &j in &order[..pos] {
            if ranks[j] >= ranks[i]
                && points[j] != points[i]
                && (0..4).all(|d| points[j][d] <= points[i][d])
            {
                ranks[i] = ranks[j] + 1;
                witnesses[i] = Some(j);
            }
        }
    }
    let mut frontier = Vec::new();
    let mut ranked = Vec::with_capacity(tiers.len());
    for (i, tier) in tiers.iter().enumerate() {
        if ranks[i] == 0 {
            frontier.push(tier.id.clone());
        }
        let tchebycheff = (0..4)
            .filter(|&d| worst[d] > best[d])
            .map(|d| w[d] * ((points[i][d] - best[d]) / (worst[d] - best[d])))
            .fold(0.0, f64::max);
        ranked.push(RankedTier {
            tier: tier.clone(),
            rank: ranks[i],
            dominated_by: witnesses[i].map(|j| tiers[j].id.clone()),
            tchebycheff,
        });
    }
    let recommended = ranked
        .iter()
        .filter(|r| r.rank == 0)
        .min_by(|a, b| {
            a.tchebycheff
                .total_cmp(&b.tchebycheff)
                .then_with(|| a.tier.id.cmp(&b.tier.id))
        })
        .ok_or(EmptyInput)?
        .tier
        .id
        .clone();
    Ok(TierAnalysis {
        tiers: ranked,
        frontier,
        recommended,
    })
}

impl TierAnalysis {
    /// Normalized dominated area in `[quality, USD/task]` in O(n log n).
    /// Use the same fixed bounds across comparisons. Each ideal coordinate
    /// must strictly improve on the nadir and all points must be inside the box.
    pub fn hypervolume_2d(&self, ideal: [f64; 2], nadir: [f64; 2]) -> Result<f64> {
        // Extrude the area through a unit depth.
        self.hypervolume([ideal[0], ideal[1], 0.0], [nadir[0], nadir[1], 1.0], false)
    }

    /// Normalized dominated volume in `[quality, USD/task, latency in seconds]`
    /// in O(n²). The bounds follow the same rules as [`Self::hypervolume_2d`].
    pub fn hypervolume_3d(&self, ideal: [f64; 3], nadir: [f64; 3]) -> Result<f64> {
        self.hypervolume(ideal, nadir, true)
    }

    fn hypervolume(&self, ideal: [f64; 3], nadir: [f64; 3], latency: bool) -> Result<f64> {
        if self.tiers.is_empty() {
            return Err(EmptyInput);
        }
        if !ideal.into_iter().chain(nadir).all(nonnegative)
            || ideal[0] > 1.0
            || ideal[0] <= nadir[0]
            || ideal[1] >= nadir[1]
            || ideal[2] >= nadir[2]
        {
            return Err(InvalidConfig);
        }
        // Normalize to boxes anchored at the origin with larger extents better.
        let mut boxes = Vec::with_capacity(self.tiers.len());
        let mut depths = Vec::with_capacity(self.tiers.len());
        for ranked in &self.tiers {
            let t = &ranked.tier;
            let mut p = [
                t.quality_score,
                t.usd_per_task,
                if latency { t.wall_clock_latency_s } else { 0.0 },
            ];
            for d in 0..3 {
                let bounds = ideal[d].min(nadir[d])..=ideal[d].max(nadir[d]);
                if !bounds.contains(&p[d]) {
                    return Err(InvalidConfig);
                }
                p[d] = (p[d] - nadir[d]) / (ideal[d] - nadir[d]);
            }
            boxes.push(p);
            depths.push(p[2]);
        }

        // Slice at every distinct depth. Within a slice, in descending
        // width order, each rectangle adds only its newly covered height.
        boxes.sort_unstable_by(|a, b| b[0].total_cmp(&a[0]));
        depths.sort_unstable_by(f64::total_cmp);
        depths.dedup();
        let mut previous = 0.0;
        let mut volume = Compensated::default();
        for depth in depths {
            let mut area = Compensated::default();
            let mut height = 0.0;
            for &[x, y, z] in &boxes {
                if z >= depth && y > height {
                    area.add(x * (y - height));
                    height = y;
                }
            }
            volume.add((depth - previous) * area.value());
            previous = depth;
        }
        Ok(volume.value().clamp(0.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-10 * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    const MODELS: [CostModel; 3] = [
        CostModel::GaussianMean { variance: 1.0 },
        CostModel::GaussianMeanVariance { epsilon: 0.01 },
        CostModel::Poisson,
    ];
    const PENALTIES: [Penalty; 4] = [
        Penalty::Bic,
        Penalty::Mbic,
        Penalty::Aic,
        Penalty::Custom(7.25),
    ];

    fn configs() -> impl Iterator<Item = PeltConfig> {
        MODELS.into_iter().flat_map(|model| {
            PENALTIES.into_iter().flat_map(move |penalty| {
                [1, 2, 5]
                    .into_iter()
                    .map(move |min_segment_len| PeltConfig {
                        model,
                        penalty,
                        min_segment_len,
                    })
            })
        })
    }

    fn assert_parity(data: &[f64]) {
        for cfg in configs() {
            let dp = detect_changepoints_exact_dp(data, cfg).unwrap();
            let pelt = detect_changepoints_pelt(data, cfg).unwrap();
            assert_eq!(pelt.changepoints, dp.changepoints, "{cfg:?} on {data:?}");
            assert_eq!(pelt.segments, dp.segments, "{cfg:?}");
            assert_eq!(pelt.total_cost.to_bits(), dp.total_cost.to_bits());
            assert!(pelt.candidates_evaluated <= dp.candidates_evaluated);
            assert_eq!(dp.candidates_pruned, 0);
            assert_eq!(dp.pruning_ratio, 0.0);
            close(
                pelt.pruning_ratio,
                1.0 - pelt.candidates_evaluated as f64 / dp.candidates_evaluated as f64,
            );
            let mut start = 0;
            for segment in pelt.segments {
                assert_eq!(segment.start, start);
                assert!(segment.end - start >= cfg.min_segment_len);
                start = segment.end;
            }
            assert_eq!(start, data.len());
        }
    }

    #[test]
    fn pelt_matches_dp_on_constant_and_all_zero_series() {
        for data in [[0.0; 31], [5.0; 31]] {
            assert_parity(&data);
            for cfg in configs() {
                let report = detect_changepoints_pelt(&data, cfg).unwrap();
                assert!(report.changepoints.is_empty());
            }
        }
    }

    #[test]
    fn pelt_matches_dp_on_a_single_shift() {
        let data = [[0.0; 19], [40.0; 19]].concat();
        assert_parity(&data);
        for cfg in configs() {
            let pelt = detect_changepoints_pelt(&data, cfg).unwrap();
            assert_eq!(pelt.changepoints, [19]);
        }
    }

    #[test]
    fn pelt_matches_dp_on_multiple_shifts() {
        let data = [[4.0; 15], [90.0; 15], [0.0; 15], [30.0; 15]].concat();
        assert_parity(&data);
        for cfg in configs() {
            let pelt = detect_changepoints_pelt(&data, cfg).unwrap();
            assert_eq!(pelt.changepoints, [15, 30, 45]);
        }
    }

    #[test]
    fn pelt_matches_dp_on_high_frequency_changes() {
        let data: Vec<_> = (0..83).map(|i| (i % 2) as f64 * 70.0).collect();
        assert_parity(&data);
        assert_eq!(
            detect_changepoints_pelt(&data, PeltConfig::default())
                .unwrap()
                .changepoints
                .len(),
            82
        );
    }

    #[test]
    fn pelt_matches_dp_on_large_offset_low_variance_data() {
        let small: Vec<_> = (0..65).map(|i| (i % 3 + 15 * (i / 17)) as f64).collect();
        let data: Vec<_> = small.iter().map(|x| 1e14 + x).collect();
        assert_parity(&data);
        for cfg in configs().filter(|c| c.model != CostModel::Poisson) {
            let a = detect_changepoints_pelt(&small, cfg).unwrap();
            let b = detect_changepoints_pelt(&data, cfg).unwrap();
            assert_eq!(a.changepoints, b.changepoints);
            assert_eq!(a.total_cost, b.total_cost);
        }
    }

    #[test]
    fn pelt_matches_dp_on_seeded_randomized_counts() {
        let mut state = 0xa39e_65ca_79c7_ab61_u64;
        for trial in 0..24 {
            let data: Vec<_> = (0..(12 + trial * 3))
                .map(|i| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let noise = (state >> 32) % (trial + 2);
                    (noise + 20 * ((i / 9) % 2)) as f64
                })
                .collect();
            assert_parity(&data);
        }
    }

    #[test]
    fn minimum_length_defers_removal_until_replacement_is_feasible() {
        // At t=4, starting at zero loses by more than beta. At t=5 it wins,
        // because the potential replacement starting at four is too short.
        let cfg = PeltConfig {
            min_segment_len: 2,
            penalty: Penalty::Custom(1.0),
            ..PeltConfig::default()
        };
        let report = detect_changepoints_pelt(&[0.0, 0.0, 0.0, 4.0, -4.0], cfg).unwrap();
        assert!(report.changepoints.is_empty());
        close(report.total_cost, 32.0);
    }

    #[test]
    fn mbic_requires_a_negative_pruning_constant() {
        // K=0 would discard the eventual winning start at t=8.
        let mut data = [0.0; 36];
        data[..4].fill(-1.0);
        data[4..8].fill(1.0);
        let cfg = PeltConfig {
            penalty: Penalty::Mbic,
            ..PeltConfig::default()
        };
        let pelt = detect_changepoints_pelt(&data, cfg).unwrap();
        assert!(pelt.changepoints.is_empty());
        close(pelt.total_cost, 8.0 + 36_f64.ln());
        assert_eq!(
            pelt.segments,
            detect_changepoints_exact_dp(&data, cfg).unwrap().segments
        );
    }

    #[test]
    fn exact_tie_keeps_the_earliest_last_start() {
        let cfg = PeltConfig {
            penalty: Penalty::Custom(2.0),
            ..PeltConfig::default()
        };
        let data = [0.0, 2.0];
        let report = detect_changepoints_pelt(&data, cfg).unwrap();
        assert_eq!(report.total_cost, 2.0);
        assert!(report.changepoints.is_empty());
    }

    #[test]
    fn pelt_skips_most_feasible_transitions_on_long_regimes() {
        let data: Vec<_> = (0..720)
            .map(|i| (2 + 80 * ((i / 36) % 2) + i % 3) as f64)
            .collect();
        for cfg in configs().filter(|c| c.min_segment_len == 5) {
            let pelt = detect_changepoints_pelt(&data, cfg).unwrap();
            let dp = detect_changepoints_exact_dp(&data, cfg).unwrap();
            assert_eq!(pelt.segments, dp.segments);
            assert_eq!(pelt.total_cost, dp.total_cost);
            assert!(pelt.candidates_pruned > 0);
            assert!(pelt.pruning_ratio > 0.5, "{cfg:?}: {}", pelt.pruning_ratio);
            assert_eq!(dp.candidates_evaluated, 716 + 711 * 712 / 2);
        }
    }

    #[test]
    fn exact_dp_agrees_with_exhaustive_partition_costs() {
        let data = [1.0, 6.0, 0.0, 0.0, 9.0, 10.0, 2.0, 1.0, 2.0, 1.0];
        let n = data.len();
        for cfg in configs() {
            let costs = SegmentCosts::new(&data, cfg.model).unwrap();
            let dp = detect_changepoints_exact_dp(&data, cfg).unwrap();
            let mut minimum = f64::INFINITY;
            'partition: for cuts in 0..1_usize << (n - 1) {
                let mut start = 0;
                let mut score = cuts.count_ones() as f64 * dp.beta;
                for end in 1..=n {
                    if end < n && cuts & (1 << (end - 1)) == 0 {
                        continue;
                    }
                    if end - start < cfg.min_segment_len {
                        continue 'partition;
                    }
                    score += costs.cost(start, end).unwrap();
                    if cfg.penalty == Penalty::Mbic {
                        score += ((end - start) as f64).ln();
                    }
                    start = end;
                }
                minimum = minimum.min(score);
            }
            close(dp.total_cost, minimum);
        }
    }

    #[test]
    fn gaussian_costs_use_mle_variance_and_known_variance_scaling() {
        let data = [99.0, 2.0, 4.0, 6.0];
        let l2 = SegmentCosts::new(&data, CostModel::GaussianMean { variance: 4.0 }).unwrap();
        close(l2.cost(1, 4).unwrap(), 2.0);
        let normal =
            SegmentCosts::new(&data, CostModel::GaussianMeanVariance { epsilon: 0.25 }).unwrap();
        close(
            normal.cost(1, 4).unwrap(),
            3.0 * (TAU.ln() + (8_f64 / 3.0 + 0.25).ln() + 1.0),
        );
        close(normal.cost(0, 1).unwrap(), TAU.ln() + 0.25_f64.ln() + 1.0);
    }

    #[test]
    fn compensated_prefix_preserves_tiny_residuals_and_constant_runs() {
        let data = [0.0, 1e12, 1e12 + 1.0, 1e12 + 2.0, 1e12 + 2.0];
        let costs = SegmentCosts::new(&data, MODELS[0]).unwrap();
        close(costs.cost(1, 4).unwrap(), 2.0);
        close(costs.cost(1, 3).unwrap(), 0.5);
        assert_eq!(costs.cost(3, 5).unwrap(), 0.0);
        let offset = [1e15, 1e15 + 0.125, 1e15 + 0.25];
        let costs = SegmentCosts::new(&offset, MODELS[0]).unwrap();
        close(costs.cost(0, 3).unwrap(), 0.03125);
    }

    #[test]
    fn prefix_costs_match_direct_independent_residuals_for_all_subranges() {
        let data: Vec<_> = (0..44)
            .map(|i| 1e12 + ((i * 11) % 17) as f64 / 8.0)
            .collect();
        let costs = SegmentCosts::new(&data, MODELS[0]).unwrap();
        for a in 0..data.len() {
            for b in a + 1..=data.len() {
                close(
                    costs.cost(a, b).unwrap(),
                    Moments::from_slice(&data[a..b]).sse,
                );
            }
        }
    }

    #[test]
    fn poisson_rate_cost_includes_zero_counts_and_zero_rate_limit() {
        let data = [0.0, 0.0, 6.0, 2.0];
        let costs = SegmentCosts::new(&data, CostModel::Poisson).unwrap();
        assert_eq!(costs.cost(0, 2).unwrap(), 0.0);
        close(costs.cost(0, 4).unwrap(), 16.0 * (1.0 - 2_f64.ln()));
        close(costs.cost(2, 4).unwrap(), 16.0 * (1.0 - 4_f64.ln()));
    }

    #[test]
    fn poisson_preserves_small_penalties_at_huge_count_rates() {
        let cfg = PeltConfig {
            model: CostModel::Poisson,
            penalty: Penalty::Custom(2.0),
            ..PeltConfig::default()
        };
        // At rate 1e15 each raw log likelihood has ulp greater than beta.
        // The gain is approximately delta²/(2*rate), i.e. 0.8 vs 3.2.
        for (delta, changes) in [(4e7, 0), (8e7, 1)] {
            let result = detect_changepoints_pelt(&[1e15, 1e15 + delta], cfg).unwrap();
            assert_eq!(result.changepoints.len(), changes);
        }
    }

    #[test]
    fn penalty_counts_changes_and_mbic_includes_both_segment_lengths() {
        let data = [0.0, 0.0, 80.0, 80.0, 80.0];
        for cfg in configs().filter(|c| c.min_segment_len == 2) {
            let r = detect_changepoints_pelt(&data, cfg).unwrap();
            let p = if cfg.model == MODELS[1] { 2.0 } else { 1.0 };
            let beta = match cfg.penalty {
                Penalty::Bic | Penalty::Mbic => p * 5_f64.ln(),
                Penalty::Aic => 2.0 * p,
                Penalty::Custom(x) => x,
            };
            let costs = SegmentCosts::new(&data, cfg.model).unwrap();
            let length = if cfg.penalty == Penalty::Mbic {
                6_f64.ln()
            } else {
                0.0
            };
            assert_eq!(r.changepoints, [2]);
            close(r.beta, beta);
            close(
                r.total_cost,
                costs.cost(0, 2).unwrap() + costs.cost(2, 5).unwrap() + length + beta,
            );
        }
    }

    #[test]
    fn one_sample_and_minimum_equal_to_n_are_legal() {
        for model in MODELS {
            let cfg = PeltConfig {
                model,
                ..PeltConfig::default()
            };
            let one = detect_changepoints_pelt(&[0.0], cfg).unwrap();
            assert_eq!(one.beta, 0.0);
            assert_eq!(one.candidates_evaluated, 1);
            assert_eq!(one.segments[0].variance, 0.0);
        }
        let cfg = PeltConfig {
            min_segment_len: 3,
            penalty: Penalty::Custom(1e100),
            ..PeltConfig::default()
        };
        let r = detect_changepoints_pelt(&[-1.0, 0.0, 1.0], cfg).unwrap();
        assert_eq!(r.total_cost, 2.0);
        assert_eq!(r.candidates_evaluated, 1);
    }

    #[test]
    fn invalid_lengths_empty_ranges_and_nonfinite_observations_fail() {
        let cfg = PeltConfig::default();
        assert_eq!(detect_changepoints_pelt(&[], cfg), Err(EmptyInput));
        for min_segment_len in [0, 4, usize::MAX] {
            let bad = PeltConfig {
                min_segment_len,
                ..cfg
            };
            assert_eq!(
                detect_changepoints_exact_dp(&[1.0; 3], bad),
                Err(InvalidConfig)
            );
            assert_eq!(detect_changepoints_pelt(&[1.0; 3], bad), Err(InvalidConfig));
        }
        for y in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(detect_changepoints_pelt(&[0.0, y], cfg), Err(InvalidSample));
        }
        let costs = SegmentCosts::new(&[1.0], cfg.model).unwrap();
        for (start, end) in [(1, 0), (0, 0), (0, 2)] {
            assert_eq!(costs.cost(start, end), Err(InvalidRange));
        }
    }

    #[test]
    fn invalid_poisson_counts_model_parameters_and_penalties_fail() {
        for x in [-1.0, 0.5, f64::NAN, f64::INFINITY] {
            assert_eq!(
                SegmentCosts::new(&[x], CostModel::Poisson).unwrap_err(),
                InvalidSample
            );
        }
        for x in [-1.0, 0.0, f64::NAN, f64::INFINITY] {
            for model in [
                CostModel::GaussianMean { variance: x },
                CostModel::GaussianMeanVariance { epsilon: x },
            ] {
                assert_eq!(SegmentCosts::new(&[0.0], model).unwrap_err(), InvalidConfig);
            }
            let cfg = PeltConfig {
                penalty: Penalty::Custom(x),
                ..PeltConfig::default()
            };
            assert_eq!(detect_changepoints_pelt(&[1.0], cfg), Err(InvalidConfig));
        }
    }

    #[test]
    fn nonrepresentable_prefix_returns_overflow() {
        assert_eq!(
            SegmentCosts::new(&[-f64::MAX, f64::MAX], MODELS[0]).unwrap_err(),
            Overflow
        );
    }

    #[test]
    fn telemetry_reports_signed_shift_standard_error_and_severity() {
        let cfg = PeltConfig {
            min_segment_len: 2,
            ..PeltConfig::default()
        };
        let r = analyze_telemetry(&[5.0, 7.0, 2.0, 4.0], &[1.0; 8], cfg, cfg).unwrap();
        assert!(r.latency.shifts.is_empty());
        let shift = &r.token_burn.shifts[0];
        assert_eq!(shift.after.start, 2);
        close(shift.before.mean, 6.0);
        close(shift.after.mean, 3.0);
        close(shift.before.variance, 1.0);
        close(shift.after.variance, 1.0);
        close(shift.shift_magnitude, 3.0);
        close(shift.mean_change, -3.0);
        close(shift.z_score.unwrap(), -3.0);
        assert_eq!(shift.severity, Severity::High);
    }

    #[test]
    fn telemetry_distinguishes_no_shift_from_a_zero_noise_jump() {
        let cfg = PeltConfig::default();
        let counts = PeltConfig {
            model: CostModel::Poisson,
            ..cfg
        };
        let r = analyze_telemetry(&[0.0; 9], &[0.0, 0.0, 10.0, 10.0], counts, cfg).unwrap();
        assert!(r.token_burn.shifts.is_empty());
        let shift = &r.latency.shifts[0];
        assert_eq!(shift.z_score, None);
        assert_eq!(shift.severity, Severity::Critical);
        assert_eq!(
            analyze_telemetry(&[1.0], &[-1.0], counts, cfg),
            Err(InvalidSample)
        );
    }

    #[test]
    fn large_future_costs_preserve_the_same_tie_order() {
        let cfg = PeltConfig {
            min_segment_len: 2,
            penalty: Penalty::Custom(1.0),
            ..PeltConfig::default()
        };
        // At t=4 the split after two wins. At t=6 every possible last
        // segment contains the two spikes and the f64 scores tie.
        let data = [0.0, 0.0, 10.0, 10.0, 1e12, -1e12];
        let exact = detect_changepoints_exact_dp(&data, cfg).unwrap();
        let pruned = detect_changepoints_pelt(&data, cfg).unwrap();
        assert_eq!(pruned.changepoints, exact.changepoints);
        assert_eq!(pruned.total_cost, exact.total_cost);
    }

    #[test]
    fn quiet_intervals_survive_extreme_outliers_and_halfway_means() {
        let big = 2_f64.powi(52);
        for data in [
            [0.0, big, big + 1.0],
            [4.0 * big, 0.0, 1.0],
            [1e30, 1.0, 2.0],
        ] {
            let costs = SegmentCosts::new(&data, MODELS[0]).unwrap();
            close(costs.cost(1, 3).unwrap(), 0.5);
            let normal = SegmentCosts::new(&data, MODELS[1]).unwrap();
            close(
                normal.cost(1, 3).unwrap(),
                2.0 * (TAU.ln() + 0.26_f64.ln() + 1.0),
            );
        }
    }

    #[test]
    fn local_prefixes_cover_partial_blocks_and_all_separating_bits() {
        let mut data: Vec<_> = (0..13 * LocalRanges::BLOCK + 7)
            .map(|i| 1e15 + (i % 2) as f64 * 0.125)
            .collect();
        data[0] = 1e30;
        let costs = SegmentCosts::new(&data, MODELS[0]).unwrap();
        assert!(costs.local.is_some());
        for a in (1..data.len()).step_by(13) {
            for b in (a + 1..=data.len()).step_by(7) {
                let n = b - a;
                let pairs = (n / 2) * n.div_ceil(2);
                close(
                    costs.cost(a, b).unwrap(),
                    0.125_f64.powi(2) * pairs as f64 / n as f64,
                );
            }
        }
    }

    #[test]
    fn gaussian_variance_shift_with_unchanged_mean() {
        let data: Vec<_> = (0..60)
            .map(|i| {
                let width = if i < 30 { 1.0 } else { 20.0 };
                25.0 + if i % 2 == 0 { width } else { -width }
            })
            .collect();
        let cfg = PeltConfig {
            min_segment_len: 6,
            model: MODELS[1],
            ..PeltConfig::default()
        };
        let report = detect_changepoints_pelt(&data, cfg).unwrap();
        assert_eq!(report.changepoints, [30]);
        assert_eq!(
            report.segments,
            detect_changepoints_exact_dp(&data, cfg).unwrap().segments
        );
        assert_eq!(report.segments[0].mean, report.segments[1].mean);
        close(report.segments[0].variance, 1.0);
        close(report.segments[1].variance, 400.0);
    }

    #[test]
    fn removing_constant_gaussian_terms_preserves_small_cost_differences() {
        let cfg = PeltConfig {
            model: CostModel::GaussianMeanVariance { epsilon: 1e20 },
            penalty: Penalty::Custom(1e-20),
            min_segment_len: 1,
        };
        let report = detect_changepoints_pelt(&[0.0, 2.0], cfg).unwrap();
        assert_eq!(report.changepoints, [1]);
        let summary = Moments::from_slice(&[1e20, 1.0, -1e20]);
        close(summary.center + summary.offset, 1.0 / 3.0);
    }

    fn power_fixture() -> PowerProfile {
        PowerProfile {
            idle_watts: 20.0,
            active_watts: 100.0,
            psu_efficiency: 0.8,
            grid_gco2_per_kwh: 500.0,
            tariff_usd_per_kwh: 0.24,
            capex_usd_per_hour: Some(0.5),
        }
    }

    const POWER_TRACE: [(f64, f64); 3] = [(10.0, 20.0), (910.0, 180.0), (3610.0, 20.0)];

    #[test]
    fn trapezoidal_power_tracks_wall_cost_and_carbon() {
        let report =
            integrate_power(&POWER_TRACE, power_fixture(), IntegrationMode::Trapezoidal).unwrap();
        close(report.duration_s, 3600.0);
        let total = report.total;
        close(total.joules, 360_000.0);
        close(total.wh, 100.0);
        close(total.kwh, 0.1);
        close(total.wall_kwh, 0.125);
        close(total.electricity_micro_usd, 30_000.0);
        close(total.electricity_usd, 0.03);
        close(total.gco2, 62.5);
        close(total.capex_usd, 0.5);
        close(total.total_usd, 0.53);
        let above = report.incremental;
        close(above.wh, 80.0);
        close(above.wall_kwh, 0.1);
        close(above.gco2, 50.0);
        close(above.total_usd, 0.524);
    }

    #[test]
    fn step_power_holds_left_sample_over_irregular_intervals() {
        let report = integrate_power(&POWER_TRACE, power_fixture(), IntegrationMode::Step).unwrap();
        let total = report.total;
        close(total.joules, 504_000.0);
        close(total.wh, 140.0);
        close(total.kwh, 0.14);
        close(total.wall_kwh, 0.175);
        close(total.gco2, 87.5);
        close(total.electricity_micro_usd, 42_000.0);
        close(total.total_usd, 0.542);
        close(report.incremental.wh, 120.0);
        close(report.incremental.wall_kwh, 0.15);
        close(report.incremental.gco2, 75.0);
        close(report.incremental.total_usd, 0.536);
    }

    #[test]
    fn linear_idle_crossings_integrate_only_positive_triangles() {
        let samples = [(0.0, 10.0), (4.0, 50.0), (12.0, 10.0)];
        let report =
            integrate_power(&samples, power_fixture(), IntegrationMode::Trapezoidal).unwrap();
        close(report.total.joules, 360.0);
        // Crossings at 1s and 10s bound a triangle of height 30W.
        close(report.incremental.joules, 135.0);
        let step = integrate_power(&samples, power_fixture(), IntegrationMode::Step).unwrap();
        close(step.incremental.joules, 240.0);
    }

    #[test]
    fn below_idle_has_zero_marginal_electricity_but_elapsed_capex() {
        let samples = [(0.0, 20.0), (1800.0, 0.0)];
        for mode in [IntegrationMode::Step, IntegrationMode::Trapezoidal] {
            let report = integrate_power(&samples, power_fixture(), mode).unwrap();
            close(report.incremental.joules, 0.0);
            close(report.incremental.gco2, 0.0);
            close(report.incremental.electricity_usd, 0.0);
            close(report.incremental.total_usd, 0.25);
        }
    }

    #[test]
    fn strix_halo_active_estimate_applies_configurable_idle_and_efficiency() {
        let p = PowerProfile::default();
        let report = p.estimate_active(7200.0).unwrap();
        close(report.total.wh, p.active_watts * 2.0);
        close(report.total.capex_usd, 0.0);
        close(report.incremental.wh, (p.active_watts - p.idle_watts) * 2.0);
        close(
            report.incremental.wall_kwh,
            report.incremental.kwh / p.psu_efficiency,
        );
    }

    #[test]
    fn wall_meter_preserves_sub_micro_dollar_charges() {
        let profile = PowerProfile {
            idle_watts: 0.0,
            active_watts: 1.0,
            psu_efficiency: 1.0,
            tariff_usd_per_kwh: 0.9,
            capex_usd_per_hour: None,
            ..power_fixture()
        };
        let report = profile.estimate_active(1.0).unwrap();
        assert_eq!(report.incremental, report.total);
        close(report.total.wall_kwh, report.total.kwh);
        close(report.total.electricity_micro_usd, 0.25);
        close(report.total.total_usd, 2.5e-7);
    }

    #[test]
    fn energy_attribution_scales_both_views_by_measured_work() {
        let report = power_fixture().estimate_active(3600.0).unwrap();
        let work = Workload {
            tasks: 4,
            tokens: 250_000,
            verified_commits: 2,
            passing_tests: 8,
            total_attempts: 5,
        };
        let allocation = report.total.attribute(work).unwrap();
        close(allocation.per_task.joules, 90_000.0);
        close(allocation.per_task.gco2, 15.625);
        close(allocation.per_task.total_usd, 0.1325);
        let million = allocation.per_million_tokens.unwrap();
        close(million.wall_kwh, 0.5);
        close(million.gco2, 250.0);
        close(million.total_usd, 2.12);
        let commit = allocation.per_verified_commit.unwrap();
        close(commit.wh, 50.0);
        close(commit.electricity_micro_usd, 15_000.0);
        close(commit.gco2, 31.25);
        let test = allocation.per_passing_test.unwrap();
        close(test.wh, 12.5);
        close(test.gco2, 7.8125);
        close(test.total_usd, 0.06625);
        let above = report
            .incremental
            .attribute(work)
            .unwrap()
            .per_verified_commit
            .unwrap();
        close(above.wh, 40.0);
        close(above.gco2, 25.0);
        close(above.total_usd, 0.262);
    }

    #[test]
    fn missing_work_units_keep_attribution_undefined() {
        let energy = power_fixture().estimate_active(1.0).unwrap().total;
        let work = Workload {
            tasks: 1,
            total_attempts: 1,
            ..Workload::default()
        };
        let allocation = energy.attribute(work).unwrap();
        assert_eq!(allocation.per_task, energy);
        assert_eq!(allocation.per_million_tokens, None);
        assert_eq!(allocation.per_passing_test, None);
        assert_eq!(allocation.per_verified_commit, None);
        assert_eq!(energy.attribute(Workload::default()), Err(InvalidWorkload));
    }

    #[test]
    fn invalid_power_profile_parameters_are_rejected() {
        let p = power_fixture();
        for invalid in [
            PowerProfile {
                idle_watts: -1.0,
                ..p
            },
            PowerProfile {
                active_watts: 19.0,
                ..p
            },
            PowerProfile {
                active_watts: f64::NAN,
                ..p
            },
            PowerProfile {
                psu_efficiency: 0.0,
                ..p
            },
            PowerProfile {
                psu_efficiency: 1.01,
                ..p
            },
            PowerProfile {
                psu_efficiency: f64::NAN,
                ..p
            },
            PowerProfile {
                tariff_usd_per_kwh: -1.0,
                ..p
            },
            PowerProfile {
                grid_gco2_per_kwh: f64::INFINITY,
                ..p
            },
            PowerProfile {
                capex_usd_per_hour: Some(-1.0),
                ..p
            },
        ] {
            assert_eq!(invalid.estimate_active(1.0), Err(InvalidProfile));
        }
    }

    #[test]
    fn power_needs_two_samples_and_strictly_increasing_time() {
        let integrate = |samples: &[(f64, f64)]| {
            integrate_power(samples, power_fixture(), IntegrationMode::Step)
        };
        assert_eq!(integrate(&[]), Err(InsufficientHistory));
        assert_eq!(integrate(&POWER_TRACE[..1]), Err(InsufficientHistory));
        for end in [0.0, 1.0] {
            assert_eq!(
                integrate(&[(1.0, 10.0), (end, 15.0)]),
                Err(InvalidTimestamps)
            );
        }
    }

    #[test]
    fn power_rejects_nonfinite_timestamps_and_bad_watts_even_at_final_step() {
        for last in [
            (f64::NAN, 1.0),
            (f64::INFINITY, 1.0),
            (1.0, f64::NAN),
            (1.0, f64::INFINITY),
            (1.0, -0.5),
        ] {
            let samples = [(0.0, 1.0), last];
            assert_eq!(
                integrate_power(&samples, power_fixture(), IntegrationMode::Step),
                Err(InvalidSample)
            );
        }
    }

    #[test]
    fn power_overflow_is_reported_in_integration_and_attribution() {
        let high = PowerProfile {
            active_watts: f64::MAX,
            ..power_fixture()
        };
        assert_eq!(high.estimate_active(2.0), Err(Overflow));
        let energy = high.estimate_active(1.0).unwrap().total;
        let work = Workload {
            tasks: 1,
            tokens: 1,
            total_attempts: 1,
            ..Workload::default()
        };
        assert_eq!(energy.attribute(work), Err(Overflow));
    }

    fn local_lane() -> ExecutionLane {
        let work = Workload {
            tasks: 4,
            tokens: 250_000,
            verified_commits: 2,
            passing_tests: 8,
            total_attempts: 5,
        };
        let report = power_fixture().estimate_active(3600.0).unwrap();
        ExecutionLane::local("Local Qwen4", work, 0.6, report.duration_s, report.total).unwrap()
    }

    #[test]
    fn local_roi_includes_wall_losses_capex_and_failed_attempts() {
        let report = local_lane().metrics().unwrap();
        close(report.total_usd, 0.53);
        close(report.usd_per_verified_commit.unwrap(), 0.265);
        close(report.usd_per_passing_test.unwrap(), 0.06625);
        close(report.kwh_per_verified_commit.unwrap(), 0.0625);
        close(report.gco2_per_verified_commit.unwrap(), 31.25);
        close(report.joules_per_1k_tokens.unwrap(), 1800.0);
        close(report.verification_yield.unwrap(), 0.4);
        close(report.verified_commits_per_hour, 2.0);
        close(report.tier.wall_clock_latency_s, 900.0);
        close(report.tier.gco2_per_task.unwrap(), 15.625);
    }

    #[test]
    fn subscription_spreads_window_charge_over_measured_outputs() {
        let mut lane = local_lane();
        lane.billing = Billing::Subscription {
            monthly_usd: 200.0,
            window_months: 0.25,
        };
        lane.workload.verified_commits = 4;
        lane.elapsed_s = 1800.0;
        lane.gco2 = None;
        lane.wall_kwh = None;
        let r = lane.metrics().unwrap();
        close(r.total_usd, 50.0);
        close(r.usd_per_verified_commit.unwrap(), 12.5);
        close(r.usd_per_passing_test.unwrap(), 6.25);
        close(r.verified_commits_per_hour, 8.0);
        assert_eq!(r.gco2_per_verified_commit, None);
        assert_eq!(r.kwh_per_verified_commit, None);
        assert_eq!(r.joules_per_1k_tokens, None);
    }

    #[test]
    fn local_subscription_and_api_flow_into_one_efficiency_report() {
        let local = local_lane();
        let pro = ExecutionLane {
            id: "Pro Astra".into(),
            quality_score: 0.8,
            wall_clock_latency_s: 500.0,
            elapsed_s: 2000.0,
            billing: Billing::Subscription {
                monthly_usd: 150.0,
                window_months: 0.01,
            },
            wall_kwh: None,
            gco2: None,
            ..local.clone()
        };
        let api = ExecutionLane {
            id: "Cloud API".into(),
            quality_score: 1.0,
            wall_clock_latency_s: 100.0,
            elapsed_s: 400.0,
            billing: Billing::Api {
                usd_per_million_tokens: 10.0,
            },
            ..pro.clone()
        };
        let report = compare_lanes(&[local, pro, api], TierWeights::default()).unwrap();
        assert_eq!(
            report.analysis.frontier,
            ["Local Qwen4", "Pro Astra", "Cloud API"]
        );
        assert_eq!(report.analysis.recommended, "Pro Astra");
        let api = &report.lanes[2];
        close(api.total_usd, 2.5);
        close(api.usd_per_verified_commit.unwrap(), 1.25);
        close(api.usd_per_passing_test.unwrap(), 0.3125);
        close(api.tier.usd_per_task, 0.625);
        close(api.verified_commits_per_hour, 18.0);
    }

    #[test]
    fn zero_verified_outputs_do_not_imply_free_commits() {
        let lane = ExecutionLane {
            workload: Workload {
                tasks: 1,
                ..Workload::default()
            },
            billing: Billing::Measured { usd: 9.0 },
            ..local_lane()
        };
        let r = lane.metrics().unwrap();
        assert_eq!(r.tier.usd_per_task, 9.0);
        assert_eq!(r.usd_per_verified_commit, None);
        assert_eq!(r.usd_per_passing_test, None);
        assert_eq!(r.joules_per_1k_tokens, None);
        assert_eq!(r.verification_yield, None);
        assert_eq!(r.verified_commits_per_hour, 0.0);
    }

    #[test]
    fn lane_validation_rejects_bad_work_costs_and_elapsed_time() {
        let mut lane = local_lane();
        lane.workload.total_attempts = 0;
        assert_eq!(lane.metrics(), Err(InvalidWorkload));
        assert_eq!(compare_lanes(&[], TierWeights::default()), Err(EmptyInput));
        let mut lane = local_lane();
        for elapsed in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            lane.elapsed_s = elapsed;
            assert_eq!(lane.metrics(), Err(InvalidTier));
        }
        let mut lane = local_lane();
        for billing in [
            Billing::Local {
                electricity_usd: -1.0,
                capex_usd: 2.0,
            },
            Billing::Subscription {
                monthly_usd: 100.0,
                window_months: 0.0,
            },
            Billing::Api {
                usd_per_million_tokens: f64::NAN,
            },
            Billing::Measured { usd: f64::INFINITY },
        ] {
            lane.billing = billing;
            assert_eq!(lane.metrics(), Err(InvalidCost));
        }
        lane.billing = Billing::Subscription {
            monthly_usd: f64::MAX,
            window_months: 2.0,
        };
        assert_eq!(lane.metrics(), Err(Overflow));
    }

    fn break_even_fixture() -> BreakEvenInput {
        BreakEvenInput {
            hardware_micro_usd: 2_400_000_000,
            amortization_months: 24,
            electricity_micro_usd_per_commit: 20_000,
            api_micro_usd_per_commit: 520_000,
            commits_per_month: 400,
        }
    }

    #[test]
    fn break_even_distinguishes_equality_from_strict_savings() {
        let r = break_even(break_even_fixture()).unwrap();
        close(r.amortized_usd_per_month, 100.0);
        close(r.savings_usd_per_commit, 0.5);
        close(r.equal_cost_commits_per_month.unwrap(), 200.0);
        assert_eq!(r.first_cheaper_commits_per_month, Some(201));
        close(r.payback_months.unwrap(), 12.0);
    }

    #[test]
    fn fractional_threshold_and_zero_volume_payback() {
        let mut input = break_even_fixture();
        input.api_micro_usd_per_commit = 320_000;
        input.commits_per_month = 0;
        let r = break_even(input).unwrap();
        close(r.equal_cost_commits_per_month.unwrap(), 1000.0 / 3.0);
        assert_eq!(r.first_cheaper_commits_per_month, Some(334));
        assert_eq!(r.payback_months, None);
        input.hardware_micro_usd = 0;
        input.commits_per_month = 1;
        let free = break_even(input).unwrap();
        assert_eq!(free.first_cheaper_commits_per_month, Some(1));
        assert_eq!(free.payback_months, Some(0.0));
    }

    #[test]
    fn no_break_even_without_positive_marginal_savings() {
        for api_micro_usd_per_commit in [0, 20_000] {
            let r = break_even(BreakEvenInput {
                api_micro_usd_per_commit,
                ..break_even_fixture()
            })
            .unwrap();
            assert!(r.savings_usd_per_commit <= 0.0);
            assert_eq!(r.equal_cost_commits_per_month, None);
            assert_eq!(r.first_cheaper_commits_per_month, None);
            assert_eq!(r.payback_months, None);
        }
        assert_eq!(
            break_even(BreakEvenInput {
                amortization_months: 0,
                ..break_even_fixture()
            }),
            Err(InvalidConfig)
        );
    }

    #[test]
    fn integer_threshold_is_exact_beyond_f64_and_u64_units() {
        let input = BreakEvenInput {
            hardware_micro_usd: u64::MAX,
            amortization_months: 1,
            electricity_micro_usd_per_commit: 0,
            api_micro_usd_per_commit: 1,
            commits_per_month: u64::MAX,
        };
        let r = break_even(input).unwrap();
        assert_eq!(r.first_cheaper_commits_per_month, Some(1_u128 << 64));
        close(r.payback_months.unwrap(), 1.0);
        let r = break_even(BreakEvenInput {
            api_micro_usd_per_commit: u64::MAX,
            ..input
        })
        .unwrap();
        assert_eq!(r.first_cheaper_commits_per_month, Some(2));
        assert!(r.payback_months.unwrap() > 0.0);
    }

    fn measured_tier(id: &str, quality_score: f64, usd_per_task: f64, latency_s: f64) -> Tier {
        Tier {
            id: id.into(),
            quality_score,
            usd_per_task,
            wall_clock_latency_s: latency_s,
            gco2_per_task: None,
        }
    }

    fn tradeoff_tiers() -> [Tier; 3] {
        [
            measured_tier("Local Qwen4", 0.5, 0.1, 10.0),
            measured_tier("Pro Astra", 0.75, 0.5, 6.0),
            measured_tier("Cloud API", 1.0, 0.9, 2.0),
        ]
    }

    #[test]
    fn pareto_balanced_weights_pick_the_knee() {
        let report = analyze_tiers(&tradeoff_tiers(), TierWeights::default()).unwrap();
        assert_eq!(report.frontier, ["Local Qwen4", "Pro Astra", "Cloud API"]);
        assert_eq!(report.recommended, "Pro Astra");
        close(report.tiers[1].tchebycheff, 0.5);
        assert!(report.tiers.iter().all(|t| t.dominated_by.is_none()));
    }

    #[test]
    fn pareto_preference_shifts_do_not_remove_tradeoffs() {
        for (quality, cost, winner) in [(1.0, 4.0, "Local Qwen4"), (4.0, 1.0, "Cloud API")] {
            let weights = TierWeights {
                quality,
                cost,
                ..TierWeights::default()
            };
            let report = analyze_tiers(&tradeoff_tiers(), weights).unwrap();
            assert_eq!(report.recommended, winner);
            assert_eq!(report.frontier.len(), 3);
        }
    }

    #[test]
    fn pareto_witnesses_trace_the_longest_chain() {
        let tiers = [
            measured_tier("worst", 0.2, 1.0, 3.0),
            measured_tier("fast", 0.6, 0.6, 1.0),
            measured_tier("best", 0.6, 0.5, 1.0),
            measured_tier("cheap", 0.6, 0.5, 2.0),
            measured_tier("middle", 0.6, 0.6, 2.0),
        ];
        let report = analyze_tiers(&tiers, TierWeights::default()).unwrap();
        assert_eq!(report.frontier, ["best"]);
        for (row, rank) in report.tiers.iter().zip([3, 1, 0, 1, 2]) {
            assert_eq!(row.rank, rank);
            if rank == 0 {
                assert!(row.dominated_by.is_none());
                continue;
            }
            let id = row.dominated_by.as_ref().unwrap();
            let witness = report.tiers.iter().find(|r| r.tier.id == *id).unwrap();
            assert_eq!(witness.rank + 1, rank);
            let (a, b) = (&witness.tier, &row.tier);
            assert!(a.quality_score >= b.quality_score);
            assert!(a.usd_per_task <= b.usd_per_task);
            assert!(a.wall_clock_latency_s <= b.wall_clock_latency_s);
            assert!(
                a.quality_score > b.quality_score
                    || a.usd_per_task < b.usd_per_task
                    || a.wall_clock_latency_s < b.wall_clock_latency_s
            );
        }
    }

    #[test]
    fn pareto_equal_points_do_not_dominate_and_ties_use_id() {
        let mut tiers = [
            measured_tier("b", 0.5, -0.0, 2.0),
            measured_tier("a", 0.5, 0.0, 2.0),
        ];
        for _ in 0..2 {
            let report = analyze_tiers(&tiers, TierWeights::default()).unwrap();
            assert_eq!(report.frontier.len(), 2);
            assert_eq!(report.recommended, "a");
            close(report.tiers[0].tchebycheff, 0.0);
            tiers.reverse();
        }
    }

    #[test]
    fn pareto_dominance_uses_exact_quality_comparisons() {
        let tiers = [
            measured_tier("a", 0.0, 0.0, 0.0),
            measured_tier("b", f64::MIN_POSITIVE, 0.0, 0.0),
        ];
        let report = analyze_tiers(&tiers, TierWeights::default()).unwrap();
        assert_eq!(report.tiers[0].dominated_by.as_deref(), Some("b"));
        assert_eq!(report.recommended, "b");
    }

    #[test]
    fn pareto_carbon_can_reverse_recommendation_and_change_dominance() {
        let mut tiers = [
            measured_tier("quick", 0.8, 0.1, 1.0),
            measured_tier("clean", 0.8, 0.1, 2.0),
            measured_tier("wasteful", 0.8, 0.1, 2.0),
        ];
        for (t, carbon) in tiers.iter_mut().zip([10.0, 1.0, 20.0]) {
            t.gco2_per_task = Some(carbon);
        }
        let base = analyze_tiers(&tiers, TierWeights::default()).unwrap();
        assert_eq!(base.frontier, ["quick"]);
        let weights = TierWeights {
            carbon: Some(3.0),
            ..TierWeights::default()
        };
        let report = analyze_tiers(&tiers, weights).unwrap();
        assert_eq!(report.frontier, ["quick", "clean"]);
        assert_eq!(report.recommended, "clean");
        assert_eq!(report.tiers[2].rank, 1);
    }

    #[test]
    fn pareto_rejects_missing_carbon_and_invalid_weights() {
        for weights in [
            TierWeights {
                carbon: Some(1.0),
                ..TierWeights::default()
            },
            TierWeights {
                cost: -0.1,
                ..TierWeights::default()
            },
            TierWeights {
                quality: f64::NAN,
                ..TierWeights::default()
            },
            TierWeights {
                quality: 0.0,
                cost: 0.0,
                latency: 0.0,
                carbon: None,
            },
        ] {
            assert!(analyze_tiers(&tradeoff_tiers(), weights).is_err());
        }
    }

    #[test]
    fn pareto_rejects_empty_and_ambiguous_tiers() {
        let weights = TierWeights::default();
        assert_eq!(analyze_tiers(&[], weights), Err(EmptyInput));
        let mut tiers = tradeoff_tiers();
        tiers[1].id = tiers[0].id.clone();
        assert_eq!(analyze_tiers(&tiers, weights), Err(DuplicateId));
        tiers[1].id = "  ".into();
        assert_eq!(analyze_tiers(&tiers, weights), Err(InvalidId));
    }

    #[test]
    fn pareto_rejects_nonfinite_or_out_of_range_objectives() {
        for tier in [
            measured_tier("a", f64::NAN, 1.0, 1.0),
            measured_tier("a", 1.1, 1.0, 1.0),
            measured_tier("a", 0.8, -1.0, 1.0),
            measured_tier("a", 0.8, 1.0, -1.0),
            measured_tier("a", 0.8, 1.0, f64::INFINITY),
            Tier {
                gco2_per_task: Some(-1.0),
                ..measured_tier("a", 0.8, 1.0, 1.0)
            },
        ] {
            assert_eq!(
                analyze_tiers(&[tier], TierWeights::default()),
                Err(InvalidTier)
            );
        }
    }

    #[test]
    fn hypervolume_subtracts_overlap_in_two_and_three_dimensions() {
        let tiers = [
            measured_tier("a", 0.75, 0.75, 0.5),
            measured_tier("b", 0.5, 0.25, 0.75),
        ];
        let report = analyze_tiers(&tiers, TierWeights::default()).unwrap();
        close(
            report.hypervolume_2d([1.0, 0.0], [0.0, 1.0]).unwrap(),
            0.4375,
        );
        close(
            report
                .hypervolume_3d([1.0, 0.0, 0.0], [0.0, 1.0, 1.0])
                .unwrap(),
            0.15625,
        );
    }

    #[test]
    fn hypervolume_uses_fixed_bounds_and_ignores_dominated_points() {
        let mut tiers = tradeoff_tiers().to_vec();
        let volume = |t: &[Tier]| {
            analyze_tiers(t, TierWeights::default())
                .unwrap()
                .hypervolume_3d([1.0, 0.0, 0.0], [0.0, 1.0, 12.0])
                .unwrap()
        };
        let initial = volume(&tiers);
        tiers.push(measured_tier("slower", 0.7, 0.6, 8.0));
        close(volume(&tiers), initial);
        tiers.push(measured_tier("ideal", 1.0, 0.0, 0.0));
        assert!(volume(&tiers) > initial);
        close(volume(&tiers), 1.0);
    }

    #[test]
    fn hypervolume_handles_nonzero_origins_and_nadir_faces() {
        let tiers = [
            measured_tier("middle", 0.75, 8.0, 5.0),
            measured_tier("slow", 1.0, 6.0, 9.0),
        ];
        let report = analyze_tiers(&tiers, TierWeights::default()).unwrap();
        close(
            report
                .hypervolume_3d([1.0, 6.0, 1.0], [0.5, 10.0, 9.0])
                .unwrap(),
            0.125,
        );
        close(report.hypervolume_2d([1.0, 6.0], [0.5, 10.0]).unwrap(), 1.0);
    }

    #[test]
    fn hypervolume_matches_independent_cell_count_on_a_grid() {
        let tiers = [
            measured_tier("a", 1.0, 0.5, 0.75),
            measured_tier("b", 0.75, 0.25, 0.5),
            measured_tier("c", 0.5, 0.75, 0.0),
            measured_tier("d", 0.5, 0.0, 0.5),
        ];
        let mut cells = 0;
        for q in 1..=4 {
            for c in 0..4 {
                for s in 0..4 {
                    if tiers.iter().any(|t| {
                        t.quality_score >= q as f64 / 4.0
                            && t.usd_per_task <= c as f64 / 4.0
                            && t.wall_clock_latency_s <= s as f64 / 4.0
                    }) {
                        cells += 1;
                    }
                }
            }
        }
        let report = analyze_tiers(&tiers, TierWeights::default()).unwrap();
        let volume = report
            .hypervolume_3d([1.0, 0.0, 0.0], [0.0, 1.0, 1.0])
            .unwrap();
        close(volume, cells as f64 / 64.0);
    }

    #[test]
    fn hypervolume_rejects_invalid_or_non_enclosing_boxes() {
        let report = analyze_tiers(&tradeoff_tiers(), TierWeights::default()).unwrap();
        for nadir in [
            [1.0, 1.0],
            [0.0, 0.5],
            [0.0, f64::NAN],
            [0.0, f64::INFINITY],
        ] {
            assert_eq!(report.hypervolume_2d([1.0, 0.0], nadir), Err(InvalidConfig));
        }
        assert_eq!(
            report.hypervolume_3d([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            Err(InvalidConfig)
        );
    }
}
