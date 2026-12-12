//! Offline, deterministic quota pacing, tail risk and provider allocation.
//!
//! * [`MpcConfig::plan`] allocates a continuous quota until reset. Replan
//!   after each observation with the remaining budget and updated forecasts.
//! * [`empirical_risk`] integrates the upper tail including fractional atoms.
//!   [`cvar_budget_guard`] converts spend per admission to a concurrency cap.
//! * [`allocate_tiers`] dispatches divisible work under fixed commitments.
//!
//! Use consistent units for each calculation. Monetary amounts and quota
//! are continuous, except for explicit integer concurrency limits.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetError {
    InvalidInput,
    Infeasible,
    Overflow,
    InfiniteMean,
    NoConvergence,
}

use BudgetError::*;
type Result<T> = std::result::Result<T, BudgetError>;

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

fn finite(x: f64) -> Result<f64> {
    x.is_finite().then_some(x).ok_or(Overflow)
}

fn check_alpha(alpha: f64) -> Result<()> {
    (0.0..1.0)
        .contains(&alpha)
        .then_some(())
        .ok_or(InvalidInput)
}

// Neumaier summation keeps small contributions even across large bursts.
fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0.0_f64, 0.0);
    for x in values {
        let next = sum + x;
        if !next.is_finite() {
            return next;
        }
        correction += if sum.abs() >= x.abs() {
            (sum - next) + x
        } else {
            (x - next) + sum
        };
        sum = next;
    }
    sum + correction
}

// Last representable point satisfying a decreasing predicate true at zero.
// Positive IEEE 754 bit patterns are ordered, even in the subnormal range.
fn last_feasible(upper: f64, mut feasible: impl FnMut(f64) -> bool) -> f64 {
    if feasible(upper) {
        return upper;
    }
    let (mut lo, mut hi) = (0, upper.to_bits());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if feasible(f64::from_bits(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::from_bits(lo)
}

fn normal_density(z: f64) -> f64 {
    (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt()
}

// Integrate around zero by expanding (Phi(z) - 1/2) / phi(z).
// In the upper tail use Laplace's continued fraction for Mills' ratio.
fn normal_survival(z: f64) -> f64 {
    if z < 0.0 {
        return 1.0 - normal_survival(-z);
    }
    if z < 2.0 {
        let mut term = z;
        let mut sum = term;
        for k in 1..=64 {
            term *= z * z / f64::from(2 * k + 1);
            sum += term;
            if term <= sum * f64::EPSILON {
                break;
            }
        }
        0.5 - sum * normal_density(z)
    } else {
        let mut fraction = 0.0;
        for k in (1..=128).rev() {
            fraction = f64::from(k) / (z + fraction);
        }
        normal_density(z) / (z + fraction)
    }
}

fn normal_isf(p: f64) -> Result<f64> {
    if !(p > 0.0 && p < 1.0) {
        return Err(InvalidInput);
    }
    if p > 0.5 {
        return Ok(-normal_isf(1.0 - p)?);
    }
    if p == 0.5 {
        return Ok(0.0);
    }
    Ok(last_feasible(40.0, |z| normal_survival(z) > p).next_up())
}

/// The forecast mean caps useful planned work, subject to the rate floor.
/// Variance describes additive, zero-mean spend error relative to the plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemandForecast {
    pub mean: f64,
    pub variance: f64,
    pub value: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyMargin {
    /// Distribution-free one-sided bound for uncorrelated errors.
    Cantelli,
    /// Requires a Gaussian aggregate error with the specified variance.
    Gaussian,
}

impl SafetyMargin {
    /// One-sided safety factor for a violation probability in (0, 1).
    /// Always retain the deterministic budget cap, even for delta > 1/2.
    pub fn factor(self, delta: f64) -> Result<f64> {
        if !(delta > 0.0 && delta < 1.0) {
            return Err(InvalidInput);
        }
        Ok(match self {
            Self::Cantelli => (1.0 - delta).sqrt() / delta.sqrt(),
            Self::Gaussian => normal_isf(delta)?.max(0.0),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MpcConfig {
    pub u_min: f64,
    pub u_max: f64,
    /// Positive slope of diminishing marginal utility.
    pub curvature: f64,
    /// Nonnegative quadratic cost of quota left at reset.
    pub waste_penalty: f64,
    pub delta: f64,
    pub safety: SafetyMargin,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MpcPlan {
    pub immediate: f64,
    pub trajectory: Vec<f64>,
    pub safety_margin: f64,
    pub safe_budget: f64,
    pub planned_spend: f64,
    pub objective: f64,
    /// Multiplier of the tightened quota cap, holding the terminal target fixed.
    pub shadow_price: f64,
    /// Net sensitivity when the terminal target also moves with the budget.
    pub marginal_value: f64,
    /// Maximum absolute primal, dual, complementarity and stationarity error.
    pub kkt_residual: f64,
}

// A rounded-up difference can strand the next solve just below its
// required reserve, even with no forecast error.
fn after_reserve(budget: f64, reserve: f64) -> f64 {
    let available = budget - reserve;
    if budget - available < reserve {
        available.next_down()
    } else {
        available
    }
}

impl MpcConfig {
    fn cap(self, slot: &DemandForecast) -> f64 {
        slot.mean.clamp(self.u_min, self.u_max)
    }

    fn utility(self, slot: &DemandForecast, units: f64) -> f64 {
        units * (-0.5 * self.curvature).mul_add(units, slot.value)
    }

    fn terminal_cost(self, remaining: f64) -> f64 {
        0.5 * self.waste_penalty * remaining * remaining
    }

    /// Maximize sum(v u - a u²/2) - w (B - S)²/2 for S = sum(u),
    /// a = curvature and w = waste_penalty. Each rate lies between u_min
    /// and clamp(mean, u_min, u_max). A minimum reserves capacity even
    /// when less work is expected. Require S <= C = B - z sqrt(sum variance).
    /// This bounds P(S + sum(errors) > B) by delta for the selected model
    /// at this solve. It is not a joint guarantee across successive replans.
    ///
    /// The Hessian is negative definite. With effective price
    /// p = lambda - w (B - S), stationarity gives u = clamp((v - p)/a).
    /// For p > 0 the budget must bind. Otherwise increase the subsidy -p
    /// until either S = C or -p = w (B - S). Both tests are monotone.
    /// Search to adjacent floats on the feasible side. Both work and
    /// storage are O(H) at fixed floating-point precision. Return
    /// [`BudgetError::NoConvergence`] if rounding prevents a feasible
    /// solution with stationarity and complementarity accurate to 1e-9
    /// relative to the price and objective scales (floored at one).
    pub fn plan(self, budget: f64, forecast: &[DemandForecast]) -> Result<MpcPlan> {
        if forecast.is_empty()
            || !nonnegative(budget)
            || !nonnegative(self.u_min)
            || !nonnegative(self.u_max)
            || self.u_max < self.u_min
            || !positive(self.curvature)
            || !nonnegative(self.waste_penalty)
            || forecast
                .iter()
                .any(|f| !nonnegative(f.mean) || !nonnegative(f.variance) || !nonnegative(f.value))
        {
            return Err(InvalidInput);
        }
        let z = self.safety.factor(self.delta)?;
        let variance = finite(compensated_sum(forecast.iter().map(|f| f.variance)))?;
        let safety_margin = finite(z * variance.sqrt())?;
        let safe_budget = after_reserve(budget, safety_margin);
        let demand = |f: &DemandForecast, p: f64, offset: f64| {
            (((f.value - p) + offset) / self.curvature).clamp(self.u_min, self.cap(f))
        };
        // Include the cap in the compensated sum. Rounding S before
        // comparing it to C could hide a small but real overspend.
        let excess = |p, offset| {
            compensated_sum(
                std::iter::once(-safe_budget).chain(forecast.iter().map(|f| demand(f, p, offset))),
            )
        };
        let top = forecast.iter().map(|f| f.value).fold(0.0, f64::max);
        if excess(top, 0.0) > 0.0 {
            return Err(Infeasible);
        }
        let w = self.waste_penalty;
        let (price, offset) = if excess(0.0, 0.0) > 0.0 {
            let lo = last_feasible(top, |p| excess(p, 0.0) > 0.0);
            let hi = lo.next_up();
            // If v and p nearly cancel, a single price ulp can span a
            // whole slot. Keep the low part separate until after v - p.
            let offset = if excess(hi, 0.0) < 0.0 {
                last_feasible(hi - lo, |d| excess(hi, d) <= 0.0)
            } else {
                0.0
            };
            (hi, offset)
        } else {
            let subsidy = last_feasible(finite(w * budget)?, |subsidy| {
                let gap = excess(-subsidy, 0.0);
                gap <= 0.0 && subsidy <= w * ((budget - safe_budget) - gap)
            });
            (-subsidy, 0.0)
        };
        let trajectory: Vec<_> = forecast.iter().map(|f| demand(f, price, offset)).collect();
        let planned_spend = finite(compensated_sum(trajectory.iter().copied()))?;
        let remaining = budget - planned_spend;
        let shadow_price = finite(w.mul_add(budget - safe_budget, price - offset))?.max(0.0);
        let marginal_value = finite((-w).mul_add(remaining, shadow_price))?;
        let slack = safe_budget - planned_spend;
        let complementarity = finite(shadow_price * slack)?.abs();
        let mut stationarity = 0.0_f64;
        for (f, &u) in forecast.iter().zip(&trajectory) {
            let gradient = finite((-self.curvature).mul_add(u, f.value) - marginal_value)?;
            if u > self.u_min {
                stationarity = stationarity.max(-gradient);
            }
            if u < self.cap(f) {
                stationarity = stationarity.max(gradient);
            }
        }
        let price_scale = top.max(marginal_value.abs()).max(1.0);
        if slack < 0.0
            || stationarity > 1e-9 * price_scale
            || complementarity > 1e-9 * shadow_price.max(1.0) * safe_budget.max(1.0)
        {
            return Err(NoConvergence);
        }
        let utility = compensated_sum(
            forecast
                .iter()
                .zip(&trajectory)
                .map(|(f, &u)| self.utility(f, u)),
        );
        Ok(MpcPlan {
            immediate: trajectory[0],
            trajectory,
            safety_margin,
            safe_budget,
            planned_spend,
            objective: finite(utility - self.terminal_cost(remaining))?,
            shadow_price,
            marginal_value,
            kkt_residual: stationarity.max(complementarity),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PacingTrace {
    /// Offered quotas, before observing demand in each slot.
    pub actions: Vec<f64>,
    pub served: Vec<f64>,
    pub remaining_budget: f64,
    pub served_value: f64,
    /// Realized concave utility less terminal waste cost.
    pub objective: f64,
    /// Number of completed slots when the budget first reached zero.
    pub exhausted_after: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PacingComparison {
    pub mpc: PacingTrace,
    pub uniform: PacingTrace,
    pub greedy: PacingTrace,
}

impl MpcConfig {
    /// Replay one reset window. At each slot only realized spend so far and
    /// the remaining forecast are known. Unused offers return to the budget.
    /// Uniform splits the balance equally over remaining slots. Greedy offers
    /// as much as possible while reserving future mandatory minima.
    pub fn simulate(
        self,
        budget: f64,
        forecast: &[DemandForecast],
        realized: &[f64],
    ) -> Result<PacingComparison> {
        if forecast.is_empty()
            || forecast.len() != realized.len()
            || !realized.iter().copied().all(nonnegative)
        {
            return Err(InvalidInput);
        }
        let replay = |policy: &dyn Fn(f64, &[DemandForecast]) -> Result<f64>| {
            let mut remaining = budget;
            let mut exhausted_after = (budget == 0.0).then_some(0);
            let mut actions = Vec::with_capacity(forecast.len());
            let mut served = Vec::with_capacity(forecast.len());
            for (i, &demand) in realized.iter().enumerate() {
                let offer = policy(remaining, &forecast[i..])?.min(remaining);
                let units = offer.min(demand);
                actions.push(offer);
                served.push(units);
                remaining -= units;
                if remaining == 0.0 && exhausted_after.is_none() {
                    exhausted_after = Some(i + 1);
                }
            }
            let pairs = forecast.iter().zip(&served);
            let served_value = finite(compensated_sum(pairs.clone().map(|(f, &u)| u * f.value)))?;
            let utility = compensated_sum(pairs.map(|(f, &u)| self.utility(f, u)));
            Ok::<_, BudgetError>(PacingTrace {
                actions,
                served,
                remaining_budget: remaining,
                served_value,
                objective: finite(utility - self.terminal_cost(remaining))?,
                exhausted_after,
            })
        };
        let future_minimum = |n: usize| self.u_min * (n - 1) as f64;
        let mpc = replay(&|b, future| {
            let plan = self.plan(b, future)?;
            let limit = after_reserve(plan.safe_budget, future_minimum(future.len()));
            Ok(plan.immediate.min(limit.max(self.u_min)))
        })?;
        let uniform =
            replay(&|b, future| Ok((b / future.len() as f64).clamp(self.u_min, self.u_max)))?;
        let greedy = replay(&|b, future| {
            Ok(after_reserve(b, future_minimum(future.len())).clamp(self.u_min, self.u_max))
        })?;
        Ok(PacingComparison {
            mpc,
            uniform,
            greedy,
        })
    }
}

/// Upper-tail loss quantile and expected shortfall. Larger losses are worse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Risk {
    pub var: f64,
    pub cvar: f64,
}

/// Rockafellar-Uryasev objective t + E[(X - t)+] / (1 - alpha)
/// for equally likely outcomes. Its minimum is the expected shortfall.
pub fn rockafellar_uryasev(samples: &[f64], alpha: f64, t: f64) -> Result<f64> {
    check_alpha(alpha)?;
    if samples.is_empty() || !t.is_finite() || samples.iter().any(|x| !x.is_finite()) {
        return Err(InvalidInput);
    }
    let n = samples.len() as f64;
    let nearest = (alpha * n).round();
    // At an empirical CDF boundary the tail contains an integer number
    // of samples. In particular (1 - 0.9) * 10 rounds slightly below 1.
    let mass = if nearest / n == alpha {
        n - nearest
    } else {
        (1.0 - alpha) * n
    };
    let above = samples.iter().copied().filter(|&x| x > t);
    let (count, maximum) = above
        .clone()
        .fold((0_usize, t), |(n, max), x| (n + 1, max.max(x)));
    let count = count as f64;
    if count <= mass {
        // This is a convex combination. Integrate directly for a negative
        // threshold to avoid cancellation, and use excesses for tightly
        // clustered positive spend. Enforce the range even after rounding.
        let value = if t < 0.0 {
            let atom = t * ((mass - count) / mass);
            compensated_sum(above.map(|x| x / mass).chain([atom]))
        } else {
            t + compensated_sum(above.map(|x| (x - t) / mass))
        };
        finite(value.clamp(t, maximum))
    } else {
        finite(t + compensated_sum(above.map(|x| (x - t) / mass)))
    }
}

// Lower inverse CDF for nonempty samples and 0 <= alpha <= 1.
fn empirical_quantile(samples: &[f64], alpha: f64) -> f64 {
    let mut ranked = samples.to_vec();
    let n = ranked.len();
    // Compare the CDF directly, avoiding ceil(alpha * n) rounding up
    // an entire rank for probabilities such as 0.07 at n = 100.
    let mut rank = (alpha * n as f64) as usize;
    if rank > 0 && rank as f64 / n as f64 >= alpha {
        rank -= 1;
    }
    *ranked.select_nth_unstable_by(rank, f64::total_cmp).1
}

/// Empirical inverse CDF (sample minimum at alpha = 0) and exact mean
/// of the worst 1 - alpha mass. Atoms at VaR enter only in the amount
/// needed to fill the tail. Accepts signed losses and 0 <= alpha < 1.
pub fn empirical_risk(samples: &[f64], alpha: f64) -> Result<Risk> {
    check_alpha(alpha)?;
    if samples.is_empty() || samples.iter().any(|x| !x.is_finite()) {
        return Err(InvalidInput);
    }
    let var = empirical_quantile(samples, alpha);
    Ok(Risk {
        var,
        cvar: rockafellar_uryasev(samples, alpha, var)?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Subadditivity {
    pub joint_cvar: f64,
    pub separate_cvar: f64,
    pub verified: bool,
}

/// Check CVaR(X + Y) <= CVaR(X) + CVaR(Y) on paired scenarios.
/// Pair before ranking to preserve the empirical dependence structure.
pub fn verify_subadditivity(x: &[f64], y: &[f64], alpha: f64) -> Result<Subadditivity> {
    if x.len() != y.len() {
        return Err(InvalidInput);
    }
    let a = empirical_risk(x, alpha)?.cvar;
    let b = empirical_risk(y, alpha)?.cvar;
    let joint = x
        .iter()
        .zip(y)
        .map(|(x, y)| finite(x + y))
        .collect::<Result<Vec<_>>>()?;
    let joint_cvar = empirical_risk(&joint, alpha)?.cvar;
    let separate_cvar = finite(a + b)?;
    let tolerance = 16.0 * f64::EPSILON * a.abs().max(b.abs()).max(joint_cvar.abs());
    Ok(Subadditivity {
        joint_cvar,
        separate_cvar,
        verified: joint_cvar - separate_cvar <= tolerance,
    })
}

/// Location-scale Student t for signed spend deviations. The upper first
/// moment exists for df > 1. The variance when df > 2 is scale² df / (df - 2).
/// Requires 0 < alpha < 1 and a representable two-sided confidence below 1.
pub fn student_t_risk(location: f64, scale: f64, df: f64, alpha: f64) -> Result<Risk> {
    check_alpha(alpha)?;
    if alpha == 0.0 || !location.is_finite() || !positive(scale) || !positive(df) {
        return Err(InvalidInput);
    }
    if df <= 1.0 {
        return Err(InfiniteMean);
    }
    let confidence = 2.0 * alpha - 1.0;
    let t = if confidence == 0.0 {
        0.0
    } else {
        if confidence.abs() >= 1.0 {
            return Err(Overflow);
        }
        crate::swarm_quota_governor::student_t_critical(df, confidence.abs())
            .map_err(|_| NoConvergence)?
            .copysign(confidence)
    };

    // Gamma(a+1/2)/Gamma(a) via recurrence and the Stirling expansion of
    // the log ratio. At a >= 32 the omitted a^-9 term is below 5e-17.
    let mut a = df / 2.0;
    let mut factor = 1.0;
    while a < 32.0 {
        factor *= a / (a + 0.5);
        a += 1.0;
    }
    let y = 1.0 / (a * a);
    let correction = (-0.125 + y * (1.0 / 192.0 + y * (-1.0 / 640.0 + y * 17.0 / 14_336.0))) / a;
    let density_at_zero = factor * (a / df / std::f64::consts::PI).sqrt() * correction.exp();
    // Integrate x f_df(x) from t to infinity, then divide by the tail mass.
    let partial =
        density_at_zero * (df / (df - 1.0)) * ((1.0 - df) * 0.5 * (t * t / df).ln_1p()).exp();
    Ok(Risk {
        var: finite(scale.mul_add(t, location))?,
        cvar: finite(scale.mul_add(partial / (1.0 - alpha), location))?,
    })
}

/// Spend is max(0, Normal(mean, std_dev²)) or a type I Pareto spike with
/// survival (minimum / x)^shape above minimum. The atom at zero is retained.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalPareto {
    pub mean: f64,
    pub std_dev: f64,
    pub spike_probability: f64,
    pub minimum: f64,
    pub shape: f64,
}

impl NormalPareto {
    /// Invert the mixture survival, then integrate both component tails.
    /// Averaging the two component quantiles would give a different law.
    pub fn risk(self, alpha: f64) -> Result<Risk> {
        check_alpha(alpha)?;
        let w = self.spike_probability;
        if !nonnegative(self.mean)
            || !positive(self.std_dev)
            || !positive(self.minimum)
            || !positive(self.shape)
            || !(0.0..=1.0).contains(&w)
        {
            return Err(InvalidInput);
        }
        if w > 0.0 && self.shape <= 1.0 {
            return Err(InfiniteMean);
        }
        let p = 1.0 - alpha;
        let z = |x: f64| (x - self.mean) / self.std_dev;
        let spike_tail = |x: f64| w * (self.minimum / x.max(self.minimum)).powf(self.shape);
        let below_quantile = |x: f64| {
            if alpha < 0.5 && alpha < 1.0 - w {
                let spike_cdf = -(-self.shape * (x / self.minimum).max(1.0).ln()).exp_m1();
                (1.0 - w) * normal_survival(-z(x)) + w * spike_cdf < alpha
            } else {
                // The normal survival is strictly positive even if it
                // underflows between widely separated components.
                let residual = p - spike_tail(x);
                residual <= 0.0 || (1.0 - w) * normal_survival(z(x)) > residual
            }
        };
        let var = if w == 1.0 {
            finite(self.minimum * (-(-alpha).ln_1p() / self.shape).exp())?
        } else if !below_quantile(0.0) {
            0.0
        } else {
            finite(last_feasible(f64::MAX, below_quantile).next_up())?
        };
        // Integrate the positive part above VaR for Rockafellar-Uryasev.
        // This also accounts for fractional mass at zero.
        let body = (1.0 - w) * (self.mean - var) * normal_survival(z(var))
            + (1.0 - w) * self.std_dev * normal_density(z(var));
        let spike = if w == 0.0 {
            0.0
        } else if w == 1.0 {
            p * var / (self.shape - 1.0)
        } else {
            w * (self.minimum - var).max(0.0)
                + spike_tail(var) * var.max(self.minimum) / (self.shape - 1.0)
        };
        Ok(Risk {
            var,
            cvar: finite(var + (body.max(0.0) + spike) / p)?,
        })
    }
}

/// Peaks over threshold. Conditional excesses follow a generalized Pareto
/// with scale β and shape ξ, exponential in the limit ξ = 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneralizedPareto {
    pub threshold: f64,
    pub exceedance_probability: f64,
    pub scale: f64,
    pub xi: f64,
}

impl GeneralizedPareto {
    /// Only the tail is modeled. At the join alpha = 1 - P(X > threshold)
    /// we take the threshold itself as the quantile.
    pub fn risk(self, alpha: f64) -> Result<Risk> {
        check_alpha(alpha)?;
        let p = self.exceedance_probability;
        if !nonnegative(self.threshold)
            || !positive(self.scale)
            || !self.xi.is_finite()
            || !positive(p)
            || p > 1.0
            || alpha < 1.0 - p
        {
            return Err(InvalidInput);
        }
        if self.xi >= 1.0 {
            return Err(InfiniteMean);
        }
        let log_ratio = (p.ln() - (-alpha).ln_1p()).max(0.0);
        let exponent = self.xi * log_ratio;
        let excess = if exponent == 0.0 {
            log_ratio
        } else {
            exponent.exp_m1() / self.xi
        };
        let var = finite(self.scale.mul_add(excess, self.threshold))?;
        // Threshold stability gives the residual scale at VaR directly.
        let cvar = finite(var + self.scale * exponent.exp() / (1.0 - self.xi))?;
        Ok(Risk { var, cvar })
    }
}

fn descending_spend(samples: &[f64]) -> Result<Vec<f64>> {
    if !samples.iter().all(|&x| nonnegative(x)) {
        return Err(InvalidInput);
    }
    let mut values = samples.to_vec();
    values.sort_unstable_by(|a, b| b.total_cmp(a));
    Ok(values)
}

/// Hill estimate from the largest k observations above rank k + 1.
/// Ranks start at one. Use for regularly varying upper tails.
pub fn hill_index(samples: &[f64], k: usize) -> Result<f64> {
    if k == 0 || k >= samples.len() {
        return Err(InvalidInput);
    }
    let x = descending_spend(samples)?;
    let threshold = x[k];
    if threshold <= 0.0 {
        return Err(InvalidInput);
    }
    let sum = compensated_sum(x[..k].iter().map(|&v| {
        let r = (v - threshold) / threshold;
        if r.is_finite() {
            r.ln_1p()
        } else {
            v.ln() - threshold.ln()
        }
    }));
    Ok(sum / k as f64)
}

/// Pickands estimate from descending ranks k, 2k and 4k. Requires two
/// strictly positive spacings, and permits negative shape estimates.
pub fn pickands_index(samples: &[f64], k: usize) -> Result<f64> {
    if k == 0 || k > samples.len() / 4 {
        return Err(InvalidInput);
    }
    let x = descending_spend(samples)?;
    let upper = x[k - 1] - x[2 * k - 1];
    let lower = x[2 * k - 1] - x[4 * k - 1];
    if upper <= 0.0 || lower <= 0.0 {
        return Err(InvalidInput);
    }
    Ok(upper.log2() - lower.log2())
}

/// Grimshaw profile maximum likelihood for **heavy tails** (ξ >= 0),
/// including the exponential boundary. Uses all strict exceedances and
/// estimates their unconditional probability from the full sample.
///
/// With t = ξ/β and m(t) = mean(log(1 + t Y)), profiling gives ξ = m,
/// β = m/t. Maximize -log(β) - m (constant omitted) to 1e-12 per excess.
/// A bounded search handles multiple stationary points without assuming
/// unimodality or relying on a starting estimate.
pub fn fit_gpd(samples: &[f64], threshold: f64) -> Result<GeneralizedPareto> {
    if !nonnegative(threshold) || !samples.iter().all(|&v| nonnegative(v)) {
        return Err(InvalidInput);
    }
    let mut excesses: Vec<_> = samples
        .iter()
        .copied()
        .filter(|&v| v > threshold)
        .map(|v| v - threshold)
        .collect();
    if excesses.len() < 2 {
        return Err(InvalidInput);
    }
    let max = excesses.iter().copied().fold(0.0, f64::max);
    let mut min = 1.0_f64;
    for y in &mut excesses {
        *y /= max;
        min = min.min(*y);
    }
    if min == 0.0 {
        return Err(Overflow);
    }
    let n = excesses.len() as f64;

    #[derive(Clone, Copy)]
    struct Profile {
        t: f64,
        xi: f64,
        scale: f64,
        value: f64,
        // Derivative of -log(scale).
        slope: f64,
    }
    let profile = |t: f64| {
        let mut sum = 0.0;
        let mut derivative = 0.0;
        for &y in &excesses {
            if t == 0.0 {
                sum += y;
                derivative += 0.5 * y * y;
            } else {
                let x = t * y;
                let l = x.ln_1p();
                sum += l;
                derivative += l - x / (1.0 + x);
            }
        }
        let (xi, scale, slope) = if t == 0.0 {
            (0.0, sum / n, derivative / sum)
        } else {
            (sum / n, sum / n / t, derivative / sum / t)
        };
        Profile {
            t,
            xi,
            scale,
            value: -scale.ln() - xi,
            slope,
        }
    };

    let mut left = profile(0.0);
    let mut best = left;
    let mut end = 1.0;
    let mut stack = Vec::new();
    let mut intervals = 0;
    loop {
        let right = profile(end);
        stack.push((left, right));
        while let Some((a, b)) = stack.pop() {
            intervals += 1;
            if intervals > 32_768 {
                return Err(NoConvergence);
            }
            if b.value > best.value {
                best = b;
            }
            // β(t) = E[integral_0^Y 1/(1+ts) ds] is log-convex.
            // Bound -log β above by either tangent and -m by its
            // secant. Each affine bound peaks at an interval endpoint.
            let dt = b.t - a.t;
            let dm = b.xi - a.xi;
            let upper_a = a.value + (dt * a.slope - dm).max(0.0);
            let upper_b = b.value + (dm - dt * b.slope).max(0.0);
            if upper_a.min(upper_b) > best.value + 1e-12 {
                let middle = profile(a.t + dt * 0.5);
                stack.push((middle, b));
                stack.push((a, middle));
            }
        }
        // The score has sign (1+m) E[1/(1+tY)] - 1, nonpositive
        // forever once log(1+t max Y) <= t min Y.
        if end.ln_1p() <= end * min {
            break;
        }
        left = right;
        end = finite(2.0 * end)?;
    }
    let scale = max * best.scale;
    if !positive(scale) {
        return Err(Overflow);
    }
    Ok(GeneralizedPareto {
        threshold,
        exceedance_probability: n / samples.len() as f64,
        scale,
        xi: best.xi,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThrottleState {
    /// Full requested concurrency fits even under all supplied stresses.
    Green,
    /// Full concurrency fits the base case but fails a stress test.
    Amber,
    /// Run at the lower, positive base concurrency cap.
    Red,
    /// No whole admission per step is safe.
    HardStop,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThrottleLimit {
    pub multiplier: f64,
    /// Largest continuous rate up to the requested maximum.
    pub admission_rate: f64,
    pub concurrency_cap: u32,
    /// Horizon tail bound at the integer cap.
    pub horizon_cvar: f64,
    pub headroom: f64,
    /// Negative when the requested deployment would exceed the budget.
    pub requested_headroom: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BudgetGuard {
    pub state: ThrottleState,
    pub unit_risk: Risk,
    pub base: ThrottleLimit,
    pub stresses: Vec<ThrottleLimit>,
}

impl Risk {
    /// Treat this risk as spend per admission at the chosen confidence.
    /// Each worker makes one admission per step. By positive homogeneity
    /// and subadditivity, rate * steps * CVaR(unit) is safe for any
    /// dependence and tight for perfectly aligned bursts. A fractional
    /// rate denotes divisible work. Recompute as budget and horizon change.
    pub fn budget_guard(
        self,
        budget: f64,
        steps: u32,
        requested: u32,
        stress_multipliers: &[f64],
    ) -> Result<BudgetGuard> {
        if !nonnegative(budget)
            || steps == 0
            || requested == 0
            || !nonnegative(self.var)
            || !nonnegative(self.cvar)
            || self.cvar < self.var
            || stress_multipliers
                .iter()
                .any(|&m| !m.is_finite() || m < 1.0)
        {
            return Err(InvalidInput);
        }
        let limit = |multiplier| {
            let unit = finite(self.cvar * f64::from(steps) * multiplier)?;
            let target = f64::from(requested);
            let requested_headroom = budget - finite(target * unit)?;
            let admission_rate = if budget == 0.0 && unit > 0.0 {
                0.0
            } else {
                last_feasible(target, |r| r * unit <= budget)
            };
            let concurrency_cap = admission_rate as u32;
            let horizon_cvar = f64::from(concurrency_cap) * unit;
            Ok(ThrottleLimit {
                multiplier,
                admission_rate,
                concurrency_cap,
                horizon_cvar,
                headroom: budget - horizon_cvar,
                requested_headroom,
            })
        };
        let base = limit(1.0)?;
        let stresses = stress_multipliers
            .iter()
            .copied()
            .map(limit)
            .collect::<Result<Vec<_>>>()?;
        let state = if base.concurrency_cap == 0 {
            ThrottleState::HardStop
        } else if base.concurrency_cap < requested {
            ThrottleState::Red
        } else if stresses.iter().any(|s| s.concurrency_cap < requested) {
            ThrottleState::Amber
        } else {
            ThrottleState::Green
        };
        Ok(BudgetGuard {
            state,
            unit_risk: self,
            base,
            stresses,
        })
    }
}

/// Empirical guard for nonnegative spend observations at 0 <= alpha < 1.
pub fn cvar_budget_guard(
    samples: &[f64],
    budget: f64,
    steps: u32,
    alpha: f64,
    requested: u32,
    stress_multipliers: &[f64],
) -> Result<BudgetGuard> {
    if samples.iter().any(|&x| x < 0.0) {
        return Err(InvalidInput);
    }
    empirical_risk(samples, alpha)?.budget_guard(budget, steps, requested, stress_multipliers)
}

/// Rates, caps and SLA latency are per completed unit. Caps reset each period.
/// A zero cap disables a tier. Spot latency should include restart delays.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TierOffer {
    pub rate: f64,
    pub capacity: f64,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Provider {
    /// Shared across all tiers in one period.
    pub capacity: f64,
    /// Already contracted for the whole horizon, including idle periods.
    pub commitment_cost: f64,
    pub reserved: TierOffer,
    pub spot: TierOffer,
    pub on_demand: TierOffer,
    /// Independent probability of failure on each attempt, in [0, 1).
    pub preemption_probability: f64,
    /// Fractional checkpoint/restart work charged on each attempt.
    pub restart_overhead: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TierPolicy {
    /// Hard ceiling for every unit of work.
    pub max_latency_ms: f64,
    /// Additional soft latency penalty per millisecond per unit.
    pub latency_price_per_ms: f64,
    pub alpha: f64,
    /// Multiplier on the CVaR of failed attempts' charges.
    pub risk_weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Reserved,
    Spot,
    OnDemand,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TierPrice {
    /// Expected bill per completed unit, excluding sunk commitments.
    pub effective_cost: f64,
    pub preemption_cvar: f64,
    pub latency_penalty: f64,
    /// Effective cost + latency penalty + risk weight * preemption CVaR.
    pub objective: f64,
}

impl TierPolicy {
    fn validate(self) -> Result<()> {
        check_alpha(self.alpha)?;
        if !nonnegative(self.max_latency_ms)
            || !nonnegative(self.latency_price_per_ms)
            || !nonnegative(self.risk_weight)
        {
            return Err(InvalidInput);
        }
        Ok(())
    }
}

impl Provider {
    fn validate(self) -> Result<()> {
        if !nonnegative(self.capacity)
            || !nonnegative(self.commitment_cost)
            || !(0.0..1.0).contains(&self.preemption_probability)
            || !nonnegative(self.restart_overhead)
            || [self.reserved, self.spot, self.on_demand].iter().any(|o| {
                !nonnegative(o.rate) || !nonnegative(o.capacity) || !nonnegative(o.latency_ms)
            })
        {
            return Err(InvalidInput);
        }
        Ok(())
    }

    fn offer(self, tier: Tier) -> TierOffer {
        match tier {
            Tier::Reserved => self.reserved,
            Tier::Spot => self.spot,
            Tier::OnDemand => self.on_demand,
        }
    }

    /// Spot costs c * (1 + overhead) / (1 - p) on average. If F is the
    /// geometric count of failed attempts, P(F >= k) = p^k. For integer q,
    /// `E[(F - q)+] = p^(q+1) / (1-p)`. Choose a minimizing q in the
    /// Rockafellar-Uryasev expression, including fractional mass at the VaR.
    pub fn tier_price(self, tier: Tier, policy: TierPolicy) -> Result<TierPrice> {
        self.validate()?;
        policy.validate()?;
        let offer = self.offer(tier);
        let mut effective_cost = offer.rate;
        let mut preemption_cvar = 0.0;
        if tier == Tier::Spot {
            let p = self.preemption_probability;
            let attempt_cost = finite(offer.rate * (1.0 + self.restart_overhead))?;
            effective_cost = finite(attempt_cost / (1.0 - p))?;
            if p > 0.0 {
                let log_tail = (-policy.alpha).ln_1p();
                let log_p = p.ln();
                let q = (log_tail / log_p).floor();
                let excess = (log_p.mul_add(q + 1.0, -log_tail)).exp() / (1.0 - p);
                preemption_cvar = finite(attempt_cost * (q + excess))?;
            }
        }
        let latency_penalty = finite(offer.latency_ms * policy.latency_price_per_ms)?;
        Ok(TierPrice {
            effective_cost,
            preemption_cvar,
            latency_penalty,
            objective: finite(
                effective_cost + latency_penalty + policy.risk_weight * preemption_cvar,
            )?,
        })
    }

    /// Highest representable p at which spot strictly beats this provider's
    /// on-demand objective. Both tiers must be available and SLA eligible.
    pub fn spot_preemption_frontier(self, policy: TierPolicy) -> Result<Option<f64>> {
        let alternative = self.tier_price(Tier::OnDemand, policy)?.objective;
        if self.capacity == 0.0
            || [self.spot, self.on_demand]
                .iter()
                .any(|o| o.capacity == 0.0 || o.latency_ms > policy.max_latency_ms)
        {
            return Ok(None);
        }
        // Increasing p stochastically increases the number of failed attempts.
        let cheaper = |preemption_probability| {
            let candidate = Self {
                preemption_probability,
                ..self
            };
            // The input is validated and p is in [0, 1). An overflowing
            // price cannot undercut the finite on-demand alternative.
            candidate
                .tier_price(Tier::Spot, policy)
                .is_ok_and(|price| price.objective < alternative)
        };
        Ok(cheaper(0.0).then(|| last_feasible(1.0_f64.next_down(), cheaper)))
    }

    /// Fraction of usable reserved capacity needed to recover the commitment
    /// from the on-demand rate spread alone. Above one means even full use
    /// falls short. No positive spread or no usable capacity gives None.
    pub fn break_even_utilization(self, periods: usize) -> Result<Option<f64>> {
        self.validate()?;
        if periods == 0 {
            return Err(InvalidInput);
        }
        let spread = self.on_demand.rate - self.reserved.rate;
        let cap = self.reserved.capacity.min(self.capacity);
        if spread <= 0.0 || cap == 0.0 {
            return Ok(None);
        }
        Ok(Some(finite(
            self.commitment_cost / periods as f64 / cap / spread,
        )?))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TierFill {
    pub provider: usize,
    pub tier: Tier,
    pub units: f64,
    pub price: TierPrice,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PeriodAllocation {
    /// Nonzero fills in increasing marginal objective order.
    pub fills: Vec<TierFill>,
    /// Left derivative of the optimal objective in demand, zero at zero.
    pub marginal_cost: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TierAllocation {
    pub periods: Vec<PeriodAllocation>,
    pub commitment_cost: f64,
    /// Expected bill including all fixed commitments, paid once.
    pub expected_cost: f64,
    pub preemption_cvar: f64,
    pub latency_penalty: f64,
    pub objective: f64,
}

/// Exact continuous LP for one or more periods with fixed contracts. Use
/// a one-element demand slice for a single period. All retry losses share a
/// common quantile across providers, units and periods (comonotonic stress).
/// Thus CVaR adds exactly and bounds CVaR for any other dependence structure.
///
/// Each provider can only benefit from exchanging expensive units for cheaper
/// ones within its cap. Truncate each sorted provider curve at its shared cap,
/// then fill the merged curves up to demand. The last filled price separates
/// saturated from unused segments, giving a KKT multiplier in each period.
pub fn allocate_tiers(
    providers: &[Provider],
    demand: &[f64],
    policy: TierPolicy,
) -> Result<TierAllocation> {
    policy.validate()?;
    if providers.is_empty() || demand.is_empty() || !demand.iter().copied().all(nonnegative) {
        return Err(InvalidInput);
    }
    let mut commitment_cost = 0.0;
    let mut segments = Vec::new();
    let mut available = Vec::with_capacity(providers.len());
    for (provider, &p) in providers.iter().enumerate() {
        p.validate()?;
        commitment_cost = finite(commitment_cost + p.commitment_cost)?;
        available.push(p.capacity);
        for tier in [Tier::Reserved, Tier::Spot, Tier::OnDemand] {
            let offer = p.offer(tier);
            if p.capacity > 0.0 && offer.capacity > 0.0 && offer.latency_ms <= policy.max_latency_ms
            {
                segments.push(TierFill {
                    provider,
                    tier,
                    units: offer.capacity,
                    price: p.tier_price(tier, policy)?,
                });
            }
        }
    }
    segments.sort_by(|a, b| a.price.objective.total_cmp(&b.price.objective));
    segments.retain_mut(|segment| {
        let cap = &mut available[segment.provider];
        segment.units = segment.units.min(*cap);
        *cap -= segment.units;
        segment.units > 0.0
    });

    let mut periods = Vec::with_capacity(demand.len());
    let mut expected_cost = commitment_cost;
    let mut latency_penalty = 0.0;
    let mut preemption_cvar = 0.0;
    for &requested in demand {
        let mut remaining = requested;
        let mut correction = 0.0;
        let mut fills = Vec::new();
        let mut marginal_cost = 0.0;
        for &segment in &segments {
            if remaining == 0.0 {
                break;
            }
            let units = remaining.min(segment.units);
            fills.push(TierFill { units, ..segment });
            // Compensate for roundoff in successive subtractions. Multiple
            // decimal caps (e.g. 3 * 0.3) can still miss a decimal request
            // (0.9) by one ulp. Do not send that residue to an expensive tier.
            let next = remaining - units;
            correction += (remaining - next) - units;
            remaining = next + correction;
            correction += next - remaining;
            if fills.len() > 1 && remaining <= requested * f64::EPSILON {
                remaining = 0.0;
            }
            let price = segment.price;
            expected_cost = units.mul_add(price.effective_cost, expected_cost);
            preemption_cvar = units.mul_add(price.preemption_cvar, preemption_cvar);
            latency_penalty = units.mul_add(price.latency_penalty, latency_penalty);
            marginal_cost = price.objective;
        }
        if remaining > 0.0 {
            return Err(Infeasible);
        }
        periods.push(PeriodAllocation {
            fills,
            marginal_cost,
        });
    }
    Ok(TierAllocation {
        periods,
        commitment_cost,
        expected_cost,
        preemption_cvar: finite(preemption_cvar)?,
        latency_penalty,
        objective: finite(expected_cost + latency_penalty + policy.risk_weight * preemption_cvar)?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReservationSizing {
    pub critical_fractile: f64,
    pub quantity: f64,
    pub expected_cost: f64,
}

/// Empirical newsvendor optimum for a recurring commitment Q with per-period
/// cost r Q + c (D-Q)+ - s (Q-D)+. Demand samples are equally probable.
/// A draw fee m can be folded into both r and s by adding m to each.
/// For discrete demand choose the lower quantile where the CDF first reaches
/// (c-r)/(c-s). At r >= c, buying nothing is optimal. Require s <= r and s < c.
pub fn size_reservation(
    demand: &[f64],
    reserved_effective: f64,
    on_demand: f64,
    salvage: f64,
) -> Result<ReservationSizing> {
    if demand.is_empty()
        || !demand.iter().copied().all(nonnegative)
        || !nonnegative(reserved_effective)
        || !nonnegative(on_demand)
        || !nonnegative(salvage)
        || salvage > reserved_effective
        || salvage >= on_demand
    {
        return Err(InvalidInput);
    }
    let critical_fractile = ((on_demand - reserved_effective) / (on_demand - salvage)).max(0.0);
    let quantity = if critical_fractile == 0.0 {
        0.0
    } else {
        empirical_quantile(demand, critical_fractile)
    };
    let expected_cost = compensated_sum(demand.iter().map(|&d| {
        let cost = reserved_effective * d.min(quantity)
            + on_demand * (d - quantity).max(0.0)
            + (reserved_effective - salvage) * (quantity - d).max(0.0);
        cost / demand.len() as f64
    }));
    Ok(ReservationSizing {
        critical_fractile,
        quantity,
        expected_cost: finite(expected_cost)?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostComparison {
    pub baseline_cost: f64,
    /// Baseline expected bill minus actual expected bill, possibly negative.
    pub savings: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArbitrageAudit {
    pub allocation: TierAllocation,
    pub all_on_demand: Option<CostComparison>,
    /// Same order as input providers. None denotes an infeasible baseline.
    pub single_provider: Vec<Option<CostComparison>>,
    pub certified: bool,
}

/// Compare expected bills under identical capacity and hard SLA constraints.
/// Baselines minimize expected dollars, ignoring soft penalties and risk.
/// All-on-demand bears no commitments. Each single-provider alternative pays
/// only its own commitment. Certify strict savings over all-on-demand and
/// every feasible single provider, requiring at least one of the latter.
pub fn audit_arbitrage(
    providers: &[Provider],
    demand: &[f64],
    policy: TierPolicy,
) -> Result<ArbitrageAudit> {
    let allocation = allocate_tiers(providers, demand, policy)?;
    let benchmark = TierPolicy {
        latency_price_per_ms: 0.0,
        risk_weight: 0.0,
        ..policy
    };
    let compare = |alternatives: &[Provider]| match allocate_tiers(alternatives, demand, benchmark)
    {
        Ok(plan) => Ok(Some(CostComparison {
            baseline_cost: plan.expected_cost,
            savings: plan.expected_cost - allocation.expected_cost,
        })),
        Err(Infeasible) => Ok(None),
        Err(e) => Err(e),
    };
    let mut reliable = providers.to_vec();
    for p in &mut reliable {
        p.commitment_cost = 0.0;
        p.reserved.capacity = 0.0;
        p.spot.capacity = 0.0;
    }
    let all_on_demand = compare(&reliable)?;
    let single_provider = providers
        .iter()
        .map(|p| compare(std::slice::from_ref(p)))
        .collect::<Result<Vec<_>>>()?;
    // Allow for rounding in price evaluation and accumulation across fills.
    let tolerance = 32.0 * f64::EPSILON * providers.len() as f64 * demand.len() as f64;
    let beats = |c: &CostComparison| c.savings > tolerance * c.baseline_cost;
    let certified = all_on_demand.as_ref().is_some_and(beats)
        && single_provider.iter().any(Option::is_some)
        && single_provider.iter().flatten().all(beats);
    Ok(ArbitrageAudit {
        allocation,
        all_on_demand,
        single_provider,
        certified,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0), "{a} vs {b}");
    }

    fn controller() -> MpcConfig {
        MpcConfig {
            u_min: 0.0,
            u_max: 20.0,
            curvature: 1.0,
            waste_penalty: 0.0,
            delta: 0.5,
            safety: SafetyMargin::Cantelli,
        }
    }

    fn slot(mean: f64, value: f64) -> DemandForecast {
        DemandForecast {
            mean,
            variance: 0.0,
            value,
        }
    }

    fn solve(config: MpcConfig, b: f64, slots: &[DemandForecast]) -> MpcPlan {
        let plan = config.plan(b, slots).unwrap();
        assert!(plan.kkt_residual < 1e-9, "{plan:?}");
        assert!(plan.shadow_price >= 0.0);
        assert!(plan.planned_spend <= plan.safe_budget);
        assert!(b - plan.planned_spend >= plan.safety_margin);
        assert_eq!(plan.immediate, plan.trajectory[0]);
        assert_eq!(plan.trajectory.len(), slots.len());
        for (f, &u) in slots.iter().zip(&plan.trajectory) {
            assert!((config.u_min..=config.u_max).contains(&u));
            assert!(u <= f.mean.max(config.u_min));
        }
        plan
    }

    #[test]
    fn water_filling_equalizes_positive_marginal_values() {
        let slots = [8.0, 7.0, 2.0].map(|v| slot(10.0, v));
        let plan = solve(controller(), 7.0, &slots);
        assert_eq!(plan.trajectory, [4.0, 3.0, 0.0]);
        close(plan.shadow_price, 4.0);
        close(plan.objective, 40.5);
    }

    #[test]
    fn rate_floor_ceiling_and_demand_caps_bind_together() {
        let config = MpcConfig {
            u_min: 1.0,
            u_max: 4.0,
            ..controller()
        };
        let slots = [
            slot(20.0, 16.0),
            slot(2.0, 12.0),
            slot(8.0, 6.0),
            slot(0.0, 0.0),
        ];
        let plan = solve(config, 10.0, &slots);
        assert_eq!(plan.trajectory, [4.0, 2.0, 3.0, 1.0]);
        close(plan.shadow_price, 3.0);
    }

    #[test]
    fn terminal_penalty_has_closed_form_with_slack_quota() {
        let config = MpcConfig {
            waste_penalty: 3.0,
            ..controller()
        };
        let slots = [slot(20.0, 2.0)];
        let plan = solve(config, 10.0, &slots);
        close(solve(controller(), 10.0, &slots).immediate, 2.0);
        close(plan.immediate, 8.0);
        close(plan.shadow_price, 0.0);
        close(plan.marginal_value, -6.0);
        close(plan.objective, -22.0);
    }

    #[test]
    fn binding_safety_margin_can_have_negative_net_price() {
        let config = MpcConfig {
            waste_penalty: 2.0,
            ..controller()
        };
        let slots = [DemandForecast {
            variance: 16.0,
            ..slot(20.0, 2.0)
        }];
        let plan = solve(config, 10.0, &slots);
        close(plan.immediate, 6.0);
        close(plan.shadow_price, 4.0);
        close(plan.marginal_value, -4.0);
        let objective = |b| solve(config, b, &slots).objective;
        close(
            (objective(10.001) - objective(9.999)) / 0.002,
            plan.marginal_value,
        );
    }

    #[test]
    fn shadow_price_matches_incremental_quota_value() {
        let slots = [slot(10.0, 10.0), slot(10.0, 5.0)];
        let value = |b| solve(controller(), b, &slots).objective;
        let plan = solve(controller(), 8.0, &slots);
        close(plan.shadow_price, (value(8.01) - value(7.99)) / 0.02);
        close(plan.marginal_value, plan.shadow_price);
    }

    #[test]
    fn zero_quota_and_fixed_rate_have_valid_boundary_solutions() {
        let slots = [slot(3.0, 5.0); 4];
        let zero = solve(controller(), 0.0, &slots);
        assert_eq!(zero.trajectory, [0.0; 4]);
        close(zero.shadow_price, 5.0);
        let fixed = MpcConfig {
            u_min: 2.0,
            u_max: 2.0,
            ..controller()
        };
        assert_eq!(solve(fixed, 8.0, &slots).trajectory, [2.0; 4]);
        assert_eq!(fixed.plan(7.99, &slots), Err(Infeasible));
    }

    #[test]
    fn cantelli_uses_root_sum_of_variances_and_rejects_shortfall() {
        let config = MpcConfig {
            delta: 0.2,
            ..controller()
        };
        let slots = [9.0, 16.0].map(|variance| DemandForecast {
            variance,
            ..slot(15.0, 20.0)
        });
        let plan = solve(config, 22.0, &slots);
        close(plan.safety_margin, 10.0);
        close(plan.planned_spend, 12.0);
        assert_eq!(config.plan(9.0, &slots), Err(Infeasible));
        let fixed = MpcConfig {
            u_min: 2.0,
            ..config
        };
        assert_eq!(fixed.plan(13.0, &slots), Err(Infeasible));
    }

    #[test]
    fn gaussian_one_sided_quantiles_include_extreme_tails() {
        let g = SafetyMargin::Gaussian;
        close(g.factor(0.05).unwrap(), 1.644_853_626_951_472_2);
        close(g.factor(0.01).unwrap(), 2.326_347_874_040_840_8);
        close(g.factor(1e-20).unwrap(), 9.262_340_089_798_409);
        assert_eq!(g.factor(0.75).unwrap(), 0.0);
        assert!(SafetyMargin::Cantelli
            .factor(f64::from_bits(1))
            .unwrap()
            .is_finite());
    }

    #[test]
    fn stricter_chance_limits_reserve_more_and_spend_less() {
        let slots = [DemandForecast {
            variance: 0.25,
            ..slot(20.0, 50.0)
        }; 4];
        for safety in [SafetyMargin::Cantelli, SafetyMargin::Gaussian] {
            let mut last = solve(
                MpcConfig {
                    safety,
                    ..controller()
                },
                60.0,
                &slots,
            );
            for delta in [0.2, 0.1, 0.05, 0.01, 0.001] {
                let plan = solve(
                    MpcConfig {
                        delta,
                        safety,
                        ..controller()
                    },
                    60.0,
                    &slots,
                );
                assert!(plan.safety_margin > last.safety_margin);
                assert!(plan.planned_spend < last.planned_spend);
                assert!(plan.shadow_price > last.shadow_price);
                last = plan;
            }
        }
    }

    #[test]
    fn mpc_beats_every_feasible_pair_on_an_independent_grid() {
        let mut slots = [slot(3.0, 1.0), slot(4.0, 2.0)];
        slots[0].variance = 0.25;
        for w in [0.0, 0.5, 2.0] {
            let config = MpcConfig {
                waste_penalty: w,
                ..controller()
            };
            for budget in [1.0, 2.5, 4.0, 6.0, 10.0] {
                let plan = solve(config, budget, &slots);
                for i in 0..=60 {
                    for j in 0..=80 {
                        let (x, y) = (f64::from(i) / 20.0, f64::from(j) / 20.0);
                        if x + y <= budget - 0.5 {
                            let utility =
                                x + 2.0 * y - 0.5 * (x * x + y * y + w * (budget - x - y).powi(2));
                            assert!(plan.objective + 1e-12 >= utility);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn kkt_sweep_covers_interior_active_and_saturated_forecasts() {
        let slots: Vec<_> = (0..43)
            .map(|k| DemandForecast {
                mean: f64::from(k * 13 % 17) / 2.0,
                variance: f64::from(k % 4) / 100.0,
                value: f64::from(k * 23 % 31) / 3.0,
            })
            .collect();
        for w in [0.0, 0.02, 0.5, 3.0] {
            let config = MpcConfig {
                u_min: 0.1,
                u_max: 5.0,
                curvature: 1.3,
                waste_penalty: w,
                ..controller()
            };
            for b in 6..=160 {
                solve(config, f64::from(b), &slots);
            }
        }
    }

    #[test]
    fn price_resolution_does_not_discard_high_priority_work() {
        let plan = solve(controller(), 0.5, &[slot(1.0, 1e18)]);
        close(plan.immediate, 0.5);
        close(plan.shadow_price, 1e18);
        // The unconstrained optimizer w/(1+w) lies between adjacent
        // floats. Neither has a small gradient at this extreme curvature.
        let stiff = MpcConfig {
            waste_penalty: 1e20,
            ..controller()
        };
        assert_eq!(stiff.plan(1.0, &[slot(2.0, 0.0)]), Err(NoConvergence));
    }

    #[test]
    fn mpc_rejects_invalid_forecasts_and_parameters() {
        let config = controller();
        let f = slot(1.0, 1.0);
        for invalid in [
            MpcConfig {
                delta: 0.0,
                ..config
            },
            MpcConfig {
                delta: 1.0,
                ..config
            },
            MpcConfig {
                u_min: 21.0,
                ..config
            },
            MpcConfig {
                u_max: f64::INFINITY,
                ..config
            },
            MpcConfig {
                curvature: 0.0,
                ..config
            },
            MpcConfig {
                waste_penalty: -1.0,
                ..config
            },
        ] {
            assert_eq!(invalid.plan(5.0, &[f]), Err(InvalidInput));
        }
        for invalid in [
            slot(-1.0, 1.0),
            slot(1.0, f64::NAN),
            DemandForecast {
                variance: -0.5,
                ..f
            },
        ] {
            assert_eq!(config.plan(5.0, &[invalid]), Err(InvalidInput));
        }
        assert_eq!(config.plan(-1.0, &[f]), Err(InvalidInput));
        assert_eq!(config.plan(1.0, &[]), Err(InvalidInput));
        let huge = DemandForecast {
            variance: f64::MAX,
            ..f
        };
        assert_eq!(config.plan(1.0, &[huge; 2]), Err(Overflow));
    }

    #[test]
    fn replay_reallocates_unused_offers_without_seeing_future_demand() {
        let slots = [slot(8.0, 8.0); 3];
        let run = |arrivals: &[f64]| controller().simulate(9.0, &slots, arrivals).unwrap().mpc;
        let missed = run(&[0.0, 8.0, 8.0]);
        let full = run(&[8.0; 3]);
        assert_eq!(full.actions, [3.0; 3]);
        assert_eq!(missed.actions, [3.0, 4.5, 4.5]);
        assert_eq!(missed.served, [0.0, 4.5, 4.5]);
        assert_eq!(missed.actions[..2], run(&[0.0; 3]).actions[..2]);
        assert_eq!(missed.exhausted_after, Some(3));
    }

    #[test]
    fn volatile_replays_beat_early_exhaustion_and_uniform_waste() {
        let config = MpcConfig {
            waste_penalty: 4.0,
            ..controller()
        };
        let quiet = slot(0.0, 0.0);
        let slots = [
            slot(9.0, 0.25),
            quiet,
            slot(9.0, 8.0),
            quiet,
            slot(4.0, 1.0),
            quiet,
        ];
        for arrivals in [
            [9.0, 0.0, 9.0, 0.0, 4.0, 0.0],
            [8.0, 0.0, 10.0, 0.0, 5.0, 0.0],
            [10.0, 0.0, 8.0, 0.0, 3.0, 0.0],
        ] {
            let run = config.simulate(12.0, &slots, &arrivals).unwrap();
            let unpenalized = controller().simulate(12.0, &slots, &arrivals).unwrap();
            assert!(run.mpc.remaining_budget < unpenalized.mpc.remaining_budget);
            assert!(run.mpc.remaining_budget < run.uniform.remaining_budget);
            assert_eq!(run.greedy.exhausted_after, Some(3));
            assert!(run.mpc.served[4] > 0.0);
            for baseline in [run.uniform, run.greedy] {
                assert!(run.mpc.served_value > baseline.served_value);
                assert!(run.mpc.objective > baseline.objective);
            }
        }
    }

    #[test]
    fn receding_margin_releases_buffer_for_late_priority_spike() {
        let mut slots = [
            slot(9.0, 1.0),
            slot(1.0, 1.0),
            slot(8.0, 1.0),
            slot(0.0, 0.0),
            slot(9.0, 20.0),
        ];
        slots[0].variance = 1.0;
        let plan = solve(controller(), 10.0, &slots);
        close(plan.planned_spend, 9.0);
        let run = controller()
            .simulate(10.0, &slots, &slots.map(|f| f.mean))
            .unwrap();
        close(run.mpc.served[4], 9.0);
        close(run.mpc.remaining_budget, 0.0);
        assert_eq!(run.greedy.exhausted_after, Some(2));
        assert!(run.mpc.served_value > run.uniform.served_value);
        assert!(run.mpc.served_value > run.greedy.served_value);
    }

    #[test]
    fn fractional_reserves_survive_sequential_debits() {
        let slots = [
            slot(0.9, 0.9),
            DemandForecast {
                variance: 0.01,
                ..slot(0.0, 0.0)
            },
        ];
        let run = controller().simulate(1.0, &slots, &[0.9, 0.0]).unwrap();
        assert!(run.mpc.remaining_budget >= 0.1);
        let config = MpcConfig {
            u_min: 0.1,
            ..controller()
        };
        let slots = [slot(12.0, 12.0), slot(1.0, 0.0)];
        let run = config.simulate(10.0, &slots, &[12.0, 1.0]).unwrap();
        for trace in [run.greedy, run.uniform, run.mpc] {
            assert!(trace.actions[1] >= 0.1);
            close(
                trace.remaining_budget + trace.served.iter().sum::<f64>(),
                10.0,
            );
        }
    }

    #[test]
    fn zero_budget_stays_exhausted_for_all_policies() {
        let run = controller()
            .simulate(0.0, &[slot(4.0, 2.0); 2], &[10.0, 30.0])
            .unwrap();
        for trace in [run.mpc, run.uniform, run.greedy] {
            assert_eq!(trace.exhausted_after, Some(0));
            assert_eq!(trace.served, [0.0, 0.0]);
            assert_eq!(trace.objective, 0.0);
        }
    }

    #[test]
    fn replay_rejects_bad_observations_and_unfunded_floor() {
        let config = MpcConfig {
            u_min: 1.0,
            ..controller()
        };
        let slots = [slot(3.0, 1.0)];
        for bad in [&[][..], &[-1.0], &[f64::NAN], &[1.0, 2.0]] {
            assert_eq!(config.simulate(4.0, &slots, bad), Err(InvalidInput));
        }
        assert_eq!(config.simulate(0.5, &slots, &[1.0]), Err(Infeasible));
    }

    #[test]
    fn empirical_shortfall_takes_just_enough_of_a_tied_atom() {
        let risk = empirical_risk(&[1.0, 8.0, 2.0, 2.0, 2.0], 0.7).unwrap();
        close(risk.var, 2.0);
        close(risk.cvar, 6.0);
        let mut clustered = [0.1_f64; 12];
        clustered[0] = clustered[0].next_up();
        let guard = cvar_budget_guard(&clustered, 0.1, 1, 0.21, 1, &[]).unwrap();
        assert!(guard.unit_risk.cvar >= guard.unit_risk.var);
        assert_eq!(guard.state, ThrottleState::Green);
    }

    #[test]
    fn empirical_inverse_cdf_selects_lower_endpoint_at_exact_ranks() {
        let xs: Vec<_> = (1..=100).rev().map(f64::from).collect();
        for i in 1..100 {
            let alpha = f64::from(i) / 100.0;
            let risk = empirical_risk(&xs, alpha).unwrap();
            close(risk.var, f64::from(i));
            close(risk.cvar, f64::from(i + 101) / 2.0);
            close(
                empirical_risk(&xs, alpha.next_up()).unwrap().var,
                f64::from(i + 1),
            );
        }
    }

    #[test]
    fn signed_losses_preserve_the_tail_across_large_offsets() {
        let risk = empirical_risk(&[-1e20, 1.0], 0.5).unwrap();
        close(risk.cvar, 1.0);
        let xs = [-12.0, -7.0, -1.0, 2.0, 9.0];
        let base = empirical_risk(&xs, 0.3).unwrap();
        let scaled = empirical_risk(&xs.map(|x| 5.0 * x - 9.0), 0.3).unwrap();
        close(scaled.var, 5.0 * base.var - 9.0);
        close(scaled.cvar, 5.0 * base.cvar - 9.0);
    }

    #[test]
    fn rockafellar_uryasev_has_a_flat_minimum_between_order_statistics() {
        let xs = [1.0, 5.0, 2.0, 12.0];
        let risk = empirical_risk(&xs, 0.5).unwrap();
        close(risk.var, 2.0);
        close(risk.cvar, 8.5);
        for tick in -20..=80 {
            let t = f64::from(tick) / 5.0;
            let ru = rockafellar_uryasev(&xs, 0.5, t).unwrap();
            if (2.0..=5.0).contains(&t) {
                close(ru, risk.cvar);
            } else {
                assert!(ru > risk.cvar);
            }
        }
    }

    #[test]
    fn empirical_extremes_give_mean_and_worst_case() {
        let xs = [-1.0, 2.0, 2.0, 9.0];
        let mean = empirical_risk(&xs, 0.0).unwrap();
        close(mean.var, -1.0);
        close(mean.cvar, 3.0);
        let worst = empirical_risk(&xs, 1.0_f64.next_down()).unwrap();
        assert_eq!(
            worst,
            Risk {
                var: 9.0,
                cvar: 9.0
            }
        );
        assert_eq!(empirical_risk(&[9.0], 0.95).unwrap(), worst);
    }

    #[test]
    fn expected_shortfall_matches_direct_inverse_cdf_integration() {
        let mut xs: Vec<_> = (0..37).map(|i| f64::from(i * 19 % 23) - 7.0).collect();
        xs.sort_by(f64::total_cmp);
        for k in 0..100 {
            let alpha = f64::from(k) / 100.0;
            let expected: f64 = xs
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let lo = i as f64 / 37.0;
                    let hi = (i + 1) as f64 / 37.0;
                    x * (hi - lo.max(alpha)).max(0.0) / (1.0 - alpha)
                })
                .sum();
            let risk = empirical_risk(&xs, alpha).unwrap();
            close(risk.cvar, expected);
            close(rockafellar_uryasev(&xs, alpha, risk.var).unwrap(), expected);
        }
    }

    #[test]
    fn subadditivity_preserves_pairing_and_detects_diversification() {
        let x = [0.0, 10.0, 0.0, 10.0];
        let y = [10.0, 0.0, 10.0, 0.0];
        let separate = verify_subadditivity(&x, &y, 0.75).unwrap();
        assert!(separate.verified);
        close(separate.joint_cvar, 10.0);
        close(separate.separate_cvar, 20.0);
        let aligned = verify_subadditivity(&x, &x, 0.75).unwrap();
        assert!(aligned.verified);
        close(aligned.joint_cvar, aligned.separate_cvar);
    }

    #[test]
    fn cvar_remains_subadditive_when_var_fails() {
        let x = [0.0, 0.0, 0.0, 10.0];
        let y = [0.0, 0.0, 10.0, 0.0];
        let joint = [0.0, 0.0, 10.0, 10.0];
        assert_eq!(empirical_risk(&x, 0.75).unwrap().var, 0.0);
        assert_eq!(empirical_risk(&y, 0.75).unwrap().var, 0.0);
        assert_eq!(empirical_risk(&joint, 0.75).unwrap().var, 10.0);
        assert!(verify_subadditivity(&x, &y, 0.75).unwrap().verified);
    }

    #[test]
    fn tail_risk_rejects_bad_confidence_unpaired_losses_and_overflow() {
        for alpha in [-0.01, 1.0, f64::INFINITY, f64::NAN] {
            assert_eq!(empirical_risk(&[1.0], alpha), Err(InvalidInput));
        }
        assert_eq!(empirical_risk(&[], 0.5), Err(InvalidInput));
        assert_eq!(empirical_risk(&[f64::NAN], 0.5), Err(InvalidInput));
        assert_eq!(
            rockafellar_uryasev(&[2.0], 0.1, f64::INFINITY),
            Err(InvalidInput)
        );
        assert_eq!(verify_subadditivity(&[1.0], &[], 0.1), Err(InvalidInput));
        assert_eq!(
            verify_subadditivity(&[f64::MAX], &[f64::MAX], 0.1),
            Err(Overflow)
        );
    }

    #[test]
    fn guard_moves_from_green_through_amber_and_red_to_stop() {
        use ThrottleState::*;
        for (budget, expected, workers) in [
            (80.0, Green, 4),
            (40.0, Amber, 4),
            (39.0, Red, 3),
            (10.0, Red, 1),
            (9.0, HardStop, 0),
            (0.0, HardStop, 0),
        ] {
            let guard = cvar_budget_guard(&[2.0], budget, 5, 0.95, 4, &[2.0]).unwrap();
            assert_eq!(guard.state, expected);
            assert_eq!(guard.base.concurrency_cap, workers);
            assert!(guard.base.horizon_cvar <= budget);
            if budget == 0.0 {
                assert_eq!(guard.base.admission_rate, 0.0);
            }
            close(guard.base.headroom, budget - 10.0 * f64::from(workers));
        }
    }

    #[test]
    fn guard_rate_is_maximal_and_integer_cap_is_affordable() {
        let guard = cvar_budget_guard(&[1.0, 5.0, 7.0, 8.0], 88.0, 4, 0.5, 9, &[]).unwrap();
        let limit = guard.base;
        close(guard.unit_risk.cvar, 7.5);
        close(limit.admission_rate, 88.0 / 30.0);
        assert!(limit.admission_rate.next_up() * 30.0 > 88.0);
        assert_eq!(limit.concurrency_cap, 2);
        close(limit.horizon_cvar, 60.0);
        close(limit.headroom, 28.0);
        close(limit.requested_headroom, -182.0);
    }

    #[test]
    fn exactly_funded_empirical_tail_is_admitted() {
        let mut xs = [0.0; 10];
        xs[9] = 10.0;
        let guard = cvar_budget_guard(&xs, 10.0, 1, 0.9, 1, &[]).unwrap();
        assert_eq!(guard.unit_risk.cvar, 10.0);
        assert_eq!(guard.base.headroom, 0.0);
        assert_eq!(guard.state, ThrottleState::Green);
    }

    #[test]
    fn stress_and_horizon_resizing_recompute_limits() {
        let xs = [1.0, 2.0, 3.0, 10.0];
        let run = |steps, alpha| {
            cvar_budget_guard(&xs, 100.0, steps, alpha, 10, &[1.0, 1.5, 4.0]).unwrap()
        };
        let guard = run(2, 0.99);
        assert_eq!(guard.stresses[0], guard.base);
        assert_eq!(guard.stresses[1].concurrency_cap, 3);
        assert_eq!(guard.stresses[2].concurrency_cap, 1);
        close(guard.stresses[2].headroom, 20.0);
        assert_eq!(run(1, 0.99).base.concurrency_cap, 10);
        assert!(run(2, 0.5).base.concurrency_cap > guard.base.concurrency_cap);
    }

    #[test]
    fn free_admissions_need_no_budget_even_under_stress() {
        let guard = cvar_budget_guard(&[0.0; 3], 0.0, u32::MAX, 0.99, u32::MAX, &[100.0]).unwrap();
        assert_eq!(guard.state, ThrottleState::Green);
        assert_eq!(guard.base.concurrency_cap, u32::MAX);
        assert_eq!(guard.stresses[0].headroom, 0.0);
    }

    #[test]
    fn guard_uses_parametric_pot_shortfall_without_sampling() {
        let risk = pot_model(0.5).risk(0.9375).unwrap();
        let guard = risk.budget_guard(240.0, 2, 3, &[2.0]).unwrap();
        assert_eq!(guard.state, ThrottleState::Amber);
        assert_eq!(guard.base.concurrency_cap, 3);
        assert_eq!(guard.stresses[0].concurrency_cap, 1);
    }

    #[test]
    fn guard_rejects_bad_horizons_costs_and_stress_inputs() {
        let guard = |xs: &[f64], b, h, k, m| cvar_budget_guard(xs, b, h, 0.9, k, &[m]);
        for invalid in [
            guard(&[-1.0], 1.0, 1, 1, 1.0),
            guard(&[1.0], -1.0, 1, 1, 1.0),
            guard(&[1.0], 1.0, 0, 1, 1.0),
            guard(&[1.0], 1.0, 1, 0, 1.0),
            guard(&[1.0], 1.0, 1, 1, 0.5),
            guard(&[1.0], 1.0, 1, 1, f64::NAN),
        ] {
            assert_eq!(invalid, Err(InvalidInput));
        }
        assert_eq!(guard(&[f64::MAX], 1.0, 2, 1, 1.0), Err(Overflow));
    }

    #[test]
    fn student_two_degrees_matches_closed_form_on_both_sides() {
        for alpha in [0.1_f64, 0.5, 0.75, 0.999] {
            let risk = student_t_risk(10.0, 3.0, 2.0, alpha).unwrap();
            let q = (2.0 * alpha - 1.0) / (2.0 * alpha * (1.0 - alpha)).sqrt();
            let es = (2.0 * alpha / (1.0 - alpha)).sqrt();
            close(risk.var, 10.0 + 3.0 * q);
            close(risk.cvar, 10.0 + 3.0 * es);
        }
    }

    #[test]
    fn student_quantile_and_shortfall_match_reference_at_five_degrees() {
        let risk = student_t_risk(0.0, 1.0, 5.0, 0.99).unwrap();
        close(risk.var, 3.364_929_998_907_275);
        close(risk.cvar, 4.452_429_111_817_759);
    }

    #[test]
    fn student_requires_positive_scale_finite_mean_and_interior_confidence() {
        assert_eq!(student_t_risk(1.0, 1.0, 1.0, 0.99), Err(InfiniteMean));
        assert_eq!(student_t_risk(1.0, 0.0, 2.0, 0.99), Err(InvalidInput));
        assert_eq!(student_t_risk(1.0, 1.0, 2.0, 0.0), Err(InvalidInput));
        assert_eq!(student_t_risk(1.0, 1.0, f64::NAN, 0.99), Err(InvalidInput));
    }

    fn spike_model() -> NormalPareto {
        NormalPareto {
            mean: 2.0,
            std_dev: 1.0,
            spike_probability: 0.5,
            minimum: 8.0,
            shape: 2.0,
        }
    }

    #[test]
    fn mixture_quantile_below_spikes_integrates_entire_pareto_component() {
        let risk = spike_model().risk(0.25).unwrap();
        close(risk.var, 2.0);
        let partial = 1.0 + 1.0 / std::f64::consts::TAU.sqrt();
        close(risk.cvar, 0.5 * (partial + 16.0) / 0.75);
    }

    #[test]
    fn mixture_censored_normal_preserves_atom_at_zero() {
        let model = NormalPareto {
            mean: 0.0,
            ..spike_model()
        };
        let risk = model.risk(0.125).unwrap();
        assert_eq!(risk.var, 0.0);
        close(risk.cvar, model.risk(0.0).unwrap().cvar / 0.875);
    }

    #[test]
    fn mixture_pure_normal_and_pareto_limits() {
        let mut model = spike_model();
        model.spike_probability = 0.0;
        let normal = model.risk(0.5).unwrap();
        close(normal.var, 2.0);
        close(normal.cvar, 2.0 + (2.0 / std::f64::consts::PI).sqrt());
        model.spike_probability = 1.0;
        let pareto = model.risk(0.75).unwrap();
        close(pareto.var, 16.0);
        close(pareto.cvar, 32.0);
    }

    #[test]
    fn rare_spikes_dominate_the_upper_tail_across_scales() {
        let model = NormalPareto {
            spike_probability: 0.01,
            minimum: 1e9,
            ..spike_model()
        };
        let risk = model.risk(0.999).unwrap();
        close(risk.var, 1e9 * 10.0_f64.sqrt());
        close(risk.cvar, 2.0 * risk.var);
        let separated = NormalPareto {
            spike_probability: 0.125,
            ..model
        };
        close(separated.risk(0.875).unwrap().var, 1e9);
    }

    #[test]
    fn divergent_spike_mean_only_matters_at_positive_weight() {
        let mut model = NormalPareto {
            shape: 0.9,
            ..spike_model()
        };
        assert_eq!(model.risk(0.95), Err(InfiniteMean));
        model.spike_probability = 0.0;
        assert!(model.risk(0.95).is_ok());
        model.spike_probability = 1.01;
        assert_eq!(model.risk(0.95), Err(InvalidInput));
    }

    fn pot_model(xi: f64) -> GeneralizedPareto {
        GeneralizedPareto {
            threshold: 10.0,
            exceedance_probability: 0.25,
            scale: 5.0,
            xi,
        }
    }

    #[test]
    fn pot_uses_unconditional_tail_probability_and_adjusted_scale() {
        let risk = pot_model(0.5).risk(0.9375).unwrap();
        close(risk.var, 20.0);
        close(risk.cvar, 40.0);
        let join = pot_model(0.5).risk(0.75).unwrap();
        close(join.var, 10.0);
        close(join.cvar, 20.0);
    }

    #[test]
    fn pot_exponential_limit_is_continuous() {
        for xi in [0.0, -1e-14, 1e-14] {
            let risk = pot_model(xi).risk(0.9375).unwrap();
            close(risk.var, 10.0 + 5.0 * 4.0_f64.ln());
            close(risk.cvar, risk.var + 5.0);
        }
    }

    #[test]
    fn negative_unit_shape_matches_uniform_tail() {
        let risk = pot_model(-1.0).risk(0.875).unwrap();
        close(risk.var, 12.5);
        close(risk.cvar, 13.75);
    }

    #[test]
    fn pot_rejects_body_quantiles_and_infinite_expected_shortfall() {
        assert_eq!(pot_model(0.5).risk(0.74), Err(InvalidInput));
        assert_eq!(pot_model(1.0).risk(0.99), Err(InfiniteMean));
        assert_eq!(pot_model(2.0).risk(0.99), Err(InfiniteMean));
    }

    #[test]
    fn hill_recovers_shape_on_deterministic_pareto_quantiles() {
        let sample: Vec<_> = (1..=8192)
            .rev()
            .map(|rank| (8192.0 / f64::from(rank)).powf(0.4))
            .collect();
        let xi = hill_index(&sample, 2048).unwrap();
        assert!((xi - 0.4).abs() < 0.001);
        let scaled: Vec<_> = sample.iter().map(|x| x * 1e50).collect();
        close(hill_index(&scaled, 2048).unwrap(), xi);
    }

    #[test]
    fn pickands_exact_rank_spacings_allow_both_signs() {
        let sample: Vec<_> = (1..=128)
            .map(|rank| (128.0 / f64::from(rank)).sqrt())
            .collect();
        close(pickands_index(&sample, 32).unwrap(), 0.5);
        close(pickands_index(&[2.0, 0.0, 3.0, 1.0], 1).unwrap(), -1.0);
    }

    #[test]
    fn tail_indices_reject_invalid_ranks_and_degenerate_spacings() {
        assert_eq!(hill_index(&[0.0, 1.0], 1), Err(InvalidInput));
        assert_eq!(hill_index(&[1.0, 2.0], 2), Err(InvalidInput));
        assert_eq!(pickands_index(&[1.0; 4], 1), Err(InvalidInput));
        assert_eq!(pickands_index(&[1.0; 4], usize::MAX), Err(InvalidInput));
    }

    #[test]
    fn grimshaw_boundary_counts_only_strict_exceedances() {
        let fit = fit_gpd(&[0.0, 1.0, 4.0, 4.0], 1.0).unwrap();
        assert_eq!(fit.xi, 0.0);
        close(fit.scale, 3.0);
        close(fit.exceedance_probability, 0.5);
        assert_eq!(fit_gpd(&[0.0, 1.0, 4.0], 1.0), Err(InvalidInput));
        assert_eq!(fit_gpd(&[1.0, f64::NAN], 0.0), Err(InvalidInput));
    }

    #[test]
    fn grimshaw_interior_solution_satisfies_profile_score_and_scale_equivariance() {
        let y = [1.0, 2.0, 3.0, 8.0, 50.0, 150.0];
        let fit = fit_gpd(&y, 0.0).unwrap();
        let t = fit.xi / fit.scale;
        let score = (1.0 + fit.xi) * y.iter().map(|v| 1.0 / (1.0 + t * v)).sum::<f64>() / 6.0 - 1.0;
        assert!(score.abs() < 1e-6);
        assert!((fit.xi - 1.415_758_997_137).abs() < 1e-5);
        assert!((fit.scale - 5.736_874_299_545).abs() < 1e-5);
        let scaled = fit_gpd(&y.map(|v| 2.0 * v + 1.0), 1.0).unwrap();
        close(scaled.xi, fit.xi);
        close(scaled.scale, 2.0 * fit.scale);
    }

    fn tier_policy() -> TierPolicy {
        TierPolicy {
            max_latency_ms: 60.0,
            latency_price_per_ms: 0.0,
            alpha: 0.75,
            risk_weight: 0.0,
        }
    }

    fn provider() -> Provider {
        Provider {
            capacity: 20.0,
            commitment_cost: 8.0,
            reserved: TierOffer {
                rate: 1.0,
                capacity: 4.0,
                latency_ms: 20.0,
            },
            spot: TierOffer {
                rate: 2.0,
                capacity: 3.0,
                latency_ms: 60.0,
            },
            on_demand: TierOffer {
                rate: 10.0,
                capacity: 20.0,
                latency_ms: 10.0,
            },
            preemption_probability: 0.5,
            restart_overhead: 0.25,
        }
    }

    #[test]
    fn spot_geometric_retries_include_checkpoint_work_and_latency() {
        let policy = TierPolicy {
            latency_price_per_ms: 0.01,
            risk_weight: 0.2,
            ..tier_policy()
        };
        let price = provider().tier_price(Tier::Spot, policy).unwrap();
        close(price.effective_cost, 2.0 * 1.25 / 0.5);
        // Upper quarter consists of F >= 2. By memorylessness E[F | F >= 2] = 3.
        close(price.preemption_cvar, 3.0 * 2.5);
        close(price.latency_penalty, 0.6);
        close(price.objective, 7.1);
    }

    #[test]
    fn geometric_cvar_counts_fractional_mass_at_var() {
        let price = |alpha| {
            provider()
                .tier_price(
                    Tier::Spot,
                    TierPolicy {
                        alpha,
                        ..tier_policy()
                    },
                )
                .unwrap()
                .preemption_cvar
        };
        close(price(0.0), 2.5);
        close(price(0.6), 2.5 * (0.15 + 0.25 * 3.0) / 0.4);
        close(price(0.875), 2.5 * 4.0);
    }

    #[test]
    fn spot_risk_increases_toward_certain_preemption() {
        let mut p = provider();
        let mut previous = 0.0;
        for probability in [0.0, 0.01, 0.5, 0.99, 1.0_f64.next_down()] {
            p.preemption_probability = probability;
            let price = p.tier_price(Tier::Spot, tier_policy()).unwrap();
            assert!(price.preemption_cvar.is_finite() && price.preemption_cvar >= previous);
            previous = price.preemption_cvar;
        }
    }

    #[test]
    fn risk_aversion_changes_routing_and_preserves_bill_accounting() {
        let policy = TierPolicy {
            risk_weight: 1.0,
            ..tier_policy()
        };
        let cheap = allocate_tiers(&[provider()], &[6.0], tier_policy()).unwrap();
        let safe = allocate_tiers(&[provider()], &[6.0], policy).unwrap();
        assert_eq!(safe.periods[0].fills[1].tier, Tier::OnDemand);
        close(safe.preemption_cvar, 0.0);
        close(cheap.preemption_cvar, 15.0);
        assert!(cheap.expected_cost < safe.expected_cost);
        assert!(safe.objective < cheap.expected_cost + cheap.preemption_cvar);
    }

    #[test]
    fn preemption_frontier_is_tight_and_contracts_with_risk() {
        let mut p = provider();
        let cutoff = p.spot_preemption_frontier(tier_policy()).unwrap().unwrap();
        close(cutoff, 1.0 - 2.5 / 10.0);
        let policy = TierPolicy {
            risk_weight: 1.0,
            ..tier_policy()
        };
        let risk_cutoff = p.spot_preemption_frontier(policy).unwrap().unwrap();
        assert!(risk_cutoff < cutoff);
        p.preemption_probability = risk_cutoff;
        assert!(p.tier_price(Tier::Spot, policy).unwrap().objective < 10.0);
        p.preemption_probability = risk_cutoff.next_up();
        assert!(p.tier_price(Tier::Spot, policy).unwrap().objective >= 10.0);
    }

    #[test]
    fn preemption_frontier_requires_strict_eligible_advantage() {
        let mut p = provider();
        let policy = TierPolicy {
            max_latency_ms: 59.0,
            ..tier_policy()
        };
        assert_eq!(p.spot_preemption_frontier(policy), Ok(None));
        p.spot.rate = 8.0;
        assert_eq!(p.spot_preemption_frontier(tier_policy()), Ok(None));
    }

    #[test]
    fn reservation_break_even_counts_each_period_of_usable_capacity() {
        let mut p = provider();
        p.capacity = 2.0;
        close(
            p.break_even_utilization(4).unwrap().unwrap(),
            8.0 / (8.0 * 9.0),
        );
        p.commitment_cost = 36.0;
        close(p.break_even_utilization(1).unwrap().unwrap(), 2.0);
        p.reserved.rate = p.on_demand.rate;
        assert_eq!(p.break_even_utilization(3), Ok(None));
        assert_eq!(p.break_even_utilization(0), Err(InvalidInput));
    }

    #[test]
    fn tier_price_of_last_fill_matches_marginal_demand_cost() {
        let quote = |units| allocate_tiers(&[provider()], &[units], tier_policy()).unwrap();
        let plan = quote(8.0);
        let period = &plan.periods[0];
        assert_eq!(
            period.fills.iter().map(|f| f.units).collect::<Vec<_>>(),
            [4.0, 3.0, 1.0]
        );
        close(plan.expected_cost, 8.0 + 4.0 + 15.0 + 10.0);
        close(
            period.marginal_cost,
            2.0 * (plan.objective - quote(7.5).objective),
        );
    }

    #[test]
    fn tier_caps_reset_and_fixed_contract_is_charged_once() {
        let plan = allocate_tiers(&[provider()], &[6.0, 0.0, 6.0], tier_policy()).unwrap();
        assert_eq!(plan.periods[0], plan.periods[2]);
        assert!(plan.periods[1].fills.is_empty());
        close(plan.commitment_cost, 8.0);
        close(plan.expected_cost, 8.0 + 2.0 * 14.0);
        close(plan.preemption_cvar, 4.0 * 7.5);
    }

    #[test]
    fn provider_cap_is_shared_across_tiers() {
        let a = Provider {
            capacity: 5.0,
            ..provider()
        };
        let mut b = provider();
        b.reserved.rate = 6.0;
        b.spot.capacity = 0.0;
        let plan = allocate_tiers(&[a, b], &[7.0], tier_policy()).unwrap();
        let fills = &plan.periods[0].fills;
        assert_eq!((fills[1].provider, fills[1].units), (0, 1.0));
        assert_eq!((fills[2].provider, fills[2].units), (1, 2.0));
        close(plan.expected_cost, 16.0 + 4.0 + 5.0 + 12.0);
        let fractional = Provider { capacity: 0.3, ..a };
        let plan = allocate_tiers(&[fractional; 3], &[0.9], tier_policy()).unwrap();
        close(plan.expected_cost, 24.9);
        assert_eq!(
            allocate_tiers(&[fractional; 3], &[0.9000001], tier_policy()),
            Err(Infeasible)
        );
        let mut many = vec![Provider { capacity: 0.1, ..a }; 100];
        let mut last = provider();
        last.reserved.rate = 1e30;
        last.spot.capacity = 0.0;
        last.on_demand.capacity = 0.0;
        many.push(last);
        let plan = allocate_tiers(&many, &[10.0], tier_policy()).unwrap();
        assert_eq!(plan.periods[0].fills.len(), 100);
        close(plan.expected_cost, 818.0);
    }

    #[test]
    fn hard_sla_cannot_be_bought_out_or_borrowed_across_periods() {
        let policy = TierPolicy {
            max_latency_ms: 10.0,
            ..tier_policy()
        };
        let plan = allocate_tiers(&[provider()], &[7.0], policy).unwrap();
        assert_eq!(plan.periods[0].fills[0].tier, Tier::OnDemand);
        assert_eq!(
            allocate_tiers(&[provider()], &[0.0, 21.0], policy),
            Err(Infeasible)
        );
        let blocked = TierPolicy {
            max_latency_ms: 9.0,
            ..policy
        };
        assert_eq!(
            allocate_tiers(&[provider()], &[1.0], blocked),
            Err(Infeasible)
        );
    }

    #[test]
    fn latency_penalty_changes_merit_order_without_affecting_rates() {
        let policy = TierPolicy {
            latency_price_per_ms: 0.2,
            ..tier_policy()
        };
        let plan = allocate_tiers(&[provider()], &[5.0], policy).unwrap();
        close(plan.expected_cost, 8.0 + 4.0 + 10.0);
        close(plan.latency_penalty, 0.2 * (80.0 + 10.0));
        close(plan.objective, 40.0);
    }

    #[test]
    fn allocation_ties_resolve_in_provider_order() {
        let plan = allocate_tiers(&[provider(); 2], &[4.5], tier_policy()).unwrap();
        assert_eq!(plan.periods[0].fills[0].provider, 0);
        close(plan.periods[0].fills[0].units, 4.0);
        close(plan.periods[0].fills[1].units, 0.5);
    }

    #[test]
    fn merit_order_matches_exhaustive_two_provider_optima() {
        let mut a = provider();
        a.capacity = 5.0;
        let mut b = a;
        b.reserved.rate = 7.0;
        b.preemption_probability = 0.0;
        let policy = TierPolicy {
            risk_weight: 0.25,
            ..tier_policy()
        };
        let local = |p: Provider, n: i32| {
            let mut best = f64::INFINITY;
            for r in 0..=4.min(n) {
                for s in 0..=3.min(n - r) {
                    let spot = p.tier_price(Tier::Spot, policy).unwrap().objective;
                    best = best.min(
                        p.commitment_cost
                            + r as f64 * p.reserved.rate
                            + s as f64 * spot
                            + (n - r - s) as f64 * p.on_demand.rate,
                    );
                }
            }
            best
        };
        for n in 0..=10 {
            let plan = allocate_tiers(&[a, b], &[n as f64], policy).unwrap();
            let best = (0..=5)
                .filter(|&x| (0..=5).contains(&(n - x)))
                .map(|x| local(a, x) + local(b, n - x))
                .fold(f64::INFINITY, f64::min);
            close(plan.objective, best);
            close(
                plan.periods[0].fills.iter().map(|f| f.units).sum(),
                n as f64,
            );
        }
    }

    #[test]
    fn allocation_rejects_malformed_contracts_and_demand() {
        let run = |p: Provider, demand: &[f64]| allocate_tiers(&[p], demand, tier_policy());
        for probability in [1.0, -0.5, f64::NAN] {
            let p = Provider {
                preemption_probability: probability,
                ..provider()
            };
            assert_eq!(run(p, &[0.0]), Err(InvalidInput));
        }
        assert_eq!(run(provider(), &[]), Err(InvalidInput));
        assert_eq!(run(provider(), &[-1.0]), Err(InvalidInput));
        let policy = TierPolicy {
            risk_weight: -1.0,
            ..tier_policy()
        };
        assert_eq!(
            allocate_tiers(&[provider()], &[1.0], policy),
            Err(InvalidInput)
        );
    }

    #[test]
    fn allocation_reports_overflow_in_quotes_and_totals() {
        let mut p = provider();
        p.spot.rate = f64::MAX;
        assert_eq!(p.tier_price(Tier::Spot, tier_policy()), Err(Overflow));
        p.spot.capacity = 0.0;
        p.on_demand.rate = f64::MAX;
        assert_eq!(allocate_tiers(&[p], &[7.0], tier_policy()), Err(Overflow));
    }

    #[test]
    fn newsvendor_uses_lower_empirical_quantile_at_atom() {
        let plan = size_reservation(&[12.0, 1.0, 3.0, 4.0], 4.0, 10.0, 2.0).unwrap();
        close(plan.critical_fractile, 0.75);
        close(plan.quantity, 4.0);
        close(
            plan.expected_cost,
            4.0 * 4.0 + (10.0 * 8.0 - 2.0 * 4.0) / 4.0,
        );
        let samples: Vec<_> = (1..=100).map(f64::from).collect();
        let plan = size_reservation(&samples, 93.0, 100.0, 0.0).unwrap();
        close(plan.quantity, 7.0);
    }

    #[test]
    fn newsvendor_beats_all_alternative_commitments_with_draw_fees() {
        let demand = [0.0, 1.0, 4.0, 4.0, 7.0, 20.0];
        for fee in 1..=12 {
            let plan = size_reservation(&demand, fee as f64 + 2.0, 10.0, 2.0).unwrap();
            let cost = |q: f64| {
                demand
                    .iter()
                    .map(|&d| q * fee as f64 + 2.0 * d.min(q) + 10.0 * (d - q).max(0.0))
                    .sum::<f64>()
                    / demand.len() as f64
            };
            close(plan.expected_cost, cost(plan.quantity));
            for n in 0..=50 {
                assert!(plan.expected_cost <= cost(0.5 * n as f64) + 1e-10);
            }
        }
    }

    #[test]
    fn newsvendor_extreme_fractiles_choose_zero_or_max_demand() {
        let optimum = |rate| {
            size_reservation(&[7.0, 1.0, 3.0], rate, 9.0, 2.0)
                .unwrap()
                .quantity
        };
        close(optimum(2.0), 7.0);
        close(optimum(9.0), 0.0);
        close(optimum(10.0), 0.0);
    }

    #[test]
    fn newsvendor_rejects_unbounded_salvage_and_invalid_samples() {
        assert_eq!(size_reservation(&[2.0], 1.0, 3.0, 2.0), Err(InvalidInput));
        assert_eq!(size_reservation(&[], 2.0, 3.0, 1.0), Err(InvalidInput));
        assert_eq!(
            size_reservation(&[f64::NAN], 2.0, 3.0, 1.0),
            Err(InvalidInput)
        );
    }

    #[test]
    fn audit_certifies_strict_multi_provider_savings_after_commitments() {
        let audit = audit_arbitrage(&[provider(); 2], &[8.0], tier_policy()).unwrap();
        assert!(audit.certified);
        close(audit.all_on_demand.unwrap().baseline_cost, 80.0);
        close(audit.allocation.expected_cost, 24.0);
        for baseline in audit.single_provider {
            close(baseline.unwrap().savings, 37.0 - 24.0);
        }
    }

    #[test]
    fn audit_does_not_certify_against_missing_baselines() {
        let p = Provider {
            capacity: 4.0,
            ..provider()
        };
        let audit = audit_arbitrage(&[p; 2], &[7.0], tier_policy()).unwrap();
        assert!(audit.all_on_demand.is_some());
        assert_eq!(audit.single_provider, [None, None]);
        assert!(!audit.certified);
        let mut p = provider();
        p.on_demand.capacity = 0.0;
        let audit = audit_arbitrage(&[p; 2], &[7.0], tier_policy()).unwrap();
        assert!(audit.all_on_demand.is_none());
        assert!(!audit.certified);
    }

    #[test]
    fn audit_distinguishes_ties_and_losses_from_savings() {
        let audit = audit_arbitrage(&[provider()], &[0.5], tier_policy()).unwrap();
        close(audit.single_provider[0].unwrap().savings, 0.0);
        assert!(audit.all_on_demand.unwrap().savings < 0.0);
        assert!(!audit.certified);
    }
}
