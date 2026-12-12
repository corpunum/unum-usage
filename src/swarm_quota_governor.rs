//! In-memory routing of one simultaneous wave, worker sizing and reset planning.
//! Times are seconds from now. Prices are micro-USD per million tokens.
//! Routing capacities and budget checks use integer arithmetic. Statistical
//! results, times, harvests and utilities use f64. No clock, I/O or provider calls.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GovernorError {
    InvalidId,
    DuplicateId,
    InvalidTier,
    InvalidTask,
    InvalidConfig,
    InvalidRate,
    InvalidConfidence,
    InsufficientHistory,
    InvalidVoucher,
    SearchLimit,
    Overflow,
    NoConvergence,
}

use GovernorError::*;
type Result<T> = std::result::Result<T, GovernorError>;

fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

fn finite(x: f64) -> Result<f64> {
    x.is_finite().then_some(x).ok_or(Overflow)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TierKind {
    OpenAiPro,
    OpenAiPlus,
    HostedApi,
    LocalQwen4,
    Custom(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct AccountTier {
    /// Unique account identifier. Several accounts may have the same kind.
    pub account_id: String,
    pub kind: TierKind,
    pub remaining_tokens: u64,
    pub cost_per_million_micro_usd: u64,
    pub quality_score: f64,
    pub latency_p95_ms: u32,
    pub max_concurrency: u32,
    /// Higher total priority breaks ties in net utility.
    pub weight_priority: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SwarmTask {
    pub task_id: String,
    pub estimated_tokens: u64,
    pub min_quality: f64,
    pub max_latency_ms: u32,
    pub utility: f64,
    pub critical_interactive: bool,
    /// None permits all kinds. An empty list permits none.
    pub allowed_tiers: Option<Vec<TierKind>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutingConfig {
    pub max_budget_micro_usd: u64,
    /// Utility units per USD.
    pub cost_weight: f64,
}

// One token times its price is a millionth of a micro-USD. Even the product
// of two u64 maxima fits. Subtract from the budget before adding a charge.
const MILLION: u128 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Spend {
    pub micro_usd: u64,
    /// Millionths of a micro-USD, in 0..1_000_000.
    pub micro_usd_rem: u32,
}

fn spend(units: u128) -> Spend {
    Spend {
        micro_usd: (units / MILLION) as u64,
        micro_usd_rem: (units % MILLION) as u32,
    }
}

fn charge(tier: &AccountTier, tokens: u64) -> u128 {
    u128::from(tokens) * u128::from(tier.cost_per_million_micro_usd)
}

#[derive(Debug, Clone, PartialEq)]
pub struct TierAllocation {
    pub account_id: String,
    pub kind: TierKind,
    pub assigned_tasks: Vec<String>,
    pub tokens_used: u64,
    pub utilization_pct: f64,
    pub spent: Spend,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeferralReason {
    NoAllowedTier,
    QualityFloor,
    LatencyCeiling,
    TokenCapacity,
    ConcurrencyLimit,
    Budget,
    LowerUtility,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeferredTask {
    pub task_id: String,
    pub reason: DeferralReason,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptimalityCertificate {
    pub integer_objective: f64,
    pub lp_upper_bound: f64,
    pub gap: f64,
    /// True if the relaxation alone certifies optimality. A positive gap
    /// leaves the independent proof by exhaustive dynamic programming intact.
    pub is_provably_optimal: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RoutingPlan {
    pub allocations: Vec<TierAllocation>,
    pub deferred: Vec<DeferredTask>,
    pub interactive_served: usize,
    pub total_spent: Spend,
    pub certificate: OptimalityCertificate,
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Usage {
    tokens: u64,
    slots: u32,
}

impl SwarmTask {
    // The last filter to eliminate a candidate explains the deferral. Apply
    // these same filters to the winning residual capacities for reporting.
    fn eligible(
        &self,
        tiers: &[AccountTier],
        used: &[Usage],
        budget: u128,
    ) -> std::result::Result<Vec<usize>, DeferralReason> {
        use DeferralReason::*;
        let mut ids: Vec<_> = (0..tiers.len()).collect();
        let mut filter = |predicate: &dyn Fn(usize) -> bool, reason| {
            ids.retain(|&i| predicate(i));
            if ids.is_empty() {
                Err(reason)
            } else {
                Ok(())
            }
        };
        filter(
            &|i| {
                self.allowed_tiers
                    .as_ref()
                    .is_none_or(|k| k.contains(&tiers[i].kind))
            },
            NoAllowedTier,
        )?;
        filter(
            &|i| tiers[i].quality_score >= self.min_quality,
            QualityFloor,
        )?;
        filter(
            &|i| tiers[i].latency_p95_ms <= self.max_latency_ms,
            LatencyCeiling,
        )?;
        filter(
            &|i| self.estimated_tokens <= tiers[i].remaining_tokens - used[i].tokens,
            TokenCapacity,
        )?;
        filter(
            &|i| used[i].slots < tiers[i].max_concurrency,
            ConcurrencyLimit,
        )?;
        filter(
            &|i| charge(&tiers[i], self.estimated_tokens) <= budget,
            Budget,
        )?;
        Ok(ids)
    }
}

#[derive(Clone, Copy, Default)]
struct Path {
    interactive: usize,
    utility: f64,
    spent: u128,
    priority: f64,
    tail: Option<usize>,
}

impl Path {
    fn extend(self, task: &SwarmTask, tier: &AccountTier) -> Result<Self> {
        Ok(Self {
            interactive: self.interactive + usize::from(task.critical_interactive),
            utility: finite(self.utility + task.utility)?,
            spent: self.spent + charge(tier, task.estimated_tokens),
            priority: finite(self.priority + tier.weight_priority)?,
            tail: None,
        })
    }

    fn fits(self, used: Usage, task: &SwarmTask, tier: &AccountTier, budget: u128) -> bool {
        used.slots < tier.max_concurrency
            && task.estimated_tokens <= tier.remaining_tokens - used.tokens
            && charge(tier, task.estimated_tokens) <= budget - self.spent
    }

    fn objective(self, weight: f64) -> f64 {
        self.utility - weight * (self.spent as f64 / 1e12)
    }

    fn better(self, other: Self, weight: f64) -> bool {
        self.interactive
            .cmp(&other.interactive)
            .then_with(|| self.objective(weight).total_cmp(&other.objective(weight)))
            .then_with(|| self.priority.total_cmp(&other.priority))
            .then_with(|| other.spent.cmp(&self.spent))
            .is_gt()
    }
}

struct Bid {
    value: f64,
    tokens: u128,
    cost: u128,
}

// Greedy fractional knapsack determines a shadow price at the first split.
// For any lambda >= 0 and sum(w_i x_i) <= B, 0 <= x_i <= 1,
// sum(v_i x_i) <= lambda B + sum(max(0, v_i - lambda w_i)).
// Evaluate this dual so even a rounded density tie gives a valid price.
fn fractional_bound(bids: &mut [Bid], capacity: u128, weight: impl Fn(&Bid) -> u128) -> f64 {
    let density = |b: &Bid| b.value / weight(b) as f64;
    bids.sort_by(|a, b| density(b).total_cmp(&density(a)));
    let mut left = capacity;
    let mut price = 0.0;
    for b in bids.iter() {
        let w = weight(b);
        if w > left {
            price = density(b);
            break;
        }
        left -= w;
    }
    bids.iter().fold(price * capacity as f64, |total, b| {
        total + (b.value - price * weight(b) as f64).max(0.0)
    })
}

fn relaxation(tiers: &[AccountTier], bids: &mut [Bid], budget: u128) -> f64 {
    let tokens = tiers.iter().map(|t| u128::from(t.remaining_tokens)).sum();
    let slots = tiers.iter().map(|t| u128::from(t.max_concurrency)).sum();
    fractional_bound(bids, tokens, |b| b.tokens)
        .min(fractional_bound(bids, slots, |_| 1))
        .min(fractional_bound(bids, budget, |b| b.cost))
}

struct Solution {
    usage: Vec<Usage>,
    assigned: Vec<Option<usize>>,
    best: Path,
}

fn solve_contested(
    tiers: &[AccountTier],
    tasks: &[SwarmTask],
    weight: f64,
    budget: u128,
    blocked: &[Option<DeferralReason>],
) -> Result<Solution> {
    const MAX_NODES: usize = 500_000;
    // A wide state key can be more expensive than the backpointers.
    const MAX_USAGE_CELLS: usize = 4_000_000;
    let empty = vec![Usage::default(); tiers.len()];
    let mut states = BTreeMap::from([(empty.clone(), Path::default())]);
    let mut nodes = Vec::new();
    for (index, task) in tasks.iter().enumerate() {
        if blocked[index].is_some() {
            continue;
        }
        let ids = task
            .eligible(tiers, &empty, budget)
            .map_err(|_| InvalidTask)?;
        // Deferrals keep their states. Iterate the previous layer only.
        let mut next = states.clone();
        for (used, path) in states {
            for &i in &ids {
                let tier = &tiers[i];
                if !path.fits(used[i], task, tier, budget) {
                    continue;
                }
                let mut candidate = path.extend(task, tier)?;
                candidate.tail = Some(nodes.len());
                finite(candidate.objective(weight))?;
                let mut key = used.clone();
                key[i].slots += 1;
                key[i].tokens += task.estimated_tokens;
                // Spend is identical at a fixed key, so compare raw utilities.
                if next
                    .get(&key)
                    .is_some_and(|&old| !candidate.better(old, 0.0))
                {
                    continue;
                }
                if nodes.len() >= MAX_NODES
                    || next.len().saturating_mul(tiers.len()) >= MAX_USAGE_CELLS
                {
                    return Err(SearchLimit);
                }
                nodes.push((path.tail, index, i));
                next.insert(key, candidate);
            }
        }
        states = next;
    }
    let (mut usage, mut best) = (empty, Path::default());
    for (used, path) in states {
        if path.better(best, weight) {
            usage = used;
            best = path;
        }
    }
    let mut assigned = vec![None; tasks.len()];
    let mut cursor = best.tail;
    while let Some(node) = cursor {
        let (previous, task, tier) = nodes[node];
        assigned[task] = Some(tier);
        cursor = previous;
    }
    Ok(Solution {
        usage,
        assigned,
        best,
    })
}

/// Maximize the number of interactive tasks served, then total utility minus
/// weighted USD cost, then priority, then prefer lower spend. Input order
/// resolves remaining ties deterministically. Each task occupies one slot.
///
/// After each task, equal vectors of (tokens, slots) per account imply equal
/// spend and exactly the same possible suffixes. Keeping the best prefix per
/// vector thus preserves the optimum. The search is exponential in the worst
/// case. Exceeding 500,000 backpointers or four million account entries
/// in a frontier returns SearchLimit, never a partial solution.
///
/// For the independent upper bound, pool accounts, charge each task its
/// cheapest eligible price, drop interactive precedence and allow fractions.
/// Each of the three single-resource relaxations contains every feasible plan.
pub fn route_tasks(
    tiers: &[AccountTier],
    tasks: &[SwarmTask],
    config: RoutingConfig,
) -> Result<RoutingPlan> {
    let weight = config.cost_weight;
    if !nonnegative(weight) {
        return Err(InvalidConfig);
    }
    unique_ids(tiers.iter().map(|t| t.account_id.as_str()))?;
    unique_ids(tasks.iter().map(|t| t.task_id.as_str()))?;
    for tier in tiers {
        if !(0.0..=1.0).contains(&tier.quality_score)
            || !nonnegative(tier.weight_priority)
            || matches!(&tier.kind, TierKind::Custom(s) if s.trim().is_empty())
        {
            return Err(InvalidTier);
        }
    }
    if tasks
        .iter()
        .any(|t| !(0.0..=1.0).contains(&t.min_quality) || !t.utility.is_finite())
    {
        return Err(InvalidTask);
    }

    let budget = u128::from(config.max_budget_micro_usd) * MILLION;
    let empty = vec![Usage::default(); tiers.len()];
    let mut bids = Vec::new();
    let mut blocked = vec![None; tasks.len()];
    let mut independent = Some(Solution {
        usage: empty.clone(),
        assigned: vec![None; tasks.len()],
        best: Path::default(),
    });
    for (index, task) in tasks.iter().enumerate() {
        let ids = match task.eligible(tiers, &empty, budget) {
            Ok(ids) => ids,
            Err(reason) => {
                blocked[index] = Some(reason);
                continue;
            }
        };
        // Ignoring contention gives a separable upper bound, including
        // interactive count and tie breakers. If the individual winners
        // fit together we have attained that bound without building a DP.
        let mut winner = Path::default();
        let mut choice = None;
        let mut cost = budget;
        for i in ids {
            let single = Path::default().extend(task, &tiers[i])?;
            cost = cost.min(single.spent);
            if single.better(winner, weight) {
                winner = single;
                choice = Some(i);
            }
        }
        let value = finite(task.utility - weight * (cost as f64 / 1e12))?;
        if value > 0.0 {
            bids.push(Bid {
                value,
                tokens: u128::from(task.estimated_tokens),
                cost,
            });
        }
        let Some(i) = choice else {
            blocked[index] = Some(DeferralReason::LowerUtility);
            continue;
        };
        if let Some(plan) = &mut independent {
            if plan.best.fits(plan.usage[i], task, &tiers[i], budget) {
                plan.usage[i].tokens += task.estimated_tokens;
                plan.usage[i].slots += 1;
                plan.assigned[index] = Some(i);
                plan.best = plan.best.extend(task, &tiers[i])?;
            } else {
                independent = None;
            }
        }
    }

    let Solution {
        usage,
        assigned,
        best,
    } = match independent {
        Some(plan) => plan,
        None => solve_contested(tiers, tasks, weight, budget, &blocked)?,
    };
    let mut allocations: Vec<_> = tiers
        .iter()
        .zip(&usage)
        .map(|(tier, used)| TierAllocation {
            account_id: tier.account_id.clone(),
            kind: tier.kind.clone(),
            assigned_tasks: Vec::new(),
            tokens_used: used.tokens,
            utilization_pct: 100.0 * used.tokens as f64 / tier.remaining_tokens.max(1) as f64,
            spent: spend(charge(tier, used.tokens)),
        })
        .collect();
    let mut deferred = Vec::new();
    for ((task, account), reason) in tasks.iter().zip(assigned).zip(blocked) {
        if let Some(i) = account {
            allocations[i].assigned_tasks.push(task.task_id.clone());
        } else {
            deferred.push(DeferredTask {
                task_id: task.task_id.clone(),
                // Prefer an intrinsic failure over contention in the chosen wave.
                reason: reason
                    .or_else(|| task.eligible(tiers, &usage, budget - best.spent).err())
                    .unwrap_or(DeferralReason::LowerUtility),
            });
        }
    }
    let integer_objective = finite(best.objective(weight))?;
    let bound = finite(relaxation(tiers, &mut bids, budget))?;
    // The sums may round oppositely at equality. Never mask a discrepancy
    // larger than roundoff in the two evaluations of net utility.
    let scale = best.utility.abs().max(integer_objective.abs()).max(bound);
    let tolerance = 8.0 * f64::EPSILON * (tasks.len() + 1) as f64 * scale;
    if integer_objective - bound > tolerance {
        return Err(NoConvergence);
    }
    let lp_upper_bound = bound.max(integer_objective);
    let gap = finite(lp_upper_bound - integer_objective)?;
    Ok(RoutingPlan {
        allocations,
        deferred,
        interactive_served: best.interactive,
        total_spent: spend(best.spent),
        certificate: OptimalityCertificate {
            integer_objective,
            lp_upper_bound,
            gap,
            is_provably_optimal: gap == 0.0,
        },
    })
}

fn normal_density(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
}

// Standard normal survival function. Near zero integrate the density via
// (Phi(z) - 1/2) / phi(z) = z + z^3/3 + z^5/15 + ... . In the tail use
// Laplace's continued fraction for Mills' ratio to avoid subtracting from 1.
fn normal_tail(z: f64) -> f64 {
    if z < 0.0 {
        return 1.0 - normal_tail(-z);
    }
    if z < 2.0 {
        let mut term = z;
        let mut sum = z;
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

// Bracket on the survival side, including very small probabilities for
// which 1 - p rounds to one. Return the safe (upper) end of the bracket.
fn upper_quantile(p: f64, tail: impl Fn(f64) -> Result<f64>) -> Result<f64> {
    if p == 0.0 {
        return Ok(f64::INFINITY);
    }
    if p >= 0.5 {
        return Ok(0.0);
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    while tail(hi)? > p {
        lo = hi;
        hi = finite(hi * 2.0)?;
    }
    for _ in 0..96 {
        let mid = lo + (hi - lo) * 0.5;
        if mid == lo || mid == hi {
            break;
        }
        if tail(mid)? > p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(hi)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkerProfile {
    pub mean_tokens_per_sec: f64,
    /// Standard deviation of independent one-second burn increments.
    pub std_tokens_per_sec: f64,
    pub avg_task_duration_sec: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GovernorInput {
    pub remaining_tokens: u64,
    pub reserved_interactive_tokens: u64,
    pub reserved_interactive_slots: u32,
    pub seconds_to_reset: f64,
    /// Active swarm workers, excluding interactive workers.
    pub active_workers: u32,
    pub profile: WorkerProfile,
    pub min_workers: u32,
    /// Total slots, including the interactive reservation.
    pub max_workers: u32,
    pub max_overshoot_prob: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Directive {
    ScaleUp,
    Hold,
    Throttle,
    DrainForReset,
    ReserveProtected,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GovernorPlan {
    /// Hard admission limit across the entire swarm. Enforce at dispatch
    /// even if realized demand exceeds the Gaussian prediction.
    pub swarm_quota_tokens: u64,
    pub swarm_slots: u32,
    /// Zero is the stop state if no safe positive deployment is feasible.
    pub target_workers: u32,
    pub directive: Directive,
    /// One-sided normal quantile. The mean constraint floors the buffer at zero.
    pub z_alpha: f64,
    pub expected_burn_tokens: f64,
    pub burn_std_tokens: f64,
    pub drain_buffer_tokens: f64,
    /// Mean time to consume the deployable quota at the target drift.
    pub expected_depletion_eta_sec: f64,
    /// Expected unused deployable tokens, excluding the interactive reserve.
    pub expected_leftover_tokens: f64,
    pub overshoot_probability: f64,
    pub overshoot_with_drain_probability: f64,
    /// Headroom above the protected reserve after the buffered quantile.
    pub interactive_safety_margin_tokens: f64,
}

fn eta(quota: f64, rate: f64) -> f64 {
    if quota == 0.0 {
        0.0
    } else if rate == 0.0 {
        f64::INFINITY
    } else {
        quota / rate
    }
}

fn overshoot(headroom: f64, sigma: f64) -> f64 {
    if sigma == 0.0 {
        f64::from(headroom < 0.0)
    } else {
        normal_tail(headroom / sigma)
    }
}

// For X ~ N(mean, sigma^2) with 0 <= mean <= quota, integrate the two
// normal tails to get E[quota - clamp(X, 0, quota)].
fn leftover(quota: f64, mean: f64, sigma: f64) -> f64 {
    let slack = quota - mean;
    if sigma == 0.0 {
        return slack;
    }
    let a = slack / sigma;
    let b = mean / sigma;
    // Subtract densities before scaling. For diffuse demand the two
    // individual partial moments can be much larger than the quota.
    let tails = slack * normal_tail(-a) + mean * normal_tail(b);
    (tails + sigma * (normal_density(a) - normal_density(b))).clamp(0.0, quota)
}

/// Largest integer deployment whose expected burn fits the deadline and
/// whose overshoot probability is within the requested limit. For T seconds
/// and a deterministic drain allowance D per worker the feasibility test is
/// W mu (T + D) + z sigma sqrt(W T) <= Q. Both terms are nondecreasing,
/// so binary search proves maximality. For risk limits above 1/2 the mean
/// constraint binds. At zero drift prefer the smallest feasible deployment.
///
/// Stop admitting work within one drain duration of reset or when reserves
/// or risk preclude the minimum. The minimum applies to running deployments.
pub fn govern_swarm(input: GovernorInput) -> Result<GovernorPlan> {
    use Directive::*;
    let p = input.profile;
    let t = input.seconds_to_reset;
    let risk = input.max_overshoot_prob;
    if input.min_workers > input.max_workers
        || !(0.0..=1.0).contains(&risk)
        || !nonnegative(t)
        || !nonnegative(p.mean_tokens_per_sec)
        || !nonnegative(p.std_tokens_per_sec)
        || !nonnegative(p.avg_task_duration_sec)
    {
        return Err(InvalidConfig);
    }
    let quota = input
        .remaining_tokens
        .saturating_sub(input.reserved_interactive_tokens);
    let slots = input
        .max_workers
        .saturating_sub(input.reserved_interactive_slots);
    // Above 2^53 never round the deployable integer quota upward.
    let mut q = quota as f64;
    if q as u128 > u128::from(quota) {
        q = q.next_down();
    }
    let z_alpha = if risk > 0.5 {
        -upper_quantile(1.0 - risk, |z| Ok(normal_tail(z)))?
    } else {
        upper_quantile(risk, |z| Ok(normal_tail(z)))?
    };
    let forecast = |workers: u32| {
        let w = f64::from(workers);
        let rate = w * p.mean_tokens_per_sec;
        let mean = rate * t;
        let drain = rate * p.avg_task_duration_sec;
        let sigma = p.std_tokens_per_sec * w.sqrt() * t.sqrt();
        let buffer = if sigma == 0.0 {
            0.0
        } else {
            z_alpha.max(0.0) * sigma
        };
        let headroom = q - mean - drain;
        (
            rate,
            mean,
            drain,
            sigma,
            headroom - buffer,
            overshoot(headroom, sigma),
        )
    };
    let mut target = 0;
    let mut high = if p.mean_tokens_per_sec == 0.0 {
        input.min_workers.min(slots)
    } else {
        slots
    };
    if quota > 0 && t > p.avg_task_duration_sec {
        while target < high {
            let mid = target + (high - target).div_ceil(2);
            let (_, _, _, _, margin, probability) = forecast(mid);
            if margin >= 0.0 && probability <= risk {
                target = mid;
            } else {
                high = mid - 1;
            }
        }
        if target < input.min_workers {
            target = 0;
        }
    }
    let directive = if quota == 0 || slots < input.min_workers.max(1) {
        ReserveProtected
    } else if t <= p.avg_task_duration_sec {
        DrainForReset
    } else if target == 0 && p.mean_tokens_per_sec > 0.0 {
        ReserveProtected
    } else {
        match target.cmp(&input.active_workers) {
            std::cmp::Ordering::Greater => ScaleUp,
            std::cmp::Ordering::Equal => Hold,
            std::cmp::Ordering::Less => Throttle,
        }
    };
    let (rate, mean, drain, sigma, margin, probability) = forecast(target);
    Ok(GovernorPlan {
        swarm_quota_tokens: quota,
        swarm_slots: slots,
        target_workers: target,
        directive,
        z_alpha,
        expected_burn_tokens: mean,
        burn_std_tokens: sigma,
        drain_buffer_tokens: drain,
        expected_depletion_eta_sec: eta(q, rate),
        expected_leftover_tokens: leftover(q, mean, sigma),
        overshoot_probability: overshoot(q - mean, sigma),
        overshoot_with_drain_probability: probability,
        interactive_safety_margin_tokens: margin,
    })
}

// log(1 / B(a, 1/2)). Shift small arguments with the gamma recurrence.
// Expand the difference of the two Stirling series directly to avoid
// subtracting nearly equal log-gammas for large samples.
fn log_beta_normalizer(mut a: f64) -> f64 {
    fn correction(x: f64) -> f64 {
        let y = 1.0 / (x * x);
        (1.0 / 12.0 + y * (-1.0 / 360.0 + y * (1.0 / 1260.0 + y * (-1.0 / 1680.0 + y / 1188.0))))
            / x
    }
    let mut shift = 0.0;
    while a < 16.0 {
        shift -= (0.5 / a).ln_1p();
        a += 1.0;
    }
    shift + 0.5 * (a / PI).ln() + a * (0.5 / a).ln_1p() - 0.5 + correction(a + 0.5) - correction(a)
}

// Modified Lentz iteration for the incomplete beta continued fraction.
// Call on the convergent side of x = (a + 1) / (a + b + 2).
fn beta_fraction(a: f64, b: f64, x: f64) -> Result<f64> {
    fn guarded(v: f64) -> f64 {
        if v.abs() < 1e-300 {
            1e-300_f64.copysign(v)
        } else {
            v
        }
    }
    let mut c = 1.0;
    let mut d = 1.0 / guarded(1.0 - (a + b) * x / (a + 1.0));
    let mut value = d;
    for m in 1..=512 {
        let m = f64::from(m);
        let k = a + 2.0 * m;
        let even = m * (b - m) * x / ((k - 1.0) * k);
        let odd = -(a + m) * (a + b + m) * x / (k * (k + 1.0));
        let mut delta = 1.0;
        for term in [even, odd] {
            d = 1.0 / guarded(1.0 + term * d);
            c = guarded(1.0 + term / c);
            delta = d * c;
            value *= delta;
        }
        if (delta - 1.0).abs() <= 4.0 * f64::EPSILON {
            return finite(value);
        }
    }
    Err(NoConvergence)
}

/// Two-sided critical value t_(1+confidence)/2. Positive infinite degrees
/// of freedom select the normal limit. For finite df invert the survival
/// function I_(df/(df+t^2))(df/2, 1/2) / 2 by bracketed bisection.
pub fn student_t_critical(df: f64, confidence: f64) -> Result<f64> {
    if df.is_nan() || df < 1.0 || !(confidence > 0.0 && confidence < 1.0) {
        return Err(InvalidConfidence);
    }
    let p = (1.0 - confidence) / 2.0;
    if df >= 100_000.0 {
        // Avoid x rounding to one in the beta fraction. At this threshold
        // the next Cornish-Fisher term is below floating point precision
        // for representable two-sided confidence levels.
        let z = upper_quantile(p, |x| Ok(normal_tail(x)))?;
        let x = z * z;
        let c1 = (x + 1.0) / 4.0;
        let c2 = (5.0 * x * x + 16.0 * x + 3.0) / 96.0;
        let c3 = ((3.0 * x + 19.0) * x * x + 17.0 * x - 15.0) / 384.0;
        let c4 = ((((79.0 * x + 776.0) * x + 1482.0) * x - 1920.0) * x - 945.0) / 92_160.0;
        return Ok(z + z * (c1 + (c2 + (c3 + c4 / df) / df) / df) / df);
    }
    let a = df / 2.0;
    let log_norm = log_beta_normalizer(a);
    upper_quantile(p, |t| {
        let r = t * t / df;
        let x = 1.0 / (1.0 + r);
        let y = r * x;
        let factor = (log_norm - a * r.ln_1p() + 0.5 * y.ln()).exp();
        let beta = if x < (a + 1.0) / (a + 2.5) {
            factor * beta_fraction(a, 0.5, x)? / a
        } else {
            1.0 - 2.0 * factor * beta_fraction(0.5, a, y)?
        };
        Ok(0.5 * beta)
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnInterval {
    pub burn_lower: f64,
    pub burn_upper: f64,
    pub cumulative_lower_tokens: f64,
    pub cumulative_upper_tokens: f64,
    pub eta_lower_sec: f64,
    pub eta_upper_sec: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnConfidence {
    pub sample_mean: f64,
    pub sample_variance: f64,
    pub t_critical: f64,
    pub student_t: BurnInterval,
    pub normal: BurnInterval,
    pub chebyshev: BurnInterval,
}

/// Independent, equal-length rate samples. Welford's unbiased variance
/// and the Student pivot give an exact mean interval under normal sampling.
/// The normal interval is the large-sample comparison. Chebyshev uses the
/// *pivot's* variance df/(df-2), since sample variance alone cannot certify
/// a distribution-free bound. It is unbounded for df <= 2.
///
/// Propagation assumes constant mean demand, not future observation noise.
/// Rates are restricted to nonnegative values. A zero lower rate gives an
/// infinite upper ETA unless the quota is already depleted.
pub fn burn_confidence(
    samples: &[f64],
    confidence: f64,
    horizon_sec: f64,
    remaining_tokens: u64,
) -> Result<BurnConfidence> {
    if samples.len() < 2 {
        return Err(InsufficientHistory);
    }
    if !nonnegative(horizon_sec) {
        return Err(InvalidConfig);
    }
    let (mut mean, mut m2) = (0.0, 0.0);
    for (i, &x) in samples.iter().enumerate() {
        if !nonnegative(x) {
            return Err(InvalidRate);
        }
        let delta = x - mean;
        mean += delta / (i + 1) as f64;
        m2 = finite(m2 + delta * (x - mean))?;
    }
    let df = (samples.len() - 1) as f64;
    let variance = m2 / df;
    let se = (variance / samples.len() as f64).sqrt();
    let t_critical = student_t_critical(df, confidence)?;
    let normal = student_t_critical(f64::INFINITY, confidence)?;
    let interval = |radius: f64| -> Result<BurnInterval> {
        let lo = (mean - radius).max(0.0);
        let hi = if radius.is_infinite() {
            radius
        } else {
            finite(mean + radius)?
        };
        let cumulative_upper_tokens = if horizon_sec == 0.0 {
            0.0
        } else if hi.is_infinite() {
            hi
        } else {
            finite(hi * horizon_sec)?
        };
        Ok(BurnInterval {
            burn_lower: lo,
            burn_upper: hi,
            cumulative_lower_tokens: finite(lo * horizon_sec)?,
            cumulative_upper_tokens,
            eta_lower_sec: eta(remaining_tokens as f64, hi),
            eta_upper_sec: eta(remaining_tokens as f64, lo),
        })
    };
    let chebyshev = if df <= 2.0 {
        f64::INFINITY
    } else {
        finite(se * (df / ((df - 2.0) * (1.0 - confidence))).sqrt())?
    };
    Ok(BurnConfidence {
        sample_mean: mean,
        sample_variance: variance,
        t_critical,
        student_t: interval(finite(se * t_critical)?)?,
        normal: interval(finite(se * normal)?)?,
        chebyshev: interval(chebyshev)?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResetVoucher {
    pub remaining_tokens: u64,
    pub full_cap_tokens: u64,
    pub voucher_expiry_sec: f64,
    pub natural_reset_sec: f64,
    pub value_per_million_micro_usd: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArbitrageGain {
    pub baseline_tokens: f64,
    pub extra_tokens: f64,
    pub extra_micro_usd: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoucherProof {
    pub t_opt_min_sec: f64,
    pub t_opt_max_sec: f64,
    pub trigger_sec: f64,
    pub harvest_tokens: f64,
    pub vs_immediate: ArbitrageGain,
    pub vs_midpoint: ArbitrageGain,
    pub vs_no_voucher: ArbitrageGain,
    pub candidates_checked: usize,
    /// Largest sampled improvement over the proposed optimum, before
    /// applying the floating point comparison tolerance.
    pub max_violation_tokens: f64,
    pub dominance_verified: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnRange {
    pub lower: f64,
    pub mean: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UncertainVoucherPlan {
    pub at_mean: VoucherProof,
    pub at_lower: VoucherProof,
    /// A maximizer shared by every nonnegative constant rate.
    pub universal_trigger_sec: f64,
    /// Harvest and gains here use the risk-adjusted objective.
    pub risk_adjusted: VoucherProof,
    /// Tight lower expectation at the selected risk-adjusted trigger.
    pub expected_harvest_tokens: f64,
    /// Pointwise minimum at the same trigger.
    pub worst_case_harvest_tokens: f64,
}

#[derive(Clone, Copy)]
struct Window {
    start: f64,
    end: f64,
}

impl ResetVoucher {
    fn validate(self) -> Result<()> {
        if self.remaining_tokens > self.full_cap_tokens
            || !nonnegative(self.natural_reset_sec)
            || !(0.0..=self.natural_reset_sec).contains(&self.voucher_expiry_sec)
        {
            return Err(InvalidVoucher);
        }
        Ok(())
    }

    fn before(self, rate: f64, t: f64) -> f64 {
        (self.remaining_tokens as f64).min(rate * t)
    }

    fn at(self, rate: f64, t: f64) -> f64 {
        self.before(rate, t)
            + (self.full_cap_tokens as f64).min(rate * (self.natural_reset_sec - t))
    }

    /// A trigger replaces the balance, discarding any unspent old quota.
    pub fn harvest(self, rate: f64, trigger_sec: f64) -> Result<f64> {
        self.validate()?;
        if !nonnegative(rate) {
            return Err(InvalidRate);
        }
        if !(0.0..=self.voucher_expiry_sec).contains(&trigger_sec) {
            return Err(InvalidVoucher);
        }
        Ok(self.at(rate, trigger_sec))
    }

    fn window(self, rate: f64) -> Window {
        let expiry = self.voucher_expiry_sec;
        if rate == 0.0 {
            return Window {
                start: 0.0,
                end: expiry,
            };
        }
        let a = (self.remaining_tokens as f64 / rate).min(expiry);
        let b = (self.natural_reset_sec - self.full_cap_tokens as f64 / rate).clamp(0.0, expiry);
        Window {
            start: a.min(b),
            end: a.max(b),
        }
    }

    // In addition to the grid, check the exact clipped kinks of every
    // scenario. Between consecutive kinks the objective is affine, so
    // endpoint dominance suffices on the entire continuous domain.
    fn certify(
        self,
        optimum: Window,
        preferred: f64,
        boundaries: &[Window],
        harvest: impl Fn(f64) -> f64,
        no_voucher: f64,
    ) -> VoucherProof {
        const STEPS: usize = 4096;
        let expiry = self.voucher_expiry_sec;
        let trigger = preferred.clamp(optimum.start, optimum.end);
        let peak = harvest(trigger);
        let mut violation = 0.0_f64;
        let grid = (0..=STEPS).map(|i| expiry * (i as f64 / STEPS as f64));
        let kinks = boundaries.iter().flat_map(|w| [w.start, w.end]);
        for t in grid.chain(kinks) {
            violation = violation.max(harvest(t) - peak);
        }
        let tolerance = 16.0 * f64::EPSILON * peak.max(1.0);
        let gain = |baseline: f64| {
            let extra = (peak - baseline).max(0.0);
            ArbitrageGain {
                baseline_tokens: baseline,
                extra_tokens: extra,
                extra_micro_usd: extra * self.value_per_million_micro_usd as f64 / 1e6,
            }
        };
        VoucherProof {
            t_opt_min_sec: optimum.start,
            t_opt_max_sec: optimum.end,
            trigger_sec: trigger,
            harvest_tokens: peak,
            vs_immediate: gain(harvest(0.0)),
            vs_midpoint: gain(harvest(expiry / 2.0)),
            vs_no_voucher: gain(no_voucher),
            candidates_checked: STEPS + 1 + 2 * boundaries.len(),
            max_violation_tokens: violation,
            dominance_verified: violation <= tolerance,
        }
    }

    /// Let a = q0/r and b = natural_reset - cap/r. H has slope +r
    /// before min(a,b), zero between the two kinks and -r afterwards.
    /// Projecting both kinks onto the valid interval gives the entire
    /// maximizing window. If a <= b the peak is q0 + cap when reachable.
    /// Otherwise the plateau harvests all demand. Prefer depletion or
    /// expiry, moving to the early plateau edge if depletion would leave
    /// too little time for a full refill. At zero burn every time ties.
    pub fn optimize(self, rate: f64) -> Result<VoucherProof> {
        self.validate()?;
        if !nonnegative(rate) {
            return Err(InvalidRate);
        }
        let w = self.window(rate);
        let depletion = eta(self.remaining_tokens as f64, rate);
        let preferred = if depletion > self.voucher_expiry_sec {
            self.voucher_expiry_sec
        } else {
            w.start
        };
        Ok(self.certify(
            w,
            preferred,
            &[w],
            |t| self.at(rate, t),
            self.before(rate, self.natural_reset_sec),
        ))
    }

    /// An unknown constant rate lies in [lower, upper] with known mean.
    /// H is concave in rate (a sum of capped linear functions). Its chord
    /// lower-bounds H, with equality at the endpoints. Hence the endpoint
    /// distribution preserving the mean attains the exact least expectation
    /// for every trigger. No assumption about interior probabilities is needed.
    ///
    /// Maximize (1 - risk_aversion) times this expectation plus risk_aversion
    /// times the worst harvest H(lower). Split the cycle in proportion to
    /// q0 and cap. At this split both periods either meet all demand or
    /// exhaust both balances, attaining min(r * natural_reset, q0 + cap)
    /// for every r. Clipping to expiry preserves optimality by concavity.
    /// Thus positive-weight scenarios share a maximizer and their window
    /// intersection is the exact optimal set. For pure worst-case planning
    /// prefer the lower-rate trigger within that set.
    pub fn optimize_uncertain(
        self,
        rates: BurnRange,
        risk_aversion: f64,
    ) -> Result<UncertainVoucherPlan> {
        if !nonnegative(rates.lower)
            || !nonnegative(rates.upper)
            || !(rates.lower..=rates.upper).contains(&rates.mean)
        {
            return Err(InvalidRate);
        }
        if !(0.0..=1.0).contains(&risk_aversion) {
            return Err(InvalidConfig);
        }
        let at_mean = self.optimize(rates.mean)?;
        let at_lower = self.optimize(rates.lower)?;
        let (lo, hi) = (rates.lower, rates.upper);
        let high_probability = if hi == lo {
            0.0
        } else {
            (rates.mean - lo) / (hi - lo)
        };
        let high_weight = (1.0 - risk_aversion) * high_probability;
        let low = self.window(lo);
        let high = self.window(hi);
        let q = self.remaining_tokens as f64;
        let share = q / (q + self.full_cap_tokens as f64).max(1.0);
        let universal_trigger_sec = (share * self.natural_reset_sec).min(self.voucher_expiry_sec);
        let (optimum, preferred) = if high_weight == 0.0 {
            (low, at_lower.trigger_sec)
        } else if high_weight == 1.0 {
            (high, at_mean.trigger_sec)
        } else {
            // The common split can differ from a computed kink by an ulp.
            let start = low.start.max(high.start);
            let end = low.end.min(high.end).max(start);
            (Window { start, end }, universal_trigger_sec)
        };
        let mix = |l: f64, h: f64, w: f64| (1.0 - w) * l + w * h;
        let risk_adjusted = self.certify(
            optimum,
            preferred,
            &[low, high],
            |t| mix(self.at(lo, t), self.at(hi, t), high_weight),
            mix(
                self.before(lo, self.natural_reset_sec),
                self.before(hi, self.natural_reset_sec),
                high_weight,
            ),
        );
        let trigger = risk_adjusted.trigger_sec;
        let worst_case_harvest_tokens = self.at(lo, trigger);
        Ok(UncertainVoucherPlan {
            at_mean,
            at_lower,
            universal_trigger_sec,
            risk_adjusted,
            expected_harvest_tokens: mix(
                worst_case_harvest_tokens,
                self.at(hi, trigger),
                high_probability,
            ),
            worst_case_harvest_tokens,
        })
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

    fn account(id: &str, kind: TierKind, tokens: u64) -> AccountTier {
        AccountTier {
            account_id: id.into(),
            kind,
            remaining_tokens: tokens,
            cost_per_million_micro_usd: 0,
            quality_score: 0.9,
            latency_p95_ms: 100,
            max_concurrency: 10,
            weight_priority: 1.0,
        }
    }

    fn task(id: &str, tokens: u64, utility: f64) -> SwarmTask {
        SwarmTask {
            task_id: id.into(),
            estimated_tokens: tokens,
            utility,
            min_quality: 0.0,
            max_latency_ms: 100,
            critical_interactive: false,
            allowed_tiers: None,
        }
    }

    const FREE: RoutingConfig = RoutingConfig {
        max_budget_micro_usd: 0,
        cost_weight: 0.0,
    };

    // Independent enumeration, using base (accounts + 1) digits to encode
    // assignments including deferral. Also solve without interactive priority
    // so the test can detect an invalid upper bound even on a negative optimum.
    fn brute_force(
        tiers: &[AccountTier],
        tasks: &[SwarmTask],
        cfg: RoutingConfig,
    ) -> (usize, f64, f64) {
        let base = tiers.len() + 1;
        let mut best = (0, 0.0);
        let mut unrestricted = 0.0_f64;
        let mut tokens = vec![0; tiers.len()];
        let mut slots = vec![0; tiers.len()];
        'plan: for mut code in 0..base.pow(tasks.len() as u32) {
            tokens.fill(0);
            slots.fill(0);
            let (mut interactive, mut utility, mut cost) = (0, 0.0, 0_u128);
            for task in tasks {
                let i = code % base;
                code /= base;
                if i == tiers.len() {
                    continue;
                }
                let tier = &tiers[i];
                tokens[i] += task.estimated_tokens;
                slots[i] += 1;
                cost +=
                    u128::from(task.estimated_tokens) * u128::from(tier.cost_per_million_micro_usd);
                if tier.quality_score < task.min_quality
                    || tier.latency_p95_ms > task.max_latency_ms
                    || task
                        .allowed_tiers
                        .as_ref()
                        .is_some_and(|k| !k.contains(&tier.kind))
                    || tokens[i] > tier.remaining_tokens
                    || slots[i] > tier.max_concurrency
                    || cost > u128::from(cfg.max_budget_micro_usd) * 1_000_000
                {
                    continue 'plan;
                }
                utility += task.utility;
                interactive += usize::from(task.critical_interactive);
            }
            let value = utility - cfg.cost_weight * cost as f64 / 1e12;
            unrestricted = unrestricted.max(value);
            if (interactive, value) > best {
                best = (interactive, value);
            }
        }
        (best.0, best.1, unrestricted)
    }

    #[test]
    fn exact_dp_and_relaxation_match_exhaustive_assignments() {
        for seed in 0..20 {
            let tiers = [
                AccountTier {
                    max_concurrency: 2,
                    quality_score: 0.6,
                    ..account("local", TierKind::LocalQwen4, 5 + seed % 4)
                },
                AccountTier {
                    cost_per_million_micro_usd: 500_000,
                    latency_p95_ms: 80,
                    ..account("plus", TierKind::OpenAiPlus, 9)
                },
                AccountTier {
                    cost_per_million_micro_usd: 1_500_000,
                    max_concurrency: 3,
                    latency_p95_ms: 40,
                    quality_score: 1.0,
                    ..account("api", TierKind::HostedApi, 13)
                },
            ];
            let tasks: Vec<_> = (0..4 + seed % 5)
                .map(|i| {
                    let k = 17 * i + 13 * seed;
                    SwarmTask {
                        critical_interactive: k % 3 == 0,
                        min_quality: if k % 4 == 0 { 0.95 } else { 0.5 },
                        max_latency_ms: if k % 5 == 0 { 80 } else { 100 },
                        allowed_tiers: (k % 7 == 0).then(|| vec![TierKind::OpenAiPlus]),
                        ..task(&i.to_string(), k % 6 + 1, (k % 11) as f64 - 2.0)
                    }
                })
                .collect();
            let config = RoutingConfig {
                max_budget_micro_usd: 2 + seed % 13,
                cost_weight: 500_000.0,
            };
            let (count, value, unrestricted) = brute_force(&tiers, &tasks, config);
            let plan = route_tasks(&tiers, &tasks, config).unwrap();
            let c = plan.certificate;
            assert_eq!(plan.interactive_served, count);
            close(c.integer_objective, value);
            assert!(c.lp_upper_bound >= unrestricted - 1e-12);
            assert!(c.gap >= 0.0);
            close(c.gap, c.lp_upper_bound - value);
            assert_eq!(c.is_provably_optimal, c.gap == 0.0);
            assert_eq!(plan, route_tasks(&tiers, &tasks, config).unwrap());
        }
    }

    #[test]
    fn global_assignment_preserves_the_only_high_quality_slot() {
        let tiers = [
            AccountTier {
                quality_score: 1.0,
                weight_priority: 5.0,
                ..account("a", TierKind::OpenAiPro, 10)
            },
            account("b", TierKind::OpenAiPro, 10),
        ];
        let tasks = [
            task("flex", 10, 4.0),
            SwarmTask {
                min_quality: 1.0,
                ..task("hard", 10, 2.0)
            },
        ];
        let plan = route_tasks(&tiers, &tasks, FREE).unwrap();
        assert_eq!(plan.allocations[0].assigned_tasks, ["hard"]);
        assert_eq!(plan.allocations[1].assigned_tasks, ["flex"]);
        assert_eq!(plan.certificate.integer_objective, 6.0);
        assert!(plan.certificate.is_provably_optimal);

        // Once contention disappears even a large wave has a separable
        // optimum. Enumerating its resource vectors would exhaust the DP.
        let mut roomy = tiers;
        roomy[0].remaining_tokens = 1_000_000;
        roomy[0].max_concurrency = 2_000;
        let wave: Vec<_> = (0..2_000)
            .map(|i| task(&i.to_string(), i % 13 + 1, 1.0))
            .collect();
        let large = route_tasks(&roomy, &wave, FREE).unwrap();
        assert_eq!(large.allocations[0].assigned_tasks.len(), 2_000);
        assert_eq!(large.certificate.lp_upper_bound, 2_000.0);
        assert!(large.certificate.is_provably_optimal);
    }

    #[test]
    fn tier_allowlist_quality_and_latency_filters_include_equality() {
        use DeferralReason::*;
        let kind = TierKind::Custom("edge".into());
        let tiers = [account("e", kind.clone(), 20)];
        let tasks = [
            SwarmTask {
                allowed_tiers: Some(vec![]),
                ..task("empty", 1, 1.0)
            },
            SwarmTask {
                allowed_tiers: Some(vec![TierKind::HostedApi]),
                ..task("wrong", 1, 1.0)
            },
            SwarmTask {
                min_quality: 0.91,
                ..task("quality", 1, 1.0)
            },
            SwarmTask {
                max_latency_ms: 99,
                ..task("slow", 1, 1.0)
            },
            SwarmTask {
                min_quality: 0.9,
                allowed_tiers: Some(vec![kind]),
                ..task("ok", 1, 1.0)
            },
        ];
        let plan = route_tasks(&tiers, &tasks, FREE).unwrap();
        assert_eq!(plan.allocations[0].assigned_tasks, ["ok"]);
        assert_eq!(
            plan.deferred.iter().map(|d| d.reason).collect::<Vec<_>>(),
            [NoAllowedTier, NoAllowedTier, QualityFloor, LatencyCeiling]
        );
    }

    #[test]
    fn slot_and_token_limits_are_independent() {
        let tiers = [AccountTier {
            max_concurrency: 1,
            ..account("a", TierKind::LocalQwen4, 10)
        }];
        let tasks = [
            task("wins", 8, 10.0),
            task("slots", 2, 1.0),
            task("quota", 3, 1.0),
        ];
        let plan = route_tasks(&tiers, &tasks, FREE).unwrap();
        assert_eq!(plan.allocations[0].tokens_used, 8);
        assert_eq!(plan.allocations[0].utilization_pct, 80.0);
        assert_eq!(plan.deferred[0].reason, DeferralReason::ConcurrencyLimit);
        assert_eq!(plan.deferred[1].reason, DeferralReason::TokenCapacity);
        assert_eq!(plan.certificate.lp_upper_bound, 10.0);
    }

    #[test]
    fn interactive_cardinality_precedes_any_utility_even_when_infeasible() {
        let tiers = [account("a", TierKind::OpenAiPro, 10)];
        let mut tasks = [
            task("batch", 10, 1e9),
            task("big", 10, 1e6),
            task("one", 4, -2.0),
            task("two", 6, -5.0),
        ];
        for task in &mut tasks[1..] {
            task.critical_interactive = true;
        }
        let plan = route_tasks(&tiers, &tasks, FREE).unwrap();
        assert_eq!(plan.allocations[0].assigned_tasks, ["one", "two"]);
        assert_eq!(plan.interactive_served, 2);
        assert_eq!(plan.certificate.integer_objective, -7.0);
        assert_eq!(plan.deferred[1].task_id, "big");
        assert_eq!(plan.deferred[1].reason, DeferralReason::TokenCapacity);
    }

    #[test]
    fn fractional_micro_usd_accumulate_before_hard_budget_check() {
        let tiers = [AccountTier {
            cost_per_million_micro_usd: 333_333,
            ..account("a", TierKind::HostedApi, 20)
        }];
        let tasks = [
            task("one", 1, 3.0),
            task("two", 2, 4.0),
            task("three", 1, 1.0),
        ];
        let plan = route_tasks(
            &tiers,
            &tasks,
            RoutingConfig {
                max_budget_micro_usd: 1,
                cost_weight: 0.0,
            },
        )
        .unwrap();
        assert_eq!(
            plan.total_spent,
            Spend {
                micro_usd: 0,
                micro_usd_rem: 999_999
            }
        );
        assert_eq!(plan.allocations[0].spent, plan.total_spent);
        assert_eq!(plan.deferred[0].reason, DeferralReason::Budget);
        close(plan.certificate.lp_upper_bound, 7.0 + 1.0 / 333_333.0);
    }

    #[test]
    fn fractional_token_relaxation_has_known_nonzero_gap() {
        let tiers = [account("a", TierKind::OpenAiPlus, 9)];
        let tasks = [task("a", 6, 12.0), task("b", 6, 6.0), task("free", 0, 1.0)];
        let c = route_tasks(&tiers, &tasks, FREE).unwrap().certificate;
        assert_eq!(c.integer_objective, 13.0);
        assert_eq!(c.lp_upper_bound, 16.0);
        assert_eq!(c.gap, 3.0);
        assert!(!c.is_provably_optimal);
    }

    #[test]
    fn dollar_cost_penalty_dominates_priority_and_can_defer() {
        let mut tiers = [
            AccountTier {
                cost_per_million_micro_usd: 2_000_000,
                weight_priority: 20.0,
                ..account("a", TierKind::HostedApi, 2_000_000)
            },
            AccountTier {
                cost_per_million_micro_usd: 1_000_000,
                ..account("b", TierKind::HostedApi, 2_000_000)
            },
        ];
        let cfg = RoutingConfig {
            max_budget_micro_usd: 5_000_000,
            cost_weight: 2.0,
        };
        let tasks = [task("good", 1_000_000, 3.0), task("bad", 1_000_000, 1.0)];
        let plan = route_tasks(&tiers, &tasks, cfg).unwrap();
        assert_eq!(plan.allocations[1].assigned_tasks, ["good"]);
        assert_eq!(plan.deferred[0].reason, DeferralReason::LowerUtility);
        assert_eq!(plan.certificate.integer_objective, 1.0);
        assert_eq!(plan.total_spent.micro_usd, 1_000_000);
        tiers[0].cost_per_million_micro_usd = 1_000_000;
        let tied = route_tasks(&tiers, &tasks, cfg).unwrap();
        assert_eq!(tied.allocations[0].assigned_tasks, ["good"]);
    }

    #[test]
    fn largest_integer_prices_cannot_wrap_budget_or_quota() {
        let mut tiers = [AccountTier {
            cost_per_million_micro_usd: u64::MAX,
            ..account("a", TierKind::HostedApi, u64::MAX)
        }];
        let cfg = RoutingConfig {
            max_budget_micro_usd: u64::MAX,
            cost_weight: 0.0,
        };
        let tasks = [task("huge", u64::MAX, 10.0), task("small", 1, 1.0)];
        assert_eq!(
            route_tasks(&tiers, &tasks, cfg).unwrap().deferred[0].reason,
            DeferralReason::Budget
        );
        tiers[0].cost_per_million_micro_usd = 1_000_000;
        let plan = route_tasks(&tiers, &tasks, cfg).unwrap();
        assert_eq!(plan.total_spent.micro_usd, u64::MAX);
        assert_eq!(plan.deferred[0].reason, DeferralReason::TokenCapacity);
    }

    #[test]
    fn empty_inputs_and_duplicate_ids() {
        let tiers = [account("a", TierKind::OpenAiPlus, 0)];
        let empty = route_tasks(&tiers, &[], FREE).unwrap();
        assert!(empty.certificate.is_provably_optimal);
        assert_eq!(empty.allocations[0].utilization_pct, 0.0);
        let tasks = [task("x", 1, 2.0), task("x", 2, 3.0)];
        assert_eq!(route_tasks(&tiers, &tasks, FREE), Err(DuplicateId));
        assert_eq!(
            route_tasks(&[], &tasks[..1], FREE).unwrap().deferred[0].reason,
            DeferralReason::NoAllowedTier
        );
        assert_eq!(
            route_tasks(&tiers, &[task(" ", 0, 0.0)], FREE),
            Err(InvalidId)
        );
    }

    #[test]
    fn router_rejects_nonfinite_inputs_and_bad_quality() {
        let mut tiers = [account("a", TierKind::OpenAiPro, 10)];
        assert_eq!(
            route_tasks(&tiers, &[task("a", 2, f64::NAN)], FREE),
            Err(InvalidTask)
        );
        assert_eq!(
            route_tasks(
                &tiers,
                &[],
                RoutingConfig {
                    cost_weight: f64::INFINITY,
                    ..FREE
                }
            ),
            Err(InvalidConfig)
        );
        tiers[0].quality_score = 1.01;
        assert_eq!(route_tasks(&tiers, &[], FREE), Err(InvalidTier));
        tiers[0].quality_score = f64::NAN;
        assert_eq!(route_tasks(&tiers, &[], FREE), Err(InvalidTier));
    }

    fn governor() -> GovernorInput {
        GovernorInput {
            remaining_tokens: 4_500,
            reserved_interactive_tokens: 500,
            reserved_interactive_slots: 2,
            seconds_to_reset: 100.0,
            active_workers: 1,
            profile: WorkerProfile {
                mean_tokens_per_sec: 10.0,
                std_tokens_per_sec: 0.0,
                avg_task_duration_sec: 0.0,
            },
            min_workers: 1,
            max_workers: 12,
            max_overshoot_prob: 0.05,
        }
    }

    #[test]
    fn exact_deadline_and_live_scale_hold_throttle_transitions() {
        for (active_workers, directive) in [
            (1, Directive::ScaleUp),
            (4, Directive::Hold),
            (9, Directive::Throttle),
        ] {
            let plan = govern_swarm(GovernorInput {
                active_workers,
                ..governor()
            })
            .unwrap();
            assert_eq!(plan.directive, directive);
            assert_eq!(plan.target_workers, 4);
            assert_eq!(plan.expected_depletion_eta_sec, 100.0);
            assert_eq!(plan.expected_burn_tokens, 4000.0);
            assert_eq!(plan.expected_leftover_tokens, 0.0);
            assert_eq!(plan.overshoot_probability, 0.0);
            assert_eq!(plan.interactive_safety_margin_tokens, 0.0);
        }
    }

    #[test]
    fn drain_buffer_changes_target_then_stops_new_work() {
        let mut input = governor();
        input.profile.avg_task_duration_sec = 10.0;
        let plan = govern_swarm(input).unwrap();
        assert_eq!(plan.target_workers, 3);
        assert_eq!(plan.drain_buffer_tokens, 300.0);
        assert_eq!(plan.interactive_safety_margin_tokens, 700.0);
        assert_eq!(plan.expected_leftover_tokens, 1000.0);
        for t in [10.0, 3.0, 0.0] {
            input.seconds_to_reset = t;
            let plan = govern_swarm(input).unwrap();
            assert_eq!(plan.directive, Directive::DrainForReset);
            assert_eq!(plan.target_workers, 0);
        }
    }

    #[test]
    fn interactive_reservations_override_running_minimum() {
        for remaining_tokens in [0, 1, 499, 500] {
            let plan = govern_swarm(GovernorInput {
                remaining_tokens,
                min_workers: 4,
                ..governor()
            })
            .unwrap();
            assert_eq!(plan.swarm_quota_tokens, 0);
            assert_eq!(plan.expected_depletion_eta_sec, 0.0);
            assert_eq!(plan.target_workers, 0);
            assert_eq!(plan.directive, Directive::ReserveProtected);
        }
        for reserved_interactive_slots in [12, 13, u32::MAX] {
            let plan = govern_swarm(GovernorInput {
                reserved_interactive_slots,
                ..governor()
            })
            .unwrap();
            assert_eq!(plan.swarm_slots, 0);
            assert_eq!(plan.target_workers, 0);
            assert_eq!(plan.directive, Directive::ReserveProtected);
        }
    }

    #[test]
    fn cap_slots_and_reject_unsafe_minimum() {
        let mut input = GovernorInput {
            min_workers: 3,
            max_workers: 5,
            ..governor()
        };
        let plan = govern_swarm(input).unwrap();
        assert_eq!(plan.target_workers, 3);
        assert_eq!(plan.swarm_slots, 3);
        input.remaining_tokens = 3499;
        let stopped = govern_swarm(input).unwrap();
        assert_eq!(stopped.target_workers, 0);
        assert_eq!(stopped.directive, Directive::ReserveProtected);
        input.min_workers = 2;
        assert_eq!(govern_swarm(input).unwrap().target_workers, 2);
    }

    #[test]
    fn gaussian_target_is_maximal_including_drain_tail() {
        let mut input = governor();
        input.profile.std_tokens_per_sec = 20.0;
        input.profile.avg_task_duration_sec = 5.0;
        input.remaining_tokens = 5200;
        let plan = govern_swarm(input).unwrap();
        close(plan.z_alpha, 1.644_853_626_951_472_2);
        assert_eq!(plan.target_workers, 3);
        close(plan.burn_std_tokens, 200.0 * 3.0_f64.sqrt());
        assert!(plan.overshoot_probability < plan.overshoot_with_drain_probability);
        assert!(plan.overshoot_with_drain_probability <= 0.05);
        // Four workers leave 500 tokens above the drain, z = 500/400.
        close(normal_tail(1.25), 0.105_649_773_666_855_35);
        assert!(normal_tail(1.25) > input.max_overshoot_prob);
        assert!(plan.interactive_safety_margin_tokens >= 0.0);
    }

    #[test]
    fn risk_sweep_matches_linear_search_with_known_normal_quantiles() {
        let mut input = governor();
        input.profile.std_tokens_per_sec = 11.0;
        for (p, z) in [
            (0.5, 0.0),
            (0.025, 1.959_963_984_540_054),
            (0.001, 3.090_232_306_167_813),
            (1e-12, 7.034_483_825_301_131),
        ] {
            input.max_overshoot_prob = p;
            for quota in (0..12_000).step_by(173) {
                input.remaining_tokens = 500 + quota;
                let plan = govern_swarm(input).unwrap();
                close(plan.z_alpha, z);
                let expected = (0..=10_u32)
                    .rev()
                    .find(|&w| {
                        let w = f64::from(w);
                        1000.0 * w + z * 110.0 * w.sqrt() <= quota as f64
                    })
                    .unwrap();
                assert_eq!(plan.target_workers, expected);
                assert!(plan.overshoot_probability <= p);
            }
        }
        input.max_overshoot_prob = 0.0;
        assert_eq!(govern_swarm(input).unwrap().target_workers, 0);
        input.profile.std_tokens_per_sec = 0.0;
        assert_eq!(govern_swarm(input).unwrap().target_workers, 10);
    }

    #[test]
    fn expected_waste_integrates_clipped_gaussian_demand() {
        let mut input = governor();
        input.max_overshoot_prob = 0.5;
        input.profile.std_tokens_per_sec = 10.0;
        let plan = govern_swarm(input).unwrap();
        close(plan.overshoot_probability, 0.5);
        close(plan.expected_leftover_tokens, 200.0 / (2.0 * PI).sqrt());
        // Symmetry at half quota even when both tails are substantial.
        close(leftover(100.0, 50.0, 200.0), 50.0);
        close(leftover(100.0, 20.0, 1e30), 50.0);
        input.max_overshoot_prob = 0.975;
        let relaxed = govern_swarm(input).unwrap();
        close(relaxed.z_alpha, -1.959_963_984_540_054);
        assert_eq!(relaxed.target_workers, 4);
    }

    #[test]
    fn zero_drift_never_predicts_depletion() {
        let mut input = governor();
        input.profile.mean_tokens_per_sec = 0.0;
        let plan = govern_swarm(input).unwrap();
        assert_eq!(plan.target_workers, input.min_workers);
        assert_eq!(plan.expected_depletion_eta_sec, f64::INFINITY);
        assert_eq!(plan.expected_leftover_tokens, 4000.0);
        input.min_workers = 0;
        assert_eq!(govern_swarm(input).unwrap().target_workers, 0);
    }

    #[test]
    fn large_quota_never_rounds_up_into_protected_tokens() {
        let mut input = governor();
        input.remaining_tokens = u64::MAX;
        input.reserved_interactive_tokens = 1;
        input.seconds_to_reset = 1.0;
        input.profile.mean_tokens_per_sec = 2.0_f64.powi(64);
        input.max_workers = u32::MAX;
        let plan = govern_swarm(input).unwrap();
        assert_eq!(plan.swarm_quota_tokens, u64::MAX - 1);
        assert_eq!(plan.target_workers, 0);
        input.profile.mean_tokens_per_sec = 1.0;
        assert_eq!(govern_swarm(input).unwrap().target_workers, u32::MAX - 2);
    }

    #[test]
    fn governor_rejects_bad_profiles_limits_and_probabilities() {
        let mut input = governor();
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            assert_eq!(
                govern_swarm(GovernorInput {
                    max_overshoot_prob: bad,
                    ..input
                }),
                Err(InvalidConfig)
            );
        }
        input.min_workers = 13;
        assert_eq!(govern_swarm(input), Err(InvalidConfig));
        input = governor();
        input.profile.std_tokens_per_sec = -1.0;
        assert_eq!(govern_swarm(input), Err(InvalidConfig));
        input.profile.std_tokens_per_sec = f64::NAN;
        assert_eq!(govern_swarm(input), Err(InvalidConfig));
        assert_eq!(
            govern_swarm(GovernorInput {
                seconds_to_reset: f64::INFINITY,
                ..governor()
            }),
            Err(InvalidConfig)
        );
    }

    #[test]
    fn student_and_normal_critical_values_at_95_percent() {
        for (df, reference) in [
            (1.0, 12.706_204_736_174_7),
            (5.0, 2.570_581_835_636_3),
            (10.0, 2.228_138_851_986_3),
            (30.0, 2.042_272_456_301_2),
            (f64::INFINITY, 1.959_963_984_540_054),
        ] {
            close(student_t_critical(df, 0.95).unwrap(), reference);
        }
    }

    #[test]
    fn beta_inversion_matches_closed_forms_on_both_branches() {
        for c in [0.01, 0.2, 0.5, 0.8, 0.99, 0.999_99] {
            close(student_t_critical(1.0, c).unwrap(), (PI * c / 2.0).tan());
            close(
                student_t_critical(2.0, c).unwrap(),
                c * (2.0 / (1.0 - c * c)).sqrt(),
            );
        }
        let large = student_t_critical(100_000.0, 0.99).unwrap();
        let adjacent = student_t_critical(99_999.0, 0.99).unwrap();
        assert!(adjacent > large && adjacent - large < 1e-8);
        assert!(large > student_t_critical(f64::INFINITY, 0.99).unwrap());
    }

    #[test]
    fn unbiased_statistics_propagate_to_cumulative_burn_and_inverted_eta() {
        let c = burn_confidence(&[8., 9., 10., 11., 12.], 0.95, 120.0, 500).unwrap();
        assert_eq!(c.sample_mean, 10.0);
        assert_eq!(c.sample_variance, 2.5);
        let radius = 2.776_445_105_197_8 * 0.5_f64.sqrt();
        let t = c.student_t;
        close(t.burn_lower, 10.0 - radius);
        close(t.burn_upper, 10.0 + radius);
        close(t.cumulative_lower_tokens, t.burn_lower * 120.0);
        close(t.cumulative_upper_tokens, t.burn_upper * 120.0);
        close(t.eta_lower_sec, 500.0 / t.burn_upper);
        close(t.eta_upper_sec, 500.0 / t.burn_lower);
        assert!(t.eta_lower_sec < 50.0 && t.eta_upper_sec > 50.0);
        assert!(c.normal.burn_upper < t.burn_upper);
        assert!(c.chebyshev.burn_upper > t.burn_upper);
        close(c.chebyshev.burn_upper, 10.0 + 20.0_f64.sqrt());
    }

    #[test]
    fn intervals_shrink_with_sample_size_and_widen_with_confidence() {
        let width = |reps, confidence| {
            let samples = [90., 110.].repeat(reps);
            let c = burn_confidence(&samples, confidence, 10.0, 1000)
                .unwrap()
                .student_t;
            c.burn_upper - c.burn_lower
        };
        assert!(width(3, 0.95) > width(30, 0.95));
        assert!(width(30, 0.95) > width(300, 0.95));
        assert!(width(10, 0.9) < width(10, 0.95));
        assert!(width(10, 0.95) < width(10, 0.99));
    }

    #[test]
    fn zero_burn_and_zero_remaining_have_distinct_eta_limits() {
        let zero = burn_confidence(&[0.0; 8], 0.95, 60.0, 20)
            .unwrap()
            .student_t;
        assert_eq!((zero.burn_lower, zero.burn_upper), (0.0, 0.0));
        assert_eq!(
            (zero.eta_lower_sec, zero.eta_upper_sec),
            (f64::INFINITY, f64::INFINITY)
        );
        let empty = burn_confidence(&[0., 0.], 0.95, 0.0, 0).unwrap();
        assert_eq!(empty.student_t.eta_upper_sec, 0.0);
        assert_eq!(empty.chebyshev.cumulative_upper_tokens, 0.0);
        let wide = burn_confidence(&[0., 5.], 0.95, 1.0, 2).unwrap();
        assert_eq!(wide.student_t.burn_lower, 0.0);
        assert!(wide.student_t.eta_lower_sec.is_finite());
        assert_eq!(wide.student_t.eta_upper_sec, f64::INFINITY);
        assert_eq!(wide.chebyshev.burn_upper, f64::INFINITY);
    }

    #[test]
    fn sample_and_confidence_validation() {
        for samples in [&[][..], &[1.0][..]] {
            assert_eq!(
                burn_confidence(samples, 0.95, 1.0, 1),
                Err(InsufficientHistory)
            );
        }
        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            assert_eq!(
                burn_confidence(&[1., bad], 0.95, 60.0, 100),
                Err(InvalidRate)
            );
            assert_eq!(
                burn_confidence(&[1., 2.], 0.95, bad, 100),
                Err(InvalidConfig)
            );
        }
        for bad in [f64::NAN, f64::INFINITY, 0.0, 1.0, -0.5] {
            assert_eq!(student_t_critical(2.0, bad), Err(InvalidConfidence));
        }
        for df in [f64::NAN, f64::NEG_INFINITY, 0.0, 0.99] {
            assert_eq!(student_t_critical(df, 0.95), Err(InvalidConfidence));
        }
    }

    #[test]
    fn welford_preserves_variance_under_large_offsets_and_rejects_overflow() {
        let shifted = [1., 2., 3., 4.].map(|x| x + 1e12);
        let c = burn_confidence(&shifted, 0.95, 1.0, 1).unwrap();
        close(c.sample_variance, 5.0 / 3.0);
        assert_eq!(
            burn_confidence(&[0., f64::MAX], 0.95, 1.0, 1),
            Err(Overflow)
        );
        assert_eq!(burn_confidence(&[2., 2.], 0.95, f64::MAX, 1), Err(Overflow));
    }

    fn voucher() -> ResetVoucher {
        ResetVoucher {
            remaining_tokens: 400,
            full_cap_tokens: 1000,
            voucher_expiry_sec: 60.0,
            natural_reset_sec: 200.0,
            value_per_million_micro_usd: 2_500_000,
        }
    }

    #[test]
    fn fast_burn_harvests_both_balances_at_depletion() {
        let v = voucher();
        let proof = v.optimize(10.0).unwrap();
        assert_eq!((proof.t_opt_min_sec, proof.t_opt_max_sec), (40.0, 60.0));
        assert_eq!(proof.trigger_sec, 40.0);
        assert_eq!(proof.harvest_tokens, 1400.0);
        assert_eq!(v.harvest(10.0, 39.0).unwrap(), 1390.0);
        assert_eq!(v.harvest(10.0, 50.0).unwrap(), 1400.0);
        assert!(proof.dominance_verified);
    }

    #[test]
    fn slow_burn_waits_until_expiry_even_when_an_earlier_trigger_ties() {
        let mut v = voucher();
        v.natural_reset_sec = 300.0;
        let unique = v.optimize(5.0).unwrap();
        assert_eq!((unique.t_opt_min_sec, unique.t_opt_max_sec), (60.0, 60.0));
        assert_eq!(unique.trigger_sec, 60.0);
        assert_eq!(unique.harvest_tokens, 1300.0);
        assert!(unique.dominance_verified);
        let plateau = voucher().optimize(5.0).unwrap();
        assert_eq!(plateau.t_opt_min_sec, 0.0);
        assert_eq!(plateau.trigger_sec, 60.0);
        assert_eq!(plateau.harvest_tokens, 1000.0);
    }

    #[test]
    fn late_cycle_moves_to_the_early_edge_of_demand_plateau() {
        let v = ResetVoucher {
            natural_reset_sec: 120.0,
            ..voucher()
        };
        let proof = v.optimize(10.0).unwrap();
        assert_eq!((proof.t_opt_min_sec, proof.t_opt_max_sec), (20.0, 40.0));
        assert_eq!(proof.trigger_sec, 20.0);
        assert_eq!(proof.harvest_tokens, 1200.0);
        assert_eq!(v.harvest(10.0, 19.0).unwrap(), 1190.0);
        assert_eq!(v.harvest(10.0, 40.0).unwrap(), 1200.0);
        assert_eq!(v.harvest(10.0, 41.0).unwrap(), 1190.0);
        let earlier = ResetVoucher {
            natural_reset_sec: 80.0,
            ..v
        }
        .optimize(10.0)
        .unwrap();
        assert_eq!(earlier.trigger_sec, 0.0);
        assert_eq!(earlier.harvest_tokens, 800.0);
    }

    #[test]
    fn arbitrage_gains_against_all_three_baselines_include_micro_usd() {
        let proof = voucher().optimize(10.0).unwrap();
        assert_eq!(
            proof.vs_immediate,
            ArbitrageGain {
                baseline_tokens: 1000.,
                extra_tokens: 400.,
                extra_micro_usd: 1000.
            }
        );
        assert_eq!(
            proof.vs_midpoint,
            ArbitrageGain {
                baseline_tokens: 1300.,
                extra_tokens: 100.,
                extra_micro_usd: 250.
            }
        );
        assert_eq!(
            proof.vs_no_voucher,
            ArbitrageGain {
                baseline_tokens: 400.,
                extra_tokens: 1000.,
                extra_micro_usd: 2500.
            }
        );
        assert_eq!(proof.candidates_checked, 4099);
        assert_eq!(proof.max_violation_tokens, 0.0);
    }

    #[test]
    fn dense_independent_grid_and_off_grid_kinks_certify_dominance() {
        for rate in [0.01, 1.7, 5.65, 7.0, 7.127, 13.123, 1234.5] {
            for expiry in [0.0, 17.123, 58.2, 199.9, 200.0] {
                let v = ResetVoucher {
                    voucher_expiry_sec: expiry,
                    ..voucher()
                };
                let proof = v.optimize(rate).unwrap();
                assert!(proof.dominance_verified);
                assert!(
                    proof.t_opt_min_sec <= proof.trigger_sec
                        && proof.trigger_sec <= proof.t_opt_max_sec
                );
                let formula = |t: f64| (rate * t).min(400.0) + (rate * (200.0 - t)).min(1000.0);
                let candidates = (0..=10_000)
                    .map(|i| expiry * f64::from(i) / 10_000.0)
                    .chain([0.0, 400.0 / rate, 200.0 - 1000.0 / rate, expiry]);
                for t in candidates.filter(|t| (0.0..=expiry).contains(t)) {
                    assert!(formula(t) <= proof.harvest_tokens + 1e-10);
                }
                close(formula(proof.t_opt_min_sec), proof.harvest_tokens);
                close(formula(proof.t_opt_max_sec), proof.harvest_tokens);
            }
        }
        let unique = voucher().optimize(7.0).unwrap();
        close(unique.t_opt_min_sec, 400.0 / 7.0);
        close(unique.t_opt_max_sec, 400.0 / 7.0);
    }

    #[test]
    fn zero_burn_empty_account_and_expiring_now() {
        let zero = voucher().optimize(0.0).unwrap();
        assert_eq!((zero.t_opt_min_sec, zero.t_opt_max_sec), (0.0, 60.0));
        assert_eq!(zero.harvest_tokens, 0.0);
        assert_eq!(zero.vs_no_voucher.extra_tokens, 0.0);
        let empty = ResetVoucher {
            remaining_tokens: 0,
            ..voucher()
        }
        .optimize(20.0)
        .unwrap();
        assert_eq!(empty.trigger_sec, 0.0);
        assert_eq!(empty.vs_no_voucher.extra_tokens, 1000.0);
        let now = ResetVoucher {
            voucher_expiry_sec: 0.0,
            ..voucher()
        }
        .optimize(20.0)
        .unwrap();
        assert_eq!(now.trigger_sec, 0.0);
        assert_eq!(now.harvest_tokens, 1000.0);
        let exhausted = ResetVoucher {
            remaining_tokens: 0,
            full_cap_tokens: 0,
            ..voucher()
        }
        .optimize(1.0)
        .unwrap();
        assert_eq!(
            (exhausted.t_opt_min_sec, exhausted.t_opt_max_sec),
            (0.0, 60.0)
        );
        assert_eq!(exhausted.harvest_tokens, 0.0);
    }

    #[test]
    fn uncertain_rate_exact_lower_expectation_and_conservative_timing() {
        let v = voucher();
        let rates = BurnRange {
            lower: 5.0,
            mean: 10.0,
            upper: 15.0,
        };
        let plan = v.optimize_uncertain(rates, 0.25).unwrap();
        assert_eq!(plan.at_mean.trigger_sec, 40.0);
        assert_eq!(plan.at_lower.trigger_sec, 60.0);
        assert_eq!(plan.expected_harvest_tokens, 1200.0);
        assert_eq!(plan.worst_case_harvest_tokens, 1000.0);
        assert_eq!(plan.risk_adjusted.harvest_tokens, 1150.0);
        assert_eq!(plan.risk_adjusted.vs_immediate.extra_tokens, 150.0);
        assert_eq!(plan.risk_adjusted.vs_no_voucher.extra_tokens, 750.0);
        assert!(plan.risk_adjusted.dominance_verified);
        close(plan.risk_adjusted.t_opt_min_sec, 400.0 / 15.0);
        assert_eq!(plan.risk_adjusted.t_opt_max_sec, 60.0);
        for i in 0..=1000 {
            let time = f64::from(i) * 0.06;
            let objective =
                0.625 * v.harvest(5.0, time).unwrap() + 0.375 * v.harvest(15.0, time).unwrap();
            assert!(objective <= plan.risk_adjusted.harvest_tokens + 1e-10);
        }
        let conservative = v.optimize_uncertain(rates, 1.0).unwrap();
        assert_eq!(
            conservative.risk_adjusted.trigger_sec,
            conservative.at_lower.trigger_sec
        );
        assert_eq!(conservative.risk_adjusted.harvest_tokens, 1000.0);
    }

    #[test]
    fn proportional_trigger_is_simultaneously_optimal_for_every_constant_rate() {
        let rates = BurnRange {
            lower: 0.0,
            mean: 7.0,
            upper: 20.0,
        };
        for expiry in [10.0, 60.0, 120.0, 200.0] {
            let v = ResetVoucher {
                voucher_expiry_sec: expiry,
                ..voucher()
            };
            let plan = v.optimize_uncertain(rates, 0.2).unwrap();
            let split = plan.universal_trigger_sec;
            close(split, (200.0_f64 * 400.0 / 1400.0).min(expiry));
            for i in 0..=200 {
                let rate = f64::from(i) / 10.0;
                let bound = (200.0 * rate).min(1400.0).min(1000.0 + expiry * rate);
                close(v.harvest(rate, split).unwrap(), bound);
            }
        }
    }

    #[test]
    fn degenerate_rate_range_reduces_to_deterministic_proof() {
        let v = voucher();
        for r in [0.0, 4.0, 7.0, 10.0] {
            let plan = v
                .optimize_uncertain(
                    BurnRange {
                        lower: r,
                        mean: r,
                        upper: r,
                    },
                    0.5,
                )
                .unwrap();
            let deterministic = v.optimize(r).unwrap();
            assert_eq!(plan.at_mean, deterministic);
            assert_eq!(plan.risk_adjusted.trigger_sec, deterministic.trigger_sec);
            assert_eq!(
                plan.risk_adjusted.harvest_tokens,
                deterministic.harvest_tokens
            );
            assert_eq!(plan.worst_case_harvest_tokens, plan.expected_harvest_tokens);
            assert!(plan.risk_adjusted.dominance_verified);
        }
    }

    #[test]
    fn voucher_rejects_bad_times_caps_rates_and_risk() {
        let v = voucher();
        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            assert_eq!(v.optimize(bad), Err(InvalidRate));
            assert_eq!(v.harvest(1.0, bad), Err(InvalidVoucher));
            assert_eq!(
                ResetVoucher {
                    natural_reset_sec: bad,
                    ..v
                }
                .optimize(1.0),
                Err(InvalidVoucher)
            );
        }
        assert_eq!(v.harvest(1.0, 60.1), Err(InvalidVoucher));
        assert_eq!(
            ResetVoucher {
                remaining_tokens: 1001,
                ..v
            }
            .optimize(1.0),
            Err(InvalidVoucher)
        );
        assert_eq!(
            ResetVoucher {
                voucher_expiry_sec: 201.0,
                ..v
            }
            .optimize(1.0),
            Err(InvalidVoucher)
        );
        let rates = BurnRange {
            lower: 1.0,
            mean: 2.0,
            upper: 3.0,
        };
        assert_eq!(
            v.optimize_uncertain(
                BurnRange {
                    mean: f64::NAN,
                    ..rates
                },
                0.0
            ),
            Err(InvalidRate)
        );
        assert_eq!(
            v.optimize_uncertain(
                BurnRange {
                    upper: 1.5,
                    ..rates
                },
                0.0
            ),
            Err(InvalidRate)
        );
        assert_eq!(v.optimize_uncertain(rates, 1.1), Err(InvalidConfig));
    }
}
