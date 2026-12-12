//! Exact request pricing, rolling admission and lifetime invoice reconciliation.
//! All times are caller-supplied milliseconds. Unlike the continuously refilled
//! shaper in [`crate::cost_attribution`], each debit expires in one step.

use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidId,
    DuplicateId,
    InvalidTier,
    InvalidRate,
    InvalidCount,
    UnknownModel,
    InvalidWindow,
    ClockReversed,
    Overflow,
}
use Error::*;
type Result<T> = std::result::Result<T, Error>;

fn validate_id(id: &str) -> Result<()> {
    if id.trim().is_empty() {
        Err(InvalidId)
    } else {
        Ok(())
    }
}

const SCALE: i128 = 1_000_000;

/// Signed millionths of a micro-USD. The Euclidean split represents -0.25
/// micro-USD as -1 whole plus 750000 millionths, including in audit JSON.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Cost(i128);

impl Cost {
    pub fn from_micro_usd(amount: i128) -> Result<Self> {
        amount.checked_mul(SCALE).map(Self).ok_or(Overflow)
    }

    pub fn micro_usd(self) -> i128 {
        self.0.div_euclid(SCALE)
    }
    pub fn micro_usd_rem(self) -> u32 {
        self.0.rem_euclid(SCALE) as u32
    }

    pub fn checked_add(self, other: Self) -> Result<Self> {
        self.0.checked_add(other.0).map(Self).ok_or(Overflow)
    }

    fn subtract(self, other: Self) -> Result<Self> {
        self.0.checked_sub(other.0).map(Self).ok_or(Overflow)
    }

    fn json(self) -> Value {
        json!({"micro_usd": self.micro_usd().to_string(), "micro_usd_rem": self.micro_usd_rem()})
    }
}

/// Whole-request rates in micro-USD per million tokens. The first tier
/// starts at zero. Each subsequent minimum is inclusive.
#[derive(Debug, Clone, Copy)]
pub struct Tier {
    pub min_prompt_tokens: u64,
    pub prompt_rate: i128,
    pub cached_rate: i128,
    /// Full write price, including the prompt charge.
    pub cache_write_rate: i128,
    pub completion_rate: i128,
}

/// Prompt includes both reads and writes, which must be disjoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct Event<'a> {
    pub event_id: &'a str,
    pub ts_ms: u64,
    pub provider: &'a str,
    pub model: &'a str,
    pub lane: &'a str,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub completion_tokens: u64,
}

pub type ModelKey = (String, String);

#[derive(Default)]
pub struct Pricing {
    tables: BTreeMap<ModelKey, Vec<Tier>>,
}

impl Pricing {
    /// Replace prices only after validating the complete table.
    pub fn set_tiers(&mut self, provider: &str, model: &str, tiers: Vec<Tier>) -> Result<()> {
        validate_id(provider)?;
        validate_id(model)?;
        if tiers.first().map(|t| t.min_prompt_tokens) != Some(0)
            || tiers
                .windows(2)
                .any(|w| w[0].min_prompt_tokens >= w[1].min_prompt_tokens)
        {
            return Err(InvalidTier);
        }
        for t in &tiers {
            if t.cached_rate > t.prompt_rate
                || t.cached_rate < 0
                || t.cache_write_rate < 0
                || t.completion_rate < 0
            {
                return Err(InvalidRate);
            }
        }
        self.tables.insert((provider.into(), model.into()), tiers);
        Ok(())
    }

    pub fn quote(&self, event: &Event<'_>) -> Result<Cost> {
        self.quote_key(&(event.provider.into(), event.model.into()), event)
    }

    fn quote_key(&self, key: &ModelKey, event: &Event<'_>) -> Result<Cost> {
        let tiers = self.tables.get(key).ok_or(UnknownModel)?;
        let index = tiers.partition_point(|t| t.min_prompt_tokens <= event.prompt_tokens);
        let t = tiers[index - 1]; // Every table starts at zero.
        let uncached = event
            .prompt_tokens
            .checked_sub(event.cached_tokens)
            .and_then(|n| n.checked_sub(event.cache_write_tokens))
            .ok_or(InvalidCount)?;
        [
            (uncached, t.prompt_rate),
            (event.cached_tokens, t.cached_rate),
            (event.cache_write_tokens, t.cache_write_rate),
            (event.completion_tokens, t.completion_rate),
        ]
        .into_iter()
        .try_fold(Cost::default(), |sum, (count, rate)| {
            sum.checked_add(Cost(i128::from(count).checked_mul(rate).ok_or(Overflow)?))
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Headroom {
    pub tokens: u128,
    pub cost: Cost,
}

/// Exact rolling limits plus lifetime attribution. Successful IDs are retained
/// for the ledger's lifetime, even after their window debits expire.
pub struct Ledger {
    window_ms: u64,
    now: u64,
    available: Headroom,
    debits: VecDeque<(u64, Headroom)>,
    seen: BTreeSet<String>,
    lanes: BTreeMap<String, Cost>,
    models: BTreeMap<ModelKey, Cost>,
    total: Cost,
}

impl Ledger {
    pub fn new(window_ms: u64, token_limit: u128, limit_micro_usd: i128) -> Result<Self> {
        if window_ms == 0 {
            return Err(InvalidWindow);
        }
        if limit_micro_usd < 0 {
            return Err(InvalidCount);
        }
        Ok(Self {
            window_ms,
            now: 0,
            available: Headroom {
                tokens: token_limit,
                cost: Cost::from_micro_usd(limit_micro_usd)?,
            },
            debits: VecDeque::new(),
            seen: BTreeSet::new(),
            lanes: BTreeMap::new(),
            models: BTreeMap::new(),
            total: Cost::default(),
        })
    }

    pub fn by_lane(&self) -> &BTreeMap<String, Cost> {
        &self.lanes
    }
    pub fn by_model(&self) -> &BTreeMap<ModelKey, Cost> {
        &self.models
    }
    pub fn total(&self) -> Cost {
        self.total
    }

    /// Advance to (now - window_ms, now]. Subtracting timestamps also works
    /// near the end of the u64 range, where adding the window could overflow.
    pub fn headroom(&mut self, now: u64) -> Result<Headroom> {
        if now < self.now {
            return Err(ClockReversed);
        }
        while let Some(&(ts, debit)) = self.debits.front() {
            if now - ts < self.window_ms {
                break;
            }
            self.available = Headroom {
                tokens: self
                    .available
                    .tokens
                    .checked_add(debit.tokens)
                    .ok_or(Overflow)?,
                cost: self.available.cost.checked_add(debit.cost)?,
            };
            self.debits.pop_front();
        }
        self.now = now;
        Ok(self.available)
    }

    /// A valid request advances the window to its timestamp. A capacity
    /// rejection returns Ok(None) and leaves the ID available for retry.
    pub fn try_admit(&mut self, prices: &Pricing, event: Event<'_>) -> Result<Option<Cost>> {
        validate_id(event.event_id)?;
        validate_id(event.lane)?;
        if self.seen.contains(event.event_id) {
            return Err(DuplicateId);
        }
        let key = (event.provider.into(), event.model.into());
        let cost = prices.quote_key(&key, &event)?;
        let tokens = u128::from(event.prompt_tokens) + u128::from(event.completion_tokens);
        let available = self.headroom(event.ts_ms)?;
        if tokens > available.tokens || cost > available.cost {
            return Ok(None);
        }

        let total = self.total.checked_add(cost)?;
        let lane = self
            .lanes
            .get(event.lane)
            .copied()
            .unwrap_or_default()
            .checked_add(cost)?;
        let model = self
            .models
            .get(&key)
            .copied()
            .unwrap_or_default()
            .checked_add(cost)?;
        self.available = Headroom {
            tokens: available.tokens.checked_sub(tokens).ok_or(Overflow)?,
            cost: available.cost.subtract(cost)?,
        };
        self.debits
            .push_back((event.ts_ms, Headroom { tokens, cost }));
        self.seen.insert(event.event_id.into());
        self.lanes.insert(event.lane.into(), lane);
        self.models.insert(key, model);
        self.total = total;
        Ok(Some(cost))
    }

    /// Reconcile the union of providers. Missing entries on either side
    /// count as zero. Tolerance is inclusive and applied before rounding.
    pub fn audit(
        &self,
        invoices: &BTreeMap<String, i128>,
        tolerance_micro_usd: i128,
    ) -> Result<Audit> {
        if tolerance_micro_usd < 0 {
            return Err(InvalidCount);
        }
        let tolerance = Cost::from_micro_usd(tolerance_micro_usd)?;
        let mut attributed = BTreeMap::<&str, Cost>::new();
        let mut billed = Cost::default();
        for (provider, &amount) in invoices {
            validate_id(provider)?;
            if amount < 0 {
                return Err(InvalidCount);
            }
            billed = billed.checked_add(Cost::from_micro_usd(amount)?)?;
            attributed.entry(provider).or_default();
        }
        for ((provider, _), &cost) in &self.models {
            let subtotal = attributed.entry(provider).or_default();
            *subtotal = subtotal.checked_add(cost)?;
        }
        let mut providers = BTreeMap::new();
        for (provider, cost) in attributed {
            let invoice = Cost::from_micro_usd(*invoices.get(provider).unwrap_or(&0))?;
            providers.insert(provider.into(), Comparison::new(invoice, cost, tolerance)?);
        }
        Ok(Audit {
            providers,
            overall: Comparison::new(billed, self.total, tolerance)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Matched,
    WithinTolerance,
    UnattributedOverage,
    OverAttributedShortfall,
}

#[derive(Debug)]
pub struct Comparison {
    pub invoice: Cost,
    pub attributed: Cost,
    pub residual: Cost,
    pub status: Status,
}

impl Comparison {
    fn new(invoice: Cost, attributed: Cost, tolerance: Cost) -> Result<Self> {
        let residual = invoice.subtract(attributed)?;
        let status = if residual.0 == 0 {
            Status::Matched
        } else if residual.0.unsigned_abs() <= tolerance.0.unsigned_abs() {
            Status::WithinTolerance
        } else if residual.0 > 0 {
            Status::UnattributedOverage
        } else {
            Status::OverAttributedShortfall
        };
        Ok(Self {
            invoice,
            attributed,
            residual,
            status,
        })
    }

    fn json(&self) -> Value {
        json!({"invoice": self.invoice.json(), "attributed": self.attributed.json(),
            "residual": self.residual.json(), "status": format!("{:?}", self.status)})
    }
}

#[derive(Debug)]
pub struct Audit {
    pub providers: BTreeMap<String, Comparison>,
    pub overall: Comparison,
}

impl Audit {
    pub fn to_json(&self) -> Value {
        let providers = self
            .providers
            .iter()
            .map(|(id, c)| (id, c.json()))
            .collect::<BTreeMap<_, _>>();
        json!({"providers": providers, "overall": self.overall.json()})
    }
}

#[derive(Debug, Clone)]
pub struct Pool {
    pub pool_id: String,
    pub remaining_units: u64,
    pub reset_at_ms: u64,
    pub micro_usd_saved_per_unit: u128,
    pub max_drain_rate_units_per_hour: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct Demand {
    pub demand_id: String,
    pub required_units: u64,
    pub eligible_pools: BTreeSet<String>,
    /// Higher values win among reachable demands.
    pub priority: i64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct PoolPlan {
    pub deadline_ms: u64,
    pub by_demand: BTreeMap<String, u64>,
    pub unused_units: u64,
    /// Unused units whose reset is at or before the horizon.
    pub expiring_units: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Plan {
    pub pools: BTreeMap<String, PoolPlan>,
    pub saved_micro_usd: u128,
}

fn validate_unique<'a>(ids: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut seen = BTreeSet::new();
    for id in ids {
        validate_id(id)?;
        if !seen.insert(id) {
            return Err(DuplicateId);
        }
    }
    Ok(())
}

/// Sparse reverse edges from demand to pools already supplying it.
struct Matching {
    eligible: Vec<Vec<usize>>,
    supplied: Vec<BTreeMap<usize, u64>>,
    unmet: Vec<u64>,
}

impl Matching {
    /// Find an alternating path to spare demand, then push its bottleneck
    /// in one step. Intermediate pools keep their entire assigned volume.
    fn augment(&mut self, root: usize, limit: u64) -> Result<u64> {
        let mut via_demand = vec![None; self.eligible.len()];
        let mut via_pool = vec![None; self.unmet.len()];
        let mut queue = VecDeque::from([root]);
        while let Some(p) = queue.pop_front() {
            for &d in &self.eligible[p] {
                if via_pool[d].is_some() {
                    continue;
                }
                via_pool[d] = Some(p);
                for &other in self.supplied[d].keys() {
                    if other != root && via_demand[other].is_none() {
                        via_demand[other] = Some(d);
                        queue.push_back(other);
                    }
                }
            }
        }
        // Demand indices are sorted by descending priority, then ID.
        let Some(end) = via_pool
            .iter()
            .enumerate()
            .position(|(d, parent)| parent.is_some() && self.unmet[d] > 0)
        else {
            return Ok(0);
        };
        let mut amount = limit.min(self.unmet[end]);
        let mut path = Vec::new();
        let mut d = end;
        while let Some(p) = via_pool[d] {
            path.push((p, d));
            let Some(previous) = via_demand[p] else {
                break;
            };
            amount = amount.min(self.supplied[previous][&p]);
            d = previous;
        }
        for (p, d) in path {
            let units = self.supplied[d].entry(p).or_default();
            *units = units.checked_add(amount).ok_or(Overflow)?;
            if let Some(previous) = via_demand[p] {
                let old = &mut self.supplied[previous];
                let remaining = old[&p].checked_sub(amount).ok_or(Overflow)?;
                if remaining == 0 {
                    old.remove(&p);
                } else {
                    old.insert(p, remaining);
                }
            }
        }
        self.unmet[end] -= amount;
        Ok(amount)
    }
}

/// All work is available at start_ms. Pools drain independently over
/// [start_ms, min(reset, end_ms)), with fractional rate capacity carried
/// across demands and rounded down once per pool. Assignments may be spread
/// uniformly across that interval. Expired pools have zero usable capacity.
///
/// Maximize savings by saturating each value-sorted prefix with augmenting
/// paths. Each prefix reaches maximum flow and later reroutes preserve all
/// prior pool totals. Thus no plan can improve any weighted sum of prefix
/// totals with nonnegative weights (here, adjacent differences in value).
/// Equal values favor earlier resets, then lexicographically smaller IDs.
pub fn schedule(start_ms: u64, end_ms: u64, pools: &[Pool], demands: &[Demand]) -> Result<Plan> {
    if end_ms < start_ms {
        return Err(InvalidWindow);
    }
    validate_unique(pools.iter().map(|p| p.pool_id.as_str()))?;
    validate_unique(demands.iter().map(|d| d.demand_id.as_str()))?;
    let mut pools: Vec<_> = pools.iter().collect();
    let mut demands: Vec<_> = demands.iter().collect();
    use std::cmp::Reverse;
    pools.sort_by_key(|p| {
        (
            Reverse(p.micro_usd_saved_per_unit),
            p.reset_at_ms,
            &p.pool_id,
        )
    });
    demands.sort_by_key(|d| (Reverse(d.priority), &d.demand_id));
    let indices: BTreeMap<_, _> = pools
        .iter()
        .enumerate()
        .map(|(i, p)| (p.pool_id.as_str(), i))
        .collect();
    let mut matching = Matching {
        eligible: vec![Vec::new(); pools.len()],
        supplied: vec![BTreeMap::new(); demands.len()],
        unmet: demands.iter().map(|d| d.required_units).collect(),
    };
    for (d, demand) in demands.iter().enumerate() {
        for id in &demand.eligible_pools {
            let &pool = indices.get(id.as_str()).ok_or(InvalidId)?;
            matching.eligible[pool].push(d);
        }
    }

    let mut plan = Plan {
        pools: BTreeMap::new(),
        saved_micro_usd: 0,
    };
    for (i, p) in pools.iter().enumerate() {
        let deadline_ms = p.reset_at_ms.min(end_ms);
        let duration = deadline_ms.saturating_sub(start_ms);
        let capacity = match (duration, p.max_drain_rate_units_per_hour) {
            (0, _) => 0,
            (_, None) => p.remaining_units,
            (_, Some(rate)) => {
                let available = u128::from(rate)
                    .checked_mul(u128::from(duration))
                    .ok_or(Overflow)?
                    / 3_600_000;
                available.min(u128::from(p.remaining_units)) as u64
            }
        };
        let mut left = capacity;
        while left > 0 {
            let added = matching.augment(i, left)?;
            if added == 0 {
                break;
            }
            left -= added;
        }
        let used = capacity - left;
        let unused_units = p.remaining_units - used;
        let savings = p
            .micro_usd_saved_per_unit
            .checked_mul(u128::from(used))
            .ok_or(Overflow)?;
        plan.saved_micro_usd = plan.saved_micro_usd.checked_add(savings).ok_or(Overflow)?;
        plan.pools.insert(
            p.pool_id.clone(),
            PoolPlan {
                deadline_ms,
                by_demand: BTreeMap::new(),
                unused_units,
                expiring_units: if p.reset_at_ms <= end_ms {
                    unused_units
                } else {
                    0
                },
            },
        );
    }
    for (d, sources) in matching.supplied.into_iter().enumerate() {
        for (p, units) in sources {
            plan.pools
                .get_mut(&pools[p].pool_id)
                .expect("all pools planned")
                .by_demand
                .insert(demands[d].demand_id.clone(), units);
        }
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Status::*;

    fn tier(rate: i128) -> Tier {
        Tier {
            min_prompt_tokens: 0,
            prompt_rate: rate,
            cached_rate: rate / 2,
            cache_write_rate: 3,
            completion_rate: 5,
        }
    }
    fn prices(rate: i128) -> Pricing {
        let mut p = Pricing::default();
        p.set_tiers("p", "m", vec![tier(rate)]).unwrap();
        p
    }
    fn event(id: &str, ts_ms: u64, prompt_tokens: u64) -> Event<'_> {
        Event {
            event_id: id,
            ts_ms,
            provider: "p",
            model: "m",
            lane: "a",
            prompt_tokens,
            ..Event::default()
        }
    }
    fn ledger() -> Ledger {
        Ledger::new(10, 10, 10).unwrap()
    }

    #[test]
    fn millions_of_tiny_events_conserve_every_fraction() {
        let mut p = prices(1);
        p.set_tiers("p", "n", vec![tier(2)]).unwrap();
        let mut l = ledger();
        for i in 0..2_000_003 {
            let id = i.to_string();
            let mut e = event(&id, i, 1);
            if i % 2 == 1 {
                e.model = "n";
            }
            if i % 3 == 1 {
                e.lane = "b";
            }
            assert!(l.try_admit(&p, e).unwrap().is_some());
        }
        assert_eq!((l.total().micro_usd(), l.total().micro_usd_rem()), (3, 4));
        for values in [
            l.by_model().values().copied().collect::<Vec<_>>(),
            l.by_lane().values().copied().collect(),
        ] {
            assert_eq!(values.len(), 2);
            assert_eq!(
                values
                    .into_iter()
                    .try_fold(Cost::default(), Cost::checked_add),
                Ok(l.total())
            );
        }
    }

    #[test]
    fn full_request_tier_boundary() {
        let mut p = prices(1);
        p.set_tiers(
            "p",
            "m",
            vec![
                tier(2),
                Tier {
                    min_prompt_tokens: 101,
                    ..tier(4)
                },
            ],
        )
        .unwrap();
        for (n, expected) in [(99, 198), (100, 200), (101, 404)] {
            assert_eq!(p.quote(&event("x", 0, n)), Ok(Cost(expected)));
        }
    }

    #[test]
    fn cache_discount_is_monotone() {
        let p = prices(10);
        let mut e = event("x", 0, 100);
        let mut last = p.quote(&e).unwrap();
        for reads in 1..=100 {
            e.cached_tokens = reads;
            let cost = p.quote(&e).unwrap();
            assert!(cost <= last);
            last = cost;
        }
        assert_eq!(last, Cost(500));
    }

    #[test]
    fn disjoint_categories_and_output_count_once() {
        let e = Event {
            cached_tokens: 2,
            cache_write_tokens: 1,
            completion_tokens: 3,
            ..event("x", 0, 7)
        };
        let mut l = ledger();
        assert_eq!(l.try_admit(&prices(10), e), Ok(Some(Cost(68))));
        assert_eq!(l.headroom(0).unwrap().tokens, 0);
    }

    #[test]
    fn invalid_cache_counts_and_unknown_models() {
        let p = prices(2);
        for (cached_tokens, cache_write_tokens) in [(4, 0), (2, 2), (1, u64::MAX)] {
            assert_eq!(
                p.quote(&Event {
                    cached_tokens,
                    cache_write_tokens,
                    ..event("x", 0, 3)
                }),
                Err(InvalidCount)
            );
        }
        assert_eq!(
            p.quote(&Event {
                model: "absent",
                ..event("x", 0, 1)
            }),
            Err(UnknownModel)
        );
    }

    #[test]
    fn invalid_tiers_preserve_prices() {
        let mut p = prices(1);
        let high = Tier {
            min_prompt_tokens: 3,
            ..tier(3)
        };
        for tiers in [
            vec![],
            vec![high],
            vec![tier(1), tier(2)],
            vec![tier(1), high, tier(1)],
        ] {
            assert_eq!(p.set_tiers("p", "m", tiers), Err(InvalidTier));
        }
        for bad in [
            tier(-1),
            Tier {
                cached_rate: 3,
                ..tier(2)
            },
            Tier {
                cached_rate: -1,
                ..tier(2)
            },
            Tier {
                cache_write_rate: -1,
                ..tier(2)
            },
            Tier {
                completion_rate: -1,
                ..tier(2)
            },
        ] {
            assert_eq!(p.set_tiers("p", "m", vec![bad]), Err(InvalidRate));
        }
        assert_eq!(p.quote(&event("x", 0, 1)), Ok(Cost(1)));
    }

    #[test]
    fn overflow_in_products_sums_and_scaling() {
        let p = prices(i128::MAX);
        assert_eq!(p.quote(&event("x", 0, 2)), Err(Overflow));
        assert_eq!(
            p.quote(&Event {
                completion_tokens: 1,
                ..event("x", 0, 1)
            }),
            Err(Overflow)
        );
        assert_eq!(Cost::from_micro_usd(i128::MAX), Err(Overflow));
    }

    #[test]
    fn lifetime_overflow_does_not_consume_capacity() {
        let limit = i128::MAX / SCALE;
        let mut l = Ledger::new(1, 1, limit).unwrap();
        let p = prices(limit * SCALE);
        l.try_admit(&p, event("x", 0, 1)).unwrap();
        assert_eq!(l.try_admit(&p, event("y", 1, 1)), Err(Overflow));
        assert_eq!(l.headroom(1).unwrap().tokens, 1);
        assert_eq!(l.try_admit(&prices(0), event("y", 1, 1)), Ok(Some(Cost(0))));
        assert_eq!(l.total(), Cost(limit * SCALE));
    }

    #[test]
    fn burst_expires_atomically_and_retry_succeeds() {
        let mut l = ledger();
        let p = prices(1);
        for id in ["x", "y"] {
            l.try_admit(&p, event(id, 0, 5)).unwrap();
        }
        assert_eq!(l.try_admit(&p, event("z", 9, 10)), Ok(None));
        assert_eq!(l.try_admit(&p, event("z", 10, 10)), Ok(Some(Cost(10))));
        assert_eq!(l.headroom(10).unwrap().tokens, 0);
        assert_eq!(l.headroom(20).unwrap().tokens, 10);
        assert_eq!(l.total(), Cost(20));
    }

    #[test]
    fn staggered_expiry_near_clock_limit() {
        let mut l = ledger();
        let p = prices(SCALE);
        l.try_admit(&p, event("a", u64::MAX - 10, 4)).unwrap();
        l.try_admit(&p, event("b", u64::MAX - 9, 6)).unwrap();
        assert_eq!(
            l.headroom(u64::MAX),
            Ok(Headroom {
                tokens: 4,
                cost: Cost(4 * SCALE)
            })
        );
    }

    #[test]
    fn fractional_cost_limit_is_exact() {
        let mut l = Ledger::new(5, 100, 1).unwrap();
        let p = prices(333_333);
        l.try_admit(&p, event("a", 0, 3)).unwrap();
        assert_eq!(l.headroom(1).unwrap().cost, Cost(1));
        assert_eq!(l.try_admit(&p, event("b", 2, 1)), Ok(None));
        assert_eq!(l.try_admit(&prices(1), event("b", 2, 1)), Ok(Some(Cost(1))));
        assert_eq!(l.headroom(5).unwrap().cost, Cost(999_999));
    }

    #[test]
    fn rejects_reversal_and_duplicate_after_expiry() {
        let mut l = ledger();
        let p = prices(1);
        l.try_admit(&p, event("x", 1, 2)).unwrap();
        l.headroom(12).unwrap();
        assert_eq!(l.headroom(11), Err(ClockReversed));
        assert_eq!(l.try_admit(&p, event("y", 11, 2)), Err(ClockReversed));
        assert_eq!(l.try_admit(&p, event("x", 12, 2)), Err(DuplicateId));
        assert_eq!(l.total(), Cost(2));
    }

    #[test]
    fn validates_limits_and_identity() {
        assert!(matches!(Ledger::new(0, 1, 1), Err(InvalidWindow)));
        assert!(matches!(Ledger::new(1, 1, -1), Err(InvalidCount)));
        assert_eq!(
            ledger().try_admit(&prices(1), event(" ", 0, 1)),
            Err(InvalidId)
        );
    }

    #[test]
    fn audits_union_and_overall_signed_difference() {
        let mut p = prices(SCALE);
        let mut l = ledger();
        for provider in ["p", "q", "r"] {
            p.set_tiers(provider, "m", vec![tier(SCALE)]).unwrap();
            l.try_admit(
                &p,
                Event {
                    provider,
                    ..event(provider, 0, 3)
                },
            )
            .unwrap();
        }
        let invoices = BTreeMap::from([("p".into(), 3), ("q".into(), 2), ("extra".into(), 5)]);
        let a = l.audit(&invoices, 1).unwrap();
        assert_eq!(a.providers["p"].status, Matched);
        assert_eq!(a.providers["q"].status, WithinTolerance);
        assert_eq!(a.providers["extra"].status, UnattributedOverage);
        assert_eq!(a.providers["r"].status, OverAttributedShortfall);
        assert_eq!(a.overall.residual, Cost(SCALE));
        assert_eq!(a.overall.status, WithinTolerance);
    }

    #[test]
    fn fractional_shortfall_json_is_stable() {
        let mut l = ledger();
        l.try_admit(&prices(250_000), event("x", 0, 5)).unwrap();
        let report = || l.audit(&BTreeMap::new(), 1).unwrap().to_json();
        assert_eq!(report().to_string(), report().to_string());
        assert_eq!(
            report()["providers"]["p"]["residual"],
            json!({"micro_usd":"-2","micro_usd_rem":750000})
        );
        assert_eq!(report()["overall"]["status"], "OverAttributedShortfall");
    }

    #[test]
    fn rejects_invalid_invoices_and_aggregate_overflow() {
        let l = ledger();
        assert!(matches!(l.audit(&BTreeMap::new(), -1), Err(InvalidCount)));
        assert!(matches!(
            l.audit(&BTreeMap::from([("p".into(), -1)]), 0),
            Err(InvalidCount)
        ));
        let max = i128::MAX / SCALE;
        assert!(matches!(
            l.audit(&BTreeMap::from([("p".into(), max), ("q".into(), 1)]), 0),
            Err(Overflow)
        ));
    }

    const HOUR: u64 = 3_600_000;
    fn pool(id: &str, value: u128, units: u64) -> Pool {
        Pool {
            pool_id: id.into(),
            remaining_units: units,
            reset_at_ms: HOUR,
            micro_usd_saved_per_unit: value,
            max_drain_rate_units_per_hour: None,
        }
    }
    fn demand(id: &str, units: u64, eligible: &[&str]) -> Demand {
        Demand {
            demand_id: id.into(),
            required_units: units,
            priority: 0,
            eligible_pools: eligible.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn rates_clip_to_reset_and_horizon() {
        let early = Pool {
            reset_at_ms: HOUR / 2,
            max_drain_rate_units_per_hour: Some(7),
            ..pool("early", 10, 8)
        };
        let late = Pool {
            max_drain_rate_units_per_hour: Some(5),
            ..pool("late", 1, 9)
        };
        let plan = schedule(
            0,
            HOUR * 3 / 4,
            &[late, early],
            &[demand("d", 10, &["early", "late"])],
        )
        .unwrap();
        assert_eq!(plan.saved_micro_usd, 33);
        assert_eq!(plan.pools["early"].expiring_units, 5);
        assert_eq!(plan.pools["late"].unused_units, 6);
        assert_eq!(plan.pools["late"].expiring_units, 0);
    }

    #[test]
    fn high_value_first_then_earlier_deadline() {
        let early = Pool {
            reset_at_ms: 1,
            ..pool("z", 5, 3)
        };
        let plan = schedule(
            0,
            HOUR,
            &[pool("a", 5, 4), pool("b", 4, 5), early],
            &[demand("d", 4, &["a", "b", "z"])],
        )
        .unwrap();
        assert_eq!(plan.saved_micro_usd, 20);
        assert_eq!(plan.pools["z"].unused_units, 0);
        assert_eq!(plan.pools["a"].unused_units, 3);
        assert_eq!(plan.pools["b"].unused_units, 5);
    }

    #[test]
    fn reroutes_flexible_pool_to_preserve_optimum() {
        let plan = schedule(
            0,
            HOUR,
            &[pool("a", 10, 5), pool("b", 9, 4)],
            &[demand("x", 5, &["a", "b"]), demand("y", 3, &["a"])],
        )
        .unwrap();
        assert_eq!(plan.saved_micro_usd, 77);
        assert_eq!(plan.pools["a"].by_demand["x"], 2);
        assert_eq!(plan.pools["a"].by_demand["y"], 3);
        assert_eq!(plan.pools["b"].by_demand["x"], 3);
    }

    #[test]
    fn priority_and_id_ties_ignore_input_order() {
        let mut pools = [pool("b", 3, 2), pool("a", 3, 2)];
        let mut demands = [
            demand("x", 1, &["a", "b"]),
            Demand {
                priority: 1,
                ..demand("y", 2, &["a", "b"])
            },
        ];
        let plan = schedule(0, HOUR, &pools, &demands).unwrap();
        assert_eq!(plan.pools["a"].by_demand["y"], 2);
        pools.reverse();
        demands.reverse();
        assert_eq!(schedule(0, HOUR, &pools, &demands), Ok(plan));
    }

    #[test]
    fn expired_and_zero_rate_pools_cannot_drain() {
        let stopped = Pool {
            reset_at_ms: HOUR * 2,
            max_drain_rate_units_per_hour: Some(0),
            ..pool("b", 3, 3)
        };
        let plan = schedule(
            HOUR,
            HOUR * 2,
            &[pool("a", 5, 2), stopped],
            &[demand("x", 3, &["a", "b"])],
        )
        .unwrap();
        assert_eq!(plan.saved_micro_usd, 0);
        assert_eq!(plan.pools["a"].expiring_units, 2);
        assert_eq!(plan.pools["b"].expiring_units, 3);
    }

    #[test]
    fn validates_schedule_and_savings_bounds() {
        assert_eq!(schedule(1, 0, &[], &[]), Err(InvalidWindow));
        assert_eq!(
            schedule(0, 1, &[pool("a", 1, 1), pool("a", 2, 3)], &[]),
            Err(DuplicateId)
        );
        assert_eq!(
            schedule(0, 1, &[], &[demand("x", 1, &["unknown"])]),
            Err(InvalidId)
        );
        assert_eq!(
            schedule(0, 1, &[pool("a", u128::MAX, 2)], &[demand("x", 2, &["a"])]),
            Err(Overflow)
        );
    }

    #[test]
    fn all_three_by_three_unit_graphs_match_exhaustive_search() {
        let pools = [pool("a", 7, 1), pool("b", 5, 1), pool("c", 4, 1)];
        for mask in 0..512 {
            let mut demands = Vec::new();
            for d in 0..3 {
                let mut request = demand(&d.to_string(), 1, &[]);
                for (i, p) in pools.iter().enumerate() {
                    if mask & (1 << (3 * d + i)) != 0 {
                        request.eligible_pools.insert(p.pool_id.clone());
                    }
                }
                demands.push(request);
            }
            // Each pool chooses one of three demands or remains unused.
            let mut best = 0;
            'choice: for choice in 0..64 {
                let mut taken = 0;
                let mut saved = 0;
                for (i, p) in pools.iter().enumerate() {
                    let d = (choice >> (2 * i)) & 3;
                    if d == 3 {
                        continue;
                    }
                    if taken & (1 << d) != 0 || mask & (1 << (3 * d + i)) == 0 {
                        continue 'choice;
                    }
                    taken |= 1 << d;
                    saved += p.micro_usd_saved_per_unit;
                }
                best = best.max(saved);
            }
            let plan = schedule(0, HOUR, &pools, &demands).unwrap();
            assert_eq!(plan.saved_micro_usd, best, "mask {mask}");
            for pool in plan.pools.values() {
                assert_eq!(pool.by_demand.values().sum::<u64>() + pool.unused_units, 1);
            }
            for d in demands {
                let assigned: u64 = plan
                    .pools
                    .values()
                    .filter_map(|p| p.by_demand.get(&d.demand_id))
                    .sum();
                assert!(assigned <= d.required_units);
            }
        }
    }
}
