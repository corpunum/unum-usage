//! In-memory accounting in nano-dollars (10^-9 USD) and admission in milliseconds.
//! No clock, provider, or persistence is accessed implicitly.

use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidRate,
    InvalidCount,
    InvalidId,
    UnknownProvider,
    Overflow,
    InfeasibleAllocation,
    ClockReversed,
    ExceedsBurst,
    UnknownReservation,
}

use Error::*;
type Result<T> = std::result::Result<T, Error>;

/// Nano-dollars per token. Writes incur input plus the surcharge.
#[derive(Debug, Clone, Copy)]
pub struct Rates {
    pub input: i64,
    pub cache_read: i64,
    pub write_surcharge: i64,
    pub output: i64,
    pub reasoning: i64,
}

impl Rates {
    fn validate(self) -> Result<()> {
        if self.cache_read > self.input
            || [
                self.input,
                self.cache_read,
                self.write_surcharge,
                self.output,
                self.reasoning,
            ]
            .iter()
            .any(|&v| v < 0)
        {
            return Err(InvalidRate);
        }
        Ok(())
    }
}

/// The higher tier applies to the whole request strictly above its input threshold.
#[derive(Debug, Clone, Copy)]
pub struct Schedule {
    pub base: Rates,
    pub long_context: Option<(i64, Rates)>,
}

/// Disjoint counts. Input excludes both cache categories, output excludes reasoning.
#[derive(Debug, Default, Clone, Copy)]
pub struct Tokens {
    pub input: i64,
    pub cache_read: i64,
    pub cache_write: i64,
    pub output: i64,
    pub reasoning: i64,
}

fn product(count: i64, rate: i64) -> i128 {
    i128::from(count) * i128::from(rate)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Bill {
    pub total_nanos: i128,
    pub read_discount_nanos: i128,
    pub write_surcharge_nanos: i128,
}

impl Bill {
    fn plus(self, other: Self) -> Result<Self> {
        Ok(Self {
            total_nanos: self
                .total_nanos
                .checked_add(other.total_nanos)
                .ok_or(Overflow)?,
            read_discount_nanos: self
                .read_discount_nanos
                .checked_add(other.read_discount_nanos)
                .ok_or(Overflow)?,
            write_surcharge_nanos: self
                .write_surcharge_nanos
                .checked_add(other.write_surcharge_nanos)
                .ok_or(Overflow)?,
        })
    }

    fn json(self) -> Value {
        json!({
            "total_nanos": self.total_nanos.to_string(),
            "read_discount_nanos": self.read_discount_nanos.to_string(),
            "write_surcharge_nanos": self.write_surcharge_nanos.to_string(),
        })
    }
}

impl Schedule {
    pub fn quote(self, t: Tokens) -> Result<Bill> {
        self.base.validate()?;
        if [t.input, t.cache_read, t.cache_write, t.output, t.reasoning]
            .iter()
            .any(|&v| v < 0)
        {
            return Err(InvalidCount);
        }
        let context = i128::from(t.input) + i128::from(t.cache_read) + i128::from(t.cache_write);
        let mut r = self.base;
        if let Some((threshold, high)) = self.long_context {
            if threshold < 0 {
                return Err(InvalidCount);
            }
            high.validate()?;
            if context > i128::from(threshold) {
                r = high;
            }
        }
        let surcharge = product(t.cache_write, r.write_surcharge);
        let total = [
            product(t.input, r.input),
            product(t.cache_read, r.cache_read),
            product(t.cache_write, r.input),
            surcharge,
            product(t.output, r.output),
            product(t.reasoning, r.reasoning),
        ]
        .into_iter()
        .try_fold(0i128, i128::checked_add)
        .ok_or(Overflow)?;
        Ok(Bill {
            total_nanos: total,
            read_discount_nanos: product(t.cache_read, r.input - r.cache_read),
            write_surcharge_nanos: surcharge,
        })
    }
}

#[derive(Default)]
pub struct Ledger {
    providers: BTreeMap<String, (Schedule, Bill)>,
    total: Bill,
}

impl Ledger {
    /// Updating prices preserves past charges.
    pub fn set_schedule(&mut self, provider: &str, schedule: Schedule) -> Result<()> {
        if provider.trim().is_empty() {
            return Err(InvalidId);
        }
        schedule.quote(Tokens::default())?;
        self.providers
            .entry(provider.to_owned())
            .or_insert((schedule, Bill::default()))
            .0 = schedule;
        Ok(())
    }

    /// Returns the event charge. Neither aggregate changes on error.
    pub fn record(&mut self, provider: &str, tokens: Tokens) -> Result<Bill> {
        let (schedule, subtotal) = self.providers.get_mut(provider).ok_or(UnknownProvider)?;
        let charge = schedule.quote(tokens)?;
        let next = subtotal.plus(charge)?;
        self.total = self.total.plus(charge)?;
        *subtotal = next;
        Ok(charge)
    }

    pub fn total(&self) -> Bill {
        self.total
    }

    /// Decimal strings preserve every i128 digit even in limited JSON readers.
    pub fn report(&self) -> Value {
        let providers = self
            .providers
            .iter()
            .map(|(id, (_, bill))| (id, bill.json()))
            .collect::<BTreeMap<_, _>>();
        json!({"providers": providers, "total": self.total.json()})
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Method {
    Shapley,
    Proportional,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Share {
    pub allocated_nanos: i128,
    pub standalone_nanos: i128,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Allocation {
    pub bill_nanos: i128,
    pub sessions: BTreeMap<String, Share>,
}

/// One prefix at a common effective tier. Uses include the first write.
/// Every nonempty coalition pays read * uses + (write - read). In a random
/// session ordering only the first session adds that fixed cost, with probability
/// 1/n. Proportional mode instead weights it by each session's use count.
/// Zero-use sessions are omitted. Ties go to the lexically smallest ID.
pub fn allocate_prefix(
    rates: Rates,
    prefix_tokens: i64,
    uses: &BTreeMap<String, i64>,
    method: Method,
) -> Result<Allocation> {
    rates.validate()?;
    if prefix_tokens <= 0 {
        return Err(InvalidCount);
    }
    let mut count = 0i64;
    let mut active = 0i128;
    for (id, &n) in uses {
        if id.trim().is_empty() {
            return Err(InvalidId);
        }
        if n < 0 {
            return Err(InvalidCount);
        }
        if n > 0 {
            count = count.checked_add(n).ok_or(Overflow)?;
            active += 1;
        }
    }
    if count == 0 {
        return Err(InvalidCount);
    }
    let uncached = product(prefix_tokens, rates.input);
    let read = product(prefix_tokens, rates.cache_read);
    let write = uncached + product(prefix_tokens, rates.write_surcharge);
    let fixed = write - read;
    let bill_nanos = read
        .checked_mul(i128::from(count - 1))
        .and_then(|v| v.checked_add(write))
        .ok_or(Overflow)?;
    let denominator = match method {
        Method::Shapley => active,
        Method::Proportional => i128::from(count),
    };
    let mut sessions = BTreeMap::new();
    let mut remainders = Vec::new();
    let mut remaining = fixed;
    for (id, &n) in uses {
        if n == 0 {
            continue;
        }
        let n = i128::from(n);
        let weight = match method {
            Method::Shapley => 1,
            Method::Proportional => n,
        };
        // Divide before multiplying. Both weight and denominator fit in i64.
        let fraction = (fixed % denominator) * weight;
        let floor = (fixed / denominator) * weight + fraction / denominator;
        remaining -= floor;
        let standalone_nanos = uncached.checked_mul(n).ok_or(Overflow)?;
        let allocated_nanos = read * n + floor;
        if allocated_nanos > standalone_nanos {
            return Err(InfeasibleAllocation);
        }
        sessions.insert(
            id.clone(),
            Share {
                allocated_nanos,
                standalone_nanos,
            },
        );
        if allocated_nanos < standalone_nanos {
            remainders.push((std::cmp::Reverse(fraction % denominator), id));
        }
    }
    remainders.sort_unstable();
    for (_, id) in remainders {
        if remaining == 0 {
            break;
        }
        sessions.get_mut(id).ok_or(InvalidId)?.allocated_nanos += 1;
        remaining -= 1;
    }
    if remaining != 0 {
        return Err(InfeasibleAllocation);
    }
    Ok(Allocation {
        bill_nanos,
        sessions,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct Limit {
    pub tokens_per_second: i64,
    pub burst: i64,
}

impl Limit {
    fn validate(self) -> Result<()> {
        if self.tokens_per_second <= 0 || self.burst <= 0 {
            return Err(InvalidRate);
        }
        Ok(())
    }

    fn capacity(self) -> i128 {
        product(self.burst, 1000)
    }
}

// A token/second is exactly one millitoken per millisecond.
struct Bucket {
    limit: Limit,
    available: i128,
    at_ms: u64,
}

impl Bucket {
    fn full(limit: Limit, at_ms: u64) -> Self {
        Self {
            limit,
            available: limit.capacity(),
            at_ms,
        }
    }

    fn credit(&mut self, amount: i128) {
        self.available = self
            .available
            .saturating_add(amount)
            .min(self.limit.capacity());
    }

    fn advance(&mut self, now: u64) {
        self.credit(i128::from(now - self.at_ms) * i128::from(self.limit.tokens_per_second));
        self.at_ms = now;
    }

    fn wait(&self, amount: i128) -> i128 {
        let missing = (amount - self.available).max(0);
        let rate = i128::from(self.limit.tokens_per_second);
        (missing + rate - 1) / rate
    }
}

/// A handle local to the issuing shaper. Settle once by commit or cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Reservation(u64);

#[derive(Debug, PartialEq, Eq)]
pub enum Admission {
    Reserved(Reservation),
    /// Earliest admission assuming no intervening consumption.
    Throttled {
        retry_after_ms: u64,
    },
}

/// Initially full global bucket and independent, lazily refilled agent buckets.
pub struct Shaper {
    global: Bucket,
    per_agent: Limit,
    agents: BTreeMap<String, Bucket>,
    pending: BTreeMap<Reservation, (String, i128)>,
    sequence: u64,
}

impl Shaper {
    pub fn new(global: Limit, per_agent: Limit, now_ms: u64) -> Result<Self> {
        global.validate()?;
        per_agent.validate()?;
        Ok(Self {
            global: Bucket::full(global, now_ms),
            per_agent,
            agents: BTreeMap::new(),
            pending: BTreeMap::new(),
            sequence: 0,
        })
    }

    pub fn advance(&mut self, now_ms: u64) -> Result<()> {
        if now_ms < self.global.at_ms {
            return Err(ClockReversed);
        }
        self.global.advance(now_ms);
        Ok(())
    }

    pub fn reserve(&mut self, agent: &str, tokens: i64, now_ms: u64) -> Result<Admission> {
        if agent.trim().is_empty() {
            return Err(InvalidId);
        }
        if tokens <= 0 {
            return Err(InvalidCount);
        }
        if tokens > self.global.limit.burst.min(self.per_agent.burst) {
            return Err(ExceedsBurst);
        }
        self.advance(now_ms)?;
        let bucket = self
            .agents
            .entry(agent.to_owned())
            .or_insert_with(|| Bucket::full(self.per_agent, now_ms));
        bucket.advance(now_ms);
        let amount = product(tokens, 1000);
        let wait = self.global.wait(amount).max(bucket.wait(amount));
        if wait > 0 {
            let retry_after_ms = u64::try_from(wait).map_err(|_| Overflow)?;
            now_ms.checked_add(retry_after_ms).ok_or(Overflow)?;
            return Ok(Admission::Throttled { retry_after_ms });
        }
        self.sequence = self.sequence.checked_add(1).ok_or(Overflow)?;
        let id = Reservation(self.sequence);
        self.global.available -= amount;
        bucket.available -= amount;
        self.pending.insert(id, (agent.to_owned(), amount));
        Ok(Admission::Reserved(id))
    }

    pub fn commit(&mut self, id: Reservation) -> Result<()> {
        self.pending.remove(&id).ok_or(UnknownReservation)?;
        Ok(())
    }

    /// Refill to the cancellation time before refunding up to each burst cap.
    pub fn cancel(&mut self, id: Reservation, now_ms: u64) -> Result<()> {
        if !self.pending.contains_key(&id) {
            return Err(UnknownReservation);
        }
        self.advance(now_ms)?;
        let (agent, amount) = self.pending.remove(&id).ok_or(UnknownReservation)?;
        let bucket = self
            .agents
            .get_mut(&agent)
            .expect("reserved agents are retained");
        bucket.advance(now_ms);
        self.global.credit(amount);
        bucket.credit(amount);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Admission::*;

    const R: Rates = Rates {
        input: 10,
        cache_read: 2,
        write_surcharge: 3,
        output: 20,
        reasoning: 30,
    };
    const S: Schedule = Schedule {
        base: R,
        long_context: None,
    };
    const T: Tokens = Tokens {
        input: 1,
        cache_read: 2,
        cache_write: 3,
        output: 4,
        reasoning: 5,
    };

    #[test]
    fn disjoint_categories() {
        assert_eq!(
            S.quote(T),
            Ok(Bill {
                total_nanos: 283,
                read_discount_nanos: 16,
                write_surcharge_nanos: 9
            })
        );
    }

    #[test]
    fn strict_context_boundary_includes_cache() {
        let s = Schedule {
            long_context: Some((200_000, Rates { output: 42, ..R })),
            ..S
        };
        let mut t = Tokens {
            input: 199_995,
            ..T
        };
        assert_eq!(s.quote(t), S.quote(t));
        t.cache_read += 1;
        assert_eq!(
            s.quote(t).unwrap().total_nanos - S.quote(t).unwrap().total_nanos,
            88
        );
    }

    #[test]
    fn exact_hundred_thousand_events() {
        let mut ledger = Ledger::default();
        ledger.set_schedule("a", S).unwrap();
        ledger
            .set_schedule(
                "b",
                Schedule {
                    base: Rates {
                        input: 1_000_000_000_000_001,
                        ..R
                    },
                    ..S
                },
            )
            .unwrap();
        for i in 0..100_000 {
            ledger
                .record(if i % 2 == 0 { "a" } else { "b" }, T)
                .unwrap();
        }
        // Each b event reprices four input tokens (one direct, three writes)
        // and changes the discount on two reads.
        let delta = 1_000_000_000_000_001i128 - 10;
        let expected = 100_000 * 283 + 50_000 * 4 * delta;
        assert_eq!(
            ledger.total(),
            Bill {
                total_nanos: expected,
                read_discount_nanos: 1_600_000 + 50_000 * 2 * delta,
                write_surcharge_nanos: 900_000
            }
        );
        assert_eq!(
            ledger.report()["total"]["total_nanos"],
            expected.to_string()
        );
    }

    #[test]
    fn report_order_and_repricing() {
        let report = |ids: [&str; 2]| {
            let mut l = Ledger::default();
            for id in ids {
                l.set_schedule(id, S).unwrap();
            }
            l.record("a", T).unwrap();
            l.set_schedule(
                "a",
                Schedule {
                    base: Rates { output: 21, ..R },
                    ..S
                },
            )
            .unwrap();
            l.record("a", T).unwrap();
            assert_eq!(l.report()["providers"]["a"]["total_nanos"], "570");
            serde_json::to_string(&l.report()).unwrap()
        };
        assert_eq!(report(["a", "b"]), report(["b", "a"]));
    }

    #[test]
    fn invalid_events_leave_ledger_unchanged() {
        let mut l = Ledger::default();
        l.set_schedule("a", S).unwrap();
        assert_eq!(
            l.record("a", Tokens { reasoning: -1, ..T }),
            Err(InvalidCount)
        );
        assert_eq!(l.record("b", T), Err(UnknownProvider));
        assert_eq!(l.total(), Bill::default());
    }

    #[test]
    fn validate_even_unused_tier() {
        for high in [
            Rates { input: -1, ..R },
            Rates {
                cache_read: 11,
                ..R
            },
            Rates {
                write_surcharge: -1,
                ..R
            },
        ] {
            assert_eq!(
                Schedule {
                    long_context: Some((999, high)),
                    ..S
                }
                .quote(T),
                Err(InvalidRate)
            );
        }
    }

    #[test]
    fn overflow_cannot_partially_update_totals() {
        let mut l = Ledger::default();
        let s = Schedule {
            base: Rates {
                input: i64::MAX,
                ..R
            },
            ..S
        };
        let t = Tokens {
            input: i64::MAX,
            ..Tokens::default()
        };
        for id in ["a", "b", "c"] {
            l.set_schedule(id, s).unwrap();
        }
        l.record("a", t).unwrap();
        l.record("b", t).unwrap();
        let before = l.report();
        assert_eq!(l.record("c", t), Err(Overflow));
        assert_eq!(l.report(), before);
        assert_eq!(
            s.quote(Tokens {
                cache_write: i64::MAX,
                cache_read: i64::MAX,
                ..t
            }),
            Err(Overflow)
        );
    }

    fn participants(a: i64, b: i64) -> BTreeMap<String, i64> {
        BTreeMap::from([("a".into(), a), ("b".into(), b), ("idle".into(), 0)])
    }

    #[test]
    fn shapley_first_marginal_and_tie_break() {
        let x = allocate_prefix(R, 1, &participants(1, 3), Method::Shapley).unwrap();
        assert_eq!(x.sessions.len(), 2);
        // 11 fixed nanos split 6/5 on top of read costs 2/6.
        assert_eq!(x.sessions["a"].allocated_nanos, 8);
        assert_eq!(x.sessions["b"].allocated_nanos, 11);
    }

    #[test]
    fn proportional_largest_remainder() {
        let x = allocate_prefix(R, 1, &participants(1, 3), Method::Proportional).unwrap();
        assert_eq!(x.sessions["a"].allocated_nanos, 5);
        assert_eq!(x.sessions["b"].allocated_nanos, 14);
    }

    #[test]
    fn standalone_cap_is_binding() {
        let rates = Rates {
            write_surcharge: 9,
            ..R
        };
        let x = allocate_prefix(rates, 1, &participants(1, 2), Method::Shapley).unwrap();
        assert_eq!(x.sessions["a"].allocated_nanos, 10);
        assert_eq!(x.sessions["b"].allocated_nanos, 13);
    }

    #[test]
    fn impossible_caps_fail_closed() {
        for m in [Method::Shapley, Method::Proportional] {
            assert_eq!(
                allocate_prefix(R, 10, &participants(1, 0), m),
                Err(InfeasibleAllocation)
            );
            assert_eq!(
                allocate_prefix(R, 10, &participants(-1, 2), m),
                Err(InvalidCount)
            );
            assert_eq!(
                allocate_prefix(R, 10, &participants(0, 0), m),
                Err(InvalidCount)
            );
            assert_eq!(
                allocate_prefix(R, -1, &participants(1, 1), m),
                Err(InvalidCount)
            );
        }
    }

    #[test]
    fn wide_products_keep_exact_remainders() {
        let rates = Rates {
            input: i64::MAX,
            cache_read: 0,
            ..R
        };
        let x = allocate_prefix(
            rates,
            i64::MAX / 8,
            &participants(5, 7),
            Method::Proportional,
        )
        .unwrap();
        assert_eq!(
            x.sessions["a"].allocated_nanos + x.sessions["b"].allocated_nanos,
            x.bill_nanos
        );
    }

    #[test]
    fn thousand_shared_prefix_bills() {
        let mut seed = 41u64;
        let mut draw = |bound: i64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 1) as i64 % bound
        };
        for _ in 0..1000 {
            let agents = 2 + draw(24);
            let prefix = 1 + draw(200_000);
            let read = draw(5000);
            let discount = 1 + draw(50_000);
            let rates = Rates {
                input: read + discount,
                cache_read: read,
                write_surcharge: draw(discount * (agents - 1) + 1),
                ..R
            };
            let uses: BTreeMap<_, _> = (0..agents).map(|i| (i.to_string(), 1 + draw(20))).collect();
            let reads = uses.values().sum::<i64>() - 1;
            let billed = Schedule { base: rates, ..S }
                .quote(Tokens {
                    cache_write: prefix,
                    cache_read: prefix * reads,
                    ..Tokens::default()
                })
                .unwrap()
                .total_nanos;
            for m in [Method::Shapley, Method::Proportional] {
                let x = allocate_prefix(rates, prefix, &uses, m).unwrap();
                assert_eq!(x.bill_nanos, billed);
                assert_eq!(x.sessions.len(), uses.len());
                assert_eq!(
                    billed - x.sessions.values().map(|s| s.allocated_nanos).sum::<i128>(),
                    0
                );
                for (id, s) in x.sessions {
                    assert_eq!(s.standalone_nanos, product(prefix * uses[&id], rates.input));
                    assert!((0..=s.standalone_nanos).contains(&s.allocated_nanos));
                }
            }
        }
    }

    fn limit(rate: i64, burst: i64) -> Limit {
        Limit {
            tokens_per_second: rate,
            burst,
        }
    }

    fn take(s: &mut Shaper, id: &str, n: i64, now: u64) -> Reservation {
        let Reserved(key) = s.reserve(id, n, now).unwrap() else {
            panic!("unexpected throttle")
        };
        key
    }

    #[test]
    fn global_denial_leaves_agent_full() {
        let mut s = Shaper::new(limit(1, 5), limit(1, 5), 0).unwrap();
        let a = take(&mut s, "a", 5, 0);
        assert_eq!(
            s.reserve("b", 5, 0),
            Ok(Throttled {
                retry_after_ms: 5000
            })
        );
        s.cancel(a, 0).unwrap();
        take(&mut s, "b", 5, 0);
    }

    #[test]
    fn agent_denial_leaves_global_available() {
        let mut s = Shaper::new(limit(1, 10), limit(1, 5), 0).unwrap();
        take(&mut s, "a", 5, 0);
        assert_eq!(
            s.reserve("a", 5, 0),
            Ok(Throttled {
                retry_after_ms: 5000
            })
        );
        take(&mut s, "b", 5, 0);
    }

    #[test]
    fn retry_is_minimal_and_sufficient() {
        for global in [1, 3, 7, 999, 1500, 10001] {
            for agent in [2, 3, 17, 1000, 20000] {
                for n in 1..=10 {
                    let mut s = Shaper::new(limit(global, 10), limit(agent, 10), 12).unwrap();
                    take(&mut s, "a", 10, 12);
                    let Throttled {
                        retry_after_ms: wait,
                    } = s.reserve("a", n, 12).unwrap()
                    else {
                        panic!()
                    };
                    assert_eq!(wait, (n as u64 * 1000).div_ceil(global.min(agent) as u64));
                    assert_eq!(
                        s.reserve("a", n, 11 + wait),
                        Ok(Throttled { retry_after_ms: 1 })
                    );
                    take(&mut s, "a", n, 12 + wait);
                }
            }
        }
    }

    #[test]
    fn frequent_advances_preserve_fractional_refill() {
        let mut s = Shaper::new(limit(3, 3), limit(3, 3), 0).unwrap();
        take(&mut s, "a", 3, 0);
        for ms in 1..334 {
            s.advance(ms).unwrap();
            assert_eq!(
                s.reserve("a", 1, ms),
                Ok(Throttled {
                    retry_after_ms: 334 - ms
                })
            );
        }
        take(&mut s, "a", 1, 334);
        take(&mut s, "a", 2, 1000);
    }

    #[test]
    fn cancellation_refunds_once_and_clamps() {
        let mut s = Shaper::new(limit(3, 5), limit(2, 5), 0).unwrap();
        let r = take(&mut s, "a", 4, 0);
        s.cancel(r, 1000).unwrap();
        assert_eq!(s.global.available, 5000);
        assert_eq!(s.agents["a"].available, 5000);
        let b = take(&mut s, "a", 5, 1000);
        assert_eq!(s.cancel(r, 1000), Err(UnknownReservation));
        s.commit(b).unwrap();
        assert_eq!(s.cancel(b, 1000), Err(UnknownReservation));
        assert_eq!(
            s.reserve("a", 1, 1000),
            Ok(Throttled {
                retry_after_ms: 500
            })
        );
    }

    #[test]
    fn reversed_time_retains_reservation() {
        let mut s = Shaper::new(limit(2, 5), limit(2, 5), 10).unwrap();
        let r = take(&mut s, "a", 5, 10);
        s.advance(20).unwrap();
        assert_eq!(s.advance(19), Err(ClockReversed));
        assert_eq!(s.reserve("b", 1, 11), Err(ClockReversed));
        assert_eq!(s.cancel(r, 19), Err(ClockReversed));
        s.cancel(r, 20).unwrap();
        take(&mut s, "a", 5, 20);
    }

    #[test]
    fn extreme_refill_clamps_and_unreachable_retry_fails() {
        let l = limit(i64::MAX, 5);
        let mut s = Shaper::new(l, l, 0).unwrap();
        take(&mut s, "a", 1, 0);
        take(&mut s, "a", 5, u64::MAX);
        assert_eq!(s.agents["a"].available, 0);
        assert_eq!(s.global.available, 0);
        assert_eq!(s.reserve("a", 1, u64::MAX), Err(Overflow));
    }

    #[test]
    fn invalid_buckets_and_demands() {
        for bad in [limit(0, 5), limit(-1, 5), limit(1, 0), limit(1, -5)] {
            assert!(matches!(Shaper::new(bad, limit(1, 5), 0), Err(InvalidRate)));
            assert!(matches!(Shaper::new(limit(1, 5), bad, 0), Err(InvalidRate)));
        }
        let mut s = Shaper::new(limit(1, 10), limit(1, 5), 0).unwrap();
        assert_eq!(s.reserve("a", -1, 0), Err(InvalidCount));
        assert_eq!(s.reserve("a", 0, 0), Err(InvalidCount));
        assert_eq!(s.reserve("a", 6, 0), Err(ExceedsBurst));
    }
}
