//! Does quoting wider after a spike in attention on the asset change anything? The same quoter
//! runs twice through [`BacktestEngine`], once with a fixed half spread and once with it doubled
//! on the days that follow a spike.
//!
//! Attention is the daily mention count of one asset from AssetFeed
//! (<https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=market-maker-rs>). Save a response, then run the example on it:
//!
//! ```bash
//! curl -sS -H "Authorization: Bearer $ASSETFEED_API_KEY" \
//!   "https://api.assetfeed.com/api/v2/get_chart_data?class=crypto&identifier=bitcoin&kind=mentions&days=7" \
//!   -o mentions.json
//! cargo run --release --example attention_spread -- mentions.json [ticks.csv]
//! ```
//!
//! `days` can be 3, 7, 14, 30, 90, 180 or 365. A key that does not include that many days is
//! refused, and the example says so, as it does for a rejected key or one with no requests left.
//!
//! `ticks.csv` holds your own `timestamp_ms,bid,ask` rows in time order, in Unix time. Without it the prices
//! are SYNTHETIC: a random walk that knows nothing about the mentions, so the two runs only show
//! that the wiring works and say nothing about a market. A few days of counts are not evidence
//! either way.
//!
//! The signal is causal. A day of ticks reads only a count at least [`DELAY_DAYS`] days older
//! than itself, because counts arrive late, and that count is compared only with counts before
//! it. It is a spike when it is at least [`SPIKE_RATIO`] times their median and there are at
//! least [`MIN_EARLIER`] of them. Crypto compares every day. Other classes compare weekdays with
//! weekdays and never read a weekend count, since mentions of them can fall sharply then. A
//! `null` or absent count is skipped, not read as zero.

use std::collections::BTreeMap;

use market_maker_rs::Decimal;
use market_maker_rs::backtest::{
    BacktestConfig, BacktestEngine, BacktestResult, BacktestStrategy, MarketTick, SimulatedFill,
    VecDataSource,
};
use market_maker_rs::dec;
use market_maker_rs::position::inventory::InventoryPosition;
use market_maker_rs::strategy::quote::Quote;
use serde_json::Value;

const DAY_MS: u64 = 86_400_000;
/// The newest count a day of ticks may read is this many days older than it.
const DELAY_DAYS: u64 = 2;
/// And it may be at most this old, which carries a Friday over to the following Tuesday.
const OLDEST_DAYS: u64 = 4;
/// Earlier comparable days needed before a day can be called a spike.
const MIN_EARLIER: usize = 3;
const SPIKE_RATIO: f64 = 1.5;
/// What the half spread is multiplied by after a spike.
const WIDEN: Decimal = dec!(2);
/// The half spread as a fraction of the mid: 2 basis points.
const HALF_SPREAD: Decimal = dec!(0.0002);
/// How far one unit of inventory shifts both quotes, in half spreads.
const SKEW: Decimal = dec!(0.2);
const FEE: Decimal = dec!(0.0001);
const SIZE: Decimal = dec!(1);

/// Daily counts of one asset, by days since 1970-01-01.
#[derive(Debug)]
struct Attention {
    class: String,
    identifier: String,
    counts: BTreeMap<u64, f64>,
}

/// What one day of ticks knows: the count it reads, and whether that count was a spike.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Signal {
    day: u64,
    /// The count over the median of the comparable days before it, when there are enough.
    ratio: Option<f64>,
    spike: bool,
}

impl Attention {
    /// Reads the body of `/api/v2/get_chart_data` with `kind=mentions`.
    fn parse(body: &str) -> Result<Self, String> {
        let body: Value = serde_json::from_str(body.trim_start_matches('\u{feff}'))
            .map_err(|error| format!("not JSON: {error}"))?;
        if body["success"] != Value::Bool(true) {
            let message = match body["error"]["code"].as_str() {
                Some("unauthenticated" | "invalid_api_key") => {
                    "the API key was not accepted. Check ASSETFEED_API_KEY."
                }
                Some("tier_restricted") => {
                    "this key does not include that many days. Use days=7 or fewer."
                }
                Some(
                    "credits_exhausted"
                    | "insufficient_credits"
                    | "rate_limited"
                    | "member_limit_reached",
                ) => "this key has no requests left for now.",
                _ => body["error"]["message"]
                    .as_str()
                    .unwrap_or("request failed"),
            };
            return Err(format!("AssetFeed: {message}"));
        }
        let data = &body["data"];
        if data["kind"] != "mentions" {
            return Err("expected a response for kind=mentions".into());
        }
        let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
        let mut counts = BTreeMap::new();
        for point in data["series"].as_array().ok_or("no data.series")? {
            let date = point["date"].as_str().ok_or("a point without a date")?;
            let day = day_of(date).ok_or_else(|| format!("bad date {date}"))?;
            if let Some(value) = point["value"].as_f64() {
                counts.insert(day, value);
            }
        }
        Ok(Self {
            class: text(&data["asset"]["class"]),
            identifier: text(&data["asset"]["identifier"]),
            counts,
        })
    }

    fn comparable(&self, day: u64) -> bool {
        self.class == "crypto" || !is_weekend(day)
    }

    /// The signal a day of ticks may act on, if a count is recent enough for one.
    fn signal(&self, day: u64) -> Option<Signal> {
        let newest = day.checked_sub(DELAY_DAYS)?;
        let oldest = day.saturating_sub(OLDEST_DAYS);
        let (&read, &count) = self
            .counts
            .range(oldest..=newest)
            .rev()
            .find(|(day, _)| self.comparable(**day))?;
        let mut earlier: Vec<f64> = self
            .counts
            .range(..read)
            .filter(|(day, _)| self.comparable(**day))
            .map(|(_, count)| *count)
            .collect();
        earlier.sort_by(f64::total_cmp);
        let ratio = (earlier.len() >= MIN_EARLIER)
            .then(|| (earlier[(earlier.len() - 1) / 2] + earlier[earlier.len() / 2]) / 2.0)
            .filter(|median| *median > 0.0)
            .map(|median| count / median);
        Some(Signal {
            day: read,
            ratio,
            spike: ratio.is_some_and(|ratio| ratio >= SPIKE_RATIO),
        })
    }
}

/// Days since 1970-01-01 of a `YYYY-MM-DD` date from 1970 on.
fn day_of(date: &str) -> Option<u64> {
    let mut parts = date.split('-').map(|part| part.parse::<u64>().ok());
    let (year, month, day) = (parts.next()??, parts.next()??, parts.next()??);
    if parts.next().is_some()
        || year < 1970
        || !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
    {
        return None;
    }
    // Counts years from March, so the leap day comes last.
    let year = if month <= 2 { year - 1 } else { year };
    let month = (month + 9) % 12;
    let in_year = (153 * month + 2) / 5 + day - 1;
    Some(year * 365 + year / 4 - year / 100 + year / 400 + in_year - 719_468)
}

fn date_of(day: u64) -> String {
    // The inverse, by search: a year is never longer than 366 days.
    let mut year = 1970 + day / 366;
    while day_of(&format!("{}-01-01", year + 1)).is_some_and(|first| first <= day) {
        year += 1;
    }
    let (mut month, mut first) = (1, 0);
    for candidate in 1..=12 {
        match day_of(&format!("{year}-{candidate:02}-01")) {
            Some(start) if start <= day => (month, first) = (candidate, start),
            _ => break,
        }
    }
    format!("{year}-{month:02}-{:02}", day - first + 1)
}

/// 1970-01-01 was a Thursday.
fn is_weekend(day: u64) -> bool {
    (day + 3) % 7 >= 5
}

/// Quotes around the mid, leaning against its inventory.
struct Quoter<'a> {
    /// `None` is the fixed arm.
    attention: Option<&'a Attention>,
}

impl BacktestStrategy for Quoter<'_> {
    fn on_tick(&mut self, tick: &MarketTick, position: &InventoryPosition) -> Option<Quote> {
        let spike = self
            .attention
            .and_then(|attention| attention.signal(tick.timestamp / DAY_MS))
            .is_some_and(|signal| signal.spike);
        let mid = tick.mid_price();
        let half = mid * HALF_SPREAD;
        let center = mid - position.quantity * half * SKEW;
        let half = if spike { half * WIDEN } else { half };
        Some(Quote {
            bid_price: center - half,
            bid_size: SIZE,
            ask_price: center + half,
            ask_size: SIZE,
            timestamp: tick.timestamp,
        })
    }

    fn on_fill(&mut self, _fill: &SimulatedFill) {}

    fn reset(&mut self) {}
}

fn run(ticks: &[MarketTick], attention: Option<&Attention>) -> BacktestResult {
    let config = BacktestConfig::default()
        .with_fee_rate(FEE)
        .with_tick_size(dec!(0.00001))
        .with_default_order_size(SIZE);
    let data = VecDataSource::new(ticks.to_vec());
    BacktestEngine::new(config, Quoter { attention }, data).run()
}

/// One tick a minute over the days that can read the counts, from a seeded random walk.
fn synthetic_ticks(attention: &Attention) -> Vec<MarketTick> {
    let (Some(&first), Some(&last)) = (
        attention.counts.keys().next(),
        attention.counts.keys().next_back(),
    ) else {
        return Vec::new();
    };
    let mut state = 0x5EED_u64;
    let mut mid = dec!(100);
    let mut ticks = Vec::new();
    for day in first + DELAY_DAYS..=last + DELAY_DAYS {
        for minute in 0..DAY_MS / 60_000 {
            // A linear congruential step: enough for a demonstration path.
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            mid += Decimal::from((state >> 33) % 17) * dec!(0.01) - dec!(0.08);
            let timestamp = day * DAY_MS + minute * 60_000;
            let (bid, ask) = (mid - dec!(0.01), mid + dec!(0.01));
            ticks.push(MarketTick::new(timestamp, bid, SIZE, ask, SIZE));
        }
    }
    ticks
}

/// Parses `timestamp_ms,bid,ask` rows, skipping a header line.
fn parse_ticks(text: &str) -> Result<Vec<MarketTick>, String> {
    let mut ticks: Vec<MarketTick> = Vec::new();
    for (index, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || (index == 0 && line.starts_with("timestamp")) {
            continue;
        }
        let bad = || format!("ticks line {}: expected timestamp_ms,bid,ask", index + 1);
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        let [timestamp, bid, ask] = fields[..] else {
            return Err(bad());
        };
        let timestamp: u64 = timestamp.parse().map_err(|_| bad())?;
        let bid: Decimal = bid.parse().map_err(|_| bad())?;
        let ask: Decimal = ask.parse().map_err(|_| bad())?;
        if bid <= Decimal::ZERO || ask < bid {
            return Err(bad());
        }
        if ticks.last().is_some_and(|last| last.timestamp > timestamp) {
            return Err(format!("ticks line {}: out of time order", index + 1));
        }
        ticks.push(MarketTick::new(timestamp, bid, SIZE, ask, SIZE));
    }
    Ok(ticks)
}

/// The signal of every day that has ticks, and the two runs over the same ticks.
fn report(attention: &Attention, ticks: &[MarketTick]) -> String {
    let mut lines = vec![format!(
        "{} ({}), {} daily counts",
        attention.identifier,
        attention.class,
        attention.counts.len()
    )];
    let mut days: Vec<u64> = ticks.iter().map(|tick| tick.timestamp / DAY_MS).collect();
    days.dedup();
    for day in days {
        let line = match attention.signal(day) {
            None => "no recent count, not widened".to_owned(),
            Some(signal) => {
                let read = date_of(signal.day);
                match signal.ratio {
                    None => format!("reads {read}: too few earlier days, not widened"),
                    Some(ratio) if signal.spike => {
                        format!("reads {read}: {ratio:.2}x usual, widened")
                    }
                    Some(ratio) => format!("reads {read}: {ratio:.2}x usual, not widened"),
                }
            }
        };
        lines.push(format!("{}  {line}", date_of(day)));
    }
    for (name, arm) in [("fixed", None), ("widened", Some(attention))] {
        let result = run(ticks, arm);
        lines.push(format!(
            "{name:<8} fills {:>6}  net PnL {:>12}  max drawdown {}  max position {}",
            result.num_trades,
            result.net_pnl.round_dp(4),
            result.max_drawdown.round_dp(4),
            result.max_position
        ));
    }
    lines.join("\n")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let Some(mentions) = args.next() else {
        return Err("usage: attention_spread <mentions.json> [ticks.csv]".into());
    };
    let attention = Attention::parse(&std::fs::read_to_string(mentions)?)?;
    let ticks = match args.next() {
        Some(path) => parse_ticks(&std::fs::read_to_string(path)?)?,
        None => {
            println!("SYNTHETIC prices: this run says nothing about a market.");
            synthetic_ticks(&attention)
        }
    };
    println!("{}", report(&attention, &ticks));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mocked response of 7 daily points from `first`. The counts are invented.
    fn body(class: &str, first: &str, values: [Option<u64>; 7]) -> String {
        let first = day_of(first).unwrap();
        let series: Vec<Value> = values
            .iter()
            .zip(first..)
            .map(|(value, day)| serde_json::json!({"date": date_of(day), "value": value}))
            .collect();
        serde_json::json!({
            "success": true,
            "data": {
                "asset": {"class": class, "identifier": "demo", "name": "Demo"},
                "kind": "mentions",
                "unit": "mentions per day",
                "days": 7,
                "series": series
            },
            "meta": null
        })
        .to_string()
    }

    fn attention(class: &str, first: &str, values: [u64; 7]) -> Attention {
        Attention::parse(&body(class, first, values.map(Some))).unwrap()
    }

    fn signal_on(attention: &Attention, date: &str) -> Option<Signal> {
        attention.signal(day_of(date).unwrap())
    }

    #[test]
    fn dates_round_trip() {
        for (date, day) in [("1970-01-01", 0), ("2024-02-29", 19_782)] {
            assert_eq!(day_of(date), Some(day));
            assert_eq!(date_of(day), date);
        }
        assert_eq!(date_of(day_of("2026-12-31").unwrap()), "2026-12-31");
        assert_eq!(day_of("2026-13-01"), None);
        // Saturday and Monday.
        assert!(is_weekend(day_of("2026-12-19").unwrap()));
        assert!(!is_weekend(day_of("2026-12-21").unwrap()));
    }

    #[test]
    fn a_spike_widens_only_once_its_count_can_be_known() {
        // 2026-12-15 to 12-21: the response ends the day before yesterday of a 12-23 run.
        let attention = attention("crypto", "2026-12-15", [100, 110, 90, 100, 105, 95, 400]);
        let last = signal_on(&attention, "2026-12-23").unwrap();
        assert_eq!(date_of(last.day), "2026-12-21");
        assert!(last.spike);
        assert!(!signal_on(&attention, "2026-12-22").unwrap().spike);
    }

    #[test]
    fn a_short_history_is_never_a_spike() {
        let attention = attention("crypto", "2026-12-15", [1, 1, 900, 1, 1, 1, 1]);
        // 12-17 has only two days before it.
        let signal = signal_on(&attention, "2026-12-19").unwrap();
        assert_eq!((signal.ratio, signal.spike), (None, false));
    }

    #[test]
    fn quiet_weekends_neither_signal_nor_lower_the_baseline() {
        // Windows of 7 days ending on each day of a week, with a plain weekly pattern.
        for end in day_of("2026-12-14").unwrap()..=day_of("2026-12-20").unwrap() {
            let first = end - 6;
            let values = std::array::from_fn(|i| {
                Some(if is_weekend(first + i as u64) {
                    250
                } else {
                    1000
                })
            });
            let attention = Attention::parse(&body("stock", &date_of(first), values)).unwrap();
            for day in first..=end + OLDEST_DAYS {
                if let Some(signal) = attention.signal(day) {
                    assert!(!is_weekend(signal.day));
                    assert!(!signal.spike);
                    assert!(signal.ratio.is_none_or(|ratio| ratio == 1.0));
                }
            }
        }
    }

    #[test]
    fn a_weekday_spike_of_a_stock_carries_over_the_weekend() {
        // Monday 12-14 to Sunday 12-20, with the spike on Friday.
        let attention = attention("stock", "2026-12-14", [100, 100, 100, 100, 300, 20, 20]);
        for date in ["2026-12-20", "2026-12-21", "2026-12-22"] {
            let signal = signal_on(&attention, date).unwrap();
            assert_eq!(date_of(signal.day), "2026-12-18");
            assert!(signal.spike);
        }
        // By Wednesday the count is too old to act on.
        assert_eq!(signal_on(&attention, "2026-12-23"), None);
    }

    #[test]
    fn a_null_count_is_skipped_and_not_read_as_zero() {
        let values = [Some(100), None, Some(100), None, Some(100), None, Some(100)];
        let attention = Attention::parse(&body("crypto", "2026-12-15", values)).unwrap();
        assert_eq!(attention.counts.len(), 4);
        let signal = signal_on(&attention, "2026-12-23").unwrap();
        assert_eq!(signal.ratio, Some(1.0));
        // A missing day reads the one before it.
        let signal = signal_on(&attention, "2026-12-22").unwrap();
        assert_eq!(date_of(signal.day), "2026-12-19");
    }

    #[test]
    fn an_error_body_is_reported() {
        let body = r#"{"success": false, "error": {"message": "invalid key"}}"#;
        assert_eq!(
            Attention::parse(body).unwrap_err(),
            "AssetFeed: invalid key"
        );
        assert!(Attention::parse("<html>").is_err());
    }

    #[test]
    fn a_refused_key_is_explained() {
        // The error bodies the API sends with HTTP 401, 403 and 429.
        for (code, expected) in [
            ("unauthenticated", "was not accepted"),
            ("invalid_api_key", "was not accepted"),
            ("tier_restricted", "does not include that many days"),
            ("credits_exhausted", "no requests left"),
            ("insufficient_credits", "no requests left"),
            ("rate_limited", "no requests left"),
        ] {
            let body = serde_json::json!({
                "success": false,
                "error": {"code": code, "message": "server text"}
            });
            let error = Attention::parse(&body.to_string()).unwrap_err();
            assert!(error.contains(expected), "{code}: {error}");
        }
    }

    #[test]
    fn the_arms_differ_only_after_a_spike() {
        let calm = attention("crypto", "2026-12-15", [100; 7]);
        let ticks = synthetic_ticks(&calm);
        assert_eq!(run(&ticks, None).net_pnl, run(&ticks, Some(&calm)).net_pnl);

        let spiky = attention("crypto", "2026-12-15", [100, 100, 100, 100, 900, 100, 100]);
        let (fixed, widened) = (run(&ticks, None), run(&ticks, Some(&spiky)));
        assert!(fixed.num_trades > widened.num_trades);
        assert!(widened.num_trades > 0);
        assert!(report(&spiky, &ticks).contains("9.00x usual, widened"));
    }

    #[test]
    fn own_ticks_are_parsed_and_checked() {
        let ticks = parse_ticks("timestamp_ms,bid,ask\n1,99.5,100.5\n2,99,101\n").unwrap();
        assert_eq!(ticks.len(), 2);
        assert_eq!(ticks[0].mid_price(), dec!(100));
        for bad in ["1,2", "1,101,100", "2,1,2\n1,1,2"] {
            assert!(parse_ticks(bad).is_err(), "{bad}");
        }
    }
}
