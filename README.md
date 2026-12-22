[![Dual License](https://img.shields.io/badge/license-MIT-blue)](./LICENSE)
[![Crates.io](https://img.shields.io/crates/v/market-maker-rs.svg)](https://crates.io/crates/market-maker-rs)
[![Downloads](https://img.shields.io/crates/d/market-maker-rs.svg)](https://crates.io/crates/market-maker-rs)
[![Stars](https://img.shields.io/github/stars/joaquinbejar/market-maker-rs.svg)](https://github.com/joaquinbejar/market-maker-rs/stargazers)
[![Issues](https://img.shields.io/github/issues/joaquinbejar/market-maker-rs.svg)](https://github.com/joaquinbejar/market-maker-rs/issues)
[![PRs](https://img.shields.io/github/issues-pr/joaquinbejar/market-maker-rs.svg)](https://github.com/joaquinbejar/market-maker-rs/pulls)

[![Build Status](https://img.shields.io/github/workflow/status/joaquinbejar/market-maker-rs/CI)](https://github.com/joaquinbejar/market-maker-rs/actions)
[![Coverage](https://img.shields.io/codecov/c/github/joaquinbejar/market-maker-rs)](https://codecov.io/gh/joaquinbejar/market-maker-rs)
[![Dependencies](https://img.shields.io/librariesio/github/joaquinbejar/market-maker-rs)](https://libraries.io/github/joaquinbejar/market-maker-rs)
[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://docs.rs/market-maker-rs)



## Market Making Library

A comprehensive Rust library implementing quantitative market making strategies based on
the Avellaneda-Stoikov model and extensions. It provides components for building
automated market making systems, causal backtests of them, and a deterministic kernel
that an external reinforcement learning trainer can step.

A live deployment still needs its own exchange connectivity, monitoring and validation:
the results in this repository are simulations and replays, not evidence of profit.

### Overview

Market making is the practice of simultaneously providing buy (bid) and sell (ask) quotes
in a financial market. The market maker profits from the bid-ask spread while providing
liquidity to the market.

#### Key Challenges Addressed

- **Inventory Risk**: Dynamic quote skewing based on position
- **Adverse Selection**: Order flow toxicity detection with VPIN
- **Optimal Pricing**: Stochastic control theory for spread optimization
- **Risk Management**: Circuit breakers, drawdown limits, and position controls
- **Multi-Asset**: Correlation-aware portfolio risk management
- **Options Market Making**: Greeks-aware quoting with delta hedging

### Features

#### Strategy Models

- **Avellaneda-Stoikov**: Classic optimal market making with reservation price
- **GLFT**: Guéant-Lehalle-Fernandez-Tapia optimal quotes with a bounded inventory (exact solution and closed form)
- **Grid Trading**: Multi-level order placement with geometric/arithmetic spacing
- **Adaptive Spread**: Dynamic spread adjustment based on order book imbalance
- **Depth-Based Offering**: Size adjustment based on market depth
- **Signal Quotes**: Causal, bounded quote adjustment from order book imbalance (`strategy::signal_quote`)
- **Walk-Forward Calibration**: Chronological splits and causal calibration, with venues that close (`strategy::walk_forward`)
- **Joint Quotes**: Closed-form quotes for correlated assets (feature `multi-underlying`)

#### Risk Management

- **Position Limits**: Maximum inventory size controls
- **Notional Limits**: Maximum value at risk
- **Circuit Breakers**: Automatic trading halts on adverse conditions
- **Drawdown Tracking**: Peak-to-trough monitoring with configurable limits
- **Alert System**: Configurable alerts for critical events
- **Portfolio Risk**: Correlation matrix and multi-asset VaR

#### Analytics

- **Order Flow Analysis**: Trade flow imbalance and toxicity metrics
- **VPIN Calculator**: Volume-synchronized probability of informed trading
- **Order Intensity Estimation**: Fill rate modeling for parameter calibration
- **Live Metrics**: Real-time operational metrics with atomic counters
- **Prometheus Export**: Optional metrics export with Grafana dashboard
- **Micro-Price**: Stoikov's micro-price (`analytics::micro_price`)

#### Backtesting

- **Event-Driven Engine**: Tick-by-tick simulation
- **Fill Models**: Immediate, queue position, probabilistic, market impact
- **Performance Metrics**: Sharpe, Sortino, Calmar, max drawdown, profit factor
- **Slippage Models**: Fixed, percentage, volatility-based
- **Evaluation Harness**: Experiments that compare strategies under one set of rules, metric
  attribution, fee scenarios and block bootstrap intervals (`backtest::evaluation`)
- **Order Flow Simulators**: A seedable queue-reactive simulator, with an opt-in reference that
  reacts to the agent (`backtest::queue_reactive`), and the QRH-I queue-reactive Hawkes model
  with seasonality (`backtest::hawkes`)
- **Hyperliquid Replay**: Decoders for its streams and a rebuilt book sampled on a time grid
  (`backtest::hyperliquid`, feature `serde`)
- **Derivative Contracts**: Several dated futures against one ledger, perpetual funding,
  contract lifecycle and initial margin before an order (features `margin` and `instruments`)

#### Execution

- **Exchange Connector Trait**: Abstract interface for any exchange
- **Order Manager**: Order lifecycle management with state tracking
- **Latency Tracking**: Histogram-based latency measurement
- **Mock Connector**: Testing without real exchange connectivity
- **OrderBook-rs Connector**: Integration with lock-free order book

#### Options Market Making (Feature: `options`)

- **Greeks Calculation**: Delta, gamma, theta, vega, rho via OptionStratLib
- **Portfolio Greeks**: Aggregation across multiple positions
- **Greeks-Aware Quoting**: Spread adjustment based on gamma exposure
- **Delta Hedging**: Automatic hedge order generation
- **Risk Management**: Greeks-based limits and circuit breakers
- **Auto-Hedging**: Configurable triggers for delta neutralization

#### Option Chain Integration (Feature: `chain`)

- **Multi-Strike Quoting**: Quote all strikes in an expiration
- **Chain-Level Risk**: Aggregate Greeks across the chain
- **ATM Detection**: Automatic spread adjustment for ATM options
- **Chain Risk Manager**: Chain-wide limits and hedging

#### Reinforcement Learning Support (Features: `kernel`, `rl`)

- **Financial Kernel**: The backtest loop as a resumable, `Copy` state machine with a canonical
  encoding, exactly equivalent to the engine inside its documented subset
- **Versioned Spaces**: Observations, actions, masks and a `Decimal` reward that reconciles with
  the evaluation harness
- **Quote Control**: Cancel-only actions and quotes that expire at the venue, exact in venue time
- **Hedging**: A hedge lane in a second instrument, and a balance gate through `margin-rs`
- **Residual Policies**: Corrections on top of a classical quote
- **Python Bridge**: `bridges/python`, a nested crate outside this package, for external trainers

#### Options, Surfaces and Settlement (Feature: `options`)

- **Pricing**: European option valuation (`options::pricing`)
- **Volatility Surfaces**: SVI slices and surfaces, calibration and upstream surfaces (`options::surface`)
- **Settlement**: Option positions held and settled in a `margin-rs` ledger (`options::settlement`, with `margin`)

#### Parameter Calibration

- **Risk Aversion (γ)**: Calibration from inventory half-life
- **Order Intensity (k)**: Estimation from historical fill rates
- **Volatility Regimes**: Automatic detection and parameter adjustment

### The Avellaneda-Stoikov Model

The Avellaneda-Stoikov model (2008) solves the optimal market making problem using
stochastic control theory. Key formulas:

#### Reservation Price
```
r = s - q × γ × σ² × (T - t)
```

#### Optimal Spread
```
spread = γ × σ² × (T - t) + (2/γ) × ln(1 + γ/k)
```

Where:
- `s`: Mid price
- `q`: Current inventory
- `γ`: Risk aversion parameter
- `σ`: Volatility
- `T - t`: Time remaining
- `k`: Order arrival intensity

### Modules

- [`strategy`]: Quote generation algorithms (A-S, GLFT, Grid, Adaptive)
- [`position`]: Inventory tracking and PnL management
- [`market_state`]: Market data and volatility estimation
- [`risk`]: Limits, circuit breakers, alerts, and portfolio risk
- [`analytics`]: Order flow, VPIN, intensity estimation, live metrics
- [`execution`]: Exchange connectivity, order management, latency tracking
- [`backtest`]: Historical simulation with fill models and metrics
- [`types`]: Common types, decimals, and error definitions
- [`prelude`]: Convenient re-exports of commonly used types
- `options`: Options pricing, surfaces, Greeks, settlement and market making (feature: `options`)
- `chain`: Option chain integration and multi-strike quoting (feature: `chain`)
- `api`: REST/WebSocket API layer (feature: `api`)
- `persistence`: Data persistence layer (feature: `persistence`)
- `multi_underlying`: Multi-asset management and closed-form joint quotes (feature: `multi-underlying`; with `margin`, each quote through a `margin-rs` gate)
- `events`: Event broadcasting system (feature: `events`)
- `data_feeds`: Real-time market data feeds (feature: `data-feeds`)
- `l3`: Order by order book reconstruction with a quality manifest and
  declared queue limits (feature: `l3`)
- `instruments`: Contract specifications shared with `margin-rs` and
  `arbitrage-rs`, and their conversion into `margin-rs` instruments
  (feature: `instruments`, with `margin` for the conversion), and the net edge
  of a spot and a dated future, a calendar spread under an assumed exit and a
  roll plan (feature: `arbitrage`)
- `rl`: Versioned observation, action and reward spaces over the kernel (feature: `rl`)

### Quick Start

```rust
use market_maker_rs::prelude::*;

// Calculate optimal quotes using Avellaneda-Stoikov
let mid_price = dec!(100.0);
let inventory = dec!(5.0);
let risk_aversion = dec!(0.5);    // γ
let volatility = dec!(0.02);
let time_to_terminal_ms = 3600_000; // 1 hour
let order_intensity = dec!(1.5);  // k

let (bid, ask) = market_maker_rs::strategy::avellaneda_stoikov::calculate_optimal_quotes(
    mid_price,
    inventory,
    risk_aversion,
    volatility,
    time_to_terminal_ms,
    order_intensity,
).unwrap();

println!("Bid: {}, Ask: {}", bid, ask);
```

### Shared Types

The order direction and the option style are the shared enums of the
`financial_types` crate, also used by `margin-rs`, `arbitrage-rs` and
OptionStratLib, and re-exported from the [`prelude`]:

- `Action` (`Buy`/`Sell`) for every order, fill and query side. It also
  has an `Other` variant, which this crate does not support: methods that
  take or process an order, a fill or a side return
  `MMError::UnsupportedAction` for it, before changing anything; a
  pretrade check rejects the order; and a pretrade policy that receives a
  fill with that side also latches a fault and rejects every later order
  until it is reset.
- `OptionStyle` (`Call`/`Put`).

`financial_types` derives `serde` unconditionally, so `serde` is compiled
even with no features enabled; the `serde` feature still gates this
crate's own serialization support.

### Feature Flags

- `prometheus`: Enable Prometheus metrics export (adds `prometheus`, `hyper`, `tokio` dependencies)
- `serde`: Enable serialization/deserialization for all types
- `options`: Enable OptionStratLib integration for options pricing and Greeks calculation
- `chain`: Enable Option-Chain-OrderBook integration (includes `options`)
- `api`: Enable REST/WebSocket API layer with OpenAPI documentation
- `persistence`: Enable persistence layer for market maker data
- `multi-underlying`: Enable multi-asset management with correlation tracking
- `events`: Enable event broadcasting system for real-time updates
- `margin`: Use `margin-rs` in the backtest: its exact ledger as the fill
  accountant (`backtest::MarginLedgerAccountant`) and its risk gate as the
  pretrade policy (`backtest::MarginAccount`)
- `data-feeds`: Enable real-time market data feed abstractions
- `l3`: Enable order by order (L3) book reconstruction: snapshot and
  sequenced messages, fail closed on gaps and inconsistencies, a quality
  manifest, and volume ahead under declared hypotheses (no dependencies)
- `instruments`: Contract specifications from `financial_types`
  (`instruments` module): validated specifications, exact money and
  dated venue snapshots, and orders and fills checked against them
  (`instruments::orders`); with `margin` too, their conversion into
  `margin-rs` instruments and executions (`instruments::margin`), and several
  dated futures in one backtest run against one ledger
  (`backtest::contracts`). Both
  together need
  `margin-rs` 0.1.1 or later: Cargo does not upgrade a lockfile at 0.1.0
  by itself, so run `cargo update -p margin-rs`
- `arbitrage`: The net edge of a spot and a linear dated future
  (`instruments::basis`), through `arbitrage-rs`, whose types stay out of this
  crate's public API, a calendar spread under an assumed exit
  (`instruments::calendar`), and a two contract roll plan (`instruments::roll`),
  checked against a ledger and run in a backtest (`instruments::roll::run`) with
  `margin` too; implies `instruments`
- `kernel`: The financial environment kernel (`backtest::kernel`): the
  backtest engine's loop as a resumable, `Copy` state machine with a
  canonical encoding, an agent-safe observation and an admission mask,
  exactly equivalent to the engine inside its documented subset. Meant to
  be stepped by an external RL trainer through a bridge crate. No extra
  dependencies.
- `rl`: Versioned observation, action and reward spaces over the kernel (`rl`),
  for an external RL trainer or engine: features a real agent could know, masks
  apart from the hard limits, and a `Decimal` reward that reconciles with
  `backtest::evaluation`, with the `f32` derived from it. Implies `kernel`.

### Research Status

The 0.7.0 cycle added an out-of-sample research program under `bridges/python/experiments`,
which is not part of the published crate. The studies fix their designs in advance, disclose
any exception, such as a holdout that had been read before, and report negative results. So
far no learned policy has been shown to beat the best classical comparator out of sample, so
the crate recommends none. Most of these studies are synthetic, and some remain open: treat
their conclusions as limited to the setting each report states.

The consolidated report, with the evidence and product matrices and the open gaps, is
`doc/RESEARCH_CONSOLIDATION.md` in the repository.

### Examples

#### Risk Management

```rust
use market_maker_rs::prelude::*;

// Set up position limits
let limits = RiskLimits::new(
    dec!(100.0),   // max 100 units position
    dec!(10000.0), // max $10,000 notional
    dec!(0.5),     // 50% scaling factor
).unwrap();

// Check if order is allowed
let allowed = limits.check_order(dec!(50.0), dec!(10.0), dec!(100.0)).unwrap();

// Circuit breaker for automatic trading halts
let config = CircuitBreakerConfig::new(
    dec!(1000.0), // max daily loss
    dec!(0.05),   // max loss per trade (5%)
    5,            // max consecutive losses
    dec!(0.10),   // max drawdown (10%)
    300_000,      // cooldown period (5 min)
    60_000,       // loss window (1 min)
).unwrap();
let breaker = CircuitBreaker::new(config);
```

#### Backtesting

```rust
use market_maker_rs::prelude::*;

// Configure backtest
let config = BacktestConfig::default()
    .with_initial_capital(dec!(100000.0))
    .with_fee_rate(dec!(0.001))
    .with_slippage(SlippageModel::Fixed(dec!(0.01)));

// Run backtest with your strategy
let mut engine = BacktestEngine::new(config, strategy, data_source);
let result = engine.run();

println!("Net PnL: {}", result.net_pnl);
println!("Sharpe Ratio: {:?}", result.sharpe_ratio);
println!("Max Drawdown: {}", result.max_drawdown);
```

#### Portfolio Risk

```rust
use market_maker_rs::risk::portfolio::*;
use market_maker_rs::dec;

// Create correlation matrix
let btc = AssetId::new("BTC");
let eth = AssetId::new("ETH");
let mut matrix = CorrelationMatrix::new(vec![btc.clone(), eth.clone()]);
matrix.set_correlation(&btc, &eth, dec!(0.8)).unwrap();

// Calculate portfolio risk
let mut portfolio = PortfolioPosition::new();
portfolio.set_position(btc, dec!(1.0), dec!(0.05));
portfolio.set_position(eth, dec!(10.0), dec!(0.08));

let calculator = PortfolioRiskCalculator::new(matrix);
let vol = calculator.portfolio_volatility(&portfolio).unwrap();
```

#### Options Greeks (Feature: `options`)

```rust
use market_maker_rs::options::{OptionsAdapter, PortfolioGreeks, PositionGreeks};
use optionstratlib::model::option::Options;

// Calculate Greeks for an option
let greeks = OptionsAdapter::calculate_greeks(&option).unwrap();
println!("Delta: {}, Gamma: {}", greeks.delta, greeks.gamma);

// Aggregate portfolio Greeks
let mut portfolio = PortfolioGreeks::new();
portfolio.add(&greeks, dec!(10.0)).unwrap(); // 10 contracts

// Check delta neutrality
let shares_to_hedge = portfolio.shares_to_hedge(dec!(100.0)).unwrap();
```

#### Options Market Making (Feature: `options`)

```rust
use market_maker_rs::options::{
    OptionsMarketMaker, OptionsMarketMakerImpl, OptionsMarketMakerConfig,
    GreeksLimits, PortfolioGreeks,
};

// Create market maker with Greeks-aware quoting
let config = OptionsMarketMakerConfig::default();
let market_maker = OptionsMarketMakerImpl::new(config);

// Calculate Greeks-adjusted quotes
let (bid, ask) = market_maker.calculate_greeks_adjusted_quotes(
    &option,
    &portfolio_greeks,
    &risk_limits,
).unwrap();

// Get delta hedge suggestions
let hedges = market_maker.calculate_delta_hedge(
    &portfolio_greeks,
    underlying_price,
    "BTC",
).unwrap();
```

#### Greeks Risk Management (Feature: `options`)

```rust
use market_maker_rs::options::{
    GreeksRiskManager, AutoHedgerConfig, GreeksLimits, OrderDecision,
};

// Create risk manager with auto-hedging
let limits = GreeksLimits::default();
let hedger_config = AutoHedgerConfig::default();
let mut risk_manager = GreeksRiskManager::new("BTC", limits, hedger_config);

// Check if order is allowed
let decision = risk_manager.check_order(&option_greeks, dec!(10.0)).unwrap();
match decision {
    OrderDecision::Allowed => { /* proceed */ },
    OrderDecision::Scaled { new_size, .. } => { /* use scaled size */ },
    OrderDecision::Rejected { reason } => { /* reject */ },
}

// Check if hedging is needed
if risk_manager.needs_hedge().unwrap() {
    let hedge = risk_manager.calculate_hedge_order(underlying_price).unwrap();
}
```

#### Option Chain Market Making (Feature: `chain`)

```rust
use market_maker_rs::chain::{ChainMarketMaker, ChainMarketMakerConfig, ChainPricing, ChainQuoteOutcome};
use market_maker_rs::options::{Dynamics, FlatSurface, SurfacePricer, tau_from_days};
use option_chain_orderbook::orderbook::ExpirationOrderBook;
use std::sync::Arc;

// Create chain market maker
let chain = Arc::new(ExpirationOrderBook::new("BTC", expiration));
let config = ChainMarketMakerConfig::default();
let mm = ChainMarketMaker::new(chain, config);

// Valuation inputs for this expiration (surface, dynamics, rates, tau)
let pricer = SurfacePricer::new(Arc::new(FlatSurface::new(dec!(0.6))?), Dynamics::StickyMoneyness)?;
let pricing = ChainPricing::new(Arc::new(pricer), tau_from_days(dec!(30))?, dec!(0), dec!(0))?;

// Refresh all quotes across the chain: one outcome per contract
for outcome in mm.refresh_all_quotes(underlying_price, &pricing)? {
    match outcome {
        ChainQuoteOutcome::Quote(quote) => { /* publish */ }
        ChainQuoteOutcome::NotQuoted { reason, .. } => { /* withdraw any resting quote */ }
        _ => {}
    }
}

// Check chain risk status. While it does not allow quoting, the refresh
// above refuses with `MMError::QuotingHalted`.
let status = mm.check_chain_risk().unwrap();
if !status.can_quote() {
    // Withdraw resting quotes, and hedge or reconcile
}
```

#### Multi-Underlying Management (Feature: `multi-underlying`)

```rust
use market_maker_rs::multi_underlying::{
    MultiUnderlyingManager, UnderlyingConfig, CapitalAllocationStrategy,
};
use market_maker_rs::dec;

// Create manager with $1M capital
let mut manager = MultiUnderlyingManager::new(dec!(1_000_000))
    .with_allocation_strategy(CapitalAllocationStrategy::RiskParity)
    .with_max_total_delta(dec!(50000));

// Add underlyings with target weights
manager.add_underlying(UnderlyingConfig::new("BTC", dec!(0.40))).unwrap();
manager.add_underlying(UnderlyingConfig::new("ETH", dec!(0.30))).unwrap();

// Set correlations
manager.set_correlation("BTC", "ETH", dec!(0.85));

// Update market data
manager.update_price("BTC", dec!(45000));
manager.update_greeks("BTC", dec!(5.5), dec!(0.02), dec!(1500));

// Get unified risk view
let risk = manager.get_unified_risk();
println!("Total delta: {}", risk.greeks.total_dollar_delta);

// Get cross-asset hedge suggestions
let hedges = manager.get_cross_asset_hedges();
```

#### Event Broadcasting (Feature: `events`)

```rust
use market_maker_rs::events::{
    EventBroadcaster, EventBroadcasterConfig, EventFilter, EventType,
    MarketMakerEvent, Action,
};
use std::sync::Arc;

// Create broadcaster
let config = EventBroadcasterConfig::default();
let broadcaster = Arc::new(EventBroadcaster::new(config));

// Subscribe to all events
let mut all_rx = broadcaster.subscribe();

// Subscribe with filter (fills only)
let filter = EventFilter::new()
    .with_event_types([EventType::OrderFilled])
    .with_symbols(["BTC".to_string()]);
let mut filtered_rx = broadcaster.subscribe_filtered(filter);

// Broadcast an event
broadcaster.broadcast(MarketMakerEvent::OrderFilled {
    order_id: "ORD-001".to_string(),
    symbol: "BTC".to_string(),
    instrument: "BTC-PERP".to_string(),
    side: Action::Buy,
    quantity: 10,
    price: 50000,
    fee: 5,
    edge: 100,
    timestamp: 1234567890,
}).await;

// Get history for reconnection
let missed = broadcaster.get_reconnection_history(last_sequence).await;
```

## 🛠 Makefile Commands

This project includes a `Makefile` with common tasks to simplify development. Here's a list of useful commands:

### 🔧 Build & Run

```sh
make build         # Compile the project
make release       # Build in release mode
make run           # Run the main binary
```

### 🧪 Test & Quality

```sh
make test          # Run all tests
make fmt           # Format code
make fmt-check     # Check formatting without applying
make lint          # Run clippy with warnings as errors
make lint-fix      # Auto-fix lint issues
make fix           # Auto-fix Rust compiler suggestions
make check         # Run fmt-check + lint + test
```

### 📦 Packaging & Docs

```sh
make doc           # Check for missing docs via clippy
make doc-open      # Build and open Rust documentation
make create-doc    # Generate internal docs
make readme        # Regenerate README using cargo-readme
make publish       # Prepare and publish crate to crates.io
```

### 📈 Coverage & Benchmarks

```sh
make coverage            # Generate code coverage report (XML)
make coverage-html       # Generate HTML coverage report
make open-coverage       # Open HTML report
make bench               # Run benchmarks using Criterion
make bench-show          # Open benchmark report
make bench-save          # Save benchmark history snapshot
make bench-compare       # Compare benchmark runs
make bench-json          # Output benchmarks in JSON
make bench-clean         # Remove benchmark data
```

### 🧪 Git & Workflow Helpers

```sh
make git-log             # Show commits on current branch vs main
make check-spanish       # Check for Spanish words in code
make zip                 # Create zip without target/ and temp files
make tree                # Visualize project tree (excludes common clutter)
```

### 🤖 GitHub Actions (via act)

```sh
make workflow-build      # Simulate build workflow
make workflow-lint       # Simulate lint workflow
make workflow-test       # Simulate test workflow
make workflow-coverage   # Simulate coverage workflow
make workflow            # Run all workflows
```

ℹ️ Requires act for local workflow simulation and cargo-tarpaulin for coverage.

## QuantStratum

market-maker-rs is maintained by [QuantStratum](https://quantstratum.com/en), which builds exchange and trading software. See its [open source projects](https://quantstratum.com/en/open-source).

- [MatchBook demo](https://matchbook.quantstratum.com): a live order book on Solana devnet where the market makers quote with models from this crate.
- [Xynthex](https://xynthex.quantstratum.com): a deterministic exchange simulator whose baseline agents use strategies from this crate.

## Contribution and Contact

We welcome contributions to this project! If you would like to contribute, please follow these steps:

1. Fork the repository.
2. Create a new branch for your feature or bug fix.
3. Make your changes and ensure that the project still builds and all tests pass.
4. Commit your changes and push your branch to your forked repository.
5. Submit a pull request to the main repository.

If you have any questions, issues, or would like to provide feedback, please feel free to contact the project
maintainer:

### **Contact Information**
- **Author**: Joaquín Béjar García
- **Email**: jb@taunais.com
- **Telegram**: [@joaquin_bejar](https://t.me/joaquin_bejar)
- **Repository**: <https://github.com/joaquinbejar/market-maker-rs>
- **Documentation**: <https://docs.rs/market-maker-rs>


We appreciate your interest and look forward to your contributions!

**License**: MIT

<!-- related-projects:start -->
## Related projects

Repositories by the same author that this project depends on, and repositories that depend on it.

### Depends on

| Repository | Description |
|------------|-------------|
| [Option-Chain-OrderBook](https://github.com/joaquinbejar/Option-Chain-OrderBook) | Option chain order book used by the optional `chain` feature for chain-level quoting. |
| [OptionStratLib](https://github.com/joaquinbejar/OptionStratLib) | Options pricing and Greeks used by the optional `options` feature. |
| [OrderBook-rs](https://github.com/joaquinbejar/OrderBook-rs) | Limit order book and matching engine used as the core book for quoting and backtesting. |
| [arbitrage-rs](https://github.com/joaquinbejar/arbitrage-rs) | Arbitrage models used by the optional `arbitrage` feature for opportunity detection. |
| [financial_types](https://github.com/joaquinbejar/financial_types) | Fundamental financial enums and contract specifications used across the crate. |
| [margin-rs](https://github.com/joaquinbejar/margin-rs) | Risk and margin engine used by the optional `margin` feature for accounting and pretrade risk. |
| [pretty-simple-display](https://github.com/joaquinbejar/pretty-simple-display) | Derive macros for JSON display formatting used by the optional `serde` feature. |

### Used by

| Repository | Description |
|------------|-------------|
| [quotebook](https://github.com/joaquinbejar/quotebook) | RFQ on Solana with off-chain signed maker quotes; uses market-maker-rs to compute maker quotes. |

<!-- related-projects:end -->
