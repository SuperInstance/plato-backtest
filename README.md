# plato-backtest

> Backtesting framework for PLATO prediction models — walk-forward validation, confusion matrices, precision/recall/F1

## What This Does

plato-backtest evaluates prediction models against historical data. It supports simple train/test splits and walk-forward validation (rolling window). Results include accuracy, precision, recall, F1 score, confusion matrices, and latency measurements.

## The Key Idea

A model that looks great on paper might fail in production because it was tested on data it had already seen. Walk-forward validation prevents this: train on days 1-30, predict day 31. Then train on days 2-31, predict day 32. Each prediction uses only past data, just like real-time deployment.

## Install

```bash
cargo add plato-backtest
```

## Quick Start

```rust
use plato_backtest::*;

let config = BacktestConfig {
    train_ratio: 0.8,
    walk_forward: true,
    window_size: 100,
};

// Run backtest with a predictor function
let result = backtest(&data, &config, |window| {
    // Simple prediction: last value
    window.last().copied()
});

println!("Accuracy: {:.1}%", result.accuracy * 100.0);
println!("F1: {:.3}", result.f1_score());
```

## API Reference

| Type | Description |
|---|---|
| `BacktestConfig { train_ratio, walk_forward, window_size }` | Config (defaults: 80/20, no walk-forward, window=100) |
| `BacktestResult { total_predictions, correct, accuracy, false_positives, false_negatives, latency_ms }` | Results with `precision()`, `recall()`, `f1_score()` |
| `ConfusionMatrix { tp, fp, tn, fn }` | Classification breakdown. `from_predictions(actual, predicted)`. |

## Testing

22 tests: train/test split, walk-forward validation, accuracy/precision/recall/F1 computation, confusion matrix, edge cases.

## License

Apache-2.0
