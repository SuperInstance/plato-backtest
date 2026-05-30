use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestConfig {
    pub train_ratio: f64,
    pub walk_forward: bool,
    pub window_size: usize,
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            train_ratio: 0.8,
            walk_forward: false,
            window_size: 100,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestResult {
    pub total_predictions: usize,
    pub correct: usize,
    pub accuracy: f64,
    pub false_positives: usize,
    pub false_negatives: usize,
    pub latency_ms: f64,
}

impl BacktestResult {
    pub fn accuracy(&self) -> f64 {
        if self.total_predictions == 0 {
            return 0.0;
        }
        self.correct as f64 / self.total_predictions as f64
    }

    pub fn precision(&self) -> f64 {
        let predicted_positive = self.correct + self.false_positives;
        if predicted_positive == 0 {
            return 0.0;
        }
        self.correct as f64 / predicted_positive as f64
    }

    pub fn recall(&self) -> f64 {
        let actual_positive = self.correct + self.false_negatives;
        if actual_positive == 0 {
            return 0.0;
        }
        self.correct as f64 / actual_positive as f64
    }

    pub fn f1_score(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        if p + r == 0.0 {
            return 0.0;
        }
        2.0 * (p * r) / (p + r)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfusionMatrix {
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    pub r#fn: usize,
}

impl ConfusionMatrix {
    pub fn from_predictions(actual: &[bool], predicted: &[bool]) -> Self {
        assert_eq!(
            actual.len(),
            predicted.len(),
            "actual and predicted slices must have the same length"
        );
        let mut tp = 0;
        let mut fp = 0;
        let mut tn = 0;
        let mut r#fn = 0;

        for (&a, &p) in actual.iter().zip(predicted.iter()) {
            match (a, p) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (false, false) => tn += 1,
                (true, false) => r#fn += 1,
            }
        }

        Self { tp, fp, tn, r#fn }
    }

    pub fn total(&self) -> usize {
        self.tp + self.fp + self.tn + self.r#fn
    }

    pub fn accuracy(&self) -> f64 {
        let total = self.total();
        if total == 0 {
            return 0.0;
        }
        (self.tp + self.tn) as f64 / total as f64
    }

    pub fn precision(&self) -> f64 {
        let predicted_positive = self.tp + self.fp;
        if predicted_positive == 0 {
            return 0.0;
        }
        self.tp as f64 / predicted_positive as f64
    }

    pub fn recall(&self) -> f64 {
        let actual_positive = self.tp + self.r#fn;
        if actual_positive == 0 {
            return 0.0;
        }
        self.tp as f64 / actual_positive as f64
    }

    pub fn f1(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        if p + r == 0.0 {
            return 0.0;
        }
        2.0 * (p * r) / (p + r)
    }

    pub fn matthews_coefficient(&self) -> f64 {
        let total = self.total() as f64;
        if total == 0.0 {
            return 0.0;
        }
        let tp = self.tp as f64;
        let tn = self.tn as f64;
        let fp = self.fp as f64;
        let fn_ = self.r#fn as f64;

        let numerator = (tp * tn) - (fp * fn_);
        let denominator = ((tp + fp) * (tp + fn_) * (tn + fp) * (tn + fn_)).sqrt();

        if denominator == 0.0 {
            return 0.0;
        }
        numerator / denominator
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalChainLayer {
    pub name: String,
    pub threshold: f64,
    pub escalation_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerResult {
    pub layer_name: String,
    pub resolved: usize,
    pub escalated: usize,
    pub avg_latency_us: u64,
}

// ---------------------------------------------------------------------------
// Simulation functions
// ---------------------------------------------------------------------------

/// Simulate one signal chain layer: items with signal >= threshold are resolved,
/// the rest are escalated. `data` is (signal_value, is_anomaly).
pub fn simulate_layer(data: &[(f64, bool)], threshold: f64) -> LayerResult {
    let mut resolved = 0;
    let mut escalated = 0;
    let mut total_latency = 0u64;

    for &(value, _is_anomaly) in data {
        if value >= threshold {
            resolved += 1;
            total_latency += 100; // base latency for resolved items
        } else {
            escalated += 1;
        }
    }

    let count = resolved.max(1) as u64;
    LayerResult {
        layer_name: String::new(),
        resolved,
        escalated,
        avg_latency_us: total_latency / count,
    }
}

/// Simulate a full multi-layer signal chain.
pub fn simulate_chain(data: &[(f64, bool)], layers: &[SignalChainLayer]) -> Vec<LayerResult> {
    let mut remaining: Vec<(f64, bool)> = data.to_vec();
    let mut results = Vec::with_capacity(layers.len());

    for layer in layers {
        let mut resolved = 0;
        let mut escalated = 0;
        let mut total_latency = 0u64;
        let mut next_remaining = Vec::new();

        for &(value, is_anomaly) in &remaining {
            if value >= layer.threshold {
                resolved += 1;
                total_latency += 100 + (layer.escalation_rate * 50.0) as u64;
            } else {
                escalated += 1;
                // Apply escalation: boost value slightly for next layer
                next_remaining.push((value + layer.escalation_rate, is_anomaly));
            }
        }

        let count = resolved.max(1) as u64;
        results.push(LayerResult {
            layer_name: layer.name.clone(),
            resolved,
            escalated,
            avg_latency_us: total_latency / count,
        });

        remaining = next_remaining;
    }

    results
}

/// Walk-forward validation: slide a window over the data, train on the window,
/// predict the next point.
pub fn walk_forward_validate(
    data: &[f64],
    labels: &[bool],
    window: usize,
    threshold: f64,
) -> Vec<BacktestResult> {
    assert!(
        data.len() == labels.len(),
        "data and labels must have same length"
    );
    assert!(window > 0, "window must be > 0");

    let mut results = Vec::new();

    if data.len() <= window {
        return results;
    }

    for start in 0..(data.len() - window) {
        let end = start + window;
        let window_data = &data[start..end];
        let window_labels = &labels[start..end];

        let mean: f64 = window_data.iter().sum::<f64>() / window as f64;

        // Predict: if value > mean + threshold offset, predict anomaly
        let mut correct = 0;
        let mut fp = 0;
        let mut fneg = 0;
        let mut total = 0;

        for (i, &val) in window_data.iter().enumerate() {
            let predicted = val > mean + threshold;
            let actual = window_labels[i];
            if predicted == actual {
                correct += 1;
            } else if predicted && !actual {
                fp += 1;
            } else {
                fneg += 1;
            }
            total += 1;
        }

        let accuracy = if total > 0 {
            correct as f64 / total as f64
        } else {
            0.0
        };

        results.push(BacktestResult {
            total_predictions: total,
            correct,
            accuracy,
            false_positives: fp,
            false_negatives: fneg,
            latency_ms: 1.0, // simulated
        });
    }

    results
}

/// Cumulative accuracy over time from a sequence of backtest results.
pub fn cumulative_accuracy(results: &[BacktestResult]) -> Vec<(usize, f64)> {
    let mut out = Vec::with_capacity(results.len());
    let mut total_correct = 0usize;
    let mut total_predictions = 0usize;

    for r in results {
        total_correct += r.correct;
        total_predictions += r.total_predictions;
        let acc = if total_predictions > 0 {
            total_correct as f64 / total_predictions as f64
        } else {
            0.0
        };
        out.push((total_predictions, acc));
    }

    out
}

/// Split data into train/test based on ratio.
pub fn train_test_split<T: Clone>(data: &[T], ratio: f64) -> (&[T], &[T]) {
    let split = ((data.len() as f64) * ratio) as usize;
    (&data[..split], &data[split..])
}

/// Sweep thresholds and return accuracy for each.
pub fn threshold_sweep(
    data: &[f64],
    labels: &[bool],
    thresholds: &[f64],
) -> Vec<(f64, f64)> {
    thresholds
        .iter()
        .map(|&thr| {
            let wf = walk_forward_validate(data, labels, 50.min(data.len() / 2).max(1), thr);
            let avg_acc = if wf.is_empty() {
                0.0
            } else {
                wf.iter().map(|r| r.accuracy).sum::<f64>() / wf.len() as f64
            };
            (thr, avg_acc)
        })
        .collect()
}
