#[cfg(test)]
mod tests {
    use plato_backtest::*;

    // ---- ConfusionMatrix ----

    #[test]
    fn confusion_matrix_from_predictions() {
        let actual = vec![true, false, true, true, false];
        let predicted = vec![true, false, false, true, true];
        let cm = ConfusionMatrix::from_predictions(&actual, &predicted);
        assert_eq!(cm.tp, 2);
        assert_eq!(cm.tn, 1);
        assert_eq!(cm.fp, 1);
        assert_eq!(cm.r#fn, 1);
    }

    #[test]
    fn confusion_matrix_accuracy() {
        let cm = ConfusionMatrix { tp: 4, fp: 1, tn: 3, r#fn: 2 };
        let acc = cm.accuracy();
        assert!((acc - 0.7).abs() < 1e-9);
    }

    #[test]
    fn confusion_matrix_precision() {
        let cm = ConfusionMatrix { tp: 3, fp: 1, tn: 5, r#fn: 1 };
        let prec = cm.precision();
        assert!((prec - 0.75).abs() < 1e-9);
    }

    #[test]
    fn confusion_matrix_recall() {
        let cm = ConfusionMatrix { tp: 3, fp: 1, tn: 5, r#fn: 2 };
        let rec = cm.recall();
        assert!((rec - 0.6).abs() < 1e-9);
    }

    #[test]
    fn confusion_matrix_f1() {
        let cm = ConfusionMatrix { tp: 2, fp: 1, tn: 4, r#fn: 1 };
        let f1 = cm.f1();
        // precision=2/3, recall=2/3, f1=2/3
        assert!((f1 - (2.0 / 3.0)).abs() < 1e-9);
    }

    #[test]
    fn matthews_coefficient_perfect() {
        let cm = ConfusionMatrix { tp: 5, fp: 0, tn: 5, r#fn: 0 };
        let mcc = cm.matthews_coefficient();
        assert!((mcc - 1.0).abs() < 1e-9);
    }

    #[test]
    fn matthews_coefficient_worst() {
        let cm = ConfusionMatrix { tp: 0, fp: 5, tn: 0, r#fn: 5 };
        let mcc = cm.matthews_coefficient();
        assert!((mcc - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn matthews_coefficient_random() {
        let cm = ConfusionMatrix { tp: 2, fp: 2, tn: 2, r#fn: 2 };
        let mcc = cm.matthews_coefficient();
        assert!(mcc.abs() < 1e-9);
    }

    // ---- BacktestResult metrics ----

    #[test]
    fn backtest_result_accuracy() {
        let r = BacktestResult {
            total_predictions: 100,
            correct: 85,
            accuracy: 0.85,
            false_positives: 5,
            false_negatives: 10,
            latency_ms: 12.0,
        };
        assert!((r.accuracy() - 0.85).abs() < 1e-9);
    }

    #[test]
    fn backtest_result_precision_recall_f1() {
        let r = BacktestResult {
            total_predictions: 20,
            correct: 10,
            accuracy: 0.5,
            false_positives: 2,
            false_negatives: 8,
            latency_ms: 5.0,
        };
        // precision = 10/(10+2) = 10/12
        assert!((r.precision() - (10.0 / 12.0)).abs() < 1e-9);
        // recall = 10/(10+8) = 10/18
        assert!((r.recall() - (10.0 / 18.0)).abs() < 1e-9);
        let f1 = r.f1_score();
        assert!(f1 > 0.0 && f1 < 1.0);
    }

    // ---- Edge cases ----

    #[test]
    fn all_positive_prediction() {
        let actual = vec![true; 10];
        let predicted = vec![true; 10];
        let cm = ConfusionMatrix::from_predictions(&actual, &predicted);
        assert_eq!(cm.tp, 10);
        assert_eq!(cm.fp, 0);
        assert_eq!(cm.tn, 0);
        assert_eq!(cm.r#fn, 0);
        assert!((cm.accuracy() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn all_negative_prediction() {
        let actual = vec![false; 10];
        let predicted = vec![false; 10];
        let cm = ConfusionMatrix::from_predictions(&actual, &predicted);
        assert_eq!(cm.tn, 10);
        assert!((cm.accuracy() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn perfect_prediction() {
        let actual = vec![true, false, true, false, true];
        let predicted = vec![true, false, true, false, true];
        let cm = ConfusionMatrix::from_predictions(&actual, &predicted);
        assert!((cm.accuracy() - 1.0).abs() < 1e-9);
        assert!((cm.f1() - 1.0).abs() < 1e-9);
        assert!((cm.matthews_coefficient() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn worst_prediction() {
        let actual = vec![true, false, true, false];
        let predicted = vec![false, true, false, true];
        let cm = ConfusionMatrix::from_predictions(&actual, &predicted);
        assert!((cm.accuracy() - 0.0).abs() < 1e-9);
        assert!((cm.matthews_coefficient() - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn empty_prediction() {
        let actual: Vec<bool> = vec![];
        let predicted: Vec<bool> = vec![];
        let cm = ConfusionMatrix::from_predictions(&actual, &predicted);
        assert_eq!(cm.tp, 0);
        assert_eq!(cm.fp, 0);
        assert_eq!(cm.tn, 0);
        assert_eq!(cm.r#fn, 0);
    }

    // ---- Layer simulation ----

    #[test]
    fn single_layer_simulation() {
        let data: Vec<(f64, bool)> = vec![
            (0.9, true),
            (0.2, false),
            (0.8, true),
            (0.1, false),
            (0.7, true),
        ];
        let result = simulate_layer(&data, 0.5);
        assert_eq!(result.resolved, 3); // 0.9, 0.8, 0.7
        assert_eq!(result.escalated, 2); // 0.2, 0.1
    }

    #[test]
    fn multi_layer_chain() {
        let data: Vec<(f64, bool)> = vec![
            (0.3, true),
            (0.1, false),
            (0.5, true),
            (0.9, true),
        ];
        let layers = vec![
            SignalChainLayer {
                name: "layer1".into(),
                threshold: 0.6,
                escalation_rate: 0.2,
            },
            SignalChainLayer {
                name: "layer2".into(),
                threshold: 0.5,
                escalation_rate: 0.1,
            },
        ];
        let results = simulate_chain(&data, &layers);
        assert_eq!(results.len(), 2);
        // Layer1: 0.9 >= 0.6 resolved (1), rest escalated (3)
        assert_eq!(results[0].layer_name, "layer1");
        assert_eq!(results[0].resolved, 1);
        assert_eq!(results[0].escalated, 3);
        // Layer2 gets escalated items with boosted values: 0.3+0.2=0.5, 0.1+0.2=0.3, 0.5+0.2=0.7
        // threshold 0.5: 0.5 >= 0.5 resolved, 0.3 escalated, 0.7 >= 0.5 resolved → 2 resolved, 1 escalated
        assert_eq!(results[1].layer_name, "layer2");
        assert_eq!(results[1].resolved, 2);
        assert_eq!(results[1].escalated, 1);
    }

    // ---- Walk-forward ----

    #[test]
    fn walk_forward_produces_results() {
        let data: Vec<f64> = (0..200).map(|i| (i as f64).sin()).collect();
        let labels: Vec<bool> = data.iter().map(|&v| v > 0.5).collect();
        let results = walk_forward_validate(&data, &labels, 50, 0.3);
        assert!(!results.is_empty());
        for r in &results {
            assert_eq!(r.total_predictions, 50);
        }
    }

    #[test]
    fn walk_forward_window_too_large() {
        let data = vec![1.0, 2.0, 3.0];
        let labels = vec![false, false, true];
        let results = walk_forward_validate(&data, &labels, 5, 0.5);
        assert!(results.is_empty());
    }

    // ---- Cumulative accuracy ----

    #[test]
    fn cumulative_accuracy_tracks_improvement() {
        let results = vec![
            BacktestResult {
                total_predictions: 10,
                correct: 5,
                accuracy: 0.5,
                false_positives: 2,
                false_negatives: 3,
                latency_ms: 1.0,
            },
            BacktestResult {
                total_predictions: 10,
                correct: 8,
                accuracy: 0.8,
                false_positives: 1,
                false_negatives: 1,
                latency_ms: 1.0,
            },
        ];
        let cum = cumulative_accuracy(&results);
        assert_eq!(cum.len(), 2);
        assert_eq!(cum[0].0, 10);
        assert!((cum[0].1 - 0.5).abs() < 1e-9);
        assert_eq!(cum[1].0, 20);
        assert!((cum[1].1 - 0.65).abs() < 1e-9);
    }

    // ---- Train/test split ----

    #[test]
    fn train_test_split_ratio() {
        let data: Vec<i32> = (0..100).collect();
        let (train, test) = train_test_split(&data, 0.8);
        assert_eq!(train.len(), 80);
        assert_eq!(test.len(), 20);
    }

    // ---- Threshold sweep ----

    #[test]
    fn threshold_sweep_finds_optimal() {
        let data: Vec<f64> = (0..200).map(|i| (i as f64 * 0.1).sin()).collect();
        let labels: Vec<bool> = data.iter().map(|&v| v > 0.3).collect();
        let thresholds = vec![0.0, 0.1, 0.2, 0.3, 0.5, 1.0];
        let sweep = threshold_sweep(&data, &labels, &thresholds);
        assert_eq!(sweep.len(), 6);
        // Check that at least one threshold gives non-zero accuracy
        assert!(sweep.iter().any(|&(_, acc)| acc > 0.0));
    }

    // ---- Serde roundtrip ----

    #[test]
    fn serde_roundtrip_config() {
        let config = BacktestConfig {
            train_ratio: 0.7,
            walk_forward: true,
            window_size: 200,
        };
        let json = serde_json::to_string(&config).unwrap();
        let back: BacktestConfig = serde_json::from_str(&json).unwrap();
        assert!((back.train_ratio - 0.7).abs() < 1e-9);
        assert!(back.walk_forward);
        assert_eq!(back.window_size, 200);
    }
}
