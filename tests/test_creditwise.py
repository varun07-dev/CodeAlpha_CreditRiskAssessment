"""Comprehensive automated tests for CREDITWISE — Credit Risk Prediction System (V3 QA)."""

from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR, BILL_COLUMNS, MODELS_DIR, PAY_AMT_COLUMNS, PAY_STATUS_COLUMNS, RAW_FEATURE_COLUMNS, RESULTS_DIR
from src.data_audit import load_dataset, split_train_test_grouped, summarize_dataset
from src.features import CreditFeatureEngineer
from src.metrics import compute_classification_metrics
from src.predict import load_prediction_bundle, predict_default_risk
from src.validation import validate_customer_input


def _sample_low_risk_customer() -> dict:
    return {
        "LIMIT_BAL": 250000,
        "SEX": 2,
        "EDUCATION": 1,
        "MARRIAGE": 2,
        "AGE": 34,
        "PAY_0": -1,
        "PAY_2": -1,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -1,
        "PAY_6": -1,
        "BILL_AMT1": 12000,
        "BILL_AMT2": 10000,
        "BILL_AMT3": 9500,
        "BILL_AMT4": 8000,
        "BILL_AMT5": 11000,
        "BILL_AMT6": 9000,
        "PAY_AMT1": 12000,
        "PAY_AMT2": 10000,
        "PAY_AMT3": 9500,
        "PAY_AMT4": 8000,
        "PAY_AMT5": 11000,
        "PAY_AMT6": 9000,
    }


def _sample_high_risk_customer() -> dict:
    return {
        "LIMIT_BAL": 30000,
        "SEX": 1,
        "EDUCATION": 3,
        "MARRIAGE": 1,
        "AGE": 28,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": 3,
        "PAY_4": 2,
        "PAY_5": 2,
        "PAY_6": 2,
        "BILL_AMT1": 29500,
        "BILL_AMT2": 29000,
        "BILL_AMT3": 28500,
        "BILL_AMT4": 28000,
        "BILL_AMT5": 27500,
        "BILL_AMT6": 27000,
        "PAY_AMT1": 0,
        "PAY_AMT2": 0,
        "PAY_AMT3": 500,
        "PAY_AMT4": 0,
        "PAY_AMT5": 500,
        "PAY_AMT6": 0,
    }


class TestDatasetAndLeakage(unittest.TestCase):
    def test_dataset_loading_and_target_mapping(self):
        df = load_dataset()
        self.assertEqual(df.shape, (30000, 24))
        self.assertNotIn("ID", df.columns)
        self.assertEqual(int(df.isnull().sum().sum()), 0)
        self.assertEqual(set(df["DEFAULT"].unique()), {0, 1})
        self.assertAlmostEqual(float(df["DEFAULT"].mean()), 0.2212, places=4)

    def test_dataset_summary_diagnostics(self):
        df = load_dataset()
        summary = summarize_dataset(df)
        self.assertEqual(summary["n_rows"], 30000)
        self.assertEqual(summary["n_features"], 23)
        self.assertEqual(summary["exact_full_duplicates"], 35)
        self.assertEqual(summary["feature_duplicate_groups"], 52)
        self.assertEqual(summary["conflicting_duplicate_groups"], 21)

    def test_grouped_split_has_zero_feature_overlap(self):
        df = load_dataset()
        X_train, X_test, y_train, y_test, _ = split_train_test_grouped(df)
        self.assertEqual(len(X_train) + len(X_test), 30000)
        train_sigs = set(map(tuple, X_train[RAW_FEATURE_COLUMNS].to_numpy()))
        test_sigs = set(map(tuple, X_test[RAW_FEATURE_COLUMNS].to_numpy()))
        self.assertEqual(len(train_sigs & test_sigs), 0)
        self.assertAlmostEqual(float(y_train.mean()), float(y_test.mean()), places=3)


class TestPreprocessingAndValidation(unittest.TestCase):
    def test_feature_engineering_consolidates_categories_and_preserves_negative_bills(self):
        sample = _sample_low_risk_customer()
        sample["EDUCATION"] = 5
        sample["MARRIAGE"] = 0
        sample["BILL_AMT1"] = -1500
        df = validate_customer_input(sample)
        eng = CreditFeatureEngineer().transform(df)
        self.assertEqual(int(eng.iloc[0]["EDUCATION_CLEAN"]), 4)
        self.assertEqual(int(eng.iloc[0]["MARRIAGE_CLEAN"]), 3)
        self.assertEqual(int(eng.iloc[0]["HAS_NEGATIVE_BILL"]), 1)
        self.assertEqual(int(eng.iloc[0]["BILL_AMT1"]), -1500)

        # Negative billing must also score cleanly through predict_default_risk
        res = predict_default_risk(sample)
        self.assertGreaterEqual(res["default_probability"], 0.0)
        self.assertLessEqual(res["default_probability"], 1.0)

    def test_missing_input_raises(self):
        bad = _sample_low_risk_customer()
        del bad["LIMIT_BAL"]
        with self.assertRaises(ValueError):
            validate_customer_input(bad)

        bad_none = _sample_low_risk_customer()
        bad_none["AGE"] = None
        with self.assertRaises(ValueError):
            validate_customer_input(bad_none)

    def test_all_invalid_input_scenarios_rejected(self):
        invalid_cases = [
            ("negative_credit_limit", {"LIMIT_BAL": -50000}),
            ("credit_limit_below_min", {"LIMIT_BAL": 500}),
            ("age_below_min", {"AGE": 18}),
            ("age_above_max", {"AGE": 120}),
            ("invalid_education_code", {"EDUCATION": 9}),
            ("invalid_marriage_code", {"MARRIAGE": 4}),
            ("invalid_sex_code", {"SEX": 3}),
            ("invalid_repayment_status_low", {"PAY_0": -5}),
            ("invalid_repayment_status_high", {"PAY_2": 12}),
            ("negative_payment_amount", {"PAY_AMT1": -100}),
            ("extremely_large_credit_limit", {"LIMIT_BAL": 10_000_000_000}),
            ("extremely_large_bill_amt", {"BILL_AMT1": 10_000_000_000}),
            ("extremely_large_pay_amt", {"PAY_AMT1": 10_000_000_000}),
            ("incorrect_type_string", {"BILL_AMT1": "not-a-number"}),
            ("incorrect_type_empty_str", {"LIMIT_BAL": ""}),
            ("incorrect_type_boolean", {"AGE": True}),
            ("incorrect_type_float_categorical", {"PAY_0": 1.5}),
            ("incorrect_type_nan", {"BILL_AMT2": float("nan")}),
        ]
        for label, patch in invalid_cases:
            payload = _sample_low_risk_customer()
            payload.update(patch)
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    validate_customer_input(payload)


class TestMetricsAndEvaluation(unittest.TestCase):
    def test_metric_calculations_match_manual_formulas(self):
        y_true = np.array([1, 1, 1, 0, 0])
        y_prob = np.array([0.9, 0.7, 0.3, 0.8, 0.2])
        m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (1, 1, 1, 2))
        self.assertAlmostEqual(m["accuracy"], 3 / 5, places=12)
        self.assertAlmostEqual(m["precision"], 2 / 3, places=12)
        self.assertAlmostEqual(m["recall"], 2 / 3, places=12)
        self.assertAlmostEqual(m["f1_score"], 2 / 3, places=12)
        self.assertAlmostEqual(m["balanced_accuracy"], (2 / 3 + 1 / 2) / 2, places=12)

    def test_saved_evaluation_artifacts_and_charts_exist(self):
        required_files = [
            RESULTS_DIR / "v2_evaluation_summary.json",
            RESULTS_DIR / "v2_model_comparison.csv",
            RESULTS_DIR / "v2_calibration_comparison.csv",
            RESULTS_DIR / "v2_threshold_sensitivity.csv",
            RESULTS_DIR / "v2_feature_importance.csv",
            RESULTS_DIR / "v1_baseline_verified_metrics.csv",
            RESULTS_DIR / "v2_roc_curves.png",
            RESULTS_DIR / "v2_pr_curves.png",
            RESULTS_DIR / "v2_calibration_curves.png",
            RESULTS_DIR / "v2_confusion_matrices.png",
            RESULTS_DIR / "v2_model_comparison.png",
            RESULTS_DIR / "v2_feature_importance.png",
            MODELS_DIR / "creditwise_selected_bundle.pkl",
        ]
        for path in required_files:
            self.assertTrue(path.exists(), f"Missing evaluation artifact: {path}")

        with open(RESULTS_DIR / "v2_evaluation_summary.json", "r", encoding="utf-8") as f:
            summary = json.load(f)
        self.assertEqual(summary["split_protocol"]["train_test_feature_overlap"], 0)
        self.assertEqual(summary["selected_model"], "Random Forest")
        self.assertAlmostEqual(float(summary["selected_threshold"]), 0.29, places=6)

        v2_df = pd.read_csv(RESULTS_DIR / "v2_model_comparison.csv")
        rf_row = v2_df[v2_df["Model"] == "Random Forest"].iloc[0]
        self.assertEqual(int(rf_row["TP"]) + int(rf_row["FN"]) + int(rf_row["FP"]) + int(rf_row["TN"]), 6000)


class TestPredictionEngineAndUI(unittest.TestCase):
    def test_model_loading_and_threshold_consistency(self):
        bundle = load_prediction_bundle()
        self.assertIn("model", bundle)
        self.assertAlmostEqual(float(bundle["threshold"]), 0.29, places=6)

        low_res = predict_default_risk(_sample_low_risk_customer())
        high_res = predict_default_risk(_sample_high_risk_customer())

        # Probability range & complement check
        for res in (low_res, high_res):
            self.assertGreaterEqual(res["default_probability"], 0.0)
            self.assertLessEqual(res["default_probability"], 1.0)
            self.assertAlmostEqual(
                res["default_probability"] + res["non_default_probability"],
                1.0,
                places=6,
            )
            self.assertIn(res["predicted_class"], (0, 1))
            expected_class = 1 if res["default_probability"] >= res["threshold"] else 0
            self.assertEqual(res["predicted_class"], expected_class)

        self.assertEqual(low_res["predicted_class"], 0)
        self.assertEqual(high_res["predicted_class"], 1)
        self.assertLess(low_res["default_probability"], high_res["default_probability"])

        # Explicit boundary check right at probability vs slightly above probability
        p_low = low_res["default_probability"]
        at_thresh = predict_default_risk(_sample_low_risk_customer(), threshold_override=p_low)
        above_thresh = predict_default_risk(
            _sample_low_risk_customer(), threshold_override=min(p_low + 0.001, 0.999)
        )
        self.assertEqual(at_thresh["predicted_class"], 1)
        self.assertEqual(above_thresh["predicted_class"], 1 if p_low >= 0.999 else 0)

    def test_repeated_predictions_are_deterministic(self):
        customer = _sample_high_risk_customer()
        r1 = predict_default_risk(customer)
        r2 = predict_default_risk(customer)
        self.assertEqual(r1["default_probability"], r2["default_probability"])
        self.assertEqual(r1["predicted_class"], r2["predicted_class"])

    def test_streamlit_navigation_empty_valid_and_about_pages(self):
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"Home load error: {at.exception}")
        self.assertEqual(at.session_state["nav_section"], "Home")

        # Home CTA navigates to Check Credit Risk
        at.button(key="home_cta_check").click().run()
        self.assertFalse(at.exception, f"Home CTA error: {at.exception}")
        self.assertEqual(at.session_state["nav_section"], "Check Credit Risk")

        # Empty form submission is safely rejected without crashing
        at.button[0].click().run()
        self.assertFalse(at.exception, f"Empty submit raised exception: {at.exception}")
        self.assertTrue(len(at.error) >= 1, "Expected validation error on empty submission")
        self.assertEqual(len(at.metric), 0, "Empty submission must not show prediction metrics")

        # Valid synthetic profile submission matches backend predict_default_risk
        at.selectbox(key="example_profile_selector").select(
            "Example Profile: Consistent On-Time Payer (Synthetic Test)"
        ).run()
        at.button[0].click().run()
        self.assertFalse(at.exception, f"Valid low-risk submit error: {at.exception}")
        self.assertEqual(len(at.error), 0)

        expected_low = predict_default_risk(_sample_low_risk_customer())
        prob_metric = next(m for m in at.metric if m.label == "Estimated default probability")
        self.assertEqual(prob_metric.value, f"{expected_low['default_probability'] * 100:.2f}%")
        rendered_html = " ".join(m.value for m in at.markdown)
        rendered_captions = " ".join(c.value for c in at.caption)
        self.assertIn("Lower estimated default risk — Class 0", rendered_html)
        self.assertIn("Classification threshold: 29%", rendered_html)
        self.assertIn("Complementary probability of non-default", rendered_captions)
        self.assertIn("not a guarantee", rendered_captions)

        # Higher-risk synthetic profile submission
        at.selectbox(key="example_profile_selector").select(
            "Example Profile: Repeated Late Payments (Synthetic Test)"
        ).run()
        at.button[0].click().run()
        self.assertFalse(at.exception, f"Valid high-risk submit error: {at.exception}")
        expected_high = predict_default_risk(_sample_high_risk_customer())
        prob_metric_high = next(m for m in at.metric if m.label == "Estimated default probability")
        self.assertEqual(prob_metric_high.value, f"{expected_high['default_probability'] * 100:.2f}%")
        rendered_html_high = " ".join(m.value for m in at.markdown)
        self.assertIn("Higher estimated default risk — Class 1", rendered_html_high)

        # Negative bill amount accepted in UI
        at.number_input(key="cw_BILL_AMT1").set_value(-2500).run()
        at.button[0].click().run()
        self.assertFalse(at.exception, f"Negative bill UI submit error: {at.exception}")
        self.assertEqual(len(at.error), 0)

        # About & Model Information page renders plain summary + Technical Model Evaluation expander
        at.radio(key="nav_section").set_value("About & Model Information").run()
        self.assertFalse(at.exception, f"About page error: {at.exception}")
        self.assertEqual(len(at.expander), 1)
        self.assertEqual(len(at.dataframe), 3)
        about_text = " ".join(m.value for m in at.markdown)
        self.assertIn("Random Forest", about_text)
        self.assertIn("79.48%", about_text)

    def test_chronological_month_order_and_repayment_mappings(self):
        import ast

        source = (BASE_DIR / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        constants = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in {"FRIENDLY_PAY_LABELS", "FRIENDLY_BILL_LABELS", "FRIENDLY_PAY_AMT_LABELS", "FRIENDLY_PAY_STATUS_LABELS"}:
                    constants[name] = ast.literal_eval(node.value)

        expected_months = [
            "Month 1 — September (Most recent)",
            "Month 2 — August",
            "Month 3 — July",
            "Month 4 — June",
            "Month 5 — May",
            "Month 6 — April (Earliest)",
        ]
        self.assertEqual([constants["FRIENDLY_PAY_LABELS"][c] for c in PAY_STATUS_COLUMNS], expected_months)
        self.assertEqual(
            [constants["FRIENDLY_BILL_LABELS"][c] for c in BILL_COLUMNS],
            [f"{m} (NT$)" for m in expected_months],
        )
        self.assertEqual(
            [constants["FRIENDLY_PAY_AMT_LABELS"][c] for c in PAY_AMT_COLUMNS],
            [f"{m} (NT$)" for m in expected_months],
        )

        # Verify exact repayment label mappings (-2 to 9)
        expected_repay_map = {
            -2: "No consumption / no applicable payment status",
            -1: "Paid the full bill on time",
            0: "Revolving credit used (no recorded payment-delay code)",
            1: "Payment delayed by 1 month",
            2: "Payment delayed by 2 months",
            3: "Payment delayed by 3 months",
            4: "Payment delayed by 4 months",
            5: "Payment delayed by 5 months",
            6: "Payment delayed by 6 months",
            7: "Payment delayed by 7 months",
            8: "Payment delayed by 8 months",
            9: "Payment delayed by 9 months or more",
        }
        self.assertEqual(constants["FRIENDLY_PAY_STATUS_LABELS"], expected_repay_map)

        # Verify UI widget order & dropdown value mapping in Check Credit Risk
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=20)
        at.run()
        at.button(key="home_cta_check").click().run()

        pay_widget_labels = [sb.label for sb in at.selectbox if sb.key and sb.key.startswith("cw_PAY_") and "AMT" not in sb.key]
        self.assertEqual(pay_widget_labels, expected_months)

        bill_widget_labels = [ni.label for ni in at.number_input if ni.key and ni.key.startswith("cw_BILL_AMT")]
        self.assertEqual(bill_widget_labels, [f"{m} (NT$)" for m in expected_months])

        pay_amt_widget_labels = [ni.label for ni in at.number_input if ni.key and ni.key.startswith("cw_PAY_AMT")]
        self.assertEqual(pay_amt_widget_labels, [f"{m} (NT$)" for m in expected_months])

        # Verify format_func mapping and that selecting values submits raw integer codes
        at.selectbox(key="example_profile_selector").select(
            "Example Profile: Consistent On-Time Payer (Synthetic Test)"
        ).run()
        pay0_sb = at.selectbox(key="cw_PAY_0")
        for code, text in expected_repay_map.items():
            self.assertEqual(pay0_sb.format_func(code), text)

        at.selectbox(key="cw_PAY_0").set_value(-1)
        at.selectbox(key="cw_PAY_2").set_value(0)
        at.selectbox(key="cw_PAY_3").set_value(-2)
        at.selectbox(key="cw_PAY_4").set_value(2)
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["cw_PAY_0"], -1)
        self.assertEqual(at.session_state["cw_PAY_2"], 0)
        self.assertEqual(at.session_state["cw_PAY_3"], -2)
        self.assertEqual(at.session_state["cw_PAY_4"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
