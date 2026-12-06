"""Hand-calculated metrics, alignment failures, weighting, and paired comparisons."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from emg_scoring.analysis import METRICS, RESOURCES, contrasts, frozen_input_identity, score, summarize


class Task6Scoring(unittest.TestCase):
    def test_newline_transport_only_preserves_frozen_input_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            raw = b"sample_index,biceps_emg_raw\n0,1.25\n1,2.5\n"
            expected = hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest()
            path.write_bytes(raw)
            identity = frozen_input_identity(path, expected)
            self.assertEqual(identity["matched_representation"], "CRLF")
            self.assertEqual(identity["local_sha256"], hashlib.sha256(raw).hexdigest())
            path.write_bytes(raw.replace(b"1.25", b"1.26"))
            with self.assertRaisesRegex(ValueError, "differs"):
                frozen_input_identity(path, expected)

    def recording(self, root, name, actual, load=0):
        n = 511 + len(actual)
        target = np.r_[np.zeros(511), actual]
        pd.DataFrame({"sample_index": np.arange(n), "elbow_angle": target}).to_csv(root / f"{name}.csv", index=False)
        return dict(recording_id=name, split="test", load_g=load, n_samples=n, target_file=f"{name}.csv")

    def predictions(self, name, values):
        return pd.DataFrame({"recording_id": name, "sample_index": np.arange(511, 511 + len(values)), "predicted_angle": values})

    def test_hand_calculated_r2_and_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame([self.recording(root, "r", [10, 20, 30, 20])]).to_csv(root / "manifest.csv", index=False)
            predictions = self.predictions("r", [12, 18, 28, 29])
            detail, _, _ = score(root, "test", predictions.iloc[::-1])
            self.assertAlmostEqual(detail.iloc[0].mae_deg, 3.75)
            self.assertAlmostEqual(detail.iloc[0].r2, .535)
            self.assertAlmostEqual(detail.iloc[0].direction_agreement, 2 / 3)
            # Unscored reference sample 510 is zero; it must not affect the direction denominator.
            self.assertEqual(detail.iloc[0].n_scored, 4)

    def test_ties_constant_reference_and_negative_r2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = [self.recording(root, "constant", [2, 2, 2]), self.recording(root, "moving", [1, 2, 3])]
            pd.DataFrame(manifest).to_csv(root / "manifest.csv", index=False)
            p = pd.concat([self.predictions("constant", [2, 2, 3]), self.predictions("moving", [3, 2, 1])])
            detail, _, overall = score(root, "test", p)
            detail = detail.set_index("recording_id")
            self.assertTrue(np.isnan(detail.loc["constant", "r2"]))
            self.assertAlmostEqual(detail.loc["constant", "direction_agreement"], .5)
            self.assertEqual(detail.loc["moving", "r2"], -3)
            self.assertEqual(overall.iloc[0].r2, -3)

    def test_equal_recording_weight_and_invalid_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = [self.recording(root, "short", [1, 2]), self.recording(root, "long", [1, 2, 3, 4, 5, 6])]
            pd.DataFrame(manifest).to_csv(root / "manifest.csv", index=False)
            p = pd.concat([self.predictions("short", [11, 12]), self.predictions("long", [1, 2, 3, 4, 5, 6])], ignore_index=True)
            _, _, overall = score(root, "test", p)
            self.assertEqual(overall.iloc[0].mae_deg, 5)  # Pooled samples would give 2.5.
            for bad in (p.iloc[1:], pd.concat([p, p.iloc[:1]]), p.assign(predicted_angle=np.inf)):
                with self.assertRaises(ValueError):
                    score(root, "test", bad)

    def test_single_sample_undefined_secondary_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame([self.recording(root, "one", [1])]).to_csv(root / "manifest.csv", index=False)
            detail, _, _ = score(root, "test", self.predictions("one", [2]))
            self.assertEqual(detail.iloc[0].mae_deg, 1)
            self.assertTrue(np.isnan(detail.iloc[0].r2))
            self.assertTrue(np.isnan(detail.iloc[0].direction_agreement))

    def test_failures_remain_in_denominator_resources_and_pairing(self):
        rows = []
        for repetition, seed in enumerate((4205, 7319, 10837), 1):
            for condition, value in (("A1", 10), ("A2", 8)):
                completed = not (condition == "A2" and repetition == 3)
                row = dict(run_id=f"r{repetition}{condition}", model_id="gemini-3.5-flash", condition=condition,
                           repetition=repetition, seed=seed, completed=completed)
                row.update({m: float(value) if completed else np.nan for m in METRICS})
                row.update({m: 2.0 for m in RESOURCES})
                rows.append(row)
        runs = pd.DataFrame(rows)
        summary = summarize(runs, ["model_id", "condition"], resources=True).set_index("condition")
        self.assertEqual(summary.loc["A2", "planned_runs"], 3)
        self.assertEqual(summary.loc["A2", "completed_runs"], 2)
        self.assertEqual(summary.loc["A2", "mae_deg_n_runs"], 2)
        self.assertEqual(summary.loc["A2", "estimated_gross_usd_n_runs"], 3)
        pairs, aggregate = contrasts(runs, runs.assign(load_g=0))
        effect = aggregate.loc[(aggregate.comparison_condition == "A2") & (aggregate.scope == "overall")].iloc[0]
        self.assertEqual(effect.mae_deg_difference_mean, -2)
        self.assertEqual(effect.mae_deg_n_pairs, 2)
        self.assertEqual(effect.estimated_gross_usd_n_pairs, 3)
        self.assertEqual(effect.planned_pairs, 3)

    def test_seed_mismatch_is_not_a_matched_pair(self):
        rows = []
        for condition, seed in (("A1", 4205), ("A2", 7319)):
            row = dict(run_id=condition, model_id="gemini-3.5-flash", condition=condition, repetition=1, seed=seed, completed=True)
            row.update({m: 1.0 for m in METRICS + RESOURCES})
            rows.append(row)
        runs = pd.DataFrame(rows)
        pairs, _ = contrasts(runs, runs.assign(load_g=0))
        self.assertTrue(pairs.empty)


if __name__ == "__main__":
    unittest.main()
