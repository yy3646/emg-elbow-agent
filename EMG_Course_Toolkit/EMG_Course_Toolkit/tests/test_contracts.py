"""Regression checks for causal features, dense TCN inference and scoring alignment."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from emg_tools.data import Recording, read_split
from emg_tools.models import fit_candidate
from emg_tools.evaluation import score
from emg_tools.features import trailing_rms, window_view
from emg_tools.tcn import AngleTCN


class Contracts(unittest.TestCase):
    def test_history_only(self):
        x = np.arange(100, dtype=np.float32)
        changed = x.copy()
        changed[50:] += 100
        a = trailing_rms(x, 7)
        np.testing.assert_array_equal(a[:50], trailing_rms(changed, 7)[:50])
        self.assertAlmostEqual(a[9], np.sqrt(np.mean(x[3:10] ** 2)), places=5)
        np.testing.assert_array_equal(window_view(x, 4)[5], x[5:9])

    def test_dense_tcn_matches_independent_windows(self):
        torch.set_num_threads(1)
        torch.manual_seed(9)
        x = torch.randn(1, 600)
        for history in (64, 128, 256, 512):
            net = AngleTCN(history).eval()
            with torch.no_grad():
                dense = net(x)
                for start in (0, 23, 67):
                    expected = net(x[:, start:start + history])
                    torch.testing.assert_close(dense[0, start], expected[0, 0])

    def test_inference_without_angle_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame(dict(recording_id=["val"], split=["validation"], load_g=[0],
                              n_samples=[2], input_file=["emg.csv"])).to_csv(root / "manifest.csv", index=False)
            pd.DataFrame(dict(sample_index=[0, 1], biceps_emg_raw=[1, 2])).to_csv(root / "emg.csv", index=False)
            recording, = read_split(root, "validation", include_targets=False)
            self.assertIsNone(recording.y)
            np.testing.assert_array_equal(recording.x, [1, 2])
            with self.assertRaisesRegex(ValueError, "evaluator"):
                read_split(root, "test", include_targets=True)

    def test_candidate_arguments(self):
        x = np.linspace(0, 1, 600, dtype=np.float32)
        train = [Recording("train", 0, x, x)]
        val = [Recording("val", 0, x, x)]
        with self.assertRaisesRegex(ValueError, "Only ridge"):
            fit_candidate(train, val, kind="tcn", alpha=1)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            fit_candidate(train, val, kind="ridge", alpha=-1)
        with self.assertRaisesRegex(ValueError, "integer"):
            trailing_rms(x, 1.5)
        with self.assertRaisesRegex(ValueError, "one angle"):
            fit_candidate(train, [Recording("val", 0, x, None)], kind="ridge")

    def test_score_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = 515
            pd.DataFrame(dict(recording_id=["demo"], split=["test"], n_samples=[n],
                              target_file=["target.csv"], load_g=[0])).to_csv(root / "manifest.csv", index=False)
            pd.DataFrame(dict(sample_index=np.arange(n), elbow_angle=np.arange(n))).to_csv(
                root / "target.csv", index=False)
            p = pd.DataFrame(dict(recording_id="demo", sample_index=np.arange(511, n),
                                  predicted_angle=np.arange(511, n)))
            _, _, overall = score(root, "test", p)
            self.assertEqual(overall.iloc[0].to_dict(), dict(mae_deg=0, r2=1, direction_agreement=1))
            for invalid in (p.iloc[1:], pd.concat([p, p.iloc[0:1]]), p.assign(predicted_angle=np.nan)):
                with self.assertRaises(ValueError):
                    score(root, "test", invalid)
