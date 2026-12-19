"""Regression checks for the published v1 tables and figure generator."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.models import plot_lightgbm_study as figures


class CsvIntegrityTests(unittest.TestCase):
    def test_uniform_newlines_in_both_directions(self):
        lf = b"name,ap\nFA5,0.8\n"
        crlf = lf.replace(b"\n", b"\r\n")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.csv"
            for raw, recorded in [(lf, lf), (lf, crlf), (crlf, lf)]:
                with self.subTest(raw=raw, recorded=recorded):
                    path.write_bytes(raw)
                    table, digest = figures.read_verified_csv(
                        path, hashlib.sha256(recorded).hexdigest()
                    )
                    self.assertEqual(table["ap"].item(), 0.8)
                    self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
                    self.assertEqual(path.read_bytes(), raw)

    def test_rejects_modified_metric(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.csv"
            path.write_bytes(b"ap\n0.9\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                figures.read_verified_csv(path, hashlib.sha256(b"ap\r\n0.8\r\n").hexdigest())

    def test_rejects_mixed_endings_on_mismatch(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.csv"
            path.write_bytes(b"ap\r\n0.8\n")
            with self.assertRaisesRegex(ValueError, "Mixed"):
                figures.read_verified_csv(path, hashlib.sha256(b"ap\n0.8\n").hexdigest())


class ArchivedStudyTests(unittest.TestCase):
    def test_reference_matches_tuning(self):
        frames, reference_ap, hashes = figures.load_inputs()
        self.assertEqual(len(hashes), 4)
        reference = frames["sensitivity"].set_index("experiment_id").loc["S00"]
        self.assertAlmostEqual(reference_ap, reference.average_precision, places=12)
        self.assertEqual(len(frames["trials"].query("state == 'COMPLETE'")), 20)

    def test_reported_confusion_counts_and_rates(self):
        data = figures.load_inputs()[0]["holdout"]
        models = data[data.study == "optimization"].set_index("experiment_id")
        for key, expected in [
            ("FA5", [1467, 71, 2825, 254972]),
            ("OPTUNA_BEST", [1492, 46, 2871, 254926]),
        ]:
            with self.subTest(model=key):
                row = models.loc[key]
                self.assertEqual([row.tp, row.fn, row.fp, row.tn], expected)
                self.assertEqual(sum(expected), row.n)
                self.assertEqual(row.tp + row.fn, row.n_fraud)
                self.assertAlmostEqual(row.tp / (row.tp + row.fp), row.precision)
                self.assertAlmostEqual(row.tp / row.n_fraud, row.recall)
                self.assertAlmostEqual(row.fp / (row.fp + row.tn), row.fpr)
                self.assertEqual(row.threshold_source, "tuning")

    def test_check_only_leaves_output_absent(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "figures"
            with patch.object(figures, "OUTPUT", output), patch("sys.argv", ["plot", "--check-only"]):
                figures.main()
            self.assertFalse(output.exists())

    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            marker = output / "keep.txt"
            marker.write_text("original", encoding="utf-8")
            with patch.object(figures, "OUTPUT", output), patch("sys.argv", ["plot"]):
                with self.assertRaises(FileExistsError):
                    figures.main()
            self.assertEqual(marker.read_text(encoding="utf-8"), "original")
