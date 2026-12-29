"""Exercise timing resumes without downloading weights or fitting real models."""

import csv
import importlib
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np

timing = importlib.import_module("09_timing")


class TimingResumeTest(unittest.TestCase):
    def test_partial_resume_and_completed_rerun(self):
        loaded = []
        fits = []
        models = weakref.WeakSet()

        def load_data(name):
            loaded.append(name)
            return np.full((16, 1), names.index(name)), np.arange(16) % 2

        class Model:
            def predict_proba(self, x):
                return np.full((len(x), 2), 0.5)

        def fit(x, y, seed):
            self.assertFalse(models, "previous model retained during the next fit")
            fits.append(int(x[0, 0]))
            model = Model()
            models.add(model)
            return model

        names = ["warmup", "done", "first", "second"]
        runs = [("mock", device, fit) for device in ("cpu", "gpu")]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(timing, "RESULTS_DIR", folder),
            patch.object(timing, "timing_datasets", return_value=names),
            patch.object(timing, "runs", return_value=runs),
            patch.object(timing, "load_data", load_data),
            patch.object(sys, "argv", ["09_timing.py", "--device", "gpu"]),
        ):
            path = Path(folder) / "timing.csv"
            path.write_text(
                "model,device,dataset,n_train,n_test,fit_seconds,predict_seconds,auroc\n"
                "mock,gpu,warmup,12,4,1,1,0.5\nmock,gpu,done,12,4,1,1,0.5\n"
            )
            timing.main()
            timing.main()
            self.assertEqual(loaded, ["warmup", "first", "second"])
            self.assertEqual(fits, [0, 2, 3])
            with path.open(newline="") as stream:
                self.assertEqual([r["dataset"] for r in csv.DictReader(stream)], names)
