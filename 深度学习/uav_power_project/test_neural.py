"""Neural preprocessing isolation and portable weight checks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neural_model import fit_preprocessor, transform, make_network, infer, load_neural


class NeuralTests(unittest.TestCase):
    def test_train_only_preprocessor_and_unknown_category(self):
        train = pd.DataFrame(dict(number=[1., 2., 3.], platform=["A", "A", "B"]))
        state = fit_preprocessor(train)
        original = transform(train, state)
        holdout = pd.DataFrame(dict(number=[1e9], platform=["UNSEEN"]))
        unknown = transform(holdout, state)
        self.assertEqual(unknown.shape, (1, 3))
        np.testing.assert_array_equal(unknown[:, 1:], [[0., 0.]])
        self.assertTrue(np.isfinite(unknown).all())
        np.testing.assert_array_equal(original, transform(train, state))
        self.assertEqual(state["categories"]["platform"], ["A", "B"])

    def test_saved_cpu_weights_and_batch_invariance(self):
        torch.manual_seed(42)
        model = make_network(3, [8, 4])
        matrix = np.random.default_rng(42).normal(size=(12, 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(model.state_dict(), path)
            loaded = load_neural(path, dict(input_dim=3, config=dict(hidden=[8, 4])))
            np.testing.assert_allclose(infer(model, matrix), infer(loaded, matrix), atol=1e-5)
            np.testing.assert_allclose(infer(model, matrix, 2), infer(loaded, matrix, 12), atol=1e-4)


if __name__ == "__main__":
    unittest.main()
