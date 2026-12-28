"""Exercise the deployed classifier without PyTorch or the RAVDESS dataset."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from src.predict_onnx import EMOTIONS, predict_emotion


class TestOnnxInference(unittest.TestCase):
    def test_wav_to_scores(self):
        # A different sample rate exercises resampling. Noise has no target label.
        sample_rate = 16_000
        samples = np.random.default_rng(42).normal(0, 0.1, sample_rate)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "probe.wav"
            sf.write(path, samples, sample_rate)
            label, scores = predict_emotion(path)

        self.assertEqual(len(set(EMOTIONS)), 8)
        self.assertEqual(scores.shape, (8,))
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(((0 <= scores) & (scores <= 1)).all())
        self.assertAlmostEqual(float(scores.sum()), 1.0, places=5)
        self.assertEqual(label, EMOTIONS[int(scores.argmax())])
