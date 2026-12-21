import unittest

import numpy as np

from neuroconnect.augment import random_crop_features
from neuroconnect.harmonize import SiteHarmonizer
from neuroconnect.metrics import best_threshold, binary_metrics, corrected_resampled_ttest
from neuroconnect.mlp import select_top_k_edges
from neuroconnect.preprocessing import fit_transform_features


class MethodsTest(unittest.TestCase):
    def _site_data(self, seed=0):
        rng = np.random.default_rng(seed)
        n, d = 240, 50
        sites = np.array(["A", "B", "C"] * (n // 3))
        y = rng.integers(0, 2, n)
        offsets = {"A": 0.0, "B": 2.0, "C": -1.5}
        scales = {"A": 1.0, "B": 3.0, "C": 0.5}
        X = np.stack(
            [offsets[s] + scales[s] * rng.normal(size=d) + 0.8 * yy for s, yy in zip(sites, y)]
        )
        return X, sites, y

    def test_harmonizer_removes_site_offsets_keeps_label_effect(self):
        X, sites, y = self._site_data()
        h = SiteHarmonizer().fit(X, sites, y)
        Z = h.transform(X, sites)
        raw_means = [X[(sites == s) & (y == 0)].mean() for s in ("A", "B", "C")]
        means = [Z[(sites == s) & (y == 0)].mean() for s in ("A", "B", "C")]
        self.assertGreater(max(raw_means) - min(raw_means), 3.0)
        self.assertLess(max(means) - min(means), 0.3)
        self.assertGreater(Z[y == 1].mean() - Z[y == 0].mean(), 0.5)

    def test_harmonizer_handles_unseen_and_small_sites(self):
        X, sites, y = self._site_data()
        sites = sites.copy()
        sites[:3] = "TINY"
        h = SiteHarmonizer(min_site_size=8).fit(X, sites, y)
        out = h.transform(X[:5], np.array(["TINY", "A", "NEW", "B", "C"]))
        self.assertEqual(out.shape, (5, X.shape[1]))
        self.assertTrue(np.isfinite(out).all())

    def test_best_threshold(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        thr = best_threshold(y, s)
        self.assertGreater(thr, 0.3)
        self.assertLessEqual(thr, 0.7)
        self.assertEqual(binary_metrics(y, s, thr)["accuracy"], 1.0)
        self.assertEqual(best_threshold(y, np.full(6, 0.4)), 0.5)
        self.assertEqual(best_threshold(y, np.array([.01, .02, .03, .96, .97, .98]), bounds=(0.25, 0.75)), 0.75)

    def test_corrected_ttest(self):
        t, p = corrected_resampled_ttest(np.zeros(15), 700, 170)
        self.assertEqual((t, p), (0.0, 1.0))
        rng = np.random.default_rng(0)
        _, p = corrected_resampled_ttest(0.05 + 0.005 * rng.normal(size=15), 700, 170)
        self.assertLess(p, 0.05)

    def test_random_crops(self):
        rng = np.random.default_rng(0)
        ts = rng.normal(size=(120, 200))
        feats = random_crop_features(ts, 3, rng)
        self.assertEqual(feats.shape, (3, 200 * 199 // 2))
        self.assertTrue(np.isfinite(feats).all())

    def test_top_k_selects_planted_edges(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 200)
        X = rng.normal(size=(200, 300))
        X[:, [5, 77]] += 1.5 * y[:, None]
        edges = select_top_k_edges(X, y, 2)
        self.assertEqual(sorted(edges.tolist()), [5, 77])

    def test_preprocessing_uses_train_only_and_shapes(self):
        X, sites, y = self._site_data()
        tr = np.arange(0, 150)
        aug = np.random.default_rng(0).normal(size=(150, 2, X.shape[1])).astype(np.float16)
        feats, a, a_y = fit_transform_features(X, y, tr, sites, aug)
        self.assertEqual(feats.shape, X.shape)
        self.assertEqual(a.shape, (300, X.shape[1]))
        self.assertEqual(len(a_y), 300)
        np.testing.assert_allclose(feats[tr].mean(axis=0), 0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
