"""Tests du module latent — bibliotheque pure (corpus, config)."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "latent"))

from lib_neur import THEMES, build_sentences, load_config  # noqa: E402


class TestCorpus(unittest.TestCase):
    def test_count_exact(self):
        self.assertEqual(len(build_sentences(100)), 100)

    def test_all_themes_present(self):
        s = build_sentences(250)
        self.assertEqual({t for t, _ in s}, set(THEMES))

    def test_theme_balance(self):
        from collections import Counter
        c = Counter(t for t, _ in build_sentences(500))
        self.assertLessEqual(max(c.values()) - min(c.values()), 1)

    def test_deterministic(self):
        self.assertEqual(build_sentences(64), build_sentences(64))


class TestConfig(unittest.TestCase):
    def test_config_keys(self):
        cfg = load_config()
        for key in ("model", "fallback_model", "corpus_shards", "pairs_per_shard",
                    "max_seq_len", "out_dir"):
            self.assertIn(key, cfg)


if __name__ == "__main__":
    unittest.main()
