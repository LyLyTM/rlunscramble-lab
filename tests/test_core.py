import unittest
from fractions import Fraction
from rlunscramble_lab import core

class TestCensus(unittest.TestCase):
    def test_claims(self):
        c=core.census(); self.assertEqual(c["claims"],48)
    def test_applied_options(self):
        self.assertEqual(core.census()["applied_total_options"],[18,24,30])
    def test_log_accuracy(self):
        self.assertEqual(core.census()["log_accuracy_options"],
                         [Fraction(3,8),Fraction(1,2),Fraction(5,8)])
    def test_guess_probs(self):
        c=core.census()
        self.assertEqual(c["coin_guess_all_48"],Fraction(1,2**48))
        self.assertEqual(c["condition_guess_all_4"],Fraction(1,81))

class TestBounds(unittest.TestCase):
    def test_zero_event(self):
        self.assertAlmostEqual(core.zero_event_upper(48),0.0605,places=3)
        self.assertAlmostEqual(core.zero_event_upper(4),0.5271,places=3)
        self.assertAlmostEqual(core.zero_event_upper(479),0.00624,places=4)
    def test_models_needed(self):
        b=core.perfect_score_bounds()
        self.assertEqual(b["models_for_10pct"],29)
        self.assertEqual(b["models_for_5pct"],59)

class TestBlind(unittest.TestCase):
    def test_or(self):
        b=core.blind_pairs()
        self.assertEqual(b["odds_ratio_vs_chance"],Fraction(47,3))
        self.assertEqual(b["error_shrink_vs_chance"],Fraction(25,3))
    def test_min_denominator(self):
        # 15/16=93.75 rounds to 94
        self.assertEqual(core.blind_pairs()["min_denominator"],16)

class TestSealed(unittest.TestCase):
    def test_rates(self):
        r=core.sealed_comparison()["rates"]
        self.assertEqual(r["weights"],Fraction(97,100))
        self.assertEqual(r["judge"],Fraction(24,25))
        self.assertEqual(r["digest"],Fraction(193,200))
    def test_discordant(self):
        self.assertEqual(core.sealed_comparison()["discordant_range"],(2,14))
    def test_mcnemar_not_significant(self):
        lo,hi=core.sealed_comparison()["mcnemar_p_range"]
        self.assertEqual(lo,Fraction(1,2))  # best case diff=2,d=2
        self.assertEqual(hi,Fraction(1619,2048))

class TestDigest(unittest.TestCase):
    def test_per_log(self):
        d=core.digest_compression()
        self.assertEqual(d["bytes_per_log"],125)
        self.assertEqual(d["bits_per_log"],1000)
    def test_ratios(self):
        d=core.digest_compression()
        self.assertEqual(d["ratio_vs_1bit_weights"],600000)
        self.assertEqual(d["ratio_vs_fp16_weights"],9600000)

class TestOnline(unittest.TestCase):
    def test_recall(self):
        self.assertEqual(core.online_rules()["recall"],Fraction(1,2))
    def test_wilson_wide(self):
        lo,hi=core.online_rules()["wilson_95"]
        self.assertLess(lo,0.2); self.assertGreater(hi,0.8)

if __name__=="__main__":
    unittest.main()
