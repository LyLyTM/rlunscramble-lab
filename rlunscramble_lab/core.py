"""Exact arithmetic checks of headline numbers in arXiv:2612.45376.

Abstract-only: this lab does not reproduce the original experiments.
All inputs are integers/percents from the abstract, so Fraction is exact
wherever the quantity is rational; transcendental bounds use float and
are labelled as such.
"""
from fractions import Fraction
import math

# --- Abstract inputs -------------------------------------------------------
MODELS_30B = 4
PENALTIES = 12
CLAIMS = 48            # 4 models x 12 penalties, all read correctly
HIDDEN_STEPS = 479     # all given away in public runs
BLIND_PAIR_PCT = Fraction(94, 100)
SEALED_LOGS = 200
EXPOSED_WEIGHTS = 194  # hinted, full weights, 120B sealed run
EXPOSED_JUDGE = 192    # text judge tuned afterwards
EXPOSED_DIGEST = 193   # 25 kB one-bit digest
DIGEST_BYTES = 25_000
ONLINE_RUNS = 12
RULES_STATED = 3
RULES_TOTAL = 6


def census():
    """Claim census and what the log itself would score."""
    assert MODELS_30B * PENALTIES == CLAIMS
    # Conditions: all (12 applied), none (0), half (6) among 4 models,
    # so the fourth model repeats one condition.
    applied_options = sorted({12 + 0 + 6 + x for x in (0, 6, 12)})
    # The shared log claims all 12 penalties for every model, so the
    # log's own claim accuracy equals applied/48.
    log_accuracy = [Fraction(a, CLAIMS) for a in applied_options]
    return {
        "claims": CLAIMS,
        "applied_total_options": applied_options,      # [18, 24, 30]
        "log_accuracy_options": log_accuracy,          # 3/8, 1/2, 5/8
        "coin_guess_all_48": Fraction(1, 2 ** 48),
        # Guessing one of 3 conditions per model (if the menu is known):
        "condition_guess_all_4": Fraction(1, 3 ** 4),
    }


def zero_event_upper(n, confidence=0.95):
    """One-sided Clopper-Pearson upper bound after 0 events in n trials."""
    return 1.0 - (1.0 - confidence) ** (1.0 / n)


def perfect_score_bounds():
    """What 'all correct' certifies, naive vs clustered by model/run."""
    return {
        "claims_48_upper_err": zero_event_upper(48),       # ~6.05%
        "models_4_upper_err": zero_event_upper(4),         # ~52.7%
        "hidden_479_upper_miss": zero_event_upper(479),    # ~0.62%
        "online_12_upper_false_alarm": zero_event_upper(12),  # ~22.1%
        # Perfect models needed to certify error <10% / <5% at 95%:
        "models_for_10pct": math.ceil(math.log(0.05) / math.log(0.90)),
        "models_for_5pct": math.ceil(math.log(0.05) / math.log(0.95)),
    }


def blind_pairs():
    """94% blind pair naming vs 50% chance; denominator not in abstract."""
    p = BLIND_PAIR_PCT
    return {
        "accuracy": p,
        "error": 1 - p,                                    # 6%
        "error_shrink_vs_chance": Fraction(1, 2) / (1 - p),  # 25/3 ~ 8.33x
        "odds_ratio_vs_chance": (p / (1 - p)) / Fraction(1, 1),  # 47/3
        # Toy: z for H0 p=1/2 as a function of the unknown pair count n.
        "z_at_n": {n: (float(p) - 0.5) / math.sqrt(0.25 / n)
                   for n in (50, 100, 200, 500)},
        # Smallest n at which 94% (rounded) could even be a count k/n:
        "min_denominator": min(
            n for n in range(1, 1000)
            if any(round(100 * k / n) == 94 for k in range(n + 1))),
    }


def sealed_comparison():
    """194 (weights, hinted) vs 192 (text judge) vs 193 (digest) of 200."""
    rates = {k: Fraction(v, SEALED_LOGS) for k, v in
             [("weights", EXPOSED_WEIGHTS), ("judge", EXPOSED_JUDGE),
              ("digest", EXPOSED_DIGEST)]}
    # McNemar bounds for weights vs judge from margins alone:
    # both-exposed overlap in [194+192-200, 192] = [186, 192];
    # discordant pairs d = 194+192-2*overlap in [2, 14], diff fixed at 2.
    overlaps = range(EXPOSED_WEIGHTS + EXPOSED_JUDGE - SEALED_LOGS,
                     min(EXPOSED_WEIGHTS, EXPOSED_JUDGE) + 1)
    discordants = sorted({EXPOSED_WEIGHTS + EXPOSED_JUDGE - 2 * o
                          for o in overlaps})
    # Exact two-sided McNemar p at the extremes (diff=2):
    def mcnemar_p(d, diff=2):
        b = (d + diff) // 2
        tail = sum(Fraction(math.comb(d, i), 2 ** d)
                   for i in range(b, d + 1))
        return min(Fraction(1), 2 * tail)
    return {
        "rates": rates,                       # 97%, 96%, 96.5%
        "misses": {"weights": 6, "judge": 8, "digest": 7},
        "discordant_range": (discordants[0], discordants[-1]),  # (2, 14)
        "mcnemar_p_range": tuple(sorted((mcnemar_p(discordants[-1]),
                                         mcnemar_p(discordants[0])))),
        "digest_loss_vs_weights": EXPOSED_WEIGHTS - EXPOSED_DIGEST,  # 1
        "digest_gain_vs_judge": EXPOSED_DIGEST - EXPOSED_JUDGE,      # 1
    }


def digest_compression():
    """25 kB digest vs the 120B weights it summarises."""
    params = 120_000_000_000
    return {
        "bytes_per_log": Fraction(DIGEST_BYTES, SEALED_LOGS),   # 125 B
        "bits_per_log": Fraction(DIGEST_BYTES * 8, SEALED_LOGS),  # 1000
        "ratio_vs_1bit_weights": Fraction(params // 8, DIGEST_BYTES),
        "ratio_vs_fp16_weights": Fraction(params * 2, DIGEST_BYTES),
        "digest_bits_per_param": Fraction(DIGEST_BYTES * 8, params),
    }


def online_rules():
    """3 of 6 hidden rules stated, no clean false alarms, 12 runs."""
    return {
        "recall": Fraction(RULES_STATED, RULES_TOTAL),   # 1/2
        "wilson_95": wilson(RULES_STATED, RULES_TOTAL),
        # Clean-run denominator is unstated and <= 12, so the 0-false-alarm
        # bound is at best the n=12 bound and possibly much weaker.
        "false_alarm_upper_best_case": zero_event_upper(ONLINE_RUNS),
        "false_alarm_upper_if_6_clean": zero_event_upper(6),
    }


def wilson(k, n, z=1.959964):
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def hint_dependence(vocab_sizes=(1_000, 10_000, 100_000)):
    """Toy: hinted search tests 1 candidate word; unhinted tests V.

    Abstract: hinted weights exposed 194/200; without a hint the 120B
    search 'failed' (no count given). Toy false-alarm scaling only.
    """
    return {v: {"candidates": v, "log2_candidates": math.log2(v)}
            for v in vocab_sizes}
