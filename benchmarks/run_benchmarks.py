"""Print 7 tables checking headline numbers of arXiv:2612.45376."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rlunscramble_lab import core

c=core.census(); print("1 Census:", c)
print("2 Perfect-score bounds:", core.perfect_score_bounds())
print("3 Blind pairs 94%:", core.blind_pairs())
print("4 Sealed 194/192/193:", core.sealed_comparison())
print("5 Digest compression:", core.digest_compression())
print("6 Online rules 3/6:", core.online_rules())
print("7 Hint toy:", core.hint_dependence())
