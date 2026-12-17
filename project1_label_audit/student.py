"""Implement one static audit ranking. Use --include-student to run it.

X_train: 8 by n; y_observed: n. X_validation and y_validation are
the separate allowance of 200 clean labels. p_oof contains predictions
made without fitting each observation's own label. Return a permutation
of 0,...,n-1. The runner reveals clean labels only after selections.
Adaptive querying is optional and requires a documented runner extension.

rank() delegates to RankFactory's active strategy (src/RankFactory.py). run_p1.py picks
it by strategy id with -r/--rankAlgo. With the plain run.py, set the P1_RANK_ALGO
environment variable to a strategy id; if it is unset, the default strategy is used.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from project1_label_audit.src.RankFactory import RankFactory


def rank(X_train,y_observed,X_validation,y_validation,p_oof,seed):
    return RankFactory.getActive().rank(X_train,y_observed,X_validation,y_validation,p_oof,seed)
