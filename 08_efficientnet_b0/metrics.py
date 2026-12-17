"""Use Phase 7 class-zero metrics without changing its files."""
from importlib import import_module
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
baseline = import_module("07_baseline_cnn.metrics")
aggregate,levels,measure,roc,threshold = (baseline.aggregate,baseline.levels,baseline.measure,
                                       baseline.roc,baseline.threshold)
