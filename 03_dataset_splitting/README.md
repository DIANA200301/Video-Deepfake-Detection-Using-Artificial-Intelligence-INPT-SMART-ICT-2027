# Phase 3 · grouped Celeb-DF partitions

Run from the project root in WSL using the Phase 2 environment (Python 3.12, NumPy 2.5, OpenCV 5.1, Matplotlib 3.11). Use one writer and keep Python assertions enabled.

```bash
source ~/.venvs/deepfake/bin/activate
cd 03_dataset_splitting
export PYTHONDONTWRITEBYTECODE=1
set -eo pipefail
python -u fingerprints.py 2>&1 | tee -a execution.log
python split_dataset.py 2>&1 | tee -a execution.log
python validate_split.py 2>&1 | tee -a execution.log
python -m unittest -v test_split 2>&1 | tee -a execution.log
```

The initial run verifies each video against its Phase 2 digest and caches packed perceptual hashes in fingerprints.jsonl. Replays trust unchanged inputs and reuse those digests. Move the cache aside before rerunning if videos or fingerprint settings change. The scripts resolve all paths relative to this directory. No frame images are saved.

Use train.csv and validation.csv for development. Keep test.csv sealed for final evaluation. Never load excluded_videos.csv for fitting. All four files retain the original partition and add split, family, group_id, reason and related_test. The group identifier is the lexicographically first path in the connected component. Labels are FAKE=0 and REAL=1.

See phase3_report.md for assumptions, split_statistics.json for overlap details, family_checks.csv for competing original hypotheses, and visual_pairs.csv for every flagged pair.
