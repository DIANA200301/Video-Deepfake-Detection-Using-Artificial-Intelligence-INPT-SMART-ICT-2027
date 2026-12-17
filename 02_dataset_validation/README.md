# Celeb-DF validation

The [initial audit](../01_project_analysis/project_audit.md), [environment](../01_project_analysis/environment_report.md) and [architecture](../01_project_analysis/architecture_analysis.md) document the starting state. See [Phase 2](phase2.md) for current findings, [measurements](test_report.md) and [machine-readable statistics](dataset_statistics.json). The [roadmap](../01_project_analysis/roadmap.md) describes later work.

## Reproduce from the WSL project root

```bash
source ~/.venvs/deepfake/bin/activate
cd 02_dataset_validation
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
sha256sum -c protocol.sha256
python -m unittest -v test_metadata 2>&1 | tee execution.log
python -u analyze_dataset.py --mode full 2>&1 | tee -a scan.log
sha256sum -c protocol.sha256
python analyze_project.py
python verify_results.py
```

Use a single writer. The full command validates the list and rereads every file to compute SHA-256. It reuses successful matching records in checkpoint.jsonl, retries failures and discards an incomplete final line. Rerun after interruption. To force fresh decoding, move checkpoint.jsonl to an unused backup filename here first. The checkpoint assumes unchanged decoder code and environment. The final CSV is replaced atomically only after the loop ends. Reports read that CSV, so regenerate them only after successful completion. Smoke and inventory modes write separate CSVs. The three seed-42 smoke decodes also populate the checkpoint. Matplotlib stores its font cache here.

## Data dictionary

dataset_analysis.csv uses relative paths, FAKE=0 and REAL=1. Partition is development or test per the supplied list. Bytes and SHA-256 refer to the entire file. Frames is the number reported by OpenCV, decoded counts successful FFmpeg frame grabs, and seconds estimates duration from decoded frames divided by FPS. Dimensions come from the first retrieved frame. Blank values indicate missing measurements. Status values include ok, unreadable, invalid_header, count_mismatch and unchecked (partial runs). The plot uses teal for real and coral for fake in the class panel.

candidate_links.csv lists successful same-FPS and same-frame-count matches to real clips by either ID position plus numeric suffix. Dimension deltas are synthetic minus real. Shared keys occur in both partitions among real clips and matched synthetic clips. The broader first-ID family audit in the JSON also includes trimmed or otherwise mismatched clips. No train or validation assignments are made.
