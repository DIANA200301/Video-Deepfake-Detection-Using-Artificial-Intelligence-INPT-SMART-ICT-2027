# Phase 4 · native-resolution PNG sampling

From the WSL project root, use the existing Python environment with OpenCV, NumPy, PyYAML, tqdm and Matplotlib. Run one writer at a time.

```bash
source ~/.venvs/deepfake/bin/activate
cd 04_frame_extraction
export PYTHONDONTWRITEBYTECODE=1
set -e
python extract_frames.py --smoke
python validate_frames.py --smoke
python -m unittest -v test_extraction
```

Inspect frame_samples.png and smoke.csv before the full run. The six development examples cover both development partitions and each source. The sample sheet is a display preview only.

```bash
python extract_frames.py
python validate_frames.py
```

The same two commands resume and verify interrupted runs. No GPU or package installation is needed. Worker concurrency is limited to three videos with three CPU decoder threads each. The default configuration selects 20 distinct zero-based positions including first and last, with nearest-integer rounding. One requested image selects the midpoint. Short clips use every available index once. Equal temporal positions across different clips are independent. Distinct frame indices may have identical pixels in still or repeated portions.

## Storage and recovery

The source SHA-256 must match Phase 3. Output paths are project-relative, under data/frames/{split}/{source}/{video_stem}_{index:06}.png. PNG encoding uses lossless compression level 1 without resize, crop or augmentation. Each checkpoint line commits one video after atomic PNG replacements. An incomplete trailing line is discarded. Resume compares source metadata and PNG digests before skipping. Missing or altered PNGs are regenerated. An interrupted video without a checkpoint may be regenerated. Do not edit checkpoint.jsonl or run two writers. Exceptions appear in execution.log and cause a nonzero exit. Rerun after correcting the problem. Treat results as complete only after validation succeeds.

Set frames_per_video in extraction_config.yaml before starting a new dataset version. If changing it after a completed run, archive previous frame outputs and metadata separately first. The validator flags unlisted images and never deletes them. Repeat the smoke step for each configuration.

## Metadata and isolation

frame_metadata.csv preserves split, source, video_id, label (0 FAKE, 1 REAL), group_id and paths. timestamp_sec is zero-based frame_index divided by Phase 2 FPS, an estimate for variable-rate footage. Width and height are native decoded dimensions. png_bytes measures compressed file length. png_sha256 covers file bytes and pixel_sha256 covers the contiguous OpenCV BGR pixels before encoding.

The validator reconstructs expected records from the three Phase 3 manifests and checks ordered coverage, dimensions, encoded and decoded hashes, output paths and exact cross-partition pixel reuse. It inherits Phase 3 identity and near-duplicate limitations. Load downstream images by metadata, never by random frame-level splitting.
