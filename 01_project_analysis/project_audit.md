# Project audit · 2026-12-16

Initial stage: staged dataset and empty Python scaffold. All seven Python files under ai_engine/preprocessing were zero bytes. No README, notebooks, configuration, requirements, tests or application entry points existed. No imports or executable logic to review. Git status failed with no visible repository metadata. Reserved mounts appeared empty. Windows .venv contained Include, Lib and Scripts with pip and setuptools.

| Component | Current status | Detected problems | Recommended improvements | Priority | Next action |
|---|---|---|---|---|---|
| data/raw/Celeb-DF | 158 Celeb-real, 250 YouTube-real, 795 Celeb-synthesis | Integrity largely unknown | Stream decode and log failures | P0 | Obtain scan approval |
| List_of_testing_videos.txt | 100 unique matching paths | Release authenticity unverified | Preserve local assignments | P0 | Audit lineage |
| generate_metadata.py, explore_dataset.py | Empty | No production validation | Reuse tested audit logic after approval | P0 | Phase 2 |
| split_dataset.py | Empty | Shared footage risk | Group related sources | P1 | Phase 3 |
| extract_frames.py, detect_faces.py | Empty | No provenance | Record split and frame IDs | P1 | Phase 4 |
| augmentation.py, dataset.py | Empty | No train-only controls | Lazy loading and isolation tests | P1 | Phase 4 |
| data/frames, faces, processed, metadata | Empty | No manifests | Keep originals separate | P1 | Plan derived outputs |
| WSL runtime | CPU verified | GPU blocked | Check host access | P1 | Verify CUDA before training |
| Models, FastAPI, React, Docker | Missing | No upload controls | Bound decode time and memory, exclude private data from builds | P2 | After validation |

## Environment and risks

Ubuntu 24.04.5, Microsoft WSL2 kernel 6.18.58.1, i7-13700H, 20 logical CPUs, 7.6 GiB visible RAM and 2 GiB swap, 293 GiB free on mounted C drive. Host Windows version and VRAM unverified. NVIDIA NVML reports OS blocked access, /dev/dxg absent, nvcc absent and torch unavailable. CUDA execution unverified. Use one decoder at a time and avoid caching videos in memory. WSL Python 3.12.3 imported OpenCV 5.1.0, NumPy 2.5.5, PyYAML 6.0.5 and Matplotlib 3.11.2. Check torch, torchvision and MTCNN version constraints together in an isolated environment before installation. Mounted drive permissions appear broad. Keep face crops private and avoid trusting paths from manifests.

## Ordered roadmap

1. Complete metadata and quality checks after smoke validation and approval for full decode.
2. Lock the official test paths. Among 1,103 remaining paths investigate both IDs in names like id0_id16_0000 against real id0_0000 and id16_0000. Suffixes alone cannot establish lineage. Check hashes and near duplicates including YouTube clips. Group confirmed related footage into connected components, split development groups with seed 42, measure identity and source overlap across all pairs and disclose unavoidable official overlap. Never split frames independently.
3. Sample 20 uniform distinct frames where possible, log short clips, resume from verified outputs, run MTCNN and inspect 224×224 crops and misses before training.
4. Build lazy PyTorch Dataset and seeded DataLoader starting with zero workers. Augment training only. Compare baseline CNN with pretrained EfficientNet-B0 under identical splits. Test training-only class weighting, tune learning rate, batch size and freezing on validation, checkpoint by video ROC-AUC. Average frame fake probabilities per video, report missing predictions and freeze threshold before testing. Compare accuracy, precision, recall, F1, ROC-AUC and confusion matrices with fake as positive (invert source labels). Evaluate frozen models on an independent deduplicated dataset before serving.

## Verified coverage

408 real and 795 fake (66.08% fake). Development contains 370 real and 733 fake. The supplied test list contains 8 Celeb-real, 30 YouTube-real and 62 synthetic paths. All three seeded smoke samples decoded with matching counts. The other 1,200 remain unchecked. See [results](../02_dataset_validation/test_report.md), [environment](environment_report.md), [issues](issues_report.md) and [next steps](roadmap.md).
