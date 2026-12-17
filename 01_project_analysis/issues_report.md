# Open issues

- P0. Full scan complete. See [Phase 2](../02_dataset_validation/phase2.md). OpenCV frame-count agreement cannot rule out concealed decoder errors. Duration is approximate for variable frame rates. Quarantine failures logically without moving originals.
- P0. Eight potential source families and 14 identity tokens span the official boundary. Avoid tuning on the sampled test clip.
- P1. CUDA inaccessible in this session. Check host WSL GPU access before selecting a torch build.
- P1. Mounted drive metadata access is slow. Avoid repeated directory walks and large in-memory batches.
- P1. No visible Git history or dependency lock. Confirm version control before implementation. Keep originals and biometric derivatives out of commits.
