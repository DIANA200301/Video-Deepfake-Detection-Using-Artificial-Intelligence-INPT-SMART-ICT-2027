# Phase 4 · verified frame extraction

All 1,188 eligible videos produced 20 distinct frame indices each. The 15 excluded paths were screened before decoding. The 100 test videos remain in their original split. No failed videos, missing frames, unexpected PNGs, pixel mismatches or cross-split video, group, output path or exact pixel collisions were found.

| Partition | Videos | FAKE (0) | REAL (1) | Frames | PNG bytes |
|---|---:|---:|---:|---:|---:|
| Training | 870 | 11,540 | 5,860 | 17,400 | 4,821,979,715 |
| Validation | 218 | 2,900 | 1,460 | 4,360 | 1,150,060,115 |
| Test | 100 | 1,240 | 760 | 2,000 | 608,079,489 |
| Total | 1,188 | 15,680 | 8,080 | 23,760 | 6,580,119,319 |

PNG payload totals 6.58 GB (6.13 GiB), excluding filesystem allocation overhead and analysis artifacts.

![Distribution](frame_distribution.png)

## Method and evidence

A six-video training and validation smoke run covered all three sources. Its 120 PNGs passed read-back and metadata validation. Visual inspection of the sample sheet showed intact scenes and corresponding real and synthetic backgrounds. The full run reused verified smoke images. Three CPU workers sampled rounded evenly spaced indices from zero through the final decoded frame. No source resizing, face processing or augmentation was applied.

![Development samples](frame_samples.png)

All saved images were read back. Compressed SHA-256, decoded BGR pixel digest and dimensions agreed with the extraction records. Validation reconstructed each expected path and index from Phase 3 and checked exact pixel isolation. Six automated tests passed, including invalid video, short input, interrupted checkpoint, damaged output, split exclusion and reproducible sampling checks. See tests.log, execution.log and progress.log.

## Limitations and next phase

There are 23,759 distinct pixel hashes. Training video Celeb-real/id10_0006.mp4 has identical decoded pixels at indices 63 and 72. Both temporal samples were retained. No identical frame appeared across videos. Timestamp estimates use index divided by reported FPS. Exact pixel checks cannot rule out perceptually similar images. Phase 3 celebrity overlap and unresolved YouTube identities remain.

The verified frame manifest is ready for a development-only Phase 5 face detection smoke test. Keep split, group and parent video provenance for every future crop and record missed detections. GPU access and detector dependencies remain unverified. No face detection or training has run.
