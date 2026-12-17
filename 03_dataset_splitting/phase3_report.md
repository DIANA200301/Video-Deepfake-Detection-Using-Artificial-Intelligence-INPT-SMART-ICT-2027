# Phase 3 · Celeb-DF source-aware split

## Frozen result

| Assignment | Videos | REAL (1) | FAKE (0) | Celeb-real | YouTube-real | Groups |
|---|---:|---:|---:|---:|---:|---:|
| Train | 870 | 293 | 577 | 117 | 176 | 292 |
| Validation | 218 | 73 | 145 | 29 | 44 | 73 |
| Test | 100 | 38 | 62 | 8 | 30 | 42 |
| Excluded | 15 | 4 | 11 | 4 | 0 | 8 |

![Class and source distributions](split_distribution.png)

All fake clips come from Celeb-synthesis. The 1,088 eligible videos split 79.96% / 20.04%. Fake proportions are 66.32% and 66.51%. Excluded group counts overlap the test group count by design. All 1,203 rows retain original paths, labels, metadata and SHA-256 values. No original video was moved or deleted.

## Footage investigation

On first pass the CPU reader verified all content digests against Phase 2. It sampled nine positions from 7% to 93% of each video in memory. Each image became a 144-bit hash by thresholding a 12×12 low-frequency DCT block of 48×48 grayscale intensity at its median after removing DC. Only hashes were cached. For every unordered pair (723,003 pairs), the score was the smallest mean Hamming distance over shifts of zero, one or two samples in either direction, using seven to nine aligned observations.

The first identity and suffix predict a real path for all 795 synthetic clips. Phase 2 identified 54 timing mismatches and two ties. All 56 fall within the 26-bit family corroboration heuristic. Across all synthetic videos, the worst first-candidate score was 20.0. The best competing second-ID candidate scored 56.286. All 751 available comparisons favor the first ID. The remaining 44 have no corresponding second-ID original. See family_checks.csv.

The stricter general screen at 22 bits (about 15% differing bits) flagged 3,097 pairs, including all 795 first-ID links. Nine cross-family links connect id13_0000 and id13_0001. They may reflect a common scene. Conservatively merging the two avoids putting visually similar footage into separate splits. No YouTube pair passed this screen. See visual_pairs.csv for scores and offsets.

## Grouping and exclusions

Connected components join first-ID families, equal SHA-256 values and flagged visual pairs. The 158 initial celebrity families and 250 YouTube singletons became 407 components. Test membership is fixed by the supplied file. Eight groups crossed its boundary. Their 15 development members are reserved in excluded_videos.csv with the related test paths. The additional visual merge required no extra exclusion. Training on this reduced development pool affects comparison with studies using all 1,103 development videos.

The seed-42 search shuffles sorted eligible component IDs 4,000 times and evaluates prefixes around the 20% target. It minimizes squared residuals in total and per-source video counts. Source balance controls class balance here. No model outcomes enter selection.

## Integrity checks and remaining risk

| Pair | Common paths | Equal SHA-256 | Shared families | Shared components | Flagged visual pairs | Shared identity tokens |
|---|---:|---:|---:|---:|---:|---:|
| Train / validation | 0 | 0 | 0 | 0 | 0 | 15 |
| Train / test | 0 | 0 | 0 | 0 | 0 | 14 |
| Validation / test | 0 | 0 | 0 | 0 | 0 | 14 |

All five automated tests passed, covering integrity and balance, seeded replay, transitive exclusion, shifted fingerprints and complete visual pair replay from cached hashes. The supplied 100 path-label pairs matched exactly. See execution.log and split_statistics.json for evidence.

The protocol measures source separation. Both celebrity tokens count toward overlap. All 250 YouTube identities remain unresolved (176 train, 44 validation, 30 test). Results cannot establish generalization to unseen people. The thresholds are heuristic and have no independently calibrated recall. Cropping, mirroring, short reused segments, substantial edits or temporal shifts may escape detection. Similar static backgrounds may cause conservative merges. Preserve assignments for every downstream derivative. No preprocessing images or models were generated.
