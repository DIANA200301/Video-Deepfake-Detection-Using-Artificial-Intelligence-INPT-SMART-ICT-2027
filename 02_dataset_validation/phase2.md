# Phase 2 results

Sequential CPU decoding completed for 1,203 unique video paths including three checkpointed smoke samples. OpenCV with FFmpeg software decoding grabbed 488,278 frames, retrieving the first image per video for dimension checks. All 1,203 frame counts agreed with OpenCV metadata. No unreadable files, invalid headers or exact SHA-256 duplicates were detected. Frame counts cannot exclude concealed codec errors or visual artifacts. FPS was 30 for 1,200 clips and approximately 29.868 for three. Estimated duration totaled 16,276.13 seconds. See [statistics](test_report.md) for ranges.

FAKE=0 accounts for 795 clips (66.08%) and REAL=1 for 408 (33.92%). Development contains 733 fake and 370 real. Test contains 62 fake and 38 real. The original test-list checksum and all memberships passed verification. Five automated tests and the final consistency check passed.

## Leakage findings

All 795 synthetic names link to an existing real filename by first ID and clip number, versus 751 by second ID. Matching FPS and decoded count supports the first candidate in 741 cases, including two ties with the second. No second-only match occurred. The 54 without a timing match require review. Differences between related files are distinct from internal header mismatches.

Six real clip keys cross partitions with timing corroboration (12 direct real/synthetic cross-partition pairs). The broader first-ID rule finds eight shared families among 158, involving 15 development and 43 test clips. See dataset_statistics.json for names and candidate_links.csv for timing matches. These are provisional associations. No visual near-duplicate or face recognition analysis was performed. Fourteen celebrity identity tokens occur in both partitions. YouTube filenames leave 250 identities unresolved at the video level.

Follow the [split proposal](split_proposal.md) before preprocessing. No train/validation split or training was performed.
