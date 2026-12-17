# Architecture review

The only application module directory is ai_engine/preprocessing. Its seven zero-byte files define no callable interfaces. There is no import graph, executable pipeline, frontend, API, persistence service or container configuration to validate.

Keep the existing module boundaries. After approval, generate_metadata should own relative video IDs and source labels. Feed validated rows to explore_dataset and split_dataset. Assign partitions before extract_frames and detect_faces. Use partition, video ID and frame index as crop keys. Let dataset load crops lazily and call augmentation only in training. Keep the API dependent on a shared inference transform and video aggregator. Return an explicit insufficient-evidence result for missing faces.
