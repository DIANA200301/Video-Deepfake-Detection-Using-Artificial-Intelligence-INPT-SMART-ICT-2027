# Prisme — AI-Powered Video Deepfake Detection

**INPT · Smart ICT Engineering · Academic Project 2026–2027**

Prisme is an end-to-end computer vision application designed to detect facial manipulation in videos. It combines OpenCV, MTCNN, PyTorch and EfficientNet-B0 with a FastAPI backend, a React frontend and a Docker/DevSecOps deployment workflow.

The selected model achieved **95% video-level accuracy** and **98.64% ROC-AUC** on the project's 100-video Celeb-DF test set. Prisme is intended as a supervised academic prototype, not a definitive forensic authentication tool.

## Project objectives

- Build a reproducible deepfake detection pipeline, from raw video to video-level prediction.
- Compare a custom CNN trained from scratch with a pretrained EfficientNet-B0.
- Reduce source-video data leakage using group-aware dataset splitting.
- Deliver a web interface for video upload and analysis.
- Integrate testing, containerization, security checks and monitoring into the software lifecycle.

## System architecture

```mermaid
flowchart TD
    U[User] --> F[React frontend]
    F -->|REST API| B[FastAPI backend]
    B --> V[Video validation]
    V --> E[OpenCV: uniform frame sampling]
    E --> M[MTCNN: face detection and landmarks]
    M --> A[Face alignment and ImageNet normalization]
    A --> N[EfficientNet-B0 inference]
    N --> S[Video-level score aggregation]
    S --> R[Result: REAL, FAKE or insufficient evidence]
    R --> B
    B --> F
    B -.-> L[Operational logs and metrics]
```

## Dataset and methodology

The local Celeb-DF dataset contains 1,203 videos (408 authentic and 795 manipulated). After grouping related source footage and reserving 15 development videos to limit overlap with test footage, 1,188 videos remained eligible.

| Partition | Videos | Extracted frames | Aligned face images |
|---|---:|---:|---:|
| Training | 870 | 17,400 | 17,390 |
| Validation | 218 | 4,360 | 4,360 |
| Test | 100 | 2,000 | 2,000 |
| **Total** | **1,188** | **23,760** | **23,750** |

The pipeline samples 20 frames per video, detects faces and aligns them using facial landmarks, then prepares RGB images of 224 × 224 pixels. Training augmentation is applied dynamically; validation and test transformations are deterministic. The numeric label convention is FAKE = 0 and REAL = 1. Evaluation treats FAKE as the positive class.

### Training and evaluation

The CNN baseline is trained from scratch. EfficientNet-B0 uses ImageNet transfer learning followed by fine-tuning. Model selection uses validation video-level ROC-AUC. Video scores aggregate the frame-level fake-class scores. The held-out test is reserved for final evaluation.

| Video-level validation metric | Baseline CNN | EfficientNet-B0 |
|---|---:|---:|
| Accuracy | 88.53% | **95.41%** |
| Precision | 97.62% | **99.27%** |
| Recall | 84.83% | **93.79%** |
| F1-score | 90.77% | **96.45%** |
| ROC-AUC | 95.48% | **99.40%** |

Both validation columns use the same decision threshold (approximately 0.659189). A separately optimized EfficientNet validation threshold achieved 96.79% accuracy; this is not a test result.

### Final test — EfficientNet-B0

| Metric | Result |
|---|---:|
| Accuracy | **95.00%** |
| Precision | 100.00% |
| Recall | 91.94% |
| F1-score | 95.80% |
| ROC-AUC | 98.64% |

The final test contains 62 manipulated and 38 authentic videos. The reported metrics correspond to 57 true positives, 38 true negatives, 5 false negatives and 0 observed false positives. See the Phase 9 deployment configuration for the frozen inference threshold.

## Technology stack

| Layer | Technology |
|---|---|
| Computer vision | OpenCV, MTCNN, Pillow |
| Deep learning | PyTorch, torchvision, CNN, EfficientNet-B0 |
| Backend | FastAPI, Pydantic |
| Frontend | React, Vite |
| Deployment | Docker, Docker Compose |
| DevSecOps workflow | GitHub Actions, automated tests, dependency and image scanning |
| Development environment | Ubuntu WSL2, Python 3.12, NVIDIA RTX 3050 (6 GB) |

## Repository organization

The project follows a phase-based structure. Data, generated face crops, large checkpoints and secrets should not be committed.

```text
deepFake/
├── 01_project_analysis/
├── 02_dataset_validation/
├── 03_dataset_splitting/
├── 04_frame_extraction/
├── 05_face_extraction/
├── 06_dataset_dataloader/
├── 07_baseline_cnn/
├── 08_efficientnet_b0/
├── 09_final_evaluation/
├── 10_fullstack_devsecops/
├── ai_engine/
└── data/                  # Local datasets and derived images
```

## Getting started — Windows with Ubuntu WSL2

Clone the repository once its files have been pushed, then follow the Phase 10 guide for dependency installation and model artifact setup. Access to the model checkpoint and compatible Python environments is required; cloning the source alone does not supply the dataset or weights.

For the existing development workstation, open Ubuntu (not PowerShell) and run:

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/10_fullstack_devsecops
export API_PYTHON="$HOME/ns-3-dev/.venv/bin/python"
export MODEL_PYTHON="$HOME/.venvs/deepfake-mtcnn/bin/python"
DEVICE=cuda bash run.sh
```

The paths above are specific to the original development machine. On another machine, set both variables to the Python executables of the corresponding compatible environments and adjust the project path.

Wait for the application startup message, then open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser.

If GPU startup fails, stop the process with Ctrl+C and run:

```bash
DEVICE=cpu bash run.sh
```

Use the on-screen upload controls to analyze an authorized local video. The target upload limits are 100 MB and 60 seconds; the runtime configuration determines the actual enforced limits. Keep the terminal open during use.

### Docker and DevSecOps

Consult the Phase 10 documentation for the actual Compose services, required environment variables, test commands, scan reports and monitoring endpoints. The intended workflow is:

```mermaid
flowchart LR
    A[Source change] --> B[Lint and automated tests]
    B --> C[Dependency, secret and static analysis]
    C --> D[Container build]
    D --> E[Container security scan]
    E --> F[Local deployment]
    F --> G[Logs and monitoring]
```

A successful build is not a guarantee of security. Keep dependencies reviewed, restrict access to uploaded videos, and document unresolved scan findings. Do not expose the local prototype to the public internet without additional security and privacy review.

## Limitations and responsible use

- The reported scores are specific to the local Celeb-DF evaluation protocol; they do not demonstrate generalization to all manipulation methods or unseen identities.
- Source-family separation and heuristic near-duplicate checks reduce known overlap but cannot eliminate every potential leak. Celebrity identity overlap remains, and YouTube identities are unresolved.
- The detector analyzes visible facial content, not audio or all types of digital manipulation.
- A model score is not proof that a video is genuine or manipulated. Low-quality footage, multiple faces and missing detections may produce unreliable results.
- Use only media you are authorized to process. Respect dataset access conditions and do not redistribute protected videos or biometric derivatives.
- External dataset validation and further robustness testing are recommended before real-world deployment.

## Acknowledgments

- Celeb-DF: A large-scale challenging dataset for DeepFake Forensics.
- PyTorch and torchvision projects; OpenCV; facenet-pytorch.
- INPT Smart ICT engineering program.

## Project status

Academic prototype developed through ten phases, from dataset audit and model training to application integration and deployment preparation. Refer to each phase's reports for recorded results and implementation details.

**Prisme — Video Deepfake Detection Using Artificial Intelligence**
