import os


BASELINE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_STARSS23_ROOT = os.path.join(BASELINE_DIR, "data_dcase2023_task3")
DEFAULT_STAIRS26_ROOT = os.path.join(BASELINE_DIR, "data_links", "STAIRS26")

STARSS23_ROOT = os.environ.get("DCASE2026_STARSS23_ROOT", DEFAULT_STARSS23_ROOT)
STAIRS26_ROOT = os.environ.get("DCASE2026_STAIRS26_ROOT", DEFAULT_STAIRS26_ROOT)

FRAMES_BASE = os.environ.get("DCASE2026_FRAMES_BASE", os.path.join(STAIRS26_ROOT, "frames_dev"))
LABELS_BASE = os.environ.get("DCASE2026_LABELS_BASE", os.path.join(STAIRS26_ROOT, "labels_dev"))

# The baseline can read 32-channel STAIRS26 Eigenmike audio and internally
# select the sparse 4-channel subset used by UpLAM.
MIC_BASE = os.environ.get("DCASE2026_MIC_BASE", os.path.join(STAIRS26_ROOT, "eigen_dev"))

UPLAM_CHECKPOINT = os.environ.get(
    "DCASE2026_UPLAM_CHECKPOINT",
    os.path.join(BASELINE_DIR, "UpLAM.pth"),
)
