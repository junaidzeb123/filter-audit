"""Dataset definitions, study constants and default paths (all relative to the repository root)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

NS = [10, 25, 50, 100]
COMMON_CAP = 600
COCO_RARE_CAP = 500
POOL_SEED = 1234
DET_ITERS = 6000
LORA_STEPS = 800
SELECTORS = ["q2b", "q8b", "clip", "rand"]
Q2B_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
Q8B_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
CLIP_MODEL = "openai/clip-vit-large-patch14"
SD_INPAINT_DIR = ROOT / "models/stable-diffusion-inpainting"
FILTER_THRESHOLD = 0.5

LABELS_DIR = ROOT / "labels"
AUDIT_SAMPLE = LABELS_DIR / "audit200_sample.json"
AUDIT_A1 = LABELS_DIR / "audit200_A1.csv"
AUDIT_A2 = LABELS_DIR / "audit200_A2.csv"
ORACLE_A1 = LABELS_DIR / "oracle750_A1.csv"
REAL_CONTROLS = ROOT / "results/voc/vlm_real_controls.jsonl"

COCO_CLIP_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "hydrant",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]
VOC_CLIP_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]


@dataclass(frozen=True)
class Dataset:
    name: str
    common: list[str]
    rare: list[str]
    clip_classes: list[str]
    seeds: list[int]
    full_design: bool
    raw_dir: Path
    image_dir: Path
    extra: dict = field(default_factory=dict)

    @property
    def classes(self) -> list[str]:
        return self.common + self.rare

    @property
    def rare_ids(self) -> list[int]:
        return [self.classes.index(c) for c in self.rare]

    @property
    def split_dir(self) -> Path:
        return ROOT / "data/splits" / self.name

    @property
    def synth_dir(self) -> Path:
        return ROOT / "synth" / self.name

    @property
    def lora_dir(self) -> Path:
        return ROOT / "loras" / self.name

    @property
    def lists_dir(self) -> Path:
        return ROOT / "lists" / self.name

    @property
    def runs_dir(self) -> Path:
        return ROOT / "results" / self.name / "runs"

    @property
    def report_dir(self) -> Path:
        return ROOT / "results" / self.name / "report"

    def ratios(self, n: int) -> list[int]:
        return [1, 2, 5, 10] if (n == 25 and self.full_design) else [5]

    def pool_ratio(self, n: int) -> int:
        return 10 if (n == 25 and self.full_design) else 5


VOC = Dataset(
    name="voc",
    common=["person", "car", "dog"],
    rare=["bicycle", "boat", "sheep"],
    clip_classes=VOC_CLIP_CLASSES,
    seeds=[0, 1, 2, 3, 4],
    full_design=True,
    raw_dir=ROOT / "data/voc/VOCdevkit/VOC2007",
    image_dir=ROOT / "data/voc/VOCdevkit/VOC2007/JPEGImages",
)

COCO = Dataset(
    name="coco",
    common=["person", "car", "chair"],
    rare=["giraffe", "hydrant", "umbrella"],
    clip_classes=COCO_CLIP_CLASSES,
    seeds=[0, 1, 2],
    full_design=False,
    raw_dir=ROOT / "data/coco",
    image_dir=ROOT / "data/coco/images/train2017",
    extra={"coco_names": {"hydrant": "fire hydrant"}},
)

DATASETS = {"voc": VOC, "coco": COCO}


def get_dataset(name: str) -> Dataset:
    return DATASETS[name]


def add_dataset_arg(parser) -> None:
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="voc", help="which dataset design to use (default: voc)")
