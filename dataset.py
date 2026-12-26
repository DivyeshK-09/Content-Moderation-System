import os
import cv2
import torch
import random
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

LABEL_MAP = {
    "safe": 0,
    "nudity": 1,
    "violence": 2,
    "crime": 3,
    "danger": 4,
}

BASE = os.path.dirname(os.path.abspath(__file__))
UCF = os.path.join(BASE, "data", "UCF_Crime")

IMAGE_FOLDERS = {
    os.path.join(BASE, "data", "nudity"): "nudity",
    os.path.join(UCF, "Assault"): "violence",
    os.path.join(UCF, "Fighting"): "violence",
    os.path.join(UCF, "Shooting"): "violence",
    os.path.join(UCF, "Abuse"): "violence",
    os.path.join(UCF, "Robbery"): "crime",
    os.path.join(UCF, "Burglary"): "crime",
    os.path.join(UCF, "Stealing"): "crime",
    os.path.join(UCF, "Shoplifting"): "crime",
    os.path.join(UCF, "Arrest"): "crime",
    os.path.join(UCF, "Vandalism"): "crime",
    os.path.join(UCF, "Arson"): "danger",
    os.path.join(UCF, "Explosion"): "danger",
    os.path.join(UCF, "RoadAccidents"): "danger",
}

SAFE_DIR = os.path.join(BASE, "data", "safe")
VIOLENCE_DIR = os.path.join(BASE, "data", "violence")

MAX_PER_CLASS = 50000
SEQ_LEN = 16


class CombinedDataset(Dataset):
    def __init__(self, seq_len=SEQ_LEN, transform=None):
        self.seq_len = seq_len
        self.transform = transform or transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        self.aug_transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self.sequences = []
        class_sequences = {label: [] for label in LABEL_MAP.values()}

        # ── Image-only folders ──────────────────────────────────────────
        for folder, class_name in IMAGE_FOLDERS.items():
            label = LABEL_MAP[class_name]
            if not os.path.exists(folder):
                print(f"[SKIP] Missing: {folder}")
                continue
            images = sorted(
                [
                    os.path.join(folder, f)
                    for f in os.listdir(folder)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ]
            )
            seqs = []
            for i in range(0, len(images) - seq_len + 1, seq_len):
                seq = images[i : i + seq_len]
                if len(seq) == seq_len:
                    seqs.append(("images", seq, False))
            class_sequences[label].extend(seqs)
            print(
                f"[IMG] {class_name} ← {os.path.basename(folder)}: {len(images)} frames → {len(seqs)} sequences"
            )

        # ── Safe folder — images + videos ───────────────────────────────
        safe_label = LABEL_MAP["safe"]

        if not os.path.exists(SAFE_DIR):
            print(f"[SKIP] Missing: {SAFE_DIR}")
            safe_images, safe_videos = [], []
        else:
            safe_images = sorted(
                [
                    os.path.join(SAFE_DIR, f)
                    for f in os.listdir(SAFE_DIR)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ]
            )
            safe_videos = sorted(
                [
                    f
                    for f in os.listdir(SAFE_DIR)
                    if f.lower().endswith((".mp4", ".avi", ".mkv"))
                ]
            )

        safe_img_seqs = []
        for i in range(0, len(safe_images) - seq_len + 1, seq_len):
            seq = safe_images[i : i + seq_len]
            if len(seq) == seq_len:
                safe_img_seqs.append(("images", seq, False))
        class_sequences[safe_label].extend(safe_img_seqs)
        print(
            f"[IMG] safe ← safe/: {len(safe_images)} frames → {len(safe_img_seqs)} sequences"
        )

        for fname in safe_videos:
            class_sequences[safe_label].append(
                ("video_linspace", os.path.join(SAFE_DIR, fname), False)
            )
        print(f"[VID] safe ← safe/: {len(safe_videos)} videos")

        # ── Violence folder — videos only ───────────────────────────────
        violence_label = LABEL_MAP["violence"]

        if not os.path.exists(VIOLENCE_DIR):
            print(f"[SKIP] Missing: {VIOLENCE_DIR}")
            violence_videos = []
        else:
            violence_videos = sorted(
                [
                    f
                    for f in os.listdir(VIOLENCE_DIR)
                    if f.lower().endswith((".mp4", ".avi", ".mkv"))
                ]
            )

        for fname in violence_videos:
            class_sequences[violence_label].append(
                ("video_linspace", os.path.join(VIOLENCE_DIR, fname), False)
            )
        print(f"[VID] violence ← violence/: {len(violence_videos)} videos")

        # ── Balance, cap, augment ───────────────────────────────────────
        print("\n--- Dataset Summary ---")
        for label, seqs in class_sequences.items():
            random.shuffle(seqs)
            class_name = [k for k, v in LABEL_MAP.items() if v == label][0]

            if len(seqs) == 0:
                print(
                    f"  [WARNING] {class_name} (class {label}): 0 sequences found — this class will be empty!"
                )
                continue

            if len(seqs) >= MAX_PER_CLASS:
                capped = seqs[:MAX_PER_CLASS]
            else:
                capped = seqs[:]
                shortage = MAX_PER_CLASS - len(seqs)
                aug_pool = seqs * (shortage // max(len(seqs), 1) + 1)
                random.shuffle(aug_pool)
                aug_seqs = [(t, d, True) for t, d, _ in aug_pool[:shortage]]
                capped.extend(aug_seqs)

            self.sequences.extend([(seq, label) for seq in capped])
            print(
                f"  {class_name} (class {label}): {len(capped)} sequences (original: {len(seqs)})"
            )

        random.shuffle(self.sequences)
        print(f"  TOTAL: {len(self.sequences)} sequences\n")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        (seq_type, seq_data, augment), label = self.sequences[idx]
        tfm = self.aug_transform if augment else self.transform

        if seq_type == "images":
            frames = []
            for path in seq_data:
                try:
                    img = Image.open(path).convert("RGB")
                    frames.append(tfm(img))
                except Exception:
                    frames.append(torch.zeros(3, 224, 224))
            return torch.stack(frames), label

        elif seq_type == "video_linspace":
            return self._extract_linspace(seq_data, tfm), label

    def _extract_linspace(self, video_path, tfm):
        try:
            cap = cv2.VideoCapture(video_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if total < self.seq_len:
                cap.release()
                print(
                    f"[WARN] Video too short, skipping frames: {video_path} ({total} frames)"
                )
                return torch.zeros(self.seq_len, 3, 224, 224)

            frames = []
            indices = torch.linspace(0, total - 1, self.seq_len).long()
            for i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i.item())
                ret, frame = cap.read()
                if ret:
                    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    frames.append(tfm(img))
                else:
                    frames.append(torch.zeros(3, 224, 224))

            cap.release()
            while len(frames) < self.seq_len:
                frames.append(frames[-1])
            return torch.stack(frames)

        except Exception as e:
            print(f"[ERROR] Failed to read video {video_path}: {e}")
            return torch.zeros(self.seq_len, 3, 224, 224)
