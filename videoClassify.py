import os
import torch
import torchvision.transforms as transforms
from PIL import Image
from model import ContentModerationModel

BASE = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 16
NUM_CLASSES = 5

LABEL_MAP = {0: "safe", 1: "nudity", 2: "violence", 3: "crime", 4: "danger"}

model = ContentModerationModel(num_classes=NUM_CLASSES, seq_len=SEQ_LEN)
model.load_state_dict(
    torch.load(os.path.join(BASE, "best_model.pth"), map_location=DEVICE)
)
model.eval()
model.to(DEVICE)

transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def VideoFrameClassification(frames):
    """
    frames: list of SEQ_LEN numpy arrays (BGR from OpenCV)
    returns: (int label, str label_name)
    """
    tensors = []
    for frame in frames:
        pil = Image.fromarray(frame[..., ::-1]).convert("RGB")
        tensors.append(transform(pil))

    while len(tensors) < SEQ_LEN:
        tensors.append(tensors[-1])

    sequence = torch.stack(tensors).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(sequence)
        output_mean = output.mean(dim=1)
        _, predicted = torch.max(output_mean, 1)

    label = int(predicted.item())
    return label, LABEL_MAP[label]
