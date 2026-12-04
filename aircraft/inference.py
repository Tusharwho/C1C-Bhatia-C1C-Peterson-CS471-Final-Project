"""Predict the aircraft type in a new image with a saved checkpoint."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .data import letterbox, padded_box


def preprocess(image, meta, box=None) -> torch.Tensor:
    """Apply exactly the evaluation preprocessing used in training: optional padded crop -> letterbox -> normalise."""
    im = image if isinstance(image, Image.Image) else Image.open(image)
    im = im.convert("RGB")
    if box is not None:
        im = im.crop(padded_box(box, im.width, im.height, meta["box_padding"]))
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(meta["mean"], meta["std"])])
    return tf(letterbox(im, meta["img_size"], tuple(meta["pad_color"])))


@torch.no_grad()
def predict_aircraft(model, meta, image, box=None, top_k: int = 5, device="cpu"):
    """Return the ``top_k`` most likely aircraft types as [(class_name, probability), ...], best first.

    ``box`` = (xmin, ymin, xmax, ymax) in pixels, or None if ``image`` is already a crop of one aircraft.
    Probabilities express the model's confidence; they are not a guarantee.
    """
    x = preprocess(image, meta, box).unsqueeze(0).to(device)
    model.eval()
    probs = F.softmax(model(x), dim=1)[0].cpu().numpy()
    top = np.argsort(probs)[::-1][:top_k]
    return [(meta["classes"][i], float(probs[i])) for i in top]
