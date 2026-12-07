import os
import sys
import numpy as np
from PIL import Image
import torch

from model import CanopyAxisUNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, "test_data", "uav_r01_chip.png")
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def load_net(ckpt_path, device):
    net = CanopyAxisUNet().to(device)
    try:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location="cpu")
    net.load_state_dict(state)
    net.eval()
    return net


@torch.no_grad()
def predict_sliding_window(net, rgb, device, win_size=512, stride=256, pad=128):
    h, w = rgb.shape[:2]
    h_pad = win_size + int(np.ceil(max(0, h + 2 * pad - win_size) / stride)) * stride
    w_pad = win_size + int(np.ceil(max(0, w + 2 * pad - win_size) / stride)) * stride
    im = np.pad(rgb, ((pad, h_pad - h - pad), (pad, w_pad - w - pad), (0, 0)), mode="reflect")

    # 2D Hann weights for smooth blending across overlapping tiles
    hann = np.outer(np.hanning(win_size), np.hanning(win_size)).astype(np.float32)
    hann = np.maximum(hann, 1e-4)

    prob_sum = np.zeros((2, h_pad, w_pad), dtype=np.float32)
    w_sum = np.zeros((h_pad, w_pad), dtype=np.float32)

    for y in range(0, h_pad - win_size + 1, stride):
        for x in range(0, w_pad - win_size + 1, stride):
            tile = im[y : y + win_size, x : x + win_size].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            tile = (tile - MEAN) / STD
            out = net(torch.from_numpy(tile).to(device))
            p_e = torch.sigmoid(out["canopy_logits"])[0, 0].cpu().numpy()
            p_r = torch.sigmoid(out["axis_logits"])[0, 0].cpu().numpy()
            prob_sum[0, y : y + win_size, x : x + win_size] += p_e * hann
            prob_sum[1, y : y + win_size, x : x + win_size] += p_r * hann
            w_sum[y : y + win_size, x : x + win_size] += hann

    probs = prob_sum[:, pad : pad + h, pad : pad + w] / w_sum[None, pad : pad + h, pad : pad + w]
    return probs[0], probs[1]


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rgb = np.array(Image.open(IMG_PATH).convert("RGB"), dtype=np.uint8)
    print("Input image:", IMG_PATH, rgb.shape, "device:", device)

    # Dual checkpoints: E_canopy_FINAL for canopy mask, R_axis_FINAL for row axes
    net_e = load_net(os.path.join(BASE_DIR, "weights", "E_canopy_FINAL.pt"), device)
    net_r = load_net(os.path.join(BASE_DIR, "weights", "R_axis_FINAL.pt"), device)

    canopy_prob, _ = predict_sliding_window(net_e, rgb, device)
    _, axis_prob = predict_sliding_window(net_r, rgb, device)

    canopy_mask = canopy_prob >= 0.5
    axis_mask = axis_prob >= 0.5

    # Save probabilities, masks, and an overlay preview
    np.savez_compressed(
        os.path.join(OUT_DIR, "uav_probs.npz"),
        canopy_prob=canopy_prob.astype(np.float32),
        axis_prob=axis_prob.astype(np.float32),
    )
    Image.fromarray((canopy_mask * 255).astype(np.uint8)).save(os.path.join(OUT_DIR, "canopy_mask.png"))
    Image.fromarray((axis_mask * 255).astype(np.uint8)).save(os.path.join(OUT_DIR, "row_axis_mask.png"))

    overlay = rgb.astype(np.float32).copy()
    overlay[canopy_mask] = overlay[canopy_mask] * 0.65 + np.array([30, 210, 90], dtype=np.float32) * 0.35
    overlay[axis_mask] = np.array([255, 75, 30], dtype=np.float32)
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(os.path.join(OUT_DIR, "uav_overlay.png"))

    print(f"Done. Canopy area: {canopy_mask.mean() * 100:.2f}%, row-axis band: {axis_mask.mean() * 100:.2f}%")
    print("Outputs saved to:", OUT_DIR)
