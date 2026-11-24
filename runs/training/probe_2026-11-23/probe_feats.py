"""Probe experiment, box half 1 (2026-11-23): one model's features pooled over every region in regions.json
(probe_regions.py). Per region two vectors per layer, concatenated: the mean over the region's box and over its
surroundings (the box widened; captions sit beside or above). Layers: the backbone's four outputs (DINOv2 blocks 3,
6, 9, 12, already back on the 70 x 70 patch grid at 1120 px) and, for RF-DETR models, the projector's output (what
the decoder reads). Models:

    ours_s1   manual-only detector, build f3b20fb1 seed 1 (the one whose misses regions.json marks)
    both_s1   bulk + manual detector, build 89386fa0 seed 1
    coco      RF-DETR medium, COCO weights (where ours started)
    ffdetr    jbarrow/FFDetr (RF-DETR medium trained on CommonForms)
    3c        our three-class RF-DETR (2026-11-13 run, remote_out/3c_e30; --ckpt)
    random    RF-DETR medium, no weights loaded (random backbone and projector: the floor)
    dinov2    facebook/dinov2-with-registers-small, raw (patch 14, so 980 px for the same 70 x 70 grid)
    pixels    the page itself, grey, pooled to 8 x 16 (the other floor)

    python probe_feats.py --model ours_s1 --regions regions.json --pages /data/build/key_pages --out /data/out/probe
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import roi_align

GRID = 70
CKPT = {"ours_s1": "/data/out_build_s1/ours/checkpoint_best_total.pth",
        "both_s1": "/data/out_build_both_s1/both/checkpoint_best_total.pth",
        "coco": "rf-detr-medium.pth"}
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def context(r):
    w, h = r[2] - r[0], r[3] - r[1]
    px, py = max(0.5 * w, 40.0), max(h, 12.0)
    return [r[0] - px, r[1] - py, r[2] + px, r[3] + py]


def to_grid(r, m, size):
    """Page points -> feature-grid units (the page is squashed to a square, so x and y scale apart)."""
    s, (ox, oy) = m["scale"], m["origin"]
    W, H = m["px"]
    return [(r[0] - ox) * s * size / W, (r[1] - oy) * s * size / H, (r[2] - ox) * s * size / W, (r[3] - oy) * s * size / H]


def pool(feat, rects, m, out=(1, 1)):
    """feat (1, C, h, w); rects in page points -> (K, 2 * C * out) float16: box mean, surroundings mean."""
    size = feat.shape[-1]
    boxes = [to_grid(r, m, size) for r in rects] + [to_grid(context(r), m, size) for r in rects]
    b = torch.tensor([[0.0] + q for q in boxes], dtype=torch.float32, device=feat.device)
    v = roi_align(feat.float(), b, output_size=out, spatial_scale=1.0, sampling_ratio=4, aligned=True).flatten(1)
    k = len(rects)
    return torch.cat([v[:k], v[k:]], 1).cpu().numpy().astype(np.float16)


class RFDETRTaps:
    """An RF-DETR medium with forward hooks on the backbone's encoder (4 maps) and projector (1 map)."""

    def __init__(self, name, device):
        from rfdetr import RFDETRMedium
        kw = dict(resolution=1120, device=device)
        if name == "random":
            torch.manual_seed(0)
            self.m = RFDETRMedium(pretrain_weights=None, num_classes=1, **kw)
        elif name == "ffdetr":
            from huggingface_hub import hf_hub_download
            self.m = RFDETRMedium(pretrain_weights=hf_hub_download("jbarrow/FFDetr", "FFDetr.pth"), num_classes=1, **kw)
        elif name == "3c":
            self.m = RFDETRMedium(pretrain_weights=CKPT[name], num_classes=3, **kw)
        elif name == "coco":
            self.m = RFDETRMedium(pretrain_weights=CKPT[name], **kw)
        else:
            self.m = RFDETRMedium(pretrain_weights=CKPT[name], num_classes=1, **kw)
        bb = self.m.model.model.backbone[0]
        self.got = {}
        bb.encoder.register_forward_hook(lambda mod, i, o: self.got.__setitem__("enc", o))
        bb.projector.register_forward_hook(lambda mod, i, o: self.got.__setitem__("proj", o))

    def __call__(self, img):
        self.got.clear()
        with torch.no_grad():
            self.m.predict(img, threshold=0.99, include_source_image=False)
        maps = list(self.got["enc"]) + [self.got["proj"][0]]
        for f in maps:
            assert f.dim() == 4 and f.shape[-1] == GRID and f.shape[-2] == GRID, f.shape
        return dict(zip(["L3", "L6", "L9", "L12", "P"], maps))


class DinoTaps:
    def __init__(self, device):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained("facebook/dinov2-with-registers-small").to(device).eval()
        self.device, self.skip = device, 1 + self.m.config.num_register_tokens

    def __call__(self, img):
        x = torch.from_numpy(np.asarray(img.resize((980, 980), Image.BILINEAR), dtype=np.float32) / 255).permute(2, 0, 1)
        x = ((x - MEAN) / STD)[None].to(self.device)
        out = {}
        with torch.no_grad():
            hs = self.m(pixel_values=x, output_hidden_states=True).hidden_states
            for i in (3, 6, 9, 12):
                t = self.m.layernorm(hs[i])[:, self.skip:]                 # patch tokens only
                out[f"L{i}"] = t.transpose(1, 2).reshape(1, -1, GRID, GRID)
        return out


def pixels(img):
    g = torch.from_numpy(np.asarray(img.convert("L").resize((1120, 1120), Image.BILINEAR), dtype=np.float32) / 255)
    return {"px": g[None, None]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--regions", required=True)
    ap.add_argument("--pages", required=True, help="key_pages folder (jpgs + manifest.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="first N pages only (smoke test)")
    ap.add_argument("--ckpt", help="checkpoint path instead of the box's (smoke test at home)")
    a = ap.parse_args()
    if a.ckpt:
        CKPT[a.model] = a.ckpt
    R = json.load(open(a.regions))
    man = {m["pid"]: m for m in json.load(open(Path(a.pages) / "manifest.json"))}
    pages = R["pages"][:a.limit] if a.limit else R["pages"]
    by_page = {}
    for j, r in enumerate(R["regions"]):
        by_page.setdefault(r["pid"], []).append(j)
    keep = [j for p in pages for j in by_page[p]]                      # region order of the output rows
    row = {j: n for n, j in enumerate(keep)}
    taps = (pixels if a.model == "pixels" else DinoTaps(a.device) if a.model == "dinov2" else RFDETRTaps(a.model, a.device))
    out, t0 = {}, time.time()
    for i, p in enumerate(pages):
        img = Image.open(Path(a.pages) / f"{p}.jpg").convert("RGB")
        js = by_page[p]
        rects = [R["regions"][j]["rect"] for j in js]
        for name, f in taps(img).items():
            v = pool(f, rects, man[p], out=(8, 16) if name == "px" else (1, 1))
            if name not in out:
                out[name] = np.zeros((len(keep), v.shape[1]), np.float16)
            out[name][[row[j] for j in js]] = v
        if i % 200 == 0:
            print(a.model, i, f"{time.time() - t0:.0f}s", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / f"feats_{a.model}.npz", rows=np.array(keep), **out)
    print("done", a.model, len(pages), "pages", len(keep), "regions", f"{time.time() - t0:.0f}s", flush=True)
