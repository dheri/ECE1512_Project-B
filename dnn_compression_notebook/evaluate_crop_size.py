"""Compare frozen learned codecs with optimized JPEG on larger center crops."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from codec import _parts, compress, decompress, payload_size
from comparison import jpeg_roundtrip
from data import ImageDataset
from engine import load_checkpoint
from evaluate_ablations import inference_only, metrics, plt

BASE = "VQ 256 / zlib"
CONTEXT = "VQ 256 / context"
JPEG = "JPEG optimized"
QUALITIES = (*range(1, 51), *range(55, 91, 5))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["q"]].append(row)
    results = []
    for (method, q), group in groups.items():
        pixels = sum(row["pixels"] for row in group)
        result = dict(method=method, q=q, n=len(group),
                      bpp=8 * sum(row["file_bytes"] for row in group) / pixels,
                      psnr=math.fsum(row["psnr"] for row in group) / len(group),
                      ssim=math.fsum(row["ssim"] for row in group) / len(group))
        if method != JPEG:
            result["payload_bpp"] = 8 * sum(row["payload_bytes"] for row in group) / pixels
            result["modes"] = dict(Counter(row["mode"] for row in group))
        results.append(result)
    return results


def match_rate(rate, jpeg):
    """Return an observed JPEG point and a local equal-rate estimate."""
    nearest = min(jpeg, key=lambda row: abs(row["bpp"] - rate))
    below = [row for row in jpeg if row["bpp"] <= rate]
    above = [row for row in jpeg if row["bpp"] >= rate]
    if not below or not above:
        return dict(nearest=nearest, bracket=None, interpolated=None)
    lo = max(below, key=lambda row: row["bpp"])
    hi = min(above, key=lambda row: row["bpp"])
    fraction = (rate - lo["bpp"]) / (hi["bpp"] - lo["bpp"]) if hi["bpp"] > lo["bpp"] else 0
    estimate = {m: lo[m] + fraction * (hi[m] - lo[m]) for m in ("psnr", "ssim")}
    return dict(nearest=nearest, bracket=[lo, hi], interpolated=estimate)


def plot_rates(results, output):
    jpeg = sorted((r for r in results if r["method"] == JPEG), key=lambda r: r["bpp"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for ax, key, ylabel in zip(axes, ("psnr", "ssim"), ("Mean PSNR (dB)", "Mean RGB SSIM")):
        ax.plot([r["bpp"] for r in jpeg], [r[key] for r in jpeg], ".-", label=JPEG)
        for row in results:
            if row["method"] != JPEG:
                ax.scatter(row["bpp"], row[key], s=36, label=row["method"], zorder=3)
        ax.set(xlabel="Whole-file bits per pixel", ylabel=ylabel)
        ax.grid(alpha=.22)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.savefig(output / "rate_distortion.png", dpi=185)
    plt.close(fig)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--context-checkpoint", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.crop_size < 11:
        parser.error("Crop size must be at least 11 for valid-window SSIM.")
    torch.set_num_threads(args.threads)
    protocol = json.loads(args.protocol.read_text())
    items = protocol["used_paths"]["test"]
    paths = [Path(p) for p in items]
    if not paths or len(set(paths)) != len(paths) or any(
        not p.parts or p.parts[0] != "test" or ".." in p.parts for p in paths
    ):
        parser.error("Expected unique relative paths under the prepared test split.")
    dataset = ImageDataset([args.data_root / p for p in paths], args.crop_size)
    device = torch.device("cpu")
    base, base_state = load_checkpoint(args.checkpoint, inference_only, device)
    context, context_state = load_checkpoint(args.context_checkpoint, inference_only, device)
    assert base.config == context.config
    for name, tensor in base_state["state_dict"].items():
        torch.testing.assert_close(tensor, context_state["state_dict"][name], rtol=0, atol=0)
    assert not hasattr(base, "coder_left") and hasattr(context, "coder_left")
    args.output.mkdir(parents=True, exist_ok=False)

    rows = []
    pixels = args.crop_size**2
    for i in range(len(dataset)):
        x = dataset[i][None]
        array = x[0].permute(1, 2, 0).numpy()
        hard = base(x)
        common = dict(image=i, path=items[i], pixels=pixels)
        for name, model in ((BASE, base), (CONTEXT, context)):
            stream = compress(model, x)
            with patch.object(model, "decode_indices", wraps=model.decode_indices) as lookup:
                decoded = decompress(model, stream)
                torch.testing.assert_close(lookup.call_args.args[0], hard["indices"], rtol=0, atol=0)
            torch.testing.assert_close(decoded, hard["reconstruction"], rtol=0, atol=0)
            if name == BASE:
                psnr, ssim = metrics(decoded, x)
            rows.append(dict(common, method=name, q="", file_bytes=len(stream),
                             payload_bytes=payload_size(stream), psnr=psnr, ssim=ssim,
                             mode=_parts(stream)[1].get("c", 0)))
        for q in QUALITIES:
            stream, jpeg = jpeg_roundtrip(array, q, optimize=True)
            psnr, ssim = metrics(torch.from_numpy(jpeg).permute(2, 0, 1)[None], x)
            rows.append(dict(common, method=JPEG, q=q, file_bytes=len(stream),
                             payload_bytes="", psnr=psnr, ssim=ssim, mode=""))
        if (i + 1) % 32 == 0 or i + 1 == len(dataset):
            print(f"Evaluated {i + 1}/{len(dataset)} crops", flush=True)

    with (args.output / "per_image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    results = summarize(rows)
    jpeg = [r for r in results if r["method"] == JPEG]
    matches = {r["method"]: match_rate(r["bpp"], jpeg) for r in results if r["method"] != JPEG}
    summary = dict(crop_size=args.crop_size, test_count=len(dataset),
                   training_crop_size=protocol["data_config"]["crop_size"],
                   jpeg_settings=dict(optimize=True, subsampling=0, qualities=QUALITIES),
                   exact_index_and_image_checks=2 * len(dataset),
                   shared_checkpoint_bytes={BASE: args.checkpoint.stat().st_size,
                                            CONTEXT: args.context_checkpoint.stat().st_size},
                   rate_definition="8 * sum(complete file bytes) / sum(input pixels); shared weights excluded",
                   jpeg_matching="Linear interpolation between the two bracketing mean JPEG points; no extrapolation",
                   results=results, matched_jpeg=matches)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_rates(results, args.output)
    for row in results:
        if row["method"] == JPEG:
            continue
        matched = matches[row["method"]]
        nearest = matched["nearest"]
        print(f"{row['method']}: {row['bpp']:.4f} BPP, {row['psnr']:.3f} dB, SSIM {row['ssim']:.5f}")
        print(f"  Nearest optimized JPEG Q{nearest['q']}: {nearest['bpp']:.4f} BPP, "
              f"{nearest['psnr']:.3f} dB, SSIM {nearest['ssim']:.5f}")
        if estimate := matched["interpolated"]:
            print(f"  Delta vs interpolated JPEG at equal BPP: "
                  f"{row['psnr'] - estimate['psnr']:+.3f} dB, {row['ssim'] - estimate['ssim']:+.5f} SSIM")


if __name__ == "__main__":
    main()
