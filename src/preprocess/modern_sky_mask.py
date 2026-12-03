import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

CITYSCAPES_SKY_ID = 10
MODEL_ID = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate DriveStudio-compatible sky masks using HuggingFace SegFormer."
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path("data/nuscenes/processed_10Hz/mini"),
        help="Path to processed scenes directory (contains 000/, 001/, ...).",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        help="Specific scene IDs to process (e.g. 000 001 008). Defaults to all scenes.",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def get_scene_dirs(data_root: Path, scenes: list[str] | None) -> list[Path]:
    if scenes is not None:
        return [data_root / f"{int(s):03d}" if s.isdigit() else data_root / s for s in scenes]
    return sorted([p for p in data_root.iterdir() if p.is_dir() and (p / "images").exists()])


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    processor = SegformerImageProcessor.from_pretrained(MODEL_ID)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(device).eval()

    scene_dirs = get_scene_dirs(args.data_root, args.scenes)
    if not scene_dirs:
        raise FileNotFoundError(f"No valid scene directories found under {args.data_root}")

    for scene_dir in scene_dirs:
        img_dir = scene_dir / "images"
        mask_dir = scene_dir / "sky_masks"
        mask_dir.mkdir(parents=True, exist_ok=True)

        img_paths = sorted(
            [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        if not args.overwrite:
            img_paths = [p for p in img_paths if not (mask_dir / f"{p.stem}.png").exists()]

        if not img_paths:
            print(f"[{scene_dir.name}] Sky masks already exist, skipping.")
            continue

        for i in tqdm(range(0, len(img_paths), args.batch_size), desc=f"SkyMask {scene_dir.name}"):
            batch_paths = img_paths[i : i + args.batch_size]
            pil_images = [Image.open(p).convert("RGB") for p in batch_paths]
            orig_sizes = [(im.height, im.width) for im in pil_images]

            inputs = processor(images=pil_images, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(**inputs).logits  # (B, C, H/4, W/4)

            for idx, (img_path, (h, w)) in enumerate(zip(batch_paths, orig_sizes)):
                up_logits = F.interpolate(
                    logits[idx : idx + 1].float(),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )
                pred = up_logits.argmax(dim=1).squeeze(0).cpu().numpy()
                sky_mask = (pred == CITYSCAPES_SKY_ID).astype(np.uint8) * 255
                Image.fromarray(sky_mask, mode="L").save(mask_dir / f"{img_path.stem}.png")

    print("Done generating sky masks.")


if __name__ == "__main__":
    main()