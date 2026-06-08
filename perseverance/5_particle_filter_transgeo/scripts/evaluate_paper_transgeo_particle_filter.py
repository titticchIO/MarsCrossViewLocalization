from __future__ import annotations
# --- bootstrap: espone ogni src/ e scripts/ di fase su sys.path ---
import sys as _sys
from pathlib import Path as _Path
_PERS = _Path(__file__).resolve().parents[2]
for _d in sorted(_PERS.glob('*/src')) + sorted(_PERS.glob('*/scripts')):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
# --- fine bootstrap ---


import argparse
import csv
import math
import sys
from pathlib import Path


import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from PaperTransGeo.dataset import get_transgeo_transform
from PaperTransGeo.evaluate_retrieval import load_model, resolve_device
from PaperTransGeo.particle_filter import (
    ParticleFilter,
    ParticleFilterConfig,
    angular_error_rad,
    initialise_gaussian_particles,
    initialise_grid_particles,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a TransGeo checkpoint as the measurement model in a particle filter."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--trajectory-csv",
        required=True,
        help="CSV with time/order, x_m, y_m, bearing_rad, and ground_relpath columns.",
    )
    parser.add_argument("--aerial-map", required=True)
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["known_start", "lost_in_space"], default="known_start")
    parser.add_argument("--map-meters-per-pixel", type=float, required=True)
    parser.add_argument("--local-patch-meters", type=float, default=None)
    parser.add_argument("--patch-pixels", type=int, default=256)
    parser.add_argument("--num-particles", type=int, default=500)
    parser.add_argument("--sigma-bearing-deg", type=float, default=15.0)
    parser.add_argument("--mean-step-m", type=float, default=0.25)
    parser.add_argument("--sigma-step-m", type=float, default=0.10)
    parser.add_argument("--sigma-position-m", type=float, default=0.10)
    parser.add_argument("--measurement-base", type=float, default=1e10)
    parser.add_argument("--x-min", type=float, default=0.0)
    parser.add_argument("--x-max", type=float, default=None)
    parser.add_argument("--y-min", type=float, default=0.0)
    parser.add_argument("--y-max", type=float, default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def resolve_path(path: str, root_dir: str | Path) -> Path:
    path_obj = Path(path)
    if path_obj.is_absolute():
        return path_obj
    return Path(root_dir) / path_obj


def extract_rotated_patch(
    aerial_map: Image.Image,
    x_m: float,
    y_m: float,
    bearing_rad: float,
    map_meters_per_pixel: float,
    local_patch_meters: float,
    patch_pixels: int,
) -> Image.Image:
    width, height = aerial_map.size
    x_px = x_m / map_meters_per_pixel
    y_px = height - (y_m / map_meters_per_pixel)
    crop_pixels = local_patch_meters / map_meters_per_pixel
    bearing_deg = math.degrees(bearing_rad)
    rotated = aerial_map.rotate(
        -bearing_deg,
        resample=Image.Resampling.BICUBIC,
        center=(x_px, y_px),
        fillcolor=(0, 0, 0),
    )
    half = crop_pixels / 2.0
    crop = rotated.crop((x_px - half, y_px - half, x_px + half, y_px + half))
    return crop.resize((patch_pixels, patch_pixels), Image.Resampling.BICUBIC)


@torch.no_grad()
def score_particles(
    model,
    transform,
    ground_path: Path,
    aerial_map: Image.Image,
    particles: torch.Tensor,
    args,
    device: torch.device,
) -> torch.Tensor:
    with Image.open(ground_path) as image:
        ground = transform(image.convert("RGB")).unsqueeze(0).to(device)
    ground_embedding = model.forward_ground(ground)

    aerial_tensors = []
    for particle in particles.cpu():
        patch = extract_rotated_patch(
            aerial_map=aerial_map,
            x_m=float(particle[0]),
            y_m=float(particle[1]),
            bearing_rad=float(particle[2]),
            map_meters_per_pixel=args.map_meters_per_pixel,
            local_patch_meters=args.local_patch_meters,
            patch_pixels=args.patch_pixels,
        )
        aerial_tensors.append(transform(patch.convert("RGB")))
    aerial_batch = torch.stack(aerial_tensors).to(device)
    aerial_embeddings = model.forward_aerial(aerial_batch)
    return (ground_embedding @ aerial_embeddings.T).squeeze(0).detach()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, ckpt_args = load_model(args.checkpoint, device)
    image_size = int(ckpt_args.get("image_size", args.patch_pixels))
    transform = get_transgeo_transform(image_size=image_size, is_train=False)
    if image_size != args.patch_pixels:
        transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    trajectory = pd.read_csv(args.trajectory_csv)
    required = {"x_m", "y_m", "bearing_rad", "ground_relpath"}
    missing = required - set(trajectory.columns)
    if missing:
        raise ValueError(f"Trajectory CSV missing columns: {sorted(missing)}")
    if "time" in trajectory.columns:
        trajectory = trajectory.sort_values("time")

    aerial_map = Image.open(args.aerial_map).convert("RGB")
    if args.local_patch_meters is None:
        args.local_patch_meters = args.patch_pixels * args.map_meters_per_pixel
    if args.x_max is None:
        args.x_max = aerial_map.width * args.map_meters_per_pixel
    if args.y_max is None:
        args.y_max = aerial_map.height * args.map_meters_per_pixel

    first = trajectory.iloc[0]
    generator = torch.Generator(device=device).manual_seed(args.seed)
    sigma_bearing_rad = math.radians(args.sigma_bearing_deg)
    if args.mode == "known_start":
        initial_particles = initialise_gaussian_particles(
            center_x=float(first["x_m"]),
            center_y=float(first["y_m"]),
            center_bearing_rad=float(first["bearing_rad"]),
            num_particles=args.num_particles,
            sigma_position_m=args.sigma_position_m,
            sigma_bearing_rad=sigma_bearing_rad,
            device=device,
            generator=generator,
        )
    else:
        initial_particles = initialise_grid_particles(
            x_min=args.x_min,
            x_max=args.x_max,
            y_min=args.y_min,
            y_max=args.y_max,
            bearing_rad=float(first["bearing_rad"]),
            num_particles=args.num_particles,
            device=device,
        )

    particle_filter = ParticleFilter(
        initial_particles=initial_particles,
        config=ParticleFilterConfig(
            num_particles=args.num_particles,
            sigma_bearing_rad=sigma_bearing_rad,
            mean_step_m=args.mean_step_m,
            sigma_step_m=args.sigma_step_m,
            measurement_base=args.measurement_base,
        ),
        generator=generator,
    )

    rows = []
    for index, row in tqdm(list(trajectory.iterrows()), desc="Particle filter"):
        if index != trajectory.index[0]:
            particle_filter.predict()
        similarities = score_particles(
            model=model,
            transform=transform,
            ground_path=resolve_path(str(row["ground_relpath"]), args.root_dir),
            aerial_map=aerial_map,
            particles=particle_filter.particles,
            args=args,
            device=device,
        )
        particle_filter.update_from_cosine_similarity(similarities)
        estimate = particle_filter.estimate().detach().cpu()
        truth = torch.tensor(
            [float(row["x_m"]), float(row["y_m"]), float(row["bearing_rad"])],
            dtype=torch.float32,
        )
        distance_error = torch.linalg.norm(estimate[:2] - truth[:2]).item()
        bearing_error_deg = math.degrees(
            angular_error_rad(estimate[2], truth[2]).item()
        )
        rows.append(
            {
                "index": int(index),
                "time": row.get("time", index),
                "x_m": truth[0].item(),
                "y_m": truth[1].item(),
                "bearing_rad": truth[2].item(),
                "estimate_x_m": estimate[0].item(),
                "estimate_y_m": estimate[1].item(),
                "estimate_bearing_rad": estimate[2].item(),
                "distance_error_m": distance_error,
                "bearing_error_deg": bearing_error_deg,
                "effective_sample_size": particle_filter.effective_sample_size(),
                "mean_similarity": similarities.mean().item(),
                "max_similarity": similarities.max().item(),
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    mean_distance = sum(float(row["distance_error_m"]) for row in rows) / len(rows)
    mean_bearing = sum(float(row["bearing_error_deg"]) for row in rows) / len(rows)
    print(f"Frames: {len(rows)}")
    print(f"Mean distance error (m): {mean_distance:.3f}")
    print(f"Mean bearing error (deg): {mean_bearing:.3f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
