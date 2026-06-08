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
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm



from PaperTransGeo.particle_filter import (  # noqa: E402
    ParticleFilter,
    ParticleFilterConfig,
    angular_error_rad,
    initialise_gaussian_particles,
    initialise_uniform_particles,
)
from PaperTransGeo.dataset import get_transgeo_transform  # noqa: E402
from PaperTransGeo.model import TransGeoDualEncoder, is_paper_transgeo_checkpoint  # noqa: E402
from Retrieval.dataset_best_retrieval import (  # noqa: E402
    extract_ground_patches,
    get_transform,
    load_ground_patch_manifest,
)
from evaluate_retrieval_best import (  # noqa: E402
    load_cache_manifest,
    load_model,
    resolve_device,
    resolve_image_path,
    resolve_path,
    within_rate,
)
from generate_perseverance_hard_negatives import PdsRgbRaster  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate local sequential PDS Navcam localization with a particle filter."
    )
    parser.add_argument(
        "--sequence-csv",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/sequences/pds_navcam_particle_sequences.csv"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("log/pds_navcam_horizon_retrieval_triplet_dual_resnet18_e25/best.pt"),
    )
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--raster",
        type=Path,
        default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"),
    )
    parser.add_argument(
        "--raster-label",
        type=Path,
        default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/results/particle_filter/pds_particle_filter_known_start.csv"),
    )
    parser.add_argument("--mode", choices=["known_start", "lost_local"], default="known_start")
    parser.add_argument("--lost-window-m", type=float, default=500.0)
    parser.add_argument("--num-particles", type=int, default=500)
    parser.add_argument("--crop-size", type=int, default=2048)
    parser.add_argument("--map-resolution-meters-per-pixel", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--top-k-observations", type=int, default=3)
    parser.add_argument(
        "--measurement-fusion",
        choices=["always", "prior_soft"],
        default="always",
        help=(
            "'always' applies the visual likelihood unchanged. "
            "'prior_soft' attenuates it when the visual best particle is far "
            "from the odometry-predicted particle-filter mean."
        ),
    )
    parser.add_argument(
        "--measurement-prior-scale-m",
        type=float,
        default=25.0,
        help=(
            "Gaussian scale for --measurement-fusion=prior_soft. "
            "At this offset from the prior estimate the visual likelihood "
            "weight is exp(-0.5)."
        ),
    )
    parser.add_argument(
        "--measurement-min-weight",
        type=float,
        default=0.0,
        help="Lower bound for the adaptive visual likelihood weight.",
    )
    parser.add_argument("--stationary-threshold-m", type=float, default=0.5)
    parser.add_argument("--sigma-position-m", type=float, default=2.0)
    parser.add_argument("--sigma-heading-deg", type=float, default=15.0)
    parser.add_argument("--sigma-translation-m", type=float, default=1.0)
    parser.add_argument(
        "--odometry-noise-mode",
        choices=["particle", "control"],
        default="particle",
        help=(
            "'particle' keeps the previous behavior: the ground-truth delta is "
            "used as the mean motion and noise only diffuses particles. "
            "'control' adds one shared noisy odometry error to the delta before "
            "the particle prediction, which better simulates a biased/noisy "
            "odometry reading."
        ),
    )
    parser.add_argument(
        "--process-translation-m",
        type=float,
        default=1.0,
        help=(
            "Residual per-particle motion noise used when "
            "--odometry-noise-mode=control."
        ),
    )
    parser.add_argument("--resample-threshold-fraction", type=float, default=0.5)
    parser.add_argument("--ground-mode", choices=["single", "multipatch"], default="single")
    parser.add_argument("--num-ground-patches", type=int, default=5)
    parser.add_argument("--ground-patch-top", type=float, default=0.10)
    parser.add_argument("--ground-patch-bottom", type=float, default=0.95)
    parser.add_argument("--ground-patch-aspect-ratio", type=float, default=1.6)
    parser.add_argument("--ground-patch-manifest", type=Path, default=None)
    parser.add_argument("--cache-manifest", type=Path, default=None)
    parser.add_argument("--patch-aggregation", choices=["mean", "max_similarity"], default="mean")
    parser.add_argument(
        "--backbone",
        choices=["mobilenet_v2", "resnet18", "transgeo_deit_small_distilled"],
        default=None,
    )
    parser.add_argument("--sequence-id", action="append", default=None)
    parser.add_argument("--max-sequences", type=int, default=None)
    parser.add_argument("--max-poses", type=int, default=None)
    parser.add_argument("--disable-measurement", action="store_true")
    parser.add_argument("--distance-thresholds-m", default="5,10,25,50")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def parse_thresholds(value: str) -> list[float]:
    thresholds = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        threshold = float(item)
        if threshold <= 0:
            raise ValueError("distance thresholds must be > 0")
        thresholds.append(threshold)
    if not thresholds:
        raise ValueError("At least one threshold is required.")
    return thresholds


def as_float(row: dict[str, object], column: str) -> float:
    value = row.get(column)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite value for {column}: {value}")
    return number


def validate_args(args: argparse.Namespace) -> None:
    if args.num_particles < 1:
        raise ValueError("--num-particles must be >= 1")
    if args.crop_size <= 0:
        raise ValueError("--crop-size must be > 0")
    if args.temperature <= 0:
        raise ValueError("--temperature must be > 0")
    if args.top_k_observations < 1:
        raise ValueError("--top-k-observations must be >= 1")
    if args.measurement_prior_scale_m <= 0:
        raise ValueError("--measurement-prior-scale-m must be > 0")
    if not (0 <= args.measurement_min_weight <= 1):
        raise ValueError("--measurement-min-weight must be in [0, 1]")
    if args.map_resolution_meters_per_pixel <= 0:
        raise ValueError("--map-resolution-meters-per-pixel must be > 0")
    if args.ground_mode == "multipatch" and args.num_ground_patches < 1:
        raise ValueError("--num-ground-patches must be >= 1")
    if args.sigma_translation_m < 0:
        raise ValueError("--sigma-translation-m must be >= 0")
    if args.process_translation_m < 0:
        raise ValueError("--process-translation-m must be >= 0")


def load_sequences(sequence_csv: Path):
    df = pd.read_csv(sequence_csv)
    required = {
        "sequence_id",
        "pose_index",
        "sample_m",
        "line_m",
        "heading_rad",
        "image_relpath",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Sequence CSV missing columns: {sorted(missing)}")

    sequences = []
    for sequence_id, sequence_df in df.groupby("sequence_id", sort=True):
        poses = []
        for _, pose_df in sequence_df.sort_values("pose_index").groupby(
            "pose_index",
            sort=True,
        ):
            poses.append(pose_df.sort_values("observation_index").to_dict("records"))
        sequences.append((str(sequence_id), poses))
    return sequences


def select_sequences(
    sequences,
    sequence_ids: list[str] | None,
    max_sequences: int | None,
):
    if sequence_ids:
        wanted = set(sequence_ids)
        sequences = [item for item in sequences if item[0] in wanted]
    if max_sequences is not None:
        sequences = sequences[:max_sequences]
    return sequences


def load_ground_batch(
    observations: list[dict[str, object]],
    root_dir: Path,
    cache_paths: dict[str, str],
    ground_patch_paths: dict[str, list[str]],
    transform,
    args: argparse.Namespace,
) -> torch.Tensor:
    tensors = []
    for observation in observations:
        relpath = str(observation["image_relpath"])
        cached_patch_paths = ground_patch_paths.get(relpath)
        if args.ground_mode == "multipatch" and cached_patch_paths:
            patch_tensors = []
            for patch_path in cached_patch_paths:
                with Image.open(resolve_path(patch_path, root_dir)) as patch_img:
                    patch_tensors.append(transform(patch_img.convert("RGB")))
            tensors.append(torch.stack(patch_tensors, dim=0))
            continue

        use_cache = args.ground_mode != "multipatch"
        image_path = resolve_image_path(relpath, root_dir, cache_paths, use_cache=use_cache)
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if args.ground_mode == "multipatch":
                patches = extract_ground_patches(
                    image=image,
                    num_patches=args.num_ground_patches,
                    top_ratio=args.ground_patch_top,
                    bottom_ratio=args.ground_patch_bottom,
                    patch_aspect_ratio=args.ground_patch_aspect_ratio,
                )
                tensors.append(torch.stack([transform(patch) for patch in patches], dim=0))
            else:
                tensors.append(transform(image))
    return torch.stack(tensors, dim=0)


@torch.no_grad()
def compute_ground_representation(
    model,
    observations: list[dict[str, object]],
    transform,
    root_dir: Path,
    cache_paths: dict[str, str],
    ground_patch_paths: dict[str, list[str]],
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    batch = load_ground_batch(
        observations=observations,
        root_dir=root_dir,
        cache_paths=cache_paths,
        ground_patch_paths=ground_patch_paths,
        transform=transform,
        args=args,
    ).to(device)
    if args.ground_mode == "multipatch" and args.patch_aggregation == "max_similarity":
        return model.forward_ground_patches(batch)
    return model.forward_ground(batch)


@torch.no_grad()
def compute_particle_embeddings(
    model,
    raster: PdsRgbRaster,
    particles: torch.Tensor,
    transform,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    tensors = []
    invalid = 0
    for particle in particles.detach().cpu():
        center_sample = float(particle[0]) / args.map_resolution_meters_per_pixel
        center_line = float(particle[1]) / args.map_resolution_meters_per_pixel
        try:
            crop = raster.read_crop(
                center_sample=center_sample,
                center_line=center_line,
                crop_size=args.crop_size,
            )
        except ValueError:
            crop = torch.zeros((args.crop_size, args.crop_size, 3), dtype=torch.uint8).numpy()
            invalid += 1
        tensors.append(transform(Image.fromarray(crop, mode="RGB")))

    embeddings = []
    for start in range(0, len(tensors), args.batch_size):
        batch = torch.stack(tensors[start : start + args.batch_size]).to(device)
        if hasattr(model, "forward_aerial"):
            embeddings.append(model.forward_aerial(batch).detach().cpu())
        else:
            embeddings.append(model.forward_once(batch).detach().cpu())
    return torch.cat(embeddings, dim=0).to(device), invalid


def observation_distances(
    ground_representation: torch.Tensor,
    particle_embeddings: torch.Tensor,
) -> torch.Tensor:
    if ground_representation.dim() == 3:
        obs_count, patch_count, embedding_dim = ground_representation.shape
        flat_ground = ground_representation.reshape(obs_count * patch_count, embedding_dim)
        distances = torch.cdist(flat_ground, particle_embeddings)
        return distances.reshape(obs_count, patch_count, -1).min(dim=1).values
    return torch.cdist(ground_representation, particle_embeddings)


def load_mixed_model(checkpoint_path: Path, device: torch.device, args: argparse.Namespace):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_args = checkpoint.get("args", {})
    checkpoint_backbone = str(checkpoint_args.get("backbone", ""))
    if is_paper_transgeo_checkpoint(checkpoint):
        model = TransGeoDualEncoder(
            backbone=checkpoint_backbone,
            image_size=int(checkpoint_args.get("image_size", 256)),
            patch_size=int(checkpoint_args.get("patch_size", 16)),
            transformer_dim=int(checkpoint_args.get("transformer_dim", 384)),
            num_layers=int(checkpoint_args.get("num_layers", 12)),
            num_heads=int(checkpoint_args.get("num_heads", 6)),
            embedding_dim=int(checkpoint_args.get("embedding_dim", 32)),
            dropout=float(checkpoint_args.get("dropout", 0.0)),
            pooling=str(checkpoint_args.get("pooling", "mean")),
            pretrained_transgeo=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        model.backbone = checkpoint_backbone
        model._localization_model_family = "paper_transgeo"
        model._localization_image_size = int(checkpoint_args.get("image_size", 256))
        return model

    model = load_model(
        checkpoint_path,
        device=device,
        patch_aggregation=args.patch_aggregation,
        backbone=args.backbone,
    )
    model.eval()
    model._localization_model_family = "retrieval"
    model._localization_image_size = 224
    return model


def build_transforms(model):
    if getattr(model, "_localization_model_family", "retrieval") == "paper_transgeo":
        image_size = int(getattr(model, "_localization_image_size", 256))
        return (
            get_transgeo_transform(
                image_size=image_size,
                is_train=False,
                augmentation_preset="basic",
                modality="ground",
            ),
            get_transgeo_transform(
                image_size=image_size,
                is_train=False,
                augmentation_preset="basic",
                modality="aerial",
            ),
        )
    return get_transform(is_train=False)


def aggregate_distances(distances: torch.Tensor, top_k: int) -> torch.Tensor:
    k = min(top_k, distances.size(0))
    return torch.topk(distances, k=k, dim=0, largest=False).values.mean(dim=0)


def measurement_weight_from_prior(
    aggregate: torch.Tensor,
    particles: torch.Tensor,
    prior_estimate: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[float, float]:
    best_particle = particles[int(torch.argmin(aggregate).item())]
    offset_m = torch.linalg.norm(best_particle[:2] - prior_estimate[:2]).item()
    if args.measurement_fusion == "always":
        return 1.0, offset_m
    weight = math.exp(-0.5 * (offset_m / args.measurement_prior_scale_m) ** 2)
    weight = max(args.measurement_min_weight, min(1.0, weight))
    return weight, offset_m


def pose_truth(pose: list[dict[str, object]]) -> tuple[float, float, float]:
    first = pose[0]
    return (
        as_float(first, "sample_m"),
        as_float(first, "line_m"),
        as_float(first, "heading_rad"),
    )


def initialise_filter(
    first_truth: tuple[float, float, float],
    args: argparse.Namespace,
    device: torch.device,
    generator: torch.Generator,
) -> ParticleFilter:
    sample_m, line_m, heading_rad = first_truth
    sigma_heading_rad = math.radians(args.sigma_heading_deg)
    if args.mode == "known_start":
        particles = initialise_gaussian_particles(
            center_x=sample_m,
            center_y=line_m,
            center_bearing_rad=heading_rad,
            num_particles=args.num_particles,
            sigma_position_m=args.sigma_position_m,
            sigma_bearing_rad=sigma_heading_rad,
            device=device,
            generator=generator,
        )
    else:
        half = args.lost_window_m / 2.0
        particles = initialise_uniform_particles(
            x_min=sample_m - half,
            x_max=sample_m + half,
            y_min=line_m - half,
            y_max=line_m + half,
            num_particles=args.num_particles,
            device=device,
            generator=generator,
        )
    return ParticleFilter(
        initial_particles=particles,
        config=ParticleFilterConfig(
            num_particles=args.num_particles,
            sigma_bearing_rad=sigma_heading_rad,
            sigma_step_m=args.sigma_translation_m,
            resample_threshold_fraction=args.resample_threshold_fraction,
        ),
        generator=generator,
    )


def odometry_delta_for_prediction(
    delta_sample_m: float,
    delta_line_m: float,
    args: argparse.Namespace,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[float, float, float]:
    if args.odometry_noise_mode == "particle":
        return delta_sample_m, delta_line_m, args.sigma_translation_m

    noise = torch.normal(
        mean=0.0,
        std=args.sigma_translation_m,
        size=(2,),
        generator=generator,
        device=device,
    )
    noisy_delta_sample_m = delta_sample_m + float(noise[0].item())
    noisy_delta_line_m = delta_line_m + float(noise[1].item())
    return noisy_delta_sample_m, noisy_delta_line_m, args.process_translation_m


def summarize(rows: list[dict[str, object]], thresholds: list[float]) -> None:
    errors = [float(row["distance_error_m"]) for row in rows]
    final_rows = {}
    for row in rows:
        final_rows[str(row["sequence_id"])] = row
    final_errors = [float(row["distance_error_m"]) for row in final_rows.values()]
    print(f"Evaluated poses: {len(rows)}")
    print(f"Sequences: {len(final_rows)}")
    print(f"Mean distance error (m): {sum(errors) / len(errors):.3f}")
    print(f"Median distance error (m): {pd.Series(errors).median():.3f}")
    print(f"Final mean distance error (m): {sum(final_errors) / len(final_errors):.3f}")
    for threshold in thresholds:
        print(f"Within {threshold:g} m: {within_rate(errors, threshold):.4f}")
    converged = []
    for sequence_id in final_rows:
        sequence_rows = [row for row in rows if str(row["sequence_id"]) == sequence_id]
        first_converged = next(
            (
                int(row["pose_index"])
                for row in sequence_rows
                if float(row["distance_error_m"]) <= 25.0
            ),
            None,
        )
        if first_converged is not None:
            converged.append(first_converged)
    if converged:
        print(
            "Converged <=25 m: "
            f"{len(converged)}/{len(final_rows)} sequences, "
            f"median pose {pd.Series(converged).median():.1f}"
        )
    else:
        print("Converged <=25 m: 0 sequences")


def main() -> None:
    args = parse_args()
    validate_args(args)
    thresholds = parse_thresholds(args.distance_thresholds_m)
    device = resolve_device(args.device)

    print(f"Using device: {device}")
    print(f"Mode: {args.mode}")
    print(f"Particles: {args.num_particles}")
    print(f"Measurement disabled: {args.disable_measurement}")
    print(f"Measurement fusion: {args.measurement_fusion}")
    if args.measurement_fusion == "prior_soft":
        print(
            "Measurement prior scale/min weight: "
            f"{args.measurement_prior_scale_m:g} m/{args.measurement_min_weight:g}"
        )
    print(f"Odometry noise mode: {args.odometry_noise_mode}")
    if args.odometry_noise_mode == "control":
        print(
            "Control/process sigma: "
            f"{args.sigma_translation_m:g}/{args.process_translation_m:g} m"
        )

    model = None
    ground_transform = None
    overhead_transform = None
    cache_paths: dict[str, str] = {}
    ground_patch_paths: dict[str, list[str]] = {}
    raster = None
    if not args.disable_measurement:
        model = load_mixed_model(args.checkpoint, device, args)
        print(f"Backbone: {model.backbone}")
        ground_transform, overhead_transform = build_transforms(model)
        if getattr(model, "_localization_model_family", "retrieval") == "paper_transgeo":
            print(
                "Transform: PaperTransGeo "
                f"{getattr(model, '_localization_image_size', 256)}x"
                f"{getattr(model, '_localization_image_size', 256)}"
            )
        else:
            print("Transform: Retrieval 224x224")
        cache_paths = load_cache_manifest(
            str(args.cache_manifest) if args.cache_manifest else None
        )
        ground_patch_paths = load_ground_patch_manifest(
            str(args.ground_patch_manifest) if args.ground_patch_manifest else None,
            num_patches=args.num_ground_patches,
            top_ratio=args.ground_patch_top,
            bottom_ratio=args.ground_patch_bottom,
            patch_aspect_ratio=args.ground_patch_aspect_ratio,
        )
        raster = PdsRgbRaster(args.raster, args.raster_label)

    sequences = load_sequences(args.sequence_csv)
    sequences = select_sequences(sequences, args.sequence_id, args.max_sequences)
    if not sequences:
        raise ValueError("No sequences selected.")

    rows: list[dict[str, object]] = []
    total_invalid_crops = 0
    for sequence_id, poses in tqdm(sequences, desc="Sequences"):
        if args.max_poses is not None:
            poses = poses[: args.max_poses]
        if not poses:
            continue
        generator = torch.Generator(device=device).manual_seed(args.seed + len(rows))
        particle_filter = initialise_filter(
            first_truth=pose_truth(poses[0]),
            args=args,
            device=device,
            generator=generator,
        )
        previous_truth: tuple[float, float, float] | None = None

        for pose_index, observations in enumerate(poses):
            truth_sample_m, truth_line_m, truth_heading_rad = pose_truth(observations)
            if previous_truth is not None:
                delta_sample = truth_sample_m - previous_truth[0]
                delta_line = truth_line_m - previous_truth[1]
                step_m = math.hypot(delta_sample, delta_line)
                if step_m > args.stationary_threshold_m:
                    (
                        prediction_delta_sample,
                        prediction_delta_line,
                        prediction_sigma_translation,
                    ) = odometry_delta_for_prediction(
                        delta_sample_m=delta_sample,
                        delta_line_m=delta_line,
                        args=args,
                        device=device,
                        generator=generator,
                    )
                    particle_filter.predict_odometry(
                        delta_x_m=prediction_delta_sample,
                        delta_y_m=prediction_delta_line,
                        sigma_translation_m=prediction_sigma_translation,
                        sigma_bearing_rad=math.radians(args.sigma_heading_deg),
                    )
            else:
                step_m = 0.0

            if args.disable_measurement:
                aggregate = torch.zeros(args.num_particles, device=device)
                invalid_crops = 0
                prior_estimate = particle_filter.estimate().detach()
                measurement_weight = 0.0
                measurement_prior_offset_m = 0.0
                prior_ess = particle_filter.effective_sample_size()
            else:
                assert model is not None
                assert ground_transform is not None
                assert overhead_transform is not None
                assert raster is not None
                ground_repr = compute_ground_representation(
                    model=model,
                    observations=observations,
                    transform=ground_transform,
                    root_dir=args.root_dir,
                    cache_paths=cache_paths,
                    ground_patch_paths=ground_patch_paths,
                    args=args,
                    device=device,
                )
                particle_embeddings, invalid_crops = compute_particle_embeddings(
                    model=model,
                    raster=raster,
                    particles=particle_filter.particles,
                    transform=overhead_transform,
                    args=args,
                    device=device,
                )
                distances = observation_distances(ground_repr, particle_embeddings)
                aggregate = aggregate_distances(distances, args.top_k_observations)
                prior_estimate = particle_filter.estimate().detach()
                prior_ess = particle_filter.effective_sample_size()
                measurement_weight, measurement_prior_offset_m = measurement_weight_from_prior(
                    aggregate=aggregate,
                    particles=particle_filter.particles,
                    prior_estimate=prior_estimate,
                    args=args,
                )
                log_likelihood = (-aggregate / args.temperature) * measurement_weight
                particle_filter.update_from_log_likelihood(log_likelihood)
            total_invalid_crops += invalid_crops

            estimate = particle_filter.estimate().detach().cpu()
            truth = torch.tensor(
                [truth_sample_m, truth_line_m, truth_heading_rad],
                dtype=torch.float32,
            )
            distance_error = torch.linalg.norm(estimate[:2] - truth[:2]).item()
            bearing_error_deg = math.degrees(
                angular_error_rad(estimate[2], truth[2]).item()
            )
            rows.append(
                {
                    "sequence_id": sequence_id,
                    "pose_index": pose_index,
                    "observation_count": len(observations),
                    "time": observations[0].get("time", ""),
                    "loc_site": observations[0].get("loc_site", ""),
                    "loc_drive": observations[0].get("loc_drive", ""),
                    "truth_sample_m": f"{truth_sample_m:.6f}",
                    "truth_line_m": f"{truth_line_m:.6f}",
                    "truth_heading_rad": f"{truth_heading_rad:.9f}",
                    "estimate_sample_m": f"{estimate[0].item():.6f}",
                    "estimate_line_m": f"{estimate[1].item():.6f}",
                    "estimate_heading_rad": f"{estimate[2].item():.9f}",
                    "distance_error_m": f"{distance_error:.6f}",
                    "bearing_error_deg": f"{bearing_error_deg:.6f}",
                    "step_from_prev_m": f"{step_m:.6f}",
                    "prior_estimate_sample_m": f"{prior_estimate[0].item():.6f}",
                    "prior_estimate_line_m": f"{prior_estimate[1].item():.6f}",
                    "prior_effective_sample_size": f"{prior_ess:.6f}",
                    "measurement_weight": f"{measurement_weight:.6f}",
                    "measurement_prior_offset_m": f"{measurement_prior_offset_m:.6f}",
                    "effective_sample_size": f"{particle_filter.effective_sample_size():.6f}",
                    "aggregate_distance_min": f"{aggregate.min().item():.6f}",
                    "aggregate_distance_mean": f"{aggregate.mean().item():.6f}",
                    "aggregate_distance_max": f"{aggregate.max().item():.6f}",
                    "invalid_particle_crops": invalid_crops,
                }
            )
            previous_truth = (truth_sample_m, truth_line_m, truth_heading_rad)

    if not rows:
        raise ValueError("No particle-filter rows were produced.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summarize(rows, thresholds)
    print(f"Invalid particle crops: {total_invalid_crops}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
