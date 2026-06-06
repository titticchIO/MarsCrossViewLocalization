from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ParticleFilterConfig:
    num_particles: int = 500
    sigma_bearing_rad: float = 0.261799
    mean_step_m: float = 0.25
    sigma_step_m: float = 0.10
    measurement_base: float = 1e10
    resample_threshold_fraction: float = 0.5


class ParticleFilter:
    """Generic local particle filter matching the paper's state [x, y, bearing]."""

    def __init__(
        self,
        initial_particles: torch.Tensor,
        config: ParticleFilterConfig | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        if initial_particles.dim() != 2 or initial_particles.size(1) != 3:
            raise ValueError("initial_particles must have shape [M, 3]")
        self.config = config or ParticleFilterConfig()
        self.particles = initial_particles.clone().float()
        self.weights = torch.full(
            (self.particles.size(0),),
            1.0 / self.particles.size(0),
            dtype=torch.float32,
            device=self.particles.device,
        )
        self.generator = generator

    def predict(self) -> None:
        cfg = self.config
        device = self.particles.device
        bearing_noise = torch.normal(
            mean=0.0,
            std=cfg.sigma_bearing_rad,
            size=(self.particles.size(0),),
            generator=self.generator,
            device=device,
        )
        step = torch.normal(
            mean=cfg.mean_step_m,
            std=cfg.sigma_step_m,
            size=(self.particles.size(0),),
            generator=self.generator,
            device=device,
        ).clamp_min(0.0)

        self.particles[:, 2] = wrap_angle_rad(self.particles[:, 2] + bearing_noise)
        self.particles[:, 0] = self.particles[:, 0] + step * torch.sin(
            self.particles[:, 2]
        )
        self.particles[:, 1] = self.particles[:, 1] + step * torch.cos(
            self.particles[:, 2]
        )

    def update_from_cosine_similarity(self, similarities: torch.Tensor) -> None:
        if similarities.shape != self.weights.shape:
            raise ValueError("similarities must have shape [M]")
        log_weights = torch.log(self.weights.clamp_min(1e-30))
        log_weights = log_weights + similarities * torch.log(
            torch.tensor(
                self.config.measurement_base,
                device=similarities.device,
                dtype=similarities.dtype,
            )
        )
        log_weights = log_weights - torch.logsumexp(log_weights, dim=0)
        self.weights = torch.exp(log_weights)
        if self.effective_sample_size() < (
            self.config.resample_threshold_fraction * self.particles.size(0)
        ):
            self.resample()

    def update_from_log_likelihood(self, log_likelihoods: torch.Tensor) -> None:
        if log_likelihoods.shape != self.weights.shape:
            raise ValueError("log_likelihoods must have shape [M]")
        log_weights = torch.log(self.weights.clamp_min(1e-30))
        log_weights = log_weights + log_likelihoods.to(log_weights.device)
        log_weights = log_weights - torch.logsumexp(log_weights, dim=0)
        self.weights = torch.exp(log_weights)
        if self.effective_sample_size() < (
            self.config.resample_threshold_fraction * self.particles.size(0)
        ):
            self.resample()

    def predict_odometry(
        self,
        delta_x_m: float,
        delta_y_m: float,
        sigma_translation_m: float = 1.0,
        sigma_bearing_rad: float = 0.261799,
    ) -> None:
        device = self.particles.device
        step_m = float((delta_x_m**2 + delta_y_m**2) ** 0.5)
        if step_m <= 0:
            self.particles[:, 2] = wrap_angle_rad(
                self.particles[:, 2]
                + torch.normal(
                    mean=0.0,
                    std=sigma_bearing_rad,
                    size=(self.particles.size(0),),
                    generator=self.generator,
                    device=device,
                )
            )
            return

        base_bearing = torch.tensor(
            torch.atan2(
                torch.tensor(float(delta_x_m)),
                torch.tensor(float(delta_y_m)),
            ).item(),
            dtype=torch.float32,
            device=device,
        )
        noisy_bearing = wrap_angle_rad(
            base_bearing
            + torch.normal(
                mean=0.0,
                std=sigma_bearing_rad,
                size=(self.particles.size(0),),
                generator=self.generator,
                device=device,
            )
        )
        noisy_step = torch.normal(
            mean=step_m,
            std=sigma_translation_m,
            size=(self.particles.size(0),),
            generator=self.generator,
            device=device,
        ).clamp_min(0.0)
        self.particles[:, 2] = noisy_bearing
        self.particles[:, 0] = self.particles[:, 0] + noisy_step * torch.sin(
            noisy_bearing
        )
        self.particles[:, 1] = self.particles[:, 1] + noisy_step * torch.cos(
            noisy_bearing
        )

    def effective_sample_size(self) -> float:
        return float(1.0 / torch.sum(self.weights.pow(2)).item())

    def estimate(self) -> torch.Tensor:
        return torch.sum(self.particles * self.weights[:, None], dim=0)

    def resample(self) -> None:
        indices = torch.multinomial(
            self.weights,
            num_samples=self.particles.size(0),
            replacement=True,
            generator=self.generator,
        )
        self.particles = self.particles[indices]
        self.weights.fill_(1.0 / self.particles.size(0))


def initialise_gaussian_particles(
    center_x: float,
    center_y: float,
    center_bearing_rad: float,
    num_particles: int = 500,
    sigma_position_m: float = 0.1,
    sigma_bearing_rad: float = 0.261799,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    device = torch.device(device)
    particles = torch.empty((num_particles, 3), dtype=torch.float32, device=device)
    particles[:, 0] = torch.normal(
        center_x,
        sigma_position_m,
        size=(num_particles,),
        generator=generator,
        device=device,
    )
    particles[:, 1] = torch.normal(
        center_y,
        sigma_position_m,
        size=(num_particles,),
        generator=generator,
        device=device,
    )
    particles[:, 2] = torch.normal(
        center_bearing_rad,
        sigma_bearing_rad,
        size=(num_particles,),
        generator=generator,
        device=device,
    )
    particles[:, 2] = wrap_angle_rad(particles[:, 2])
    return particles


def initialise_grid_particles(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    bearing_rad: float,
    num_particles: int = 500,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    device = torch.device(device)
    side = int(torch.ceil(torch.sqrt(torch.tensor(float(num_particles)))).item())
    xs = torch.linspace(x_min, x_max, side, device=device)
    ys = torch.linspace(y_min, y_max, side, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    particles = torch.stack(
        [
            grid_x.flatten(),
            grid_y.flatten(),
            torch.full((grid_x.numel(),), bearing_rad, device=device),
        ],
        dim=1,
    )
    return particles[:num_particles].float()


def initialise_uniform_particles(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    num_particles: int = 500,
    heading_min_rad: float = -3.141592653589793,
    heading_max_rad: float = 3.141592653589793,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    device = torch.device(device)
    particles = torch.empty((num_particles, 3), dtype=torch.float32, device=device)
    particles[:, 0] = x_min + (x_max - x_min) * torch.rand(
        num_particles,
        generator=generator,
        device=device,
    )
    particles[:, 1] = y_min + (y_max - y_min) * torch.rand(
        num_particles,
        generator=generator,
        device=device,
    )
    particles[:, 2] = heading_min_rad + (
        heading_max_rad - heading_min_rad
    ) * torch.rand(
        num_particles,
        generator=generator,
        device=device,
    )
    particles[:, 2] = wrap_angle_rad(particles[:, 2])
    return particles


def wrap_angle_rad(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def angular_error_rad(estimated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.abs(wrap_angle_rad(estimated - target))
