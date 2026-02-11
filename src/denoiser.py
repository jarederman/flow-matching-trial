"""
Flow matching: x-pred velocity loss and ODE sampling (Euler / Heun).
References: LightningDiT transport (velocity + linear path), JiT-style denoiser interface.
"""

from typing import Any, Callable, Dict, Optional

import torch


def flow_matching_loss(
    model: torch.nn.Module,
    x1: torch.Tensor,
    *,
    path_type: str = "Linear",
    prediction: str = "velocity",
    train_eps: float = 0.0,
    sample_eps: float = 0.0,
    use_cosine_loss: bool = False,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Flow matching training loss (velocity / x-pred v-loss).
    Linear path: x_t = t*x1 + (1-t)*x0, u_t = x1 - x0; loss = E[||v_theta(x_t,t) - u_t||^2].
    """
    from .transport import create_transport

    transport = create_transport(
        path_type=path_type,
        prediction=prediction,
        loss_weight=None,
        train_eps=train_eps,
        sample_eps=sample_eps,
        use_cosine_loss=use_cosine_loss,
        use_lognorm=False,
    )
    if model_kwargs is None:
        model_kwargs = {}
    return transport.training_losses(model, x1, model_kwargs)


def sample_ode(
    model: torch.nn.Module,
    shape: tuple,
    device: torch.device,
    *,
    path_type: str = "Linear",
    prediction: str = "velocity",
    sample_eps: float = 0.0,
    sampling_method: str = "euler",
    num_steps: int = 50,
    atol: float = 1e-6,
    rtol: float = 1e-3,
    model_fn: Optional[Callable] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Sample from the flow matching ODE (noise -> data).
    Args:
        model: Velocity model (or wrapped with CFG).
        shape: (B, C, H, W) for initial noise.
        device: Device for tensors.
        path_type: "Linear" for linear interpolant.
        prediction: "velocity".
        sample_eps: Small epsilon at boundaries.
        sampling_method: "euler" or "heun" (maps to torchdiffeq method).
        num_steps: ODE integration steps.
        atol, rtol: Tolerances for adaptive solvers.
        model_fn: If given, called as model_fn(x, t, **model_kwargs); else model(x, t, **model_kwargs).
        model_kwargs: Passed to model (e.g. y=labels for class-cond, cfg_scale for CFG).
    Returns:
        Generated sample tensor (B, C, H, W) at the end of the trajectory.
    """
    from .transport import create_transport, Sampler

    transport = create_transport(
        path_type=path_type,
        prediction=prediction,
        train_eps=0.0,
        sample_eps=sample_eps,
    )
    sampler = Sampler(transport)
    sample_fn = sampler.sample_ode(
        sampling_method=sampling_method,
        num_steps=num_steps,
        atol=atol,
        rtol=rtol,
        reverse=False,
        timestep_shift=0.0,
    )
    x0 = torch.randn(shape, device=device, dtype=torch.float32)
    if model_fn is not None:
        # Sampler expects (x, t, model, **kwargs) -> model(x, t, **kwargs). We wrap to use model_fn.
        class Wrapper:
            def __init__(self, fn, kwargs):
                self.fn = fn
                self.kwargs = kwargs

            def __call__(self, x, t, **extra):
                return self.fn(x, t, **{**self.kwargs, **extra})

        wrapper = Wrapper(model_fn, model_kwargs or {})
        trajectory = sample_fn(x0, wrapper)
    else:
        trajectory = sample_fn(x0, model, **(model_kwargs or {}))
    # trajectory is a tensor of shape (num_steps+1, B, C, H, W) from odeint
    return trajectory[-1]


def sample_ode_trajectory(
    model: torch.nn.Module,
    shape: tuple,
    device: torch.device,
    *,
    path_type: str = "Linear",
    prediction: str = "velocity",
    sample_eps: float = 0.0,
    sampling_method: str = "euler",
    num_steps: int = 50,
    atol: float = 1e-6,
    rtol: float = 1e-3,
    model_fn: Optional[Callable] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Sample from the flow matching ODE and return the full trajectory for visualization.
    Returns:
        trajectory: (num_steps+1, B, C, H, W) from t=0 (noise) to t=1 (generated).
    """
    from .transport import create_transport, Sampler

    if seed is not None:
        torch.manual_seed(seed)
    transport = create_transport(
        path_type=path_type,
        prediction=prediction,
        train_eps=0.0,
        sample_eps=sample_eps,
    )
    sampler = Sampler(transport)
    sample_fn = sampler.sample_ode(
        sampling_method=sampling_method,
        num_steps=num_steps,
        atol=atol,
        rtol=rtol,
        reverse=False,
        timestep_shift=0.0,
    )
    x0 = torch.randn(shape, device=device, dtype=torch.float32)
    if model_fn is not None:
        class Wrapper:
            def __init__(self, fn, kwargs):
                self.fn = fn
                self.kwargs = kwargs

            def __call__(self, x, t, **extra):
                return self.fn(x, t, **{**self.kwargs, **extra})

        wrapper = Wrapper(model_fn, model_kwargs or {})
        trajectory = sample_fn(x0, wrapper)
    else:
        trajectory = sample_fn(x0, model, **(model_kwargs or {}))
    return trajectory
