import torch as th
import numpy as np
import enum

from . import path
from .utils import EasyDict, log_state, mean_flat
from .integrators import ode, sde

try:
    from scipy.stats import norm
except ImportError:
    norm = None


class ModelType(enum.Enum):
    NOISE = enum.auto()
    SCORE = enum.auto()
    VELOCITY = enum.auto()


class PathType(enum.Enum):
    LINEAR = enum.auto()
    GVP = enum.auto()
    VP = enum.auto()


class WeightType(enum.Enum):
    NONE = enum.auto()
    VELOCITY = enum.auto()
    LIKELIHOOD = enum.auto()


class Transport:
    def __init__(
        self,
        *,
        model_type,
        path_type,
        loss_type,
        train_eps,
        sample_eps,
        use_cosine_loss=False,
        use_lognorm=False,
        partitial_train=None,
        partial_ratio=1.0,
        shift_lg=False,
    ):
        path_options = {
            PathType.LINEAR: path.ICPlan,
            PathType.GVP: path.GVPCPlan,
            PathType.VP: path.VPCPlan,
        }
        self.loss_type = loss_type
        self.model_type = model_type
        self.path_sampler = path_options[path_type]()
        self.train_eps = train_eps
        self.sample_eps = sample_eps
        self.use_cosine_loss = use_cosine_loss
        self.use_lognorm = use_lognorm
        self.partitial_train = partitial_train
        self.partial_ratio = partial_ratio
        self.shift_lg = shift_lg

    def prior_logp(self, z):
        shape = th.tensor(z.size())
        N = th.prod(shape[1:])
        _fn = lambda x: -N / 2.0 * np.log(2 * np.pi) - th.sum(x ** 2) / 2.0
        return th.vmap(_fn)(z)

    def check_interval(
        self,
        train_eps,
        sample_eps,
        *,
        diffusion_form="SBDM",
        sde=False,
        reverse=False,
        eval=False,
        last_step_size=0.0,
    ):
        t0 = 0
        t1 = 1
        eps = train_eps if not eval else sample_eps
        if type(self.path_sampler) in [path.VPCPlan]:
            t1 = (
                1 - eps
                if (not sde or last_step_size == 0)
                else 1 - last_step_size
            )
        elif (type(self.path_sampler) in [path.ICPlan, path.GVPCPlan]) and (
            self.model_type != ModelType.VELOCITY or sde
        ):
            t0 = (
                eps
                if (diffusion_form == "SBDM" and sde)
                or self.model_type != ModelType.VELOCITY
                else 0
            )
            t1 = (
                1 - eps
                if (not sde or last_step_size == 0)
                else 1 - last_step_size
            )
        if reverse:
            t0, t1 = 1 - t0, 1 - t1
        return t0, t1

    def sample_logit_normal(self, mu, sigma, size=1):
        if norm is None:
            raise ImportError("scipy required for logit-normal sampling")
        samples = norm.rvs(loc=mu, scale=sigma, size=size)
        samples = 1 / (1 + np.exp(-samples))
        return th.tensor(samples, dtype=th.float32)

    def sample_in_range(
        self, mu, sigma, target_size, range_min=0, range_max=0.5
    ):
        samples = []
        while len(samples) < target_size:
            generated_samples = self.sample_logit_normal(
                mu, sigma, size=target_size
            )
            filtered_samples = generated_samples[
                (generated_samples >= range_min)
                & (generated_samples <= range_max)
            ]
            samples.extend(filtered_samples)
        samples = samples[:target_size]
        return th.tensor(samples)

    def sample(self, x1, sp_timesteps=None, shifted_mu=0):
        x0 = th.randn_like(x1)
        t0, t1 = self.check_interval(self.train_eps, self.sample_eps)
        if not self.use_lognorm:
            if (
                self.partitial_train is not None
                and th.rand(1) < self.partial_ratio
            ):
                t = (
                    th.rand((x1.shape[0],))
                    * (self.partitial_train[1] - self.partitial_train[0])
                    + self.partitial_train[0]
                )
            else:
                t = th.rand((x1.shape[0],)) * (t1 - t0) + t0
        else:
            if not self.shift_lg:
                if (
                    self.partitial_train is not None
                    and th.rand(1) < self.partial_ratio
                ):
                    t = self.sample_in_range(
                        0,
                        1,
                        x1.shape[0],
                        range_min=self.partitial_train[0],
                        range_max=self.partitial_train[1],
                    )
                else:
                    t = (
                        self.sample_logit_normal(0, 1, size=x1.shape[0])
                        * (t1 - t0)
                        + t0
                    )
            else:
                assert (
                    self.partitial_train is None
                ), "Shifted lognormal not compatible with partial training"
                t = (
                    self.sample_logit_normal(shifted_mu, 1, size=x1.shape[0])
                    * (t1 - t0)
                    + t0
                )
        if sp_timesteps is not None:
            t = (
                th.rand((x1.shape[0],))
                * (sp_timesteps[1] - sp_timesteps[0])
                + sp_timesteps[0]
            )
        t = t.to(x1)
        return t, x0, x1

    def training_losses(
        self,
        model,
        x1,
        model_kwargs=None,
        sp_timesteps=None,
        shifted_mu=0,
    ):
        if model_kwargs is None:
            model_kwargs = {}
        t, x0, x1 = self.sample(x1, sp_timesteps, shifted_mu)
        t, xt, ut = self.path_sampler.plan(t, x0, x1)
        model_output = model(xt, t, **model_kwargs)
        B, *_, C = xt.shape
        assert model_output.size() == (B, *xt.size()[1:-1], C)
        terms = {}
        terms["pred"] = model_output
        if self.model_type == ModelType.VELOCITY:
            terms["loss"] = mean_flat(((model_output - ut) ** 2))
            if self.use_cosine_loss:
                terms["cos_loss"] = mean_flat(
                    1
                    - th.nn.functional.cosine_similarity(
                        model_output, ut, dim=1
                    )
                )
        else:
            _, drift_var = self.path_sampler.compute_drift(xt, t)
            sigma_t, _ = self.path_sampler.compute_sigma_t(
                path.expand_t_like_x(t, xt)
            )
            if self.loss_type in [WeightType.VELOCITY]:
                weight = (drift_var / sigma_t) ** 2
            elif self.loss_type in [WeightType.LIKELIHOOD]:
                weight = drift_var / (sigma_t ** 2)
            elif self.loss_type in [WeightType.NONE]:
                weight = 1
            else:
                raise NotImplementedError()
            if self.model_type == ModelType.NOISE:
                terms["loss"] = mean_flat(
                    weight * ((model_output - x0) ** 2)
                )
            else:
                terms["loss"] = mean_flat(
                    weight * ((model_output * sigma_t + x0) ** 2)
                )
        return terms

    def get_drift(self):
        def score_ode(x, t, model, **model_kwargs):
            drift_mean, drift_var = self.path_sampler.compute_drift(x, t)
            model_output = model(x, t, **model_kwargs)
            return -drift_mean + drift_var * model_output

        def noise_ode(x, t, model, **model_kwargs):
            drift_mean, drift_var = self.path_sampler.compute_drift(x, t)
            sigma_t, _ = self.path_sampler.compute_sigma_t(
                path.expand_t_like_x(t, x)
            )
            model_output = model(x, t, **model_kwargs)
            score = model_output / -sigma_t
            return -drift_mean + drift_var * score

        def velocity_ode(x, t, model, **model_kwargs):
            model_output = model(x, t, **model_kwargs)
            return model_output

        if self.model_type == ModelType.NOISE:
            drift_fn = noise_ode
        elif self.model_type == ModelType.SCORE:
            drift_fn = score_ode
        else:
            drift_fn = velocity_ode

        def body_fn(x, t, model, **model_kwargs):
            model_output = drift_fn(x, t, model, **model_kwargs)
            assert model_output.shape == x.shape
            return model_output

        return body_fn

    def get_score(self):
        if self.model_type == ModelType.NOISE:
            score_fn = lambda x, t, model, **kwargs: model(
                x, t, **kwargs
            ) / -self.path_sampler.compute_sigma_t(
                path.expand_t_like_x(t, x)
            )[0]
        elif self.model_type == ModelType.SCORE:
            score_fn = lambda x, t, model, **kwargs: model(x, t, **kwargs)
        elif self.model_type == ModelType.VELOCITY:
            score_fn = lambda x, t, model, **kwargs: self.path_sampler.get_score_from_velocity(
                model(x, t, **kwargs), x, t
            )
        else:
            raise NotImplementedError()
        return score_fn


class Sampler:
    def __init__(self, transport):
        self.transport = transport
        self.drift = self.transport.get_drift()
        self.score = self.transport.get_score()

    def __get_sde_diffusion_and_drift(
        self, *, diffusion_form="SBDM", diffusion_norm=1.0
    ):
        def diffusion_fn(x, t):
            return self.transport.path_sampler.compute_diffusion(
                x, t, form=diffusion_form, norm=diffusion_norm
            )

        sde_drift = lambda x, t, model, **kwargs: self.drift(
            x, t, model, **kwargs
        ) + diffusion_fn(x, t) * self.score(x, t, model, **kwargs)
        sde_diffusion = diffusion_fn
        return sde_drift, sde_diffusion

    def __get_last_step(
        self, sde_drift, *, last_step, last_step_size
    ):
        if last_step is None:
            last_step_fn = lambda x, t, model, **model_kwargs: x
        elif last_step == "Mean":
            last_step_fn = lambda x, t, model, **model_kwargs: x + sde_drift(
                x, t, model, **model_kwargs
            ) * last_step_size
        elif last_step == "Tweedie":
            alpha = self.transport.path_sampler.compute_alpha_t
            sigma = self.transport.path_sampler.compute_sigma_t
            last_step_fn = lambda x, t, model, **model_kwargs: x / alpha(t)[0][
                0
            ] + (sigma(t)[0][0] ** 2) / alpha(t)[0][0] * self.score(
                x, t, model, **model_kwargs
            )
        elif last_step == "Euler":
            last_step_fn = lambda x, t, model, **model_kwargs: x + self.drift(
                x, t, model, **model_kwargs
            ) * last_step_size
        else:
            raise NotImplementedError()
        return last_step_fn

    def sample_sde(
        self,
        *,
        sampling_method="Euler",
        diffusion_form="SBDM",
        diffusion_norm=1.0,
        last_step="Mean",
        last_step_size=0.04,
        num_steps=250,
    ):
        if last_step is None:
            last_step_size = 0.0
        sde_drift, sde_diffusion = self.__get_sde_diffusion_and_drift(
            diffusion_form=diffusion_form, diffusion_norm=diffusion_norm
        )
        t0, t1 = self.transport.check_interval(
            self.transport.train_eps,
            self.transport.sample_eps,
            diffusion_form=diffusion_form,
            sde=True,
            eval=True,
            reverse=False,
            last_step_size=last_step_size,
        )
        _sde = sde(
            sde_drift,
            sde_diffusion,
            t0=t0,
            t1=t1,
            num_steps=num_steps,
            sampler_type=sampling_method,
        )
        last_step_fn = self.__get_last_step(
            sde_drift, last_step=last_step, last_step_size=last_step_size
        )

        def _sample(init, model, **model_kwargs):
            xs = _sde.sample(init, model, **model_kwargs)
            ts = th.ones(init.size(0), device=init.device) * t1
            x = last_step_fn(xs[-1], ts, model, **model_kwargs)
            xs.append(x)
            return xs

        return _sample

    def sample_ode(
        self,
        *,
        sampling_method="euler",
        num_steps=50,
        atol=1e-6,
        rtol=1e-3,
        reverse=False,
        timestep_shift=0.0,
    ):
        if reverse:
            drift = lambda x, t, model, **kwargs: self.drift(
                x, th.ones_like(t) * (1 - t), model, **kwargs
            )
        else:
            drift = self.drift
        t0, t1 = self.transport.check_interval(
            self.transport.train_eps,
            self.transport.sample_eps,
            sde=False,
            eval=True,
            reverse=reverse,
            last_step_size=0.0,
        )
        # torchdiffeq: euler, adaptive_heun, midpoint, rk4, dopri5, etc.
        if isinstance(sampling_method, str):
            sampling_method = sampling_method.lower()
        if sampling_method == "heun":
            sampling_method = "adaptive_heun"
        _ode = ode(
            drift=drift,
            t0=t0,
            t1=t1,
            sampler_type=sampling_method,
            num_steps=num_steps,
            atol=atol,
            rtol=rtol,
            timestep_shift=timestep_shift,
        )
        return _ode.sample
