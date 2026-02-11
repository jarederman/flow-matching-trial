"""
Training script for LightningDiT flow matching on CIFAR-10.
Loads YAML config, trains with velocity (x-pred v-loss), logs to wandb, saves checkpoints and qualitative samples.
"""

import argparse
import os
import sys
from collections import OrderedDict
from copy import deepcopy

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

# Ensure project root is on path when running as script
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.models import MODEL_REGISTRY
from src.data import build_loaders
from src.denoiser import flow_matching_loss, sample_ode
from src.transport import create_transport, Sampler
from src.utils import load_config, save_image_grid, get_latest_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description="Train LightningDiT on CIFAR-10")
    p.add_argument("--config", type=str, default="configs/cifar_lightningdit_b2.yaml")
    return p.parse_args()


def update_ema(ema_model, model, decay=0.9999):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        name = name.replace("module.", "")
        if name in ema_params:
            ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # Optional: wandb
    use_wandb = cfg.get("train", {}).get("use_wandb", True)
    if use_wandb:
        try:
            import wandb

            wandb.init(
                project=cfg.get("train", {}).get("wandb_project", "flowmatch-cifar"),
                name=cfg.get("train", {}).get("exp_name", "lightningdit-b2"),
                config=cfg,
            )
        except Exception as e:
            print("wandb not available:", e)
            use_wandb = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    opt_cfg = cfg.get("optimizer", {})
    transport_cfg = cfg.get("transport", {})
    sample_cfg = cfg.get("sample", {})

    # Data (data_root "." = project root, where cifar-10-batches-py may live)
    data_root = data_cfg.get("data_root", "./data")
    if data_root in (".", ""):
        data_root = _ROOT
    train_loader, test_loader = build_loaders(
        dataset_name=data_cfg.get("dataset", "cifar10"),
        data_root=data_root,
        batch_size=train_cfg.get("global_batch_size", 128),
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=True,
        drop_last_train=True,
    )

    # Model: LightningDiT-B/2 for CIFAR-10 (32x32, 3 channels, 10 classes)
    model_cls = MODEL_REGISTRY[model_cfg["model_type"]]
    model = model_cls(
        input_size=data_cfg.get("image_size", 32),
        patch_size=model_cfg.get("patch_size", 2),
        in_channels=data_cfg.get("in_channels", 3),
        num_classes=data_cfg.get("num_classes", 10),
        class_dropout_prob=model_cfg.get("class_dropout_prob", 0.1),
        use_qknorm=model_cfg.get("use_qknorm", False),
        use_swiglu=model_cfg.get("use_swiglu", True),
        use_rope=model_cfg.get("use_rope", False),
        use_rmsnorm=model_cfg.get("use_rmsnorm", True),
        wo_shift=model_cfg.get("wo_shift", False),
        use_checkpoint=model_cfg.get("use_checkpoint", False),
    )
    model = model.to(device)
    ema = deepcopy(model).to(device)
    for p in ema.parameters():
        p.requires_grad = False

    # Transport (flow matching: velocity + linear path)
    transport = create_transport(
        path_type=transport_cfg.get("path_type", "Linear"),
        prediction=transport_cfg.get("prediction", "velocity"),
        loss_weight=transport_cfg.get("loss_weight"),
        train_eps=transport_cfg.get("train_eps"),
        sample_eps=transport_cfg.get("sample_eps"),
        use_cosine_loss=transport_cfg.get("use_cosine_loss", False),
        use_lognorm=transport_cfg.get("use_lognorm", False),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt_cfg.get("lr", 2e-4),
        weight_decay=opt_cfg.get("weight_decay", 0),
        betas=(0.9, opt_cfg.get("beta2", 0.95)),
    )

    # Dirs
    output_dir = train_cfg.get("output_dir", "output")
    exp_name = train_cfg.get("exp_name", "cifar_lightningdit_b2")
    exp_dir = os.path.join(output_dir, exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    sample_dir = os.path.join(exp_dir, "samples")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    # Resume
    start_step = 0
    if train_cfg.get("resume"):
        latest = get_latest_checkpoint(ckpt_dir)
        if latest is not None:
            ckpt = torch.load(latest, map_location=device)
            model.load_state_dict(ckpt.get("model", ckpt), strict=False)
            if "ema" in ckpt:
                ema.load_state_dict(ckpt["ema"], strict=False)
            start_step = ckpt.get("step", 0)
            print(f"Resumed from {latest}, step {start_step}")

    max_steps = train_cfg.get("max_steps", 100_000)
    log_every = train_cfg.get("log_every", 100)
    ckpt_every = train_cfg.get("ckpt_every", 10_000)
    sample_every = train_cfg.get("sample_every", 2000)
    num_sample_rows = train_cfg.get("num_sample_rows", 4)  # 4*8 = 32 images
    cfg_scale = sample_cfg.get("cfg_scale", 1.5)
    num_sampling_steps = sample_cfg.get("num_sampling_steps", 50)
    sampling_method = sample_cfg.get("sampling_method", "euler")

    model.train()
    global_step = start_step
    running_loss = 0.0
    log_steps = 0

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print(f"Training for {max_steps} steps, batch_size={train_cfg.get('global_batch_size')}")

    while global_step < max_steps:
        for x, y in train_loader:
            x = x.to(device, dtype=torch.float32)
            y = y.to(device)

            loss_dict = transport.training_losses(model, x, {"y": y})
            loss = loss_dict["loss"].mean()
            if "cos_loss" in loss_dict:
                loss = loss + loss_dict["cos_loss"].mean()

            optimizer.zero_grad()
            loss.backward()
            if opt_cfg.get("max_grad_norm"):
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), opt_cfg["max_grad_norm"]
                )
            optimizer.step()
            update_ema(ema, model)

            running_loss += loss.item()
            log_steps += 1
            global_step += 1

            if global_step % log_every == 0:
                avg_loss = running_loss / log_steps
                print(f"step={global_step} loss={avg_loss:.4f}")
                if use_wandb:
                    wandb.log({"train/loss": avg_loss}, step=global_step)
                running_loss = 0.0
                log_steps = 0

            if global_step % sample_every == 0 and global_step > 0:
                ema.eval()
                with torch.no_grad():
                    n = num_sample_rows * 8
                    y_gen = torch.randint(
                        0, data_cfg.get("num_classes", 10), (n,), device=device
                    )
                    if cfg_scale > 1.0:
                        # CFG: duplicate batch with null labels (num_classes = unconditional)
                        y_cfg = torch.cat(
                            [
                                y_gen,
                                torch.full(
                                    (n,),
                                    data_cfg["num_classes"],
                                    device=device,
                                    dtype=torch.long,
                                ),
                            ]
                        )
                        shape = (2 * n, data_cfg.get("in_channels", 3), 32, 32)

                        def model_fn(x, t, y=None, cfg_scale=1.0, **kw):
                            return ema.forward_with_cfg(
                                x, t, y, cfg_scale=cfg_scale
                            )

                        samples = sample_ode(
                            ema,
                            shape,
                            device,
                            sampling_method=sampling_method,
                            num_steps=num_sampling_steps,
                            model_fn=model_fn,
                            model_kwargs={"y": y_cfg, "cfg_scale": cfg_scale},
                        )
                        samples = samples[:n]
                    else:
                        samples = sample_ode(
                            ema,
                            (n, data_cfg.get("in_channels", 3), 32, 32),
                            device,
                            sampling_method=sampling_method,
                            num_steps=num_sampling_steps,
                            model_kwargs={"y": y_gen},
                        )
                ema.train()
                grid_path = os.path.join(sample_dir, f"step_{global_step:07d}.png")
                save_image_grid(samples, grid_path, nrow=8, denormalize=True)
                if use_wandb:
                    wandb.log(
                        {"samples": wandb.Image(grid_path)},
                        step=global_step,
                    )
                print(f"Saved sample grid to {grid_path}")

            if global_step % ckpt_every == 0 and global_step > 0:
                path = os.path.join(ckpt_dir, f"{global_step:07d}.pt")
                torch.save(
                    {
                        "model": model.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": optimizer.state_dict(),
                        "config": cfg,
                        "step": global_step,
                    },
                    path,
                )
                print(f"Saved checkpoint {path}")

            if global_step >= max_steps:
                break

    print("Training done.")
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
