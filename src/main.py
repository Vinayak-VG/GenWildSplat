import multiprocessing.util
multiprocessing.util._exit_function = lambda *a, **k: None

import os
from pathlib import Path

import hydra
import torch
import wandb
from colorama import Fore
from jaxtyping import install_import_hook
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers.wandb import WandbLogger
from omegaconf import DictConfig, OmegaConf

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model.model import get_model

import warnings
warnings.filterwarnings("ignore")
from safetensors.torch import load_file

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.LocalLogger import LocalLogger
    from src.misc.step_tracker import StepTracker
    from src.misc.wandb_tools import update_checkpoint_path
    from src.model.model_wrapper import ModelWrapper


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"

def strip_prefix(state_dict, prefix="model."):
    """Return a new dict with the prefix removed from all keys."""
    return {
        (k[len(prefix):] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def train(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    
    # Set up the output directory.
    output_dir = Path(
        hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(cyan(f"Saving outputs to {output_dir}."))
    
    cfg.train.output_path = output_dir
    
    # Set up logging with wandb.
    callbacks = []
    if cfg_dict.wandb.mode != "disabled":
        logger = WandbLogger(
            project=cfg_dict.wandb.project,
            mode=cfg_dict.wandb.mode,
            name=f"{cfg_dict.wandb.name} ({output_dir.parent.name}/{output_dir.name})",
            tags=cfg_dict.wandb.get("tags", None),
            log_model=False,
            save_dir=output_dir,
            config=OmegaConf.to_container(cfg_dict),
        )
        callbacks.append(LearningRateMonitor("step", True))
        
        # On rank != 0, wandb.run is None.
        if wandb.run is not None:
            wandb.run.log_code("src")
    else:
        logger = LocalLogger()
    
    # Set up checkpointing.
    callbacks.append(
        ModelCheckpoint(
            output_dir / "checkpoints",
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            save_top_k=-1,
            save_weights_only=cfg.checkpointing.save_weights_only,
            monitor="info/global_step",
            mode="max",
        )
    )
    callbacks[-1].CHECKPOINT_EQUALS_CHAR = '_'

    # Prepare the checkpoint for loading.
    if cfg.checkpointing.load is None or cfg.checkpointing.load == "":
        checkpoint_dir = output_dir / "checkpoints"
        if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
            # Find the most recent checkpoint
            checkpoint_path = max(checkpoint_dir.glob("*.ckpt"), key=os.path.getctime)
            print(cyan(f"Resuming from the most recent checkpoint: {checkpoint_path}"))
        else:
            checkpoint_path = None
    else:
        checkpoint_path = update_checkpoint_path(cfg.checkpointing.load, cfg.wandb)

    # This allows the current step to be shared with the data loader processes.
    step_tracker = StepTracker()
    
    trainer = Trainer(
        max_epochs=-1,
        num_nodes=cfg.trainer.num_nodes,
        accelerator="gpu",
        logger=logger,
        devices="auto",
        strategy=(
            "ddp_find_unused_parameters_true"
            if torch.cuda.device_count() > 1
            else "auto"
        ),
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=None,
        enable_progress_bar=False,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=cfg.trainer.max_steps,
        precision=cfg.trainer.precision,
        accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
        inference_mode=False if (cfg.mode == "test" and cfg.test.align_pose) else True,
    )
    torch.manual_seed(cfg_dict.seed + trainer.global_rank)

    model = get_model(cfg.model.encoder, cfg.model.decoder)

    # AnySplat init weights. Set ANYSPLAT_INIT_CKPT to a local model.safetensors
    # to skip the download; otherwise pull from HuggingFace (lhjiang/anysplat).
    safetensors_path = os.environ.get("ANYSPLAT_INIT_CKPT")
    if safetensors_path is None:
        from huggingface_hub import hf_hub_download
        safetensors_path = hf_hub_download(repo_id="lhjiang/anysplat", filename="model.safetensors")

    state_dict = load_file(safetensors_path, device="cuda")
    state_dict = strip_prefix(state_dict, prefix="model.")

    if cfg.model.encoder.predict_app_embeds or cfg.model.encoder.lumigauss_model:
        problematic_keys = [
            "encoder.gaussian_param_head.scratch.output_conv2.2.weight",
            "encoder.gaussian_param_head.scratch.output_conv2.2.bias",
        ]
        for key in problematic_keys:
            if key in state_dict:
                state_dict.pop(key)

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    # Initialize the frozen distill copies from the live aggregator/heads, then move to CPU
    # to keep them out of the GPU optimizer state.
    model.encoder.distill_aggregator.load_state_dict(model.encoder.aggregator.state_dict())
    model.encoder.distill_camera_head.load_state_dict(model.encoder.camera_head.state_dict())
    model.encoder.distill_depth_head.load_state_dict(model.encoder.depth_head.state_dict())

    for m in [model.encoder.distill_aggregator, model.encoder.distill_camera_head, model.encoder.distill_depth_head]:
        for p in m.parameters():
            p.requires_grad = False
            p.data = p.data.cpu()

    print("🤩 AnySplat Model loaded successfully 🤩")

    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        model,
        get_losses(cfg.loss),
        step_tracker
    )
    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        step_tracker,
        global_rank=trainer.global_rank,
    )
    
    if cfg.mode == "train":
        trainer.fit(model_wrapper, datamodule=data_module, ckpt_path=checkpoint_path)
    else:
        trainer.test(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )


if __name__ == "__main__":
    train()