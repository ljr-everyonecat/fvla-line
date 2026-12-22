"""Isolated OpenPI JAX adapter. No changes to the stock OpenPI checkout, ROS or robot."""

import dataclasses
from pathlib import Path
import numpy as np
from rgbd import KEY, VIEW, MODEL_KEYS, encode_depth, require
from inspect_packs import FIELDS, episodes, validate

CONFIG = "pi05_realbot_line_rgbd3_force_v1"
REPO = "realbot01/line-rgbd3-force-v1"


class Dataset:
    def __init__(self, folder, split):
        self.rows = []
        self.indices = []
        self.sources = []
        for p, z in episodes(folder):
            if z["split"].item() != split:
                continue
            validate(z, p.name)
            row = {k: z[k] for k in (*FIELDS, "actions")}
            row["prompt"] = str(z["prompt"].item())
            self.sources.append(z["source_sha256"].item())
            self.indices.extend((len(self.rows), i) for i in range(len(row["actions"]) - 9))
            self.rows.append(row)
        require(len(self) > 0, "no usable " + split + " episodes")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        ep, j = self.indices[i]
        r = self.rows[ep]
        return dict({k: r[k][j] for k in FIELDS}, actions=r["actions"][j : j + 10].copy(), prompt=r["prompt"])


@dataclasses.dataclass(frozen=True)
class Inputs:
    def __call__(self, row):
        import openpi_fvla as fvla

        # Reuse the right-arm SI adapter, discarding its compatibility padding.
        obs = fvla.ScanInputs(True, fvla.POC_IMAGE_KEYS)(row)
        require(obs["state"].shape == (13,), "expected 7 joint and 6 wrench values")
        images = obs["image"]
        obs["image"] = {
            MODEL_KEYS[0]: images[MODEL_KEYS[0]],
            VIEW: encode_depth(row[KEY]),
            MODEL_KEYS[2]: images[MODEL_KEYS[2]],
        }
        obs["image_mask"] = {k: np.bool_(True) for k in MODEL_KEYS}
        return obs


@dataclasses.dataclass(frozen=True)
class Transforms:
    def __call__(self, model_config):
        import openpi_fvla as fvla
        from openpi import transforms as T

        require(model_config.pi05 and model_config.action_horizon == 10, "wrong model config")
        return T.Group(
            inputs=[Inputs(), T.DeltaActions((True,) * 7)],
            outputs=[T.AbsoluteActions((True,) * 7), fvla.ScanOutputs()],
        )


def install_three_views():
    # The pinned version of Pi0 uses stock image names in both loss and sampling.
    # Only change this process. Keep chest geometry fixed and never jitter depth.
    from openpi.models import model as m

    original = m.preprocess_observation
    if getattr(original, "line_rgbd3", False):
        return

    def preprocess(rng, observation, *, train=False, **opts):
        if VIEW not in observation.images:
            return original(rng, observation, train=train, **opts)
        require(
            set(observation.images) == set(MODEL_KEYS) and set(observation.image_masks) == set(MODEL_KEYS),
            "expected exactly three views",
        )
        opts.pop("image_keys", None)
        chest = original(None, observation, train=False, image_keys=MODEL_KEYS[:2], **opts)
        wrist = original(rng, observation, train=train, image_keys=MODEL_KEYS[2:], **opts)
        return dataclasses.replace(
            chest,
            images={**chest.images, **wrist.images},
            image_masks={**chest.image_masks, **wrist.image_masks},
        )

    preprocess.line_rgbd3 = True
    m.preprocess_observation = preprocess


def config_for(run):
    import os
    from openpi.models.pi0_config import Pi0Config
    from openpi.training import config, weight_loaders

    install_three_views()
    model = Pi0Config(
        pi05=True,
        discrete_state_input=True,
        action_dim=32,
        action_horizon=10,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m",
    )
    cache = Path(os.environ.get("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser()
    params = Path(
        os.environ.get("FVLA_PARAMS", cache / "openpi-assets/checkpoints/pi05_base/params")
    ).expanduser()
    cfg = config.TrainConfig(
        name=CONFIG,
        model=model,
        batch_size=2,
        num_workers=0,
        data=config.SimpleDataConfig(
            repo_id=REPO,
            base_config=config.DataConfig(prompt_from_task=True, action_sequence_keys=("actions",)),
            data_transforms=Transforms(),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(params)),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        wandb_enabled=False,
        num_train_steps=3000,
        assets_base_dir=str(run / "assets"),
        checkpoint_base_dir=str(run / "checkpoints"),
    )
    config._CONFIGS_DICT[CONFIG] = cfg
    return cfg


def stats(dataset, folder):
    from openpi.shared import normalize

    states = []
    actions = []
    for i in range(len(dataset)):
        row = dataset[i]
        s = np.concatenate([row["observation.state"], row["observation.force"]])
        states.append(s)
        actions.append(row["actions"] - s[:7])

    def summary(vals):
        a = np.asarray(vals).reshape(-1, vals[0].shape[-1]).astype(np.float64)
        require(np.isfinite(a).all(), "invalid training values")
        lo, hi = np.percentile(a, [1, 99], axis=0)
        # Avoid division by zero on static channels in small pilot captures.
        flat = (hi - lo) < 1e-6
        return normalize.NormStats(
            mean=a.mean(0),
            std=np.maximum(a.std(0), 1e-6),
            q01=np.where(flat, lo - 1e-3, lo),
            q99=np.where(flat, hi + 1e-3, hi),
        )

    normalize.save(folder, {"state": summary(states), "actions": summary(actions)})
