"""CPU-only contract test. No weights, real recordings, training or policy execution."""

import tempfile
from pathlib import Path
import jax
import numpy as np
from openpi.models import model
from openpi import transforms as T
from depth_policy import config_for, REPO, stats
from rgbd import RGB, KEY, MODEL_KEYS, VIEW


def main():
    row = {
        RGB[0]: np.full((224, 224, 3), 33, np.uint8),
        RGB[1]: np.full((224, 224, 3), 91, np.uint8),
        KEY: np.full((224, 224), 800, np.uint16),
        "observation.state": np.arange(7, dtype=np.float32) / 10,
        "observation.force": np.arange(6, dtype=np.float32),
        "observation.force_valid": np.ones(1, bool),
        "prompt": "沿腹部直线扫查",
        "actions": np.ones((10, 7), np.float32),
    }
    with tempfile.TemporaryDirectory() as d:
        cfg = config_for(Path(d))
        stats([row], cfg.assets_dirs / REPO)
        data = cfg.data.create(cfg.assets_dirs, cfg.model)
        assert data.norm_stats["state"].mean.shape == (13,)
        proc = T.compose(
            [
                *data.data_transforms.inputs,
                T.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
                *data.model_transforms.inputs,
            ]
        )
        packed = proc(row)
        assert tuple(packed["image"]) == MODEL_KEYS and all(packed["image_mask"].values())
        assert packed["state"].shape == (32,) and packed["actions"].shape == (10, 32)
        assert (packed["image"][MODEL_KEYS[0]] == 33).all() and (packed["image"][MODEL_KEYS[-1]] == 91).all()
        assert tuple(packed["image"][VIEW][0, 0]) == (100, 140, 255)
        batch = jax.tree.map(lambda x: np.asarray(x)[None], packed)
        obs = model.Observation.from_dict(batch)
        for train in (True, False):
            ready = model.preprocess_observation(jax.random.key(0), obs, train=train)
            assert tuple(ready.images) == MODEL_KEYS
            np.testing.assert_array_equal(ready.images[VIEW], obs.images[VIEW])
        changed = proc(dict(row, **{KEY: np.full((224, 224), 500, np.uint16)}))
        assert not np.array_equal(changed["image"][VIEW], packed["image"][VIEW])
        restored = T.compose(
            [
                T.Unnormalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
                *data.data_transforms.outputs,
            ]
        )(dict(state=packed["state"], actions=packed["actions"]))
        np.testing.assert_allclose(restored["actions"], row["actions"], atol=1e-5)
        print("OK", cfg.name, MODEL_KEYS, "13 -> 32, actions 10 x 7, no weights loaded")


if __name__ == "__main__":
    main()
