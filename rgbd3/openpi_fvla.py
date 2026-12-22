"""Right-arm state and action transforms for the three-view line task."""

import dataclasses
import numpy as np

POC_IMAGE_KEYS = (("chest_rgb_image", "base_0_rgb"), ("right_wrist_image", "right_wrist_0_rgb"))

JOINT_DIM = 7
FORCE_DIM = 6
ACTION_HORIZON = 10
MODEL_ACTION_DIM = 32
IMAGE_SIZE = 224
STATE_KEY = "observation.state"
FORCE_KEY = "observation.force"
FORCE_VALID_KEY = "observation.force_valid"


def _finite_array(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a numeric array of shape {shape}, got {array.shape}/{array.dtype}")
    with np.errstate(over="ignore"):
        array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _policy_rgb(value, name):
    image = np.asarray(value)
    if image.shape == (3, IMAGE_SIZE, IMAGE_SIZE):
        image = image.transpose(1, 2, 0)
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"{name} must be {IMAGE_SIZE} x {IMAGE_SIZE} RGB (HWC or CHW)")
    if image.dtype.kind == "f":
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError(f"{name} float pixels must be finite and in [0, 1]")
        image = np.rint(image * 255).astype(np.uint8)
    if image.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8 or normalized floating-point RGB")
    return image


@dataclasses.dataclass(frozen=True)
class ScanInputs:
    """Build the observation from an already time-aligned LeRobot or inference row."""

    use_force: bool = True
    image_keys: tuple[tuple[str, str], ...] = POC_IMAGE_KEYS

    def __call__(self, data):
        state = _finite_array(data[STATE_KEY], (JOINT_DIM,), STATE_KEY)
        if self.use_force:
            valid = np.asarray(data[FORCE_VALID_KEY])
            if valid.shape not in ((), (1,)) or valid.dtype.kind != "b" or not valid.item():
                raise ValueError(f"{FORCE_VALID_KEY} must mark a valid, time-aligned force sample")
            force = _finite_array(data[FORCE_KEY], (FORCE_DIM,), FORCE_KEY)
            state = np.concatenate((state, force))

        images = {target: _policy_rgb(data[source], source) for source, target in self.image_keys}
        prompt = data.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A non-empty scan instruction is required in 'prompt'")
        out = {
            "state": state,
            "image": images,
            "image_mask": {key: np.bool_(True) for key in images},
            "prompt": prompt,
        }
        if "actions" in data:
            out["actions"] = _finite_array(data["actions"], (ACTION_HORIZON, JOINT_DIM), "actions").copy()
        return out


@dataclasses.dataclass(frozen=True)
class ScanOutputs:
    """Select the seven real joint targets after OpenPI has undone normalization."""

    def __call__(self, data):
        actions = _finite_array(data["actions"], (ACTION_HORIZON, MODEL_ACTION_DIM), "model actions")
        return {"actions": actions[:, :JOINT_DIM].copy()}
