"""Deterministic, pixel-exact data augmentation.

All randomness used by an augmentation is derived from
:func:`farmloader.seeds.augment_seed`, i.e. from (base seed, epoch, sample
identity) only. The node and reader process that materialize the tile never
enter the seed, so property (8) holds: the same sample in the same epoch is
augmented identically regardless of where it is read.

Transforms are deliberately integer/flip/rot90 based (no interpolation, no
floating point) so outputs compare byte-for-byte across processes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .seeds import SALT_AUGMENT_TRANSFORM, augment_seed


@dataclass(frozen=True)
class AugmentConfig:
    horizontal_flip: bool = True
    vertical_flip: bool = True
    rotations: int = 4  # number of rot90 steps available; 1 disables rotation
    brightness_jitter: int = 7  # uniform +/- this many intensity levels; 0 off

    def __post_init__(self) -> None:
        if self.rotations < 1 or self.rotations > 4:
            raise ValueError("rotations must be in [1, 4]")
        if self.brightness_jitter < 0 or self.brightness_jitter > 255:
            raise ValueError("brightness_jitter must be in [0, 255]")


def apply_augment(
    tile: np.ndarray,
    *,
    base_seed: int,
    epoch: int,
    dataset_id: str,
    local_idx: int,
    config: AugmentConfig | None = None,
) -> np.ndarray:
    """Return the augmented copy of ``tile`` (uint8 HxWxC)."""
    if config is None:
        config = AugmentConfig()
    if tile.dtype != np.uint8:
        raise ValueError("augmentation expects uint8 tiles")
    seed = augment_seed(base_seed, epoch, dataset_id, local_idx)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), SALT_AUGMENT_TRANSFORM])
    )
    out = tile

    if config.horizontal_flip and rng.integers(0, 2):
        out = out[:, ::-1, :]
    if config.vertical_flip and rng.integers(0, 2):
        out = out[::-1, :, :]
    if config.rotations > 1:
        k = int(rng.integers(0, config.rotations))
        if k:
            out = np.rot90(out, k=k, axes=(0, 1))

    out = np.ascontiguousarray(out)
    if config.brightness_jitter:
        delta = int(rng.integers(-config.brightness_jitter,
                                 config.brightness_jitter + 1))
        if delta:
            # Explicit clip keeps the arithmetic well defined at the edges.
            out = np.clip(out.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    return out
