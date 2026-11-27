"""Deterministic seed derivation.

Every random decision in the loader is derived from the user-supplied base
seed through :class:`numpy.random.SeedSequence`. Derivation paths are named
with distinct salt strings so that independent random streams never
correlate, and every derived stream is reproducible across process and node
boundaries (SeedSequence generation is part of NumPy's stable API).
"""

from __future__ import annotations

import hashlib

import numpy as np


def _salt_int(salt: str) -> int:
    """Map a domain-salt string to a stable uint32 integer.

    NumPy 2.x SeedSequence no longer accepts string seed elements, so all
    named derivation salts are hashed to a fixed-width integer; the hash is
    part of the deterministic contract.
    """
    digest = hashlib.blake2b(salt.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big")


# One fixed salt per independent randomness domain.
_SALT_GLOBAL = _salt_int("farmloader.global-permutation-v1")
_SALT_BLOCK = _salt_int("farmloader.block-shuffle-v1")
_SALT_AUGMENT = _salt_int("farmloader.augment-v1")
_SALT_CHAOS = _salt_int("farmloader.chaos-v1")
_SALT_MIX_TIE = _salt_int("farmloader.mix-tiebreak-v1")
SALT_SLOT_SHUFFLE = _salt_int("farmloader.slot-shuffle-v1")
SALT_DATASET_PERM = _salt_int("farmloader.dataset-perm-v1")
SALT_AUGMENT_TRANSFORM = _salt_int("farmloader.augment-transform-v1")


def root_seed_sequence(base_seed: int) -> np.random.SeedSequence:
    """Root SeedSequence for a whole loader instance."""
    return np.random.SeedSequence([int(base_seed)])


def epoch_rng(base_seed: int, epoch: int, salt: str = _SALT_GLOBAL) -> np.random.Generator:
    """RNG whose state depends only on (base_seed, epoch, domain salt)."""
    root = np.random.SeedSequence([int(base_seed), salt])
    child = root.spawn(int(epoch) + 1)[-1]
    return np.random.default_rng(child)


def block_rng(base_seed: int, epoch: int) -> np.random.Generator:
    """Independent stream for shuffling physical blocks."""
    return epoch_rng(base_seed, epoch, _SALT_BLOCK)


def chaos_rng(base_seed: int) -> np.random.Generator:
    """Stream used by the self-test chaos harness (never by the loader)."""
    root = np.random.SeedSequence([int(base_seed), _SALT_CHAOS])
    return np.random.default_rng(root)


def augment_seed(base_seed: int, epoch: int, dataset_id: str, local_idx: int) -> int:
    """Augmentation seed for one sample occurrence.

    The seed is a pure function of (base_seed, epoch, sample identity). The
    node / worker that happens to read the sample is deliberately absent, so
    the same sample in the same epoch is augmented identically everywhere.
    ``local_idx`` is the sample's stable index inside its own dataset, so even
    if a sample is drawn twice in one epoch (weighted repeat), both
    occurrences share the same augmentation.
    """
    root = np.random.SeedSequence(
        [int(base_seed), _SALT_AUGMENT, int(epoch),
         _salt_int(str(dataset_id)), int(local_idx)]
    )
    # 64-bit unsigned integer, stable across machines.
    return int(root.generate_state(1, dtype=np.uint64)[0])
