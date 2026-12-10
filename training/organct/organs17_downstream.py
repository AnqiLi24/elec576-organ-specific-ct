"""organs17_clinical variant of the core11 weighted all-slice extractors.

The core11 extractors (`core11_h5_downstream`, `nlst_core11_downstream`) read the organ list
and the shard-format tag from module globals at call time; they stay bound to the released
v1 core11 order for every existing caller. `use_organs17()` swaps those globals in-process
for the 17 organs17_clinical concepts (training order, identical to the Stage-2 sidecar), so
the exact same pooling contract -- 64 endpoint-aligned axial frames, per-concept query,
sigmoid mask weights pooled to the patch grid -- produces [N, 17, D] embeddings. Call it
once, before building the model, in a process that does not also need the core11 order.
"""

from __future__ import annotations

from dinov3.data.organ_concepts import get_stage2_concept_set

from . import core11_h5_downstream as core
from . import nlst_core11_downstream as nlst

ORGANS17_ORGAN_NAMES = tuple(concept.name for concept in get_stage2_concept_set("organs17_clinical"))
CTRATE_SHARD_FORMAT = "organct-organs17-weighted-all-slices-h5-v1"
NLST_SHARD_FORMAT = "organct-nlst-organs17-weighted-all-slices-h5-v1"


def use_organs17() -> tuple[str, ...]:
    if len(ORGANS17_ORGAN_NAMES) != 17:
        raise RuntimeError(f"organs17_clinical has {len(ORGANS17_ORGAN_NAMES)} concepts")
    core.CORE11_ORGAN_NAMES = ORGANS17_ORGAN_NAMES
    core.SHARD_FORMAT = CTRATE_SHARD_FORMAT
    nlst.CORE11_ORGAN_NAMES = ORGANS17_ORGAN_NAMES
    nlst.SHARD_FORMAT = NLST_SHARD_FORMAT
    return ORGANS17_ORGAN_NAMES
