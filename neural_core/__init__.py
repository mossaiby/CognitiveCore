"""Language-free relational graph cognitive core (`neural_core`).

Builds strictly alpha-renaming-invariant epistemic factor graphs over `formal_core`
problems, trains a compact multi-head relational GNN (`EpistemicCoreNet`), and integrates
with `formal_core`'s exact three-valued kernel and sound verifier.
"""

from __future__ import annotations

from neural_core.dataset import (
    HindsightEpistemicTeacher,
    TransitionRecord,
    build_clean_transition_dataset,
    load_transition_dataset,
    save_transition_dataset,
)
from neural_core.graph import (
    ATOM_DYN_DIM,
    ATOM_FEAT_DIM,
    ATOM_MINIMAL_FEAT_DIM,
    ATOM_MINIMAL_STATIC_DIM,
    ATOM_STATIC_DIM,
    EDGE_RELATIONS,
    NUM_EDGE_TYPES,
    OP_DYN_DIM,
    OP_FEAT_DIM,
    OP_MINIMAL_DYN_DIM,
    OP_MINIMAL_FEAT_DIM,
    OP_MINIMAL_STATIC_DIM,
    OP_STATIC_DIM,
    BatchedFactorGraph,
    EpistemicGraphSample,
    FeatureMode,
    ProblemGraphTemplate,
    collate_factor_graphs,
    to_minimal_sample,
)
from neural_core.model import COST_SCALE, EpistemicCoreNet, NetOutputs
from neural_core.search import (
    AdaptiveNeuralPolicySearch,
    HybridNeuralGBFS,
    NeuralGuidedGBFS,
    NeuralPolicyRollout,
    NeuralRolloutWithFallback,
)

__all__ = [
    "ATOM_DYN_DIM",
    "ATOM_FEAT_DIM",
    "ATOM_MINIMAL_FEAT_DIM",
    "ATOM_MINIMAL_STATIC_DIM",
    "ATOM_STATIC_DIM",
    "AdaptiveNeuralPolicySearch",
    "COST_SCALE",
    "EDGE_RELATIONS",
    "FeatureMode",
    "NUM_EDGE_TYPES",
    "OP_DYN_DIM",
    "OP_FEAT_DIM",
    "OP_MINIMAL_DYN_DIM",
    "OP_MINIMAL_FEAT_DIM",
    "OP_MINIMAL_STATIC_DIM",
    "OP_STATIC_DIM",
    "BatchedFactorGraph",
    "EpistemicCoreNet",
    "EpistemicGraphSample",
    "HindsightEpistemicTeacher",
    "HybridNeuralGBFS",
    "NetOutputs",
    "NeuralGuidedGBFS",
    "NeuralPolicyRollout",
    "NeuralRolloutWithFallback",
    "ProblemGraphTemplate",
    "TransitionRecord",
    "build_clean_transition_dataset",
    "collate_factor_graphs",
    "load_transition_dataset",
    "save_transition_dataset",
    "to_minimal_sample",
]
