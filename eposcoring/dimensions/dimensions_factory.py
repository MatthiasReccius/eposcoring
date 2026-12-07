"""
Factory for building SemanticDimension and EPODimension objects
from plain configuration dicts.

Usage:
    from config.dimensions import SEMANTIC_DIMENSIONS, EPO_DIMENSIONS
    from eposcoring.dimensions.factory import build_dimensions

    dimensions = build_dimensions(
        language_model,
        semantic_config=SEMANTIC_DIMENSIONS,
        epo_config=EPO_DIMENSIONS,       # optional
    )
"""

import copy
from typing import Optional

from eposcoring.dimensions.semantic_dimension import SemanticDimension
from eposcoring.dimensions.epo_dimension import EPODimension


def build_dimensions(
    language_model,
    semantic_config: dict,
    epo_config: Optional[dict] = None,
) -> dict:
    """Builds and returns a dict of computed dimension objects.

    SemanticDimensions are always built first. EPODimensions are built
    second and may reference any already-built dimension by name via
    the 'make_orthogonal_to' key.

    Args:
        language_model: An instance of TransformersModel.
        semantic_config: A dict of SemanticDimension parameter dicts,
            keyed by dimension name.
        epo_config: An optional dict of EPODimension parameter dicts,
            keyed by dimension name. Each entry may include a
            'make_orthogonal_to' key containing a list of dimension
            names that must already exist in semantic_config.

    Returns:
        A dict mapping dimension names to computed dimension objects.

    Raises:
        KeyError: If a dimension name referenced in 'make_orthogonal_to'
            has not been built yet.
    """

    built = {}

    # --- Build SemanticDimensions first ---
    for name, params in semantic_config.items():
        params = copy.deepcopy(params)  # avoid mutating the config dict
        dim = SemanticDimension(
            dimension_name=name,
            language_model=language_model,
            **params,
        )
        dim()
        built[name] = dim

    # --- Build EPODimensions second ---
    if epo_config:
        for name, params in epo_config.items():
            params = copy.deepcopy(params)  # avoid mutating the config dict

            ortho_names = params.pop("make_orthogonal_to", [])

            try:
                ortho_dims = [built[n] for n in ortho_names]
            except KeyError as e:
                raise KeyError(
                    f"EPODimension '{name}' references '{e.args[0]}' in "
                    f"'make_orthogonal_to', but that dimension has not been "
                    f"built yet. Check that it is defined in semantic_config."
                ) from e

            dim = EPODimension(
                dimension_name=name,
                language_model=language_model,
                make_orthogonal_to=ortho_dims,
                **params,
            )
            dim()
            built[name] = dim

    return built