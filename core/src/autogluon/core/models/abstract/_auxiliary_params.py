"""Typed schema for model auxiliary params (``params_aux``).

:class:`AuxiliaryParams` is the single source of truth for the auxiliary-param key space:

- Its *materialized* fields seed ``AbstractModel._get_default_auxiliary_params`` (via
  :meth:`AuxiliaryParams.base_defaults`), replacing the historical literal dict.
- Its *wrapper-only* fields are the params consumed by wrapper code without being present
  in the defaults dict (the constraint params of ``_ag_params_common()`` and friends);
  they carry the same fallback defaults the consuming ``params_aux.get(...)`` calls used.
- :meth:`AuxiliaryParams.known_keys` drives the ``FitHelper.verify_model`` validation of
  ``_default_auxiliary_params_extra`` declarations.

Models keep declaring overrides as plain (naturally partial) dicts via
``_default_auxiliary_params_extra``; user overrides keep flowing in as ``ag_args_fit``
dicts. This dataclass is the *merged runtime view*: ``AbstractModel.aux_params`` builds it
from ``params_aux``, giving wrapper code typed, typo-proof attribute access. Keys that are
not fields (model-private params registered via ``_ag_params()``) land in ``extra``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

from ._mutation_deprecated_dict import _MUTATION_RAISE_MIN_VERSION, MutationDeprecatedDict

_WRAPPER_ONLY = {"materialized": False}
"""Field metadata marking params that are consumed by wrapper code but intentionally
absent from the `_get_default_auxiliary_params` defaults dict."""


class ParamsAuxDict(MutationDeprecatedDict):
    """`params_aux` container; deprecates post-construction mutation.

    Values computed at runtime belong on the model instance instead — see
    `AbstractModel.temperature_scalar` (calibration state) and
    `AbstractModel._get_max_batch_size` (sentinel resolution) for the pattern; user
    configuration flows in via `ag_args_fit`, model defaults via
    `_default_auxiliary_params_extra`.
    """

    _MUTATION_MSG = (
        "Mutating a model's `params_aux` after construction is deprecated and will raise an "
        f"exception starting in AutoGluon {_MUTATION_RAISE_MIN_VERSION}. `params_aux` is resolved "
        "configuration: store runtime values as instance state instead (see "
        "`AbstractModel.temperature_scalar` / `AbstractModel._get_max_batch_size` for the pattern), "
        "or supply configuration via `ag_args_fit` / `_default_auxiliary_params_extra`."
    )


@dataclass
class AuxiliaryParams:
    """Typed view of a model's auxiliary params. See the module docstring."""

    # -- materialized defaults: seed `AbstractModel._get_default_auxiliary_params` --
    max_memory_usage_ratio: float = 1.0
    """Ratio of memory usage allowed by the model. Values > 1.0 have an increased risk of causing OOM
    errors. Used in memory checks during model training to avoid OOM errors."""
    max_gpu_memory_usage_ratio: float | None = 1.0
    """GPU counterpart of max_memory_usage_ratio: ratio of available VRAM the model is allowed to use.
    Only checked for models that define a GPU memory estimate (see `_estimate_gpu_memory_usage`).
    If None, GPU memory checks are skipped."""
    max_estimated_time_ratio: float | None = 1.0
    """Ratio of the time left that a model's estimated fit time may take: a model whose estimate
    exceeds `time_limit * max_estimated_time_ratio` is skipped before it starts. Only checked for
    models that define a fit-time estimate (see `_estimate_fit_time`), typically models that cannot
    stop early. If None, fit-time checks are skipped."""
    max_time_limit_ratio: float = 1.0
    """Ratio of given time_limit to use during fit(). If time_limit == 10 and max_time_limit_ratio=0.3,
    time_limit would be changed to 3."""
    max_time_limit: float | None = None
    """max time_limit value during fit(). If the provided time_limit is greater than this value, it will
    be replaced by max_time_limit. Occurs after max_time_limit_ratio is applied."""
    min_time_limit: float = 0
    """min time_limit value during fit(). If the provided time_limit is less than this value, it will be
    replaced by min_time_limit. Occurs after max_time_limit is applied."""
    valid_raw_types: list[str] | None = None
    """If a feature's raw type is not in this list, it is pruned."""
    valid_special_types: list[str] | None = None
    """If a feature has a special type not in this list, it is pruned."""
    ignored_type_group_special: list[str] | None = None
    """List, drops any features in `self.feature_metadata.type_group_map_special[type]` for type in
    `ignored_type_group_special`. | Currently undocumented in task."""
    ignored_type_group_raw: list[str] | None = None
    """List, drops any features in `self.feature_metadata.type_group_map_raw[type]` for type in
    `ignored_type_group_raw`. | Currently undocumented in task."""
    get_features_kwargs: dict | None = None
    """Kwargs for `autogluon.tabular.features.feature_metadata.FeatureMetadata.get_features()`.
    Overrides valid_raw_types, valid_special_types, ignored_type_group_special and
    ignored_type_group_raw. | Currently undocumented in task."""
    get_features_kwargs_extra: dict | None = None
    """If not None, applies an additional feature filter to the result of get_feature_kwargs.
    This should be reserved for users and be None by default. | Currently undocumented in task."""
    predict_1_batch_size: int | None = None
    """If not None, calculates `self.predict_1_time` at end of fit call by predicting on this many rows
    of data."""
    temperature_scalar: float | None = None
    """Temperature scaling parameter that is set post-fit if calibrate=True during TabularPredictor.fit()
    on the model with the best validation score and eval_metric="log_loss"."""

    # -- wrapper-only params: consumed by wrapper code, absent from the defaults dict --
    # (fit-time constraints; see `_ag_params_common` / `_validate_fit_args`)
    min_rows: int | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, raises an AssertionError at fit time if len(X) < min_rows."""
    max_rows: int | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, raises an AssertionError at fit time if len(X) > max_rows."""
    min_features: int | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, raises an AssertionError at fit time if len(X.columns) < min_features."""
    max_features: int | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, raises an AssertionError at fit time if len(X.columns) > max_features."""
    min_cells: int | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, raises an AssertionError at fit time if len(X) * len(X.columns) < min_cells."""
    max_cells: int | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, raises an AssertionError at fit time if len(X) * len(X.columns) > max_cells.

    Cell bounds constrain total table size, for models whose cost tracks the cell count rather than
    rows or columns alone. Row and feature bounds cannot express that: a feature limit wide enough
    for a short-and-wide table also admits a long-and-wide one many times larger. Both cell bounds
    use the same feature count as the feature bounds (post-preprocessing where that can be
    estimated)."""
    keep_top_features: int | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, a fit on more than `keep_top_features` features keeps the `keep_top_features` features
    of the highest univariate F-score against the labels of its train rows, and predictions read the same
    features. Unlike `max_features`, which skips the model, it reduces the data so the model can fit. The
    feature and cell constraints count the features before the reduction, so the two give two thresholds: keep 500
    features above 500 (`keep_top_features=500`) and skip the model above 10,000 (`max_features=10_000`). A model
    whose defaults set `max_features` needs it raised to fit wider tables on the kept features. A feature that
    names a row's group (special type `S_GROUP_KEY`) is not ranked: it stays next to the kept features."""
    subsample_rows: int | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, a fit on more than `subsample_rows` train rows fits on a sample of that many: whole groups when
    the fit gets `groups` (a bag fitted with `groups` passes them), else each class's share of the rows, seeded by
    the model's random seed. Validation rows are not sampled. Unlike `max_rows`, which skips the model, it reduces
    the data so the model can fit. The row and cell constraints count the rows before the sample, so the two give
    two thresholds: fit on a sample above 100,000 rows (`subsample_rows=100_000`) and skip the model above
    10,000,000 (`max_rows=10_000_000`). A model whose defaults set `max_rows` needs it raised to fit larger tables
    on a sample."""
    subsample_cells: int | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, a fit on more than `subsample_cells` train cells (rows x features, after
    `keep_top_features`) fits on a sample of the rows within them, drawn as for `subsample_rows`. Unlike
    `max_cells`, which skips the model, it reduces the data so the model can fit. The cell constraints count the
    cells before the reduction, so `max_cells` above `subsample_cells` skips the tables too large to sample from."""
    max_classes: int | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, raises an AssertionError at fit time if self.num_classes > max_classes."""
    problem_types: list[str] | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, raises an AssertionError at fit time if self.problem_type not in problem_types."""
    ignore_constraints: bool = field(default=False, metadata=_WRAPPER_ONLY)
    """If True, ignores the values of `min_rows`, `max_rows`, `min_features`, `max_features`,
    `min_cells`, `max_cells`, `max_classes` and `problem_types`."""
    max_batch_size: int | str | None = field(default=None, metadata=_WRAPPER_ONLY)
    """If specified, predictions on more than `max_batch_size` rows are computed in chunks of at most
    `max_batch_size` rows each (see `_predict_proba_batch`), bounding prediction-time memory usage.
    Models may declare the sentinel "auto" and resolve it to an int during `_fit`."""
    refit_hyperparameters: dict | None = field(default=None, metadata=_WRAPPER_ONLY)
    """Hyperparameter overrides applied only when the model is refit on all the data.

    A refit trains one model on every row, with no validation data and no folds, so it can afford
    settings the fitted model could not. The canonical case is an in-context model whose ensemble
    size is a direct cost multiplier: fit the folds cheaply and spend the budget once on the model
    that is actually served::

        hyperparameters={"TABICL": {"n_estimators": 1, "ag.refit_hyperparameters": {"n_estimators": 8}}}

    Applies to both refit paths -- a bagged model's `refit_folds` / `refit_full`, and a
    holdout-fitted model's `refit_full` -- and is merged over the hyperparameters the fit
    concluded with, so values learned during fit (such as an early-stopped iteration count) are
    kept unless named here. Ignored by a model that is never refit."""

    drop_unique: bool = field(default=True, metadata=_WRAPPER_ONLY)
    """Whether to drop features that have only 1 unique value."""
    save_pretrained_weights: bool = field(default=False, metadata=_WRAPPER_ONLY)
    """Whether a fitted model's pretrained weights are written into its pickle.

    Default False: the weights are referenced and reloaded from their source when the model is
    loaded. They are identical for every model of a given checkpoint, so embedding them stores one
    copy many times over -- once per distinct model in a portfolio, and again in every saved
    predictor -- for hundreds of MB each. (Not once per bagged fold: models carrying pretrained
    weights set ``refit_folds``, so a bag keeps a single copy.) Referencing them is also no slower
    overall; skipping the write can more than pay for the re-read.

    Set True for a self-contained artifact that needs neither the checkpoint nor a network at
    inference. That is the right choice when the artifact will be moved to a host whose cache is
    not provisioned, and it pairs with ``fetch_pretrained_weights=False`` to guarantee no fetch
    can occur.

    Only honored by models that carry pretrained weights; ignored by every other model."""

    share_pretrained_weights: bool = field(default=True, metadata=_WRAPPER_ONLY)
    """Whether a model that declares ``shared_weights`` takes its pretrained network from the process-wide registry.

    Default True: the library's network loader runs once per process for a given checkpoint and
    device, and every model of that checkpoint (the bagged children, the refit model, later fits)
    reuses the network it built; the fitted model pickles without the weights and takes them back
    on load. Set False to give every fit its own network built by the library as if nothing were
    shared: the pickle then carries the weights as ``save_pretrained_weights`` decides, and nothing
    is memoized. ``save_pretrained_weights=True`` implies False. Only honored by models that
    declare ``shared_weights``; ignored by every other model."""

    fetch_pretrained_weights: bool | str = field(default=True, metadata=_WRAPPER_ONLY)
    """Whether pretrained weights may be fetched from a remote source when absent from the local cache.

    One of:

    * ``True`` (default): fetch whenever the weights are not cached locally.
    * ``False``: never fetch. If the weights are missing, raise instead of reaching the network.
    * ``"fit_only"``: fetch during `fit`, but never when loading a saved model. Use this to keep a
      serving host offline while still allowing a training host to populate its cache.

    ``"fit_only"`` exists because `save_pretrained_weights=False` makes a saved model depend on the
    weight source still being reachable at load time; the two options together decide whether that
    dependency is allowed to become a network call. Only honored by models that carry pretrained
    weights; ignored by every other model."""

    extra: dict[str, Any] = field(default_factory=dict, metadata=_WRAPPER_ONLY)
    """Keys of `params_aux` that are not fields above: model-private params (registered via
    the model's `_ag_params()`, e.g. TabPFN's `model_telemetry`) and any user-supplied extras."""

    @classmethod
    def base_defaults(cls) -> dict[str, Any]:
        """The `_get_default_auxiliary_params` base defaults dict (materialized fields only)."""
        return {f.name: f.default for f in dataclasses.fields(cls) if f.metadata.get("materialized", True)}

    @classmethod
    def known_keys(cls) -> set[str]:
        """All schema field names (materialized and wrapper-only), excluding the `extra` catch-all."""
        return {f.name for f in dataclasses.fields(cls) if f.name != "extra"}

    @classmethod
    def from_dict(cls, params_aux: dict[str, Any]) -> AuxiliaryParams:
        """Build the typed view from a `params_aux` dict; non-field keys land in `extra`."""
        known = cls.known_keys()
        kwargs = {k: v for k, v in params_aux.items() if k in known}
        extra = {k: v for k, v in params_aux.items() if k not in known}
        return cls(**kwargs, extra=extra)
