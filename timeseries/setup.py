#!/usr/bin/env python
# Thin setup.py: see common/setup.py. Supplies the dynamic version + computed deps
# (caps from _setup_utils.DEPENDENT_PACKAGES + exact `==<version>` sibling pins) and writes version.py.
###########################
# This code block is a HACK (!), but is necessary to avoid code duplication. Do NOT alter these lines.
import importlib.util
import os

from setuptools import setup

filepath = os.path.abspath(os.path.dirname(__file__))
filepath_import = os.path.join(filepath, "..", "core", "src", "autogluon", "core", "_setup_utils.py")
if not os.path.exists(filepath_import):
    filepath_import = os.path.join(filepath, "_setup_utils.py")
spec = importlib.util.spec_from_file_location("ag_min_dependencies", filepath_import)
ag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ag)
###########################

submodule = "timeseries"
version = ag.update_version(ag.load_version_file())

install_requires = [
    # version ranges added in ag.get_dependency_version_ranges()
    "joblib",
    "numpy",
    "scipy",
    "pandas",
    "torch",
    "lightning",
    "transformers[sentencepiece]",
    "accelerate",
    "huggingface_hub[torch]",  # version range defined in `core/_setup_utils.py`
    "safetensors>=0.4,<1",  # used to load the Toto 2.0 checkpoints. Major version cap
    "gluonts>=0.17.0,<0.18.0",
    "statsforecast>=1.7.0,<2.1.2",
    "mlforecast>=0.14.0,<0.15.0",  # cannot upgrade since v0.15.0 introduced a breaking change to DirectTabular
    "utilsforecast>=0.2.3,<0.2.12",  # to prevent breaking changes that propagate through mlforecast's dependency
    "coreforecast>=0.0.12,<0.0.19",  # >=0.0.17 required by statsforecast 2.1.x
    "fugue>=0.9.0",  # prevent dependency clash with omegaconf
    "tqdm",
    "orjson~=3.9",  # use faster JSON implementation in GluonTS
    "einops>=0.7,<1",  # required by Chronos-2 and Toto
    "chronos-forecasting>=3.0,<3.1",
    "peft>=0.18.1,<0.20",  # >=0.18.1 is compatible with transformers>=5.3
    "tensorboard>=2.9,<3",  # fixes https://github.com/autogluon/autogluon/issues/3612
    f"autogluon.core=={version}",
    f"autogluon.common=={version}",
    f"autogluon.features=={version}",
    f"autogluon.tabular[lightgbm,xgboost]=={version}",
]

extras_require = {
    "catboost": [
        f"autogluon.tabular[catboost]=={version}",
    ],
    "tests": [
        "pytest",
        "ruff>=0.0.285",
        "flaky>=3.7,<4",
        "pytest-timeout>=2.1,<3",
    ],
    "ray": [
        f"autogluon.core[raytune]=={version}",
    ],
    "t0": [
        # t0-gamma needs 0.6.0: older releases ignore its config.json conventions and silently degrade it.
        # Capped below the next minor release, which may change the API while tfc-t0 is pre-1.0.
        "tfc-t0[torch]>=0.6.0,<0.7",
    ],
    "chakrats": [
        # ChakraTS-OS-10M. Capped below 0.3: yhatmodels keeps its forecasting API unchanged through 0.2.x.
        "yhatmodels>=0.1.4,<0.3",
    ],
}

# ChakraTS-OS-10M's weights are non-commercial: installed for the tests only, not with `all`
extras_require["all"] = extras_require["ray"] + extras_require["t0"] + extras_require["catboost"]
extras_require["tests"] += extras_require["chakrats"]

install_requires = ag.get_dependency_version_ranges(install_requires)

if __name__ == "__main__":
    ag.create_version_file(version=version, submodule=submodule)
    setup(
        version=version,
        long_description=ag.load_readme(),
        long_description_content_type="text/markdown",
        classifiers=ag.get_classifiers(),
        install_requires=install_requires,
        extras_require=extras_require,
    )
