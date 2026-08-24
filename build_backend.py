"""Wheel-only PEP 517 backend for the PyPI binary distribution.

The project keeps its native source build for maintainers and C++ consumers,
but PyPI releases intentionally contain only precompiled wheels.  Refusing to
create an sdist prevents pip from falling back to a local CMake/native build on
an unsupported Python or platform.
"""

from scikit_build_core import build as _backend

build_wheel = _backend.build_wheel
build_editable = _backend.build_editable
prepare_metadata_for_build_wheel = _backend.prepare_metadata_for_build_wheel
get_requires_for_build_wheel = _backend.get_requires_for_build_wheel
get_requires_for_build_editable = _backend.get_requires_for_build_editable


def build_sdist(*_args, **_kwargs):
    raise RuntimeError(
        "fastsim-navigation is distributed as a Python 3.12 binary wheel only; "
        "source distributions are intentionally disabled"
    )


def get_requires_for_build_sdist(*_args, **_kwargs):
    return []
