"""Optional native CUDA planner, built with FASTSIM_SE2_BUILD_CUDA=ON.

The package's core bindings are initialized before this module. Missing CUDA
builds and unavailable devices fail explicitly; there is no CPU substitution.
"""

from ._se2_cuda import (
    CudaSeedConfig,
    CudaSeedDiagnostics,
    CudaSeedPlanner,
    CudaSeedResult,
)

__all__ = ["CudaSeedConfig", "CudaSeedDiagnostics", "CudaSeedPlanner", "CudaSeedResult"]
