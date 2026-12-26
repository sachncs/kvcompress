"""Optional Triton kernels (CUDA only).

:class:`~kvfold.kernel.triton.tucker.TritonTucker` provides fused Tucker
reconstruction; it compiles lazily and reports availability via
:meth:`~kvfold.kernel.triton.tucker.TritonTucker.available`. Importing this
package never requires Triton.
"""

from kvfold.kernel.triton.tucker import TritonTucker

__all__ = ["TritonTucker"]
