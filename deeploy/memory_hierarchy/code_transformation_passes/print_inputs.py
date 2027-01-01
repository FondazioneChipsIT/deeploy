# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import re

from deeploy.codegen.print_inputs import PrintConstantGeneration, PrintInputGeneration, PrintOutputGeneration
from deeploy.ir.context import NetworkContext


class _MemoryAwareGeneration():
    """
    Base class for memory-aware debug printing transformations.

    This class provides memory hierarchy filtering functionality for debug
    printing transformations. It allows selective printing of tensors based
    on their memory level assignments, enabling focused debugging of specific
    memory regions in multi-level memory architectures.

    Parameters
    ----------
    memory_hierarchy_regex : str, optional
        A regular expression pattern to match against buffer memory levels.
        If None, only buffers without memory level annotations are included.

    Attributes
    ----------
    regex : re.Pattern or None
        Compiled regular expression for memory level matching, or None if
        no filtering is applied.

    Notes
    -----
    This class is designed to be used as a mixin with specific printing
    transformation classes. Its `_get_rep_dict` skips the buffers whose
    memory level does not match, then defers to the printing class.

    The regex-based filtering enables fine-grained control over which
    memory levels are included in debug output, which is crucial for
    debugging complex memory hierarchies in embedded neural network
    deployments.
    """

    def __init__(self, memory_hierarchy_regex: str | None = None):
        """
        Initialize the MemoryAwareGeneration base class.

        Parameters
        ----------
        memory_hierarchy_regex : str, optional
            A regular expression pattern to match against buffer memory levels.
            If None, only buffers without memory level annotations are included.
        """
        super().__init__()
        if memory_hierarchy_regex is not None:
            self.regex = re.compile(memory_hierarchy_regex)
        else:
            self.regex = None

    def _matches_regex(self, ctxt: NetworkContext, key: str) -> bool:
        """
        Check if a buffer matches the memory hierarchy regex pattern.

        Determines whether a buffer should be included in debug output based
        on its memory level assignment and the configured regex pattern.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context containing buffer information.
        key : str
            The buffer reference key to check.

        Returns
        -------
        bool
            True if the buffer matches the criteria and should be included
            in debug output, False otherwise.

        Notes
        -----
        Matching logic:
        - If no regex is configured: matches buffers without memory level
        - If regex is configured: matches buffers whose memory level
          matches the regex pattern
        - Buffers without memory level annotations don't match when
          a regex is configured
        """
        _buffer = ctxt.lookup(key)

        if self.regex is None:
            return not hasattr(_buffer, "_memoryLevel")

        if not hasattr(_buffer, "_memoryLevel"):
            return False

        ret = self.regex.findall(ctxt.lookup(key)._memoryLevel)
        return ret != []

    def _get_rep_dict(self, ctxt: NetworkContext, ref: str, name: str):
        """Skip the buffers whose memory level does not match

        Returns
        -------
        dict or None
            None if the buffer does not match, otherwise the
            representation dictionary of the printing pass

        """
        if not self._matches_regex(ctxt, ref):
            return None
        return super()._get_rep_dict(ctxt, ref, name)


class MemoryAwarePrintInputGeneration(_MemoryAwareGeneration, PrintInputGeneration):
    """
    Memory-aware input tensor debug printing transformation.

    This class combines MemoryAwareGeneration and PrintInputGeneration to
    provide selective debug printing of input tensors based on their memory
    level assignments. It's particularly useful for debugging multi-level
    memory architectures where you want to focus on specific memory regions.

    The class inherits filtering capabilities from MemoryAwareGeneration and
    input printing logic from PrintInputGeneration, applying memory-based
    filtering before generating debug print statements.

    Notes
    -----
    This transformation is especially valuable in embedded neural network
    deployments with complex memory hierarchies (e.g., L1/L2/L3 cache levels,
    scratchpad memories, external DRAM) where debugging specific memory
    regions is crucial for performance optimization and correctness verification.
    """


class MemoryAwarePrintOutputGeneration(_MemoryAwareGeneration, PrintOutputGeneration):
    """
    Memory-aware output tensor debug printing transformation.

    This class combines MemoryAwareGeneration and PrintOutputGeneration to
    provide selective debug printing of output tensors based on their memory
    level assignments. It enables focused debugging of output data in specific
    memory regions within multi-level memory architectures.

    The class inherits filtering capabilities from MemoryAwareGeneration and
    output printing logic from PrintOutputGeneration, applying memory-based
    filtering before generating debug print statements for output tensors.

    Notes
    -----
    This transformation is particularly valuable for verifying that output
    data is correctly written to the intended memory levels in complex
    memory hierarchies, and for debugging memory management issues in
    embedded neural network deployments.
    """


class MemoryAwarePrintConstantGeneration(_MemoryAwareGeneration, PrintConstantGeneration):
    """
    Memory-aware constant tensor debug printing transformation.

    This class combines MemoryAwareGeneration and PrintConstantGeneration to
    provide selective debug printing of constant tensors based on their memory
    level assignments. It enables focused debugging of constant data (weights,
    biases, parameters) in specific memory regions within multi-level memory
    architectures.

    The class inherits filtering capabilities from MemoryAwareGeneration and
    constant printing logic from PrintConstantGeneration, applying memory-based
    filtering before generating debug print statements for constant tensors.

    Notes
    -----
    This transformation is particularly valuable for:
    - Verifying parameter placement in specific memory levels
    - Debugging weight loading and quantization in embedded deployments
    - Analyzing memory usage patterns for constant data
    - Troubleshooting parameter access issues in complex memory hierarchies

    It's especially useful in scenarios where different constant tensors
    are placed in different memory levels for performance optimization.
    """
