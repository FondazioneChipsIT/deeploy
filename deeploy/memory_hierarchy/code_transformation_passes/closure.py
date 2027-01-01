# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.codegen.closure import ClosureGeneration, _closure_call_template
from deeploy.ir.context import NetworkContext, NodeTemplate


class MemoryAwareClosureGeneration(ClosureGeneration):
    """
    Memory-aware closure generation for multi-level memory hierarchies.

    This class extends ClosureGeneration to handle memory-aware closure
    generation where only certain memory levels are included in the closure
    arguments. It filters buffers based on their memory level, including
    only those that belong to specific memory regions in the hierarchy.

    Notes
    -----
    This class is useful for multi-level memory systems where different
    memory levels have different access patterns and only certain levels
    should be passed as closure arguments. Buffers are included if they:
    - Have no memory level annotation
    - Belong to the start region
    - Do not belong to the end region (are in higher levels)
    """

    def __init__(self,
                 closure_call_template: NodeTemplate = _closure_call_template,
                 closure_suffix = "_closure",
                 writeback: bool = True,
                 generate_struct: bool = True,
                 start_region: str = "L2",
                 end_region: str = "L1"):
        """
        Initialize the MemoryAwareClosureGeneration transformation pass.

        Parameters
        ----------
        closure_call_template : NodeTemplate, optional
            Template for generating closure function calls. Default is the
            global _closureCallTemplate.
        closure_suffix : str, optional
            Suffix to append to closure function names. Default is "_closure".
        writeback : bool, optional
            Whether to generate writeback code for closure arguments.
            Default is True.
        generate_struct : bool, optional
            Whether to generate argument structure definitions. Default is True.
        start_region : str, optional
            The starting memory region to include in closures. Default is "L2".
        end_region : str, optional
            The ending memory region to include in closures. Default is "L1".
        """
        super().__init__(closure_call_template, closure_suffix, writeback, generate_struct)
        self.start_region = start_region
        self.end_region = end_region

    def _is_closure_argument(self, ctxt: NetworkContext, name: str) -> bool:
        """Return whether the closure takes this buffer as argument

        Parameters
        ----------
        ctxt : NetworkContext
            The network context containing buffer information.
        name : str
            Name of a buffer that the execution block references.

        Returns
        -------
        bool
            Whether the buffer passes the memory-level filter

        Notes
        -----
        The filter keeps:
        - buffers with no memory level annotation
        - buffers from the start region
        - buffers not from the end region (higher memory levels)

        The filtering logic ensures that only relevant buffers are passed
        as closure arguments, reducing memory transfer overhead in
        multi-level memory hierarchies.
        """
        buf = ctxt.lookup(name)
        if not hasattr(buf, "_memoryLevel") or buf._memoryLevel is None:
            return True
        return buf._memoryLevel == self.start_region or buf._memoryLevel != self.end_region
