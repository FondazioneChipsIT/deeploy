# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""
GAP9-specific deployer that uses cl_dma.h API.

This deployer extends PULPDeployer to use GAP9-specific DMA (ClDma) via
the GAP9Bindings transformers.
"""

import numpy as np

from deeploy import ConstantBuffer, NodeTemplate, SignPropDeployer, VariableBuffer
from deeploy.targets.pulpopen.deployer import PULPDeployer

# GAP9-specific L3 RAM allocation and loading templates
_gap9_l3_alloc_template = NodeTemplate("""
${locPtr} = cl_ram_malloc(${size});
""")

_gap9_l3_init_template = NodeTemplate("""
load_file_to_ram(${locPtr}, "${extName}.hex");
""")


class GAP9Deployer(PULPDeployer):
    """
    GAP9-specific deployer using cl_dma.h API.

    This deployer uses GAP9-specific transformers that employ ClDma (cl_dma.h)
    instead of the low-level MCHAN API used by PULPDeployer.

    The key differences from PULPDeployer:
    - DMA: Uses ClDma (PMSIS cl_dma.h) instead of MchanDma (MCHAN hardware API)
    - L3 RAM: Uses GAP9 APS256XXN OctaSPI RAM accessed via pi_cl_ram_* APIs
    - File System: Uses ReadFS to load L3 data from flash
    """

    def generate_buffer_allocation_code(self) -> str:
        ret_str = SignPropDeployer.generate_buffer_allocation_code(self)

        l3_file_str = ""
        global_const_buffers = [
            buf for key, buf in self.ctxt.global_objects.items() if isinstance(buf, VariableBuffer) and buf._deploy
        ]
        non_arena_buffers = [buf for buf in global_const_buffers if buf._users != []]
        output_buff_names = [output_buffer.name for output_buffer in self.graph.outputs]

        # Find all L3 constant buffers
        l3_const_buffer = []
        for buf in non_arena_buffers:
            if hasattr(buf, "_memoryLevel") and buf._memoryLevel == "L3" and buf.name not in output_buff_names:
                l3_const_buffer.append(buf)

        # Generate allocation and loading code for each L3 buffer
        for idx, buf in enumerate(l3_const_buffer):
            loc_ptr = str(buf._instance)
            ext_name = str(idx)
            buf.extName = ext_name  # This enables hex dump generation
            size = np.prod(buf.shape) * (buf._type.referenced_type.type_width // 8)

            # Allocate L3 RAM space (for constant buffers only)
            if isinstance(buf, ConstantBuffer):
                l3_file_str += _gap9_l3_alloc_template.generate({"locPtr": loc_ptr, "extName": ext_name, "size": size})

            # Load data from ReadFS
            l3_file_str += _gap9_l3_init_template.generate({"locPtr": loc_ptr, "extName": ext_name, "size": size})

        ret_str = ret_str + l3_file_str

        return ret_str
