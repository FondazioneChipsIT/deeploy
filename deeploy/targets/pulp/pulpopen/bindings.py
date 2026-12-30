# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.data_types import integer_data_types, pointer_class, uint8_t
from deeploy.futures import AutoFutureBinding
from deeploy.stdlib.type_checkers import SliceChecker
from deeploy.targets.pulp.cluster.bindings import cluster_transformers, memory_aware_fork_transformer
from deeploy.targets.pulp.soc.data_types import pulp_dma_future
from deeploy.targets.pulp.soc.dma.l3_dma import l3_dma_hack
from deeploy.targets.pulp.soc.dma.mchan_dma import MchanDma
from deeploy.targets.pulp.soc.templates import dma_slice_template

fork_transformer, cluster_transformer = cluster_transformers(MchanDma(), l3_dma_hack)

pulp_dma_slice_bindings = [
    AutoFutureBinding(
        SliceChecker([
            pointer_class(dtype),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t)
        ], [pulp_dma_future(underlying_type = dtype)]), dma_slice_template.reference_template,
        memory_aware_fork_transformer) for dtype in integer_data_types
]
