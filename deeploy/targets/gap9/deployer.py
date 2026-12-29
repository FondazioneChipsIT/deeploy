# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""
GAP9-specific deployer that uses cl_dma.h API.

This deployer extends PULPDeployer to use GAP9-specific DMA (ClDma) via
the GAP9Bindings transformers.
"""

from collections.abc import Callable

import onnx_graphsurgeon as gs

from deeploy import DeploymentPlatform, TopologyOptimizer
from deeploy.data_types import Pointer
from deeploy.targets.gap9.bindings import gap9_cluster_transformer, gap9_simple_transformer, gap9_transformer
from deeploy.targets.pulpopen.deployer import PULPDeployer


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

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable = lambda x: x,
                 name: str = 'DeeployNetwork',
                 default_channels_first = False,
                 deeploy_state_dir: str = "DeeployStateDir",
                 input_offsets = {}):
        super().__init__(graph,
                         deployment_platform,
                         input_types,
                         lowering_optimizer,
                         scheduler,
                         name,
                         default_channels_first = default_channels_first,
                         deeploy_state_dir = deeploy_state_dir,
                         input_offsets = input_offsets)

        # Override transformers to use GAP9-specific ones with ClDma
        self.transformer = gap9_transformer
        self.cluster_transformer = gap9_cluster_transformer
        self.simple_transformer = gap9_simple_transformer
