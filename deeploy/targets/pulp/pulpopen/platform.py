# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from deeploy import DeploymentEngine, DeploymentPlatform, NetworkContext, NodeMapper, TopologyOptimizer
from deeploy.memory_hierarchy import MemoryHierarchy, MemoryLevel, MemoryPlatform, MemoryPlatformWrapper
from deeploy.stdlib.parsers import SliceParser
from deeploy.stdlib.passes import DequantPatternPass, IntegerDivRequantMergePass, MergeConstAddAndRequantPass, \
    MergeTrueIntegerDivRequantShiftPass, QuantPatternPass, RemoveEmptyConvBiasPass, RemoveOnlySingletonReduceMeanPass, \
    RQSSplitPass, SkipEmptyConcatPass, SkipUnityRequantPass, iGELURequantMergePass, iHardswishRequantMergePass
from deeploy.targets.pulp.cluster.bindings import cluster_mapping
from deeploy.targets.pulp.cluster.topology_optimization_passes.passes import PULPAddRequantMergePass, \
    PULPConvRequantMergePass, PULPGEMMRequantMergePass, PULPMatMulRequantMergePass
from deeploy.targets.pulp.pulpopen.bindings import pulp_dma_slice_bindings
from deeploy.targets.pulp.soc.buffers import PULPConstantBuffer, PULPStructBuffer, PULPTransientBuffer, \
    PULPVariableBuffer
from deeploy.targets.pulp.soc.dma.l3_dma import l3_dma_hack
from deeploy.targets.pulp.soc.dma.mchan_dma import MchanDma

dma_slice_mapper = NodeMapper(SliceParser(), pulp_dma_slice_bindings)

pulp_mapping = cluster_mapping(MchanDma(), l3_dma_hack, soc_mappers = {'Slice': [dma_slice_mapper]})

pulp_optimizer = TopologyOptimizer([
    QuantPatternPass(),
    DequantPatternPass(),
    SkipEmptyConcatPass(),
    SkipUnityRequantPass(previous_op_regex = "Concat", num_inputs = 2),
    SkipUnityRequantPass(previous_op_regex = "Reshape|Transpose", num_inputs = 1),
    SkipUnityRequantPass(previous_op_regex = "Reshape|Transpose", num_inputs = 1),
    RQSSplitPass(),
    MergeTrueIntegerDivRequantShiftPass(),
    IntegerDivRequantMergePass(),
    iGELURequantMergePass(),
    iHardswishRequantMergePass(),
    PULPConvRequantMergePass(),
    MergeConstAddAndRequantPass(),
    PULPGEMMRequantMergePass(),
    PULPMatMulRequantMergePass(),
    PULPAddRequantMergePass(),
    RemoveEmptyConvBiasPass(),
    RemoveOnlySingletonReduceMeanPass(),
],
                                   name = "PULPOptimizer")

# SCHEREMO: stdint is included before pulp_nn_kernels.h because it is supposed to be included in there, but isn't...
_include_list = [
    "pmsis.h", "stdint.h", "pulp_nn_kernels.h", "DeeployPULPMath.h", "mchan_siracusa.h", "dory_mem.h", "bsp/ram.h",
    "perf_utils.h"
]


class PULPClusterEngine(DeploymentEngine):

    def __init__(self,
                 name: str,
                 mapping = pulp_mapping,
                 init_code = "",
                 include_list = _include_list,
                 n_cores: int = 8) -> None:
        super().__init__(name, mapping, init_code, include_list)
        self.n_cores = n_cores


class PULPPlatform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = PULPVariableBuffer,
                 constant_buffer = PULPConstantBuffer,
                 struct_buffer = PULPStructBuffer,
                 transient_buffer = PULPTransientBuffer) -> None:
        if engines is None:
            engines = [PULPClusterEngine("PULPCluster")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)


class MemoryPULPPlatform(MemoryPlatform):

    untiled_ops = ["add"]

    def __init__(self,
                 memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel,
                 engines = None,
                 variable_buffer = PULPVariableBuffer,
                 constant_buffer = PULPConstantBuffer,
                 struct_buffer = PULPStructBuffer,
                 transient_buffer = PULPTransientBuffer) -> None:
        if engines is None:
            engines = [PULPClusterEngine("PULPCluster")]
        super().__init__(memory_hierarchy, default_target_memory_level, engines, variable_buffer, constant_buffer,
                         struct_buffer, transient_buffer)

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        if node.op in self.untiled_ops:
            return ctxt.lookup(tensor_name)._memoryLevel
        return super().get_target_memory_level(node, tensor_name, ctxt)


class MemoryPULPPlatformWrapper(MemoryPlatformWrapper):

    untiled_ops = ["add"]

    def __init__(self, platform: PULPPlatform, memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel):
        assert isinstance(platform, PULPPlatform), \
        f"Given platform is not an instance of PULPPlatform. Platform type: {type(platform).__name__}"
        super().__init__(platform, memory_hierarchy, default_target_memory_level)

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        if node.op in self.untiled_ops:
            return ctxt.lookup(tensor_name)._memoryLevel
        return super().get_target_memory_level(node, tensor_name, ctxt)
