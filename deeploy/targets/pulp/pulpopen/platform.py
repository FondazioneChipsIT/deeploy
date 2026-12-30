# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from deeploy import DeploymentEngine, DeploymentPlatform, NetworkContext, TopologyOptimizer
from deeploy.memory_hierarchy import MemoryHierarchy, MemoryLevel, MemoryPlatform, MemoryPlatformWrapper
from deeploy.stdlib.passes import DequantPatternPass, IntegerDivRequantMergePass, MergeConstAddAndRequantPass, \
    MergeTrueIntegerDivRequantShiftPass, QuantPatternPass, RemoveEmptyConvBiasPass, RemoveOnlySingletonReduceMeanPass, \
    RQSSplitPass, SkipEmptyConcatPass, SkipUnityRequantPass, iGELURequantMergePass, iHardswishRequantMergePass
from deeploy.targets.pulp.cluster.topology_optimization_passes.passes import PULPAddRequantMergePass, \
    PULPConvRequantMergePass, PULPGEMMRequantMergePass, PULPMatMulRequantMergePass
from deeploy.targets.pulp.soc.buffers import PULPConstantBuffer, PULPStructBuffer, PULPTransientBuffer, \
    PULPVariableBuffer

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


class PULPPlatform(DeploymentPlatform):
    """Base of the platforms on the PULP SDK, with its buffers."""

    def __init__(self,
                 engines: list[DeploymentEngine],
                 variable_buffer = PULPVariableBuffer,
                 constant_buffer = PULPConstantBuffer,
                 struct_buffer = PULPStructBuffer,
                 transient_buffer = PULPTransientBuffer) -> None:
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)


class MemoryPULPPlatform(MemoryPlatform):
    """Base of the platforms on the PULP SDK, with a memory hierarchy."""

    untiled_ops = ["add"]

    def __init__(self,
                 memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel,
                 engines: list[DeploymentEngine],
                 variable_buffer = PULPVariableBuffer,
                 constant_buffer = PULPConstantBuffer,
                 struct_buffer = PULPStructBuffer,
                 transient_buffer = PULPTransientBuffer) -> None:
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
