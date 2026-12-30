# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import ConstantBuffer, DeploymentPlatform, NetworkContext, NodeMapper, NodeTemplate, StructBuffer, \
    TransientBuffer, VariableBuffer
from deeploy.memory_hierarchy import MemoryHierarchy, MemoryLevel, MemoryPlatform, MemoryPlatformWrapper
from deeploy.stdlib.parsers import SliceParser
from deeploy.stdlib.templates import allocate_template as basic_allocate_template
from deeploy.targets.pulp.cluster.bindings import cluster_mapping
from deeploy.targets.pulp.gap9.dma.l3_dma import gap9_l3_dma_hack
from deeploy.targets.pulp.gap9.dma.mchan_dma import GAP9MchanDma
from deeploy.targets.pulp.gap9.templates import allocate_template, free_template
from deeploy.targets.pulp.pulpopen.bindings import pulp_dma_slice_bindings
from deeploy.targets.pulp.pulpopen.platform import PULPClusterEngine

gap9_dma_slice_mapper = NodeMapper(SliceParser(), pulp_dma_slice_bindings)

gap9_mapping = cluster_mapping(GAP9MchanDma(), gap9_l3_dma_hack, soc_mappers = {'Slice': [gap9_dma_slice_mapper]})


class GAP9VariableBuffer(VariableBuffer):

    init_template = allocate_template.gap9_l2_init_template
    # allocTemplate = AllocateTemplate.gap9L2AllocateTemplate
    # deallocTemplate = FreeTemplate.gap9L2LocalTemplate

    alloc_template = allocate_template.gap9_generic_allocate
    dealloc_template = free_template.gap9_generic_free

    def _buffer_representation(self):

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        return {
            "type": self._instance,
            "name": self.name,
            "size": int(np.prod(self.shape)),
            "_memoryLevel": memory_level
        }


class GAP9TransientBuffer(TransientBuffer):

    init_template = allocate_template.gap9_l2_init_template
    alloc_template = allocate_template.gap9_generic_allocate
    dealloc_template = free_template.gap9_generic_free

    # allocTemplate = AllocateTemplate.gap9L2AllocateTemplate
    # deallocTemplate = FreeTemplate.gap9L2GlobalTemplate

    def _buffer_representation(self):

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        return {"type": self._type, "name": self.name, "size": self.size, "_memoryLevel": memory_level}


class GAP9ConstantBuffer(ConstantBuffer):

    init_template = allocate_template.gap9_generic_global_init_template
    alloc_template = allocate_template.gap9_l2_global_allocate_template
    dealloc_template = free_template.gap9_l2_global_template

    def _buffer_representation(self):
        op_repr = super()._buffer_representation()

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        op_repr["_memoryLevel"] = memory_level

        return op_repr


class GAP9StructBuffer(StructBuffer):

    init_template = basic_allocate_template.reference_struct_init_template
    alloc_template = basic_allocate_template.reference_struct_allocate_template
    dealloc_template = NodeTemplate("")


_include_list = ["pmsis.h", "DeeployGAP9Math.h", "pulp_nn_kernels.h", "DeeployMchan.h"]


class GAP9ClusterEngine(PULPClusterEngine):

    def __init__(self,
                 name: str,
                 mapping = gap9_mapping,
                 init_code = "",
                 include_list = _include_list,
                 n_cores: int = 8) -> None:
        super().__init__(name, mapping, init_code, include_list, n_cores)


class GAP9Platform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = GAP9VariableBuffer,
                 constant_buffer = GAP9ConstantBuffer,
                 struct_buffer = GAP9StructBuffer,
                 transient_buffer = GAP9TransientBuffer) -> None:
        if engines is None:
            engines = [GAP9ClusterEngine("GAP9Cluster")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)


class MemoryGAP9Platform(MemoryPlatform):

    untiled_ops = ["add"]

    def __init__(self,
                 memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel,
                 engines = None,
                 variable_buffer = GAP9VariableBuffer,
                 constant_buffer = GAP9ConstantBuffer,
                 struct_buffer = GAP9StructBuffer,
                 transient_buffer = GAP9TransientBuffer) -> None:
        if engines is None:
            engines = [GAP9ClusterEngine("GAP9Cluster")]
        super().__init__(memory_hierarchy, default_target_memory_level, engines, variable_buffer, constant_buffer,
                         struct_buffer, transient_buffer)

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        if node.op in self.untiled_ops:
            return ctxt.lookup(tensor_name)._memoryLevel
        return super().get_target_memory_level(node, tensor_name, ctxt)


class MemoryGAP9PlatformWrapper(MemoryPlatformWrapper):

    untiled_ops = []

    def __init__(self, platform: GAP9Platform, memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel):
        assert isinstance(platform, GAP9Platform), \
        f"Given platform is not an instance of GAP9Platform. Platform type: {type(platform).__name__}"
        super().__init__(platform, memory_hierarchy, default_target_memory_level)

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        if node.op in self.untiled_ops:
            return ctxt.lookup(tensor_name)._memoryLevel
        return super().get_target_memory_level(node, tensor_name, ctxt)
