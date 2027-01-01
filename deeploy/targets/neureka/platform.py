# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import ConstantBuffer, NodeTemplate, TopologyOptimizationPass
from deeploy.stdlib.passes import RequantizedGemmToPwPass
from deeploy.targets.neureka.engine import NeurekaEngine
from deeploy.targets.neureka.templates.allocate_template import neureka_generic_global_init_template
from deeploy.targets.neureka.topology_optimization_passes.passes import ConvEngineDiscolorationPass, \
    NeurekaNCHWtoNHWCPass, NeurekaOptimizationPass
from deeploy.targets.pulpopen.platform import PULPClusterEngine, PULPPlatform, PULPStructBuffer, PULPTransientBuffer, \
    PULPVariableBuffer, pulp_layout_passes


class NeurekaConstantBuffer(ConstantBuffer):

    init_template = neureka_generic_global_init_template
    alloc_template = NodeTemplate("")
    dealloc_template = NodeTemplate("")

    def _buffer_representation(self):
        op_repr = super()._buffer_representation()
        op_repr["_memoryLevel"] = getattr(self, "_memoryLevel", None)
        return op_repr


class NeurekaPlatform(PULPPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = PULPVariableBuffer,
                 constant_buffer = NeurekaConstantBuffer,
                 struct_buffer = PULPStructBuffer,
                 transient_buffer = PULPTransientBuffer) -> None:
        if engines is None:
            engines = [NeurekaEngine("Neureka"), PULPClusterEngine("PULPCluster")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)

    def optimization_passes(self) -> list[TopologyOptimizationPass]:
        return super().optimization_passes() + [RequantizedGemmToPwPass()]

    def layout_passes(self, default_channels_first: bool) -> list[TopologyOptimizationPass]:
        return pulp_layout_passes(NeurekaNCHWtoNHWCPass(default_channels_first, self.engines[0].name)) + [
            ConvEngineDiscolorationPass(),
            NeurekaOptimizationPass(default_channels_first, "Neureka"),
        ]
