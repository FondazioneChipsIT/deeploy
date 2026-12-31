# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from deeploy import ONNXLayer, OperatorRepresentation, TopologyOptimizationPass
from deeploy.memory_hierarchy import MemoryLevel
from deeploy.passes import SequentialPass
from deeploy.stdlib.passes import RequantizedGemmToPwPass
from deeploy.targets.pulp.cluster.engine import PULPEngine
from deeploy.targets.pulp.neureka.hardware import NeurekaSoC, NeurekaVersion
from deeploy.targets.pulp.neureka.optimization_passes.memory_level_annotation_passes import \
    AnnotateNeurekaWeightMemoryLevel
from deeploy.targets.pulp.neureka.topology_optimization_passes.passes import ConvEngineDiscolorationPass, \
    NeurekaOptimizationPass


class NeurekaEngine(PULPEngine):
    """The Neureka accelerator, which runs convolutions."""

    def __init__(self,
                 name: str,
                 mapping: dict[str, ONNXLayer],
                 version: NeurekaVersion,
                 soc: NeurekaSoC,
                 enable_strides: bool = False,
                 use_weight_memory: bool = False) -> None:
        """Build the Neureka engine of a platform.

        Parameters
        ----------
        name : str
            Name of the engine, unique per platform.
        mapping : dict[str, ONNXLayer]
            Operator mapping, built for the platform's DMAs.
        version : NeurekaVersion
            Hardware parameters of the Neureka version.
        soc : NeurekaSoC
            Neureka's integration in the platform's SoC.
        enable_strides : bool
            Whether Neureka runs convolutions with strides other
            than 1.
        use_weight_memory : bool
            Whether the weights that fit go in the SoC's weight
            memory. Otherwise they stay with the other constants.
        """
        include_list = [
            "pulp_nnx_neureka.h", "pulp_nnx_util.h", soc.header, "neureka.h", "neureka_task.h", "neureka_gvsoc.h"
        ]
        super().__init__(name, mapping, soc.init_code, include_list)
        self.version = version
        self.soc = soc
        self.enable_strides = enable_strides
        self.use_weight_memory = use_weight_memory
        self.weight_memory = MemoryLevel(soc.weight_memory_level, [], soc.weight_memory_size)

    def memory_levels(self) -> list[MemoryLevel]:
        """Return the memory levels the engine adds to the hierarchy.

        Returns
        -------
        list[MemoryLevel]
            The weight memory if used, else nothing.
        """
        return [self.weight_memory] if self.use_weight_memory else []

    def memory_level_annotation_passes(self) -> list[SequentialPass]:
        """Return the passes that place weights in the weight memory.

        Returns
        -------
        list[SequentialPass]
            The weight memory annotation if the weight memory is
            used, else nothing.
        """
        if not self.use_weight_memory:
            return []
        return [AnnotateNeurekaWeightMemoryLevel(self.name, self.weight_memory)]

    def optimizer_passes(self) -> list[TopologyOptimizationPass]:
        return [RequantizedGemmToPwPass()]

    def lowering_passes(self, default_channels_first: bool) -> list[TopologyOptimizationPass]:
        return [
            ConvEngineDiscolorationPass(),
            NeurekaOptimizationPass(default_channels_first, self.name, self.version),
        ]

    def annotate(self, op_repr: OperatorRepresentation) -> None:
        op_repr["neureka_version"] = self.version
        op_repr["neureka_device"] = self.soc.device
        op_repr["neureka_weight_memory"] = self.weight_memory.name if self.use_weight_memory else None
        op_repr["neureka_weight_memory_base"] = self.soc.weight_memory_base

    @staticmethod
    def _is_supported_conv_node(node: gs.Node) -> bool:
        # Common N-EUREKA preconditions for all convolution flavors. Keep this
        # structural: engine coloring runs before Deeploy has reliable type info.
        return node.op in ["Conv", "RequantizedConv"] and \
            len(node.inputs) > 1 and \
            isinstance(node.inputs[1], gs.Constant) and \
            node.attrs.get('dilations') == [1, 1]

    def _has_supported_strides(self, node: gs.Node) -> bool:
        # Strided convolutions are opt-in because not every N-EUREKA setup enables
        # them, while unit strides are always supported.
        return node.attrs.get('strides') == [1, 1] or self.enable_strides

    def is_dense_conv(self, node) -> bool:
        return self._is_supported_conv_node(node) and \
            node.attrs.get('kernel_shape') == [3, 3] and \
            node.attrs.get('group', 1) == 1 and \
            self._has_supported_strides(node)

    def is_pw_conv(self, node) -> bool:
        return self._is_supported_conv_node(node) and \
            node.attrs.get('kernel_shape') == [1, 1] and \
            self._has_supported_strides(node)

    def is_dw_conv(self, node) -> bool:
        return self._is_supported_conv_node(node) and \
            node.attrs.get('kernel_shape') == [3, 3] and \
            node.attrs.get('group', 1) != 1 and \
            self._has_supported_strides(node)

    def can_execute(self, node: gs.Node) -> bool:
        return self.is_pw_conv(node) or self.is_dw_conv(node) or self.is_dense_conv(node)
