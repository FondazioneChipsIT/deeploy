# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from types import MappingProxyType

import onnx_graphsurgeon as gs

from deeploy.data_types.abstract import Pointer
from deeploy.ir.context import NO_VERBOSITY, CodeGenVerbosity, ConstantBuffer, NetworkContext, Schedule
from deeploy.ir.deployment import DeploymentPlatform, NetworkDeployer
from deeploy.ir.optimizers import NetworkOptimizationPass, NetworkOptimizer, TopologyOptimizer
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.memory_hierarchy.optimization_passes.memory_level_annotation_passes import AnnotateDefaultMemoryLevel
from deeploy.network_deployers.network_deployer_wrapper import NetworkDeployerWrapper


class TargetMemoryLevelMapping:

    def __init__(self, graph: gs.Graph, platform: DeploymentPlatform, ctxt: NetworkContext) -> None:
        mapping: dict[tuple[str, str], str] = {}
        for node in graph.nodes:
            for tensor in node.inputs + node.outputs:
                mapping[node.name, tensor.name] = platform.get_target_memory_level(node, tensor.name, ctxt)
        self._mapping = MappingProxyType(mapping)

    def lookup(self, node_name: str, tensor_name: str) -> str:
        return self._mapping[node_name, tensor_name]


class MemorySummaryMixin:

    def _print_memory_summary(self):
        log.info("")
        log.info("Memory Usage Report:")
        log.info(f"  {'Level':<14} {'Capacity (bytes)':>10} {'Total':>10} (    Static + Dynamic   ) (Usage )")
        log.info("  " + "-" * 78)

        for level, dynamic_size in self.worst_case_buffer_size.items():
            static_size = 0
            for _buffer in self.ctxt.global_objects.values():
                # We do not count structs for now, since they are not properly modeled
                if isinstance(_buffer, ConstantBuffer) and getattr(_buffer, "_deploy", False):
                    if (hasattr(_buffer, "_memoryLevel") and _buffer._memoryLevel == level) or level in ("None", None):
                        static_size += _buffer.size_in_bytes

            total = static_size + dynamic_size
            mem_levels = self.platform.memory_hierarchy.memory_levels
            mem_level = mem_levels.get(level, None)
            if mem_level is None or getattr(mem_level, "size", None) is None:
                log.info(f"  {str(level):<20} {'N/A':>10} {total:10,d} "
                         f"({static_size:10,d} + {dynamic_size:10,d}) "
                         f"({'N/A':>5})")
            else:
                capacity = mem_level.size
                log.info(f"  {str(level):<20} {capacity:10,} {total:10,d} "
                         f"({static_size:10,d} + {dynamic_size:10,d}) "
                         f"({total / capacity * 100:5.1f}%)")


class MemoryLevelAwareDeployer(NetworkDeployer, MemorySummaryMixin):

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable[[gs.Graph], Schedule] = lambda graph: list(graph.nodes),
                 name: str = 'DeeployNetwork',
                 default_channels_first: bool = True,
                 deeploy_state_dir: str = "DeeployState",
                 input_offsets: dict[str, int] | None = None,
                 memory_level_annotation_passes: list[NetworkOptimizationPass] | None = None):
        super().__init__(graph, deployment_platform, input_types, lowering_optimizer, scheduler, name,
                         default_channels_first, deeploy_state_dir, input_offsets)
        if not memory_level_annotation_passes:
            memory_level_annotation_passes = [AnnotateDefaultMemoryLevel(self.platform.memory_hierarchy)]
        self.memory_level_annotation_optimizer = NetworkOptimizer(memory_level_annotation_passes)

    def get_target_memory_level_mapping(self) -> TargetMemoryLevelMapping:
        assert self.platform.memory_hierarchy is not None, "Platform should have a memory hierarchy!"
        return TargetMemoryLevelMapping(self.graph, self.platform, self.ctxt)

    def bind(self):
        log.info("- Perform Memory Level Annotation")
        # LMACAN: Annotate before bind because during binding (specifically alignToContext) templates
        #         may expect the memoryLevel annotation already.
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)

        ret = super().bind()
        if not ret:
            return False

        # SCHEREMO: There might be hoisting; reassign memoryLevel preferences
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)

        return ret

    def code_transform(self, verbose: CodeGenVerbosity = NO_VERBOSITY):
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)
        super().code_transform(verbose)


class MemoryDeployerWrapper(NetworkDeployerWrapper, MemorySummaryMixin):

    def __init__(self,
                 deployer: NetworkDeployer,
                 memory_level_annotation_passes: list[NetworkOptimizationPass] | None = None):
        super().__init__(deployer)
        assert deployer.platform.memory_hierarchy is not None, "Platform should have a memory hierarchy!"
        if not memory_level_annotation_passes:
            memory_level_annotation_passes = [AnnotateDefaultMemoryLevel(self.platform.memory_hierarchy)]
        self.memory_level_annotation_optimizer = NetworkOptimizer(memory_level_annotation_passes)

    def get_target_memory_level_mapping(self) -> TargetMemoryLevelMapping:
        assert self.platform.memory_hierarchy is not None, "Platform should have a memory hierarchy!"
        return TargetMemoryLevelMapping(self.graph, self.platform, self.ctxt)

    def bind(self):
        log.info("- Perform Memory Level Annotation")
        # LMACAN: Annotate before bind because during binding (specifically alignToContext) templates
        #         may expect the memoryLevel annotation already.
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)

        ret = super().bind()
        if not ret:
            return False

        # SCHEREMO: There might be hoisting; reassign memoryLevel preferences
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)

        return ret

    def code_transform(self, verbose: CodeGenVerbosity = NO_VERBOSITY):
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)
        super().code_transform(verbose)
