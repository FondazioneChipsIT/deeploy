# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import ConstantBuffer, DeploymentPlatform, NodeTemplate, SignPropDeployer, TopologyOptimizer, \
    VariableBuffer
from deeploy.data_types import Pointer
from deeploy.engines import EngineColoringDeployer
from deeploy.stdlib.passes import RemoveGlobalOutputReshapePass, ReshapeConstOptPass, TransposeConstOptPass, \
    TransposeMatmulInputsPass, TransposeMergePass, TransposeNoPermOptPass, TransposeSplitPass
from deeploy.targets.pulp.cluster.engine import PULPEngine
from deeploy.targets.pulp.cluster.topology_optimization_passes.layout_passes import PULPNCHWtoNHWCPass
from deeploy.targets.pulp.cluster.topology_optimization_passes.passes import RQAddTransposeSquashPass

_l3_alloc_template = NodeTemplate("""
${locPtr} = cl_ram_malloc(${size});
""")

_l3_init_template = NodeTemplate("""
load_file_to_ram(${locPtr}, "${extName}.hex");
""")


class PULPDeployer(SignPropDeployer, EngineColoringDeployer):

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
        engines: list[PULPEngine] = deployment_platform.engines
        passes = [
            *lowering_optimizer.passes,
            *(_pass for engine in engines for _pass in engine.optimizer_passes()),
            TransposeMatmulInputsPass(),
            PULPNCHWtoNHWCPass(engines, default_channels_first),
            TransposeSplitPass(),
            RQAddTransposeSquashPass(),
            TransposeSplitPass(),
            TransposeMergePass(),
            TransposeConstOptPass(),
            ReshapeConstOptPass(),
            TransposeNoPermOptPass(),
            RemoveGlobalOutputReshapePass(),
            *(_pass for engine in engines for _pass in engine.lowering_passes(default_channels_first)),
        ]
        lowering_optimizer = TopologyOptimizer(passes, name = lowering_optimizer.name)

        super().__init__(graph,
                         deployment_platform,
                         input_types,
                         lowering_optimizer,
                         scheduler,
                         name,
                         default_channels_first = default_channels_first,
                         deeploy_state_dir = deeploy_state_dir,
                         input_offsets = input_offsets)

    def bind(self) -> bool:
        for layer in self.layer_binding.values():
            self._select_engine(layer.node).annotate(layer.mapper.parser.op_repr)
        return super().bind()

    def generate_buffer_allocation_code(self) -> str:
        ret_str = super().generate_buffer_allocation_code()

        l3_file_str = ""
        global_const_buffers = [
            buf for key, buf in self.ctxt.global_objects.items() if isinstance(buf, VariableBuffer) and buf._deploy
        ]
        non_arena_buffers = [buf for buf in global_const_buffers if buf._users != []]
        output_buff_names = [output_buffer.name for output_buffer in self.graph.outputs]

        l3_const_buffer = []
        for buf in non_arena_buffers:
            if hasattr(buf, "_memoryLevel") and buf._memoryLevel == "L3" and not buf.name in output_buff_names:
                l3_const_buffer.append(buf)

        for idx, buf in enumerate(l3_const_buffer):

            loc_ptr = str(buf._instance)
            ext_name = str(idx)
            buf.extName = ext_name
            size = np.prod(buf.shape) * (buf._type.referenced_type.type_width // 8)

            if isinstance(buf, ConstantBuffer):
                l3_file_str += _l3_alloc_template.generate({"locPtr": loc_ptr, "extName": ext_name, "size": size})

            l3_file_str += _l3_init_template.generate({"locPtr": loc_ptr, "extName": ext_name, "size": size})

        ret_str = ret_str + l3_file_str

        return ret_str
