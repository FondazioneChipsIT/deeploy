# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NodeBinding
from deeploy.data_types import float32_t, float_data_types, int8_t, int32_t, integer_data_types, pointer_class, \
    signed_integer_data_types, uint8_t
from deeploy.futures import AutoFutureBinding
from deeploy.stdlib.templates import dequant_template, quant_template
from deeploy.stdlib.type_checkers import DequantChecker, QuantChecker, ReduceMeanChecker, SliceChecker
from deeploy.targets.pulp.cluster.bindings import cluster_transformers, memory_aware_fork_transformer
from deeploy.targets.pulp.cluster.templates import conv_template, float_reduce_mean_template, reduce_mean_template, \
    slice_template
from deeploy.targets.pulp.cluster.type_checkers import PULPConvChecker
from deeploy.targets.pulp.soc.data_types import pulp_dma_future
from deeploy.targets.pulp.soc.dma.l3_dma import l3_dma_hack
from deeploy.targets.pulp.soc.dma.mchan_dma import MchanDma
from deeploy.targets.pulp.soc.templates import dma_slice_template

fork_transformer, cluster_transformer = cluster_transformers(MchanDma(), l3_dma_hack)

pulp_dma_slice_bindings = [
    AutoFutureBinding(
        SliceChecker([
            pointer_class(type),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t)
        ], [pulp_dma_future(underlying_type = type)]), dma_slice_template.reference_template,
        memory_aware_fork_transformer) for type in integer_data_types
]

pulp_slice_bindings = [
    NodeBinding(
        SliceChecker(
            [
                pointer_class(float_type),  # data_in
                pointer_class(int_type),  # starts
                pointer_class(int_type),  # ends
                pointer_class(int_type),  # axes
                pointer_class(int_type)  # steps
            ],
            [pointer_class(float_type)]),
        slice_template.reference_template,
        fork_transformer) for float_type in float_data_types for int_type in integer_data_types
]

pulp_rqs_conv1d_bindings = [
    NodeBinding(
        PULPConvChecker([pointer_class(_type),
                         pointer_class(int8_t),
                         pointer_class(int32_t),
                         pointer_class(int32_t)], [pointer_class(_type)]),
        conv_template.pulp_conv1d_8_template,
        fork_transformer,
    ) for _type in (int8_t, uint8_t)
]

pulp_dw_conv1d_binding = NodeBinding(
    PULPConvChecker([pointer_class(int8_t),
                     pointer_class(int8_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t)], [pointer_class(int8_t)]), conv_template.pulp_dw_conv1d_8_template,
    fork_transformer)

pulp_reduce_mean_bindings = [
    NodeBinding(ReduceMeanChecker([pointer_class(type)], [pointer_class(type)]),
                reduce_mean_template.reference_template, cluster_transformer) for type in integer_data_types
] + [
    NodeBinding(
        ReduceMeanChecker([pointer_class(float_type), pointer_class(integer_type)], [pointer_class(float_type)]),
        float_reduce_mean_template.reference_template, fork_transformer)
    for integer_type in signed_integer_data_types
    for float_type in float_data_types
]

basic_quant_bindings = [
    NodeBinding(QuantChecker([pointer_class(float32_t)], [pointer_class(int8_t)]), quant_template.reference_template,
                fork_transformer),
]

basic_dequant_bindings = [
    NodeBinding(DequantChecker([pointer_class(int8_t)], [pointer_class(float32_t)]),
                dequant_template.reference_template, fork_transformer),
] + [
    NodeBinding(DequantChecker([pointer_class(int32_t)], [pointer_class(float32_t)]),
                dequant_template.reference_template, fork_transformer),
]
