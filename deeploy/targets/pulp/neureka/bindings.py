# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import CodeTransformation, NodeBinding, NodeMapper, NodeTemplate, ONNXLayer
from deeploy.data_types import int8_t, int32_t, pointer_class, uint8_t
from deeploy.stdlib.layers import ConvLayer
from deeploy.stdlib.type_checkers import ConvChecker
from deeploy.targets.pulp.cluster.bindings import cluster_transformers
from deeploy.targets.pulp.cluster.layers import PULPRQSConvLayer
from deeploy.targets.pulp.cluster.type_checkers import PULPConvChecker
from deeploy.targets.pulp.neureka.parsers import NeurekaDenseConv2DParser, NeurekaDWConv2DParser, \
    NeurekaPWConv2DParser, NeurekaRQSDenseConv2DParser, NeurekaRQSDWConv2DParser, NeurekaRQSPWConv2DParser
from deeploy.targets.pulp.neureka.templates.conv_template import neureka_dense_conv2d_template, \
    neureka_dw_conv2d_template, neureka_pw_conv2d_template, neureka_rqnt_dense_conv2d_template, \
    neureka_rqnt_dw_conv2d_template, neureka_rqnt_pw_conv2d_template
from deeploy.targets.pulp.neureka.tile_constraints.neureka_dense_constraint import NeurekaDenseConv2DTileConstraint, \
    NeurekaRQSDenseConv2DTileConstraint
from deeploy.targets.pulp.neureka.tile_constraints.neureka_depthwise_constraint import NeurekaDWConv2DTileConstraint, \
    NeurekaRQSDWConv2DTileConstraint
from deeploy.targets.pulp.neureka.tile_constraints.neureka_pointwise_constraint import NeurekaPWConv2DTileConstraint, \
    NeurekaRQSPWConv2DTileConstraint
from deeploy.tiling import AsyncDma, tiling_ready_node_bindings


def _rqs_conv_bindings(template: NodeTemplate, transformer: CodeTransformation) -> list[NodeBinding]:
    return [
        NodeBinding(
            PULPConvChecker([
                pointer_class(data_in_type),
                pointer_class(weight_type),
                pointer_class(int32_t),
                pointer_class(int32_t)
            ], [pointer_class(data_out_type)]), template, transformer)
        for data_in_type in [uint8_t, int8_t]
        for data_out_type in [uint8_t, int8_t]
        for weight_type in [uint8_t, int8_t]
    ]


def _conv_bindings(template: NodeTemplate, transformer: CodeTransformation) -> list[NodeBinding]:
    return [
        NodeBinding(
            ConvChecker([pointer_class(data_in_type),
                         pointer_class(weight_type),
                         pointer_class(int32_t)], [pointer_class(int32_t)]), template, transformer)
        for data_in_type in [uint8_t, int8_t]
        for weight_type in [uint8_t, int8_t]
    ]


def neureka_mapping(l2_l1_dma: AsyncDma, l3_l2_dma: AsyncDma) -> dict[str, ONNXLayer]:
    """Build the operator mapping of Neureka.

    Parameters
    ----------
    l2_l1_dma : AsyncDma
        The DMA that moves tiles between L2 and L1.
    l3_l2_dma : AsyncDma
        The DMA that moves tiles between L3 and L2.

    Returns
    -------
    dict[str, ONNXLayer]
        The layer of each supported ONNX operator.
    """
    _, transformer = cluster_transformers(l2_l1_dma, l3_l2_dma)

    rqs_mappers = [
        NodeMapper(parser(), tiling_ready_node_bindings(_rqs_conv_bindings(template, transformer), tile_constraint()))
        for parser, template, tile_constraint in [
            (NeurekaRQSPWConv2DParser, neureka_rqnt_pw_conv2d_template, NeurekaRQSPWConv2DTileConstraint),
            (NeurekaRQSDWConv2DParser, neureka_rqnt_dw_conv2d_template, NeurekaRQSDWConv2DTileConstraint),
            (NeurekaRQSDenseConv2DParser, neureka_rqnt_dense_conv2d_template, NeurekaRQSDenseConv2DTileConstraint),
        ]
    ]
    mappers = [
        NodeMapper(parser(), tiling_ready_node_bindings(_conv_bindings(template, transformer), tile_constraint()))
        for parser, template, tile_constraint in [
            (NeurekaPWConv2DParser, neureka_pw_conv2d_template, NeurekaPWConv2DTileConstraint),
            (NeurekaDWConv2DParser, neureka_dw_conv2d_template, NeurekaDWConv2DTileConstraint),
            (NeurekaDenseConv2DParser, neureka_dense_conv2d_template, NeurekaDenseConv2DTileConstraint),
        ]
    ]

    return {
        'RequantizedConv': PULPRQSConvLayer(rqs_mappers),
        'Conv': ConvLayer(mappers),
    }
