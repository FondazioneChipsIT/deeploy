# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
import itertools
from functools import partial

from deeploy import CodeTransformation, NodeBinding, NodeMapper, NodeTemplate, ONNXLayer
from deeploy.codegen import ArgumentStructGeneration, ClosureGeneration, MemoryManagementGeneration, \
    MemoryPassthroughGeneration
from deeploy.data_types import float32_t, float_data_types, int8_t, int32_t, int64_t, integer_data_types, \
    pointer_class, signed_integer_data_types, uint8_t
from deeploy.futures import FutureGeneration
from deeploy.memory_hierarchy import MemoryAwareClosureGeneration
from deeploy.stdlib.bindings import basic_gemm_bindings, basic_rq_integer_div_binding
from deeploy.stdlib.layers import AddLayer, BatchNormalizationLayer, ConcatLayer, ConvLayer, ConvTransposeLayer, \
    GatherLayer, GELUGradLayer, GELULayer, GEMMLayer, LayerNormGradLayer, LayerNormLayer, MatMulLayer, MaxPoolLayer, \
    MulLayer, PadLayer, QuantLayer, ReduceLogSumExpLayer, ReduceMeanLayer, ReduceSumLayer, ReluLayer, \
    RequantShiftLayer, ReshapeLayer, RQIntegerDivLayer, RQSiGELULayer, RQSiHardswishLayer, SGDLayer, SliceLayer, \
    SoftmaxCrossEntropyLossGradLayer, SoftmaxCrossEntropyLossLayer, SoftmaxGradLayer, SoftmaxLayer, TransposeLayer, \
    iHardswishLayer, iRMSNormLayer
from deeploy.stdlib.parsers import AddParser, BatchNormParser, ConcatParser, DequantParser, FlattenParser, \
    GatherParser, GELUGradParser, GELUParser, GEMMParser, LayerNormGradParser, LayerNormParser, MatMulParser, \
    MaxPool1DParser, MaxPool2DParser, MulParser, Pad1DParser, Pad2DParser, QuantParser, ReduceLogSumExpParser, \
    ReduceSumParser, ReluParser, RequantShiftParser, ReshapeParser, RQAddParser, RQIntegerDivParser, RQSiGELUParser, \
    RQSiHardswishParser, SGDParser, SliceParser, SoftmaxCrossEntropyLossGradParser, SoftmaxCrossEntropyLossParser, \
    SoftmaxGradParser, SoftmaxParser, TransposeParser, UniformRequantShiftParser, UnsqueezeParser, iHardswishParser, \
    iRMSNormParser, iSoftmaxParser
from deeploy.stdlib.templates import add_template, batch_normalization_template, concat_template, dequant_template, \
    float_pad_template, float_reduce_log_sum_exp_template, float_reduce_sum_template, gather_template, \
    i_hardswish_template, pad_template, quant_template, reshape_template, rqs_i_gelu_template
from deeploy.stdlib.tile_constraints import AddTileConstraint, ConcatTileConstraint, GatherTileConstraint, \
    MatMulTileConstraint, MulTileConstraint, NOPTileConstraint, TransposeTileConstraint, UnaryTileConstraint, \
    iRMSNormTileConstraint
from deeploy.stdlib.type_checkers import AddChecker, BatchNormChecker, ConcatChecker, ConvChecker, DequantChecker, \
    GatherChecker, GELUChecker, GEMMChecker, HardswishChecker, LayerNormChecker, MatMulChecker, MulChecker, \
    PadChecker, QuantChecker, ReduceLogSumExpChecker, ReduceMeanChecker, ReluChecker, ReshapeChecker, RQAddChecker, \
    RQHardswishChecker, SGDChecker, SliceChecker, SoftmaxChecker, SoftmaxCrossEntropyLossChecker, TransposeChecker
from deeploy.targets.pulp.cluster.code_transformation_passes.pulp_cluster_synch import PULPSynchCoresPass
from deeploy.targets.pulp.cluster.code_transformation_passes.pulp_cluster_tiling import PULPClusterTiling
from deeploy.targets.pulp.cluster.code_transformation_passes.pulp_microbenchmark import PULPMicrobenchmark
from deeploy.targets.pulp.cluster.code_transformation_passes.pulp_profile_untiled import PULPProfileUntiled
from deeploy.targets.pulp.cluster.layers import PULPRQSConvLayer, PULPRQSGEMMLayer
from deeploy.targets.pulp.cluster.parsers import PULPConv1DParser, PULPConv2DParser, PULPConvTranspose2DParser, \
    PULPDWConv1DParser, PULPDWConv2DParser, PULPFPConv2DParser, PULPFPDWConv2DParser, PULPGEMMParser, \
    PULPMatrixVecParser, PULPPWConv2DParser, PULPReduceMeanParser, PULPStemConv2DParser, PULPTallGEMMParser
from deeploy.targets.pulp.cluster.templates import conv_template, conv_transpose_template, float_add_template, \
    float_conv_template, float_gelu_template, float_gemm_template, float_layernorm_template, float_mat_mul_template, \
    float_max_pool_template, float_mul_template, float_reduce_mean_template, float_relu_template, \
    float_softmax_template, gemm_template, i_rms_norm_template, i_softmax_template, matrix_vector_template, \
    max_pool_template, mul_template, pad2d_template, reduce_mean_template, requant_shift_template, rq_add_template, \
    rqs_i_hardswish_template, sgd_template, slice_template, softmax_cross_entropy_loss_template, tall_gemm_template, \
    transpose_template, uniform_requant_shift_template
from deeploy.targets.pulp.cluster.tile_constraints.conv_tile_constraint import Conv2DTileConstraint, \
    RQConv1DTileConstraint, RQConv2DTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.conv_transpose_tile_constraint import ConvTranspose2DTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.dw_conv_tile_constraint import DWConv2DTileConstraint, \
    RQDWConv2DTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.gelu_tile_constraint import GeluGradTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.gemm_tile_constraint import FloatGEMMTileConstraint, \
    GEMMTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.i_softmax_tile_constraint import SoftmaxGradTileConstraint, \
    iSoftmaxTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.layernorm_tile_constraint import LayernormGradTileConstraint, \
    LayernormTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.max_pool_tile_constraint import MaxPoolCTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.pad_tile_constraint import Pad2DTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.pw_conv_tile_constraint import RQPWConv2DTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.reduce_mean_constraint import ReduceMeanTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.reduce_sum_tile_constraint import ReduceSumTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.requant_shift_tile_constraint import RequantShiftTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.sgd_tile_constraint import SGDTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.slice_constraint import SliceTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.softmax_cross_entropy_tile_constraint import \
    SoftmaxCrossEntropyGradTileConstraint, SoftmaxCrossEntropyTileConstraint
from deeploy.targets.pulp.cluster.tile_constraints.stem_conv_tile_constraint import RQStemConv2DTileConstraint
from deeploy.targets.pulp.cluster.type_checkers import PULPConvChecker, PULPLinearChecker, PULPMaxPoolChecker, \
    PULPRequantShiftChecker
from deeploy.tiling import AsyncDma, TilingVariableReplacement, TilingVariableReplacementUpdate, \
    UntiledTileConstraint, tiling_ready_node_bindings

_cluster_fork_closure_call_template = NodeTemplate("""
pi_cl_team_fork(NUM_CORES, (void*)${closureName}, &${closureStructArgName});
""")

skip_transformer = CodeTransformation(
    [ArgumentStructGeneration(),
     MemoryPassthroughGeneration("L.*"),
     MemoryPassthroughGeneration(),
     FutureGeneration()])

function_call_closure = partial(ClosureGeneration, closure_suffix = "_closure")
fork_closure = partial(ClosureGeneration,
                       closure_suffix = "_cluster_fork",
                       closure_call_template = _cluster_fork_closure_call_template)

tiling_call_closure = partial(ClosureGeneration, closure_suffix = "_tiling_closure")

memory_aware_function_call_closure = partial(MemoryAwareClosureGeneration,
                                             closure_suffix = "_closure",
                                             start_region = "L2",
                                             end_region = "L1")

l3_memory_aware_function_call_closure = partial(ClosureGeneration, closure_suffix = "_closure_L3")

memory_aware_fork_transformer = CodeTransformation([
    ArgumentStructGeneration(),
    fork_closure(generate_struct = False),
    FutureGeneration(),
    ArgumentStructGeneration(),
    MemoryManagementGeneration("L1"),
    function_call_closure(writeback = True),
    MemoryManagementGeneration("L2"),
    MemoryManagementGeneration()
])

simple_transformer = CodeTransformation([
    MemoryManagementGeneration("L2"),
    MemoryManagementGeneration("L3.*"),
    MemoryManagementGeneration(),
])


def cluster_transformers(l2_l1_dma: AsyncDma, l3_l2_dma: AsyncDma) -> tuple[CodeTransformation, CodeTransformation]:
    """Build the code transformations of the cluster kernels.

    Parameters
    ----------
    l2_l1_dma : AsyncDma
        The DMA that moves tiles between L2 and L1.
    l3_l2_dma : AsyncDma
        The DMA that moves tiles between L3 and L2.

    Returns
    -------
    tuple[CodeTransformation, CodeTransformation]
        The transformation that forks the kernel call over the cluster
        cores, and the one that calls the kernel without forking.
    """
    fork_transformer = CodeTransformation([
        TilingVariableReplacement("L1"),
        tiling_call_closure(writeback = False),
        PULPSynchCoresPass(),
        fork_closure(writeback = False, generate_struct = True),
        TilingVariableReplacementUpdate("L1"),
        PULPClusterTiling("L2", "L1", l2_l1_dma),
        ArgumentStructGeneration(),
        MemoryManagementGeneration("L1"),
        TilingVariableReplacement("L2"),
        memory_aware_function_call_closure(writeback = False, generate_struct = True),
        PULPClusterTiling("L3", "L2", l3_l2_dma),
        PULPProfileUntiled(),
        ArgumentStructGeneration(),
        l3_memory_aware_function_call_closure(writeback = False),
        MemoryManagementGeneration("L2"),
        MemoryManagementGeneration("L3.*"),
        MemoryManagementGeneration(),
        PULPMicrobenchmark(),
    ])

    cluster_transformer = CodeTransformation([
        TilingVariableReplacement("L1"),
        tiling_call_closure(writeback = False, generate_struct = True),
        TilingVariableReplacementUpdate("L1"),
        PULPClusterTiling("L2", "L1", l2_l1_dma),
        ArgumentStructGeneration(),
        MemoryManagementGeneration("L1"),
        TilingVariableReplacement("L2"),
        memory_aware_function_call_closure(writeback = False, generate_struct = True),
        PULPClusterTiling("L3", "L2", l3_l2_dma),
        PULPProfileUntiled(),
        ArgumentStructGeneration(),
        l3_memory_aware_function_call_closure(writeback = False),
        MemoryManagementGeneration("L2"),
        MemoryManagementGeneration("L3.*"),
        MemoryManagementGeneration(),
        PULPMicrobenchmark(),
    ])

    return fork_transformer, cluster_transformer


def cluster_mapping(l2_l1_dma: AsyncDma,
                    l3_l2_dma: AsyncDma,
                    soc_mappers: dict[str, list[NodeMapper]] | None = None) -> dict[str, ONNXLayer]:
    """Build the operator mapping of the PULP cluster.

    Parameters
    ----------
    l2_l1_dma : AsyncDma
        The DMA that moves tiles between L2 and L1.
    l3_l2_dma : AsyncDma
        The DMA that moves tiles between L3 and L2.
    soc_mappers : dict[str, list[NodeMapper]], optional
        Mappers of the SoC, by ONNX operator. They are tried after the
        cluster's mappers of the same operator.

    Returns
    -------
    dict[str, ONNXLayer]
        The layer of each supported ONNX operator.
    """
    fork_transformer, cluster_transformer = cluster_transformers(l2_l1_dma, l3_l2_dma)

    slice_bindings = [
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

    reshape_bindings = [
        NodeBinding(ReshapeChecker([pointer_class(type), pointer_class(int64_t)], [pointer_class(type)]),
                    reshape_template.reference_template, skip_transformer)
        for type in integer_data_types + float_data_types
    ]

    batch_norm_bindings = [
        NodeBinding(
            BatchNormChecker([
                pointer_class(type),
                pointer_class(type),
                pointer_class(type),
                pointer_class(type),
                pointer_class(type)
            ], [pointer_class(type)]), batch_normalization_template.reference_template, fork_transformer)
        for type in float_data_types
    ]

    # Input types: data, pads (int64, opset 11+), constant_value (data
    # type, opset 11+). The type checker zips the node inputs with
    # these types, so the same bindings match the legacy single-input
    # Pad and the 2- and 3-input forms. PadParser decodes pads /
    # constant_value and excludes their tensors from deployment and
    # tiling; declaring their types is still required because binding
    # reads the type of every global node input.
    pad1d_bindings = [
        NodeBinding(
            PadChecker([pointer_class(type), pointer_class(int64_t),
                        pointer_class(type)], [pointer_class(type)]), pad_template.reference1d_template,
            fork_transformer) for type in integer_data_types
    ] + [
        NodeBinding(
            PadChecker([pointer_class(type), pointer_class(int64_t),
                        pointer_class(type)], [pointer_class(type)]), float_pad_template.reference1d_template,
            fork_transformer) for type in float_data_types
    ]

    pad2d_bindings = [
        NodeBinding(
            PadChecker([pointer_class(type), pointer_class(int64_t),
                        pointer_class(type)], [pointer_class(type)]), pad2d_template.reference_int2d_template,
            fork_transformer) for type in integer_data_types
    ] + [
        NodeBinding(
            PadChecker([pointer_class(type), pointer_class(int64_t),
                        pointer_class(type)], [pointer_class(type)]), pad2d_template.reference_float2d_template,
            fork_transformer) for type in float_data_types
    ]

    rq_add_bindings = [
        NodeBinding(RQAddChecker([pointer_class(_type), pointer_class(_type2)], [pointer_class(_type3)]),
                    rq_add_template.reference_template, fork_transformer)
        for _type in [int8_t, uint8_t]
        for _type2 in [int8_t, uint8_t]
        for _type3 in [int8_t, uint8_t]
    ]

    add_bindings = [
        NodeBinding(AddChecker([pointer_class(type1), pointer_class(type2)], [pointer_class(int32_t)]),
                    add_template.reference_template, fork_transformer)
        for type1 in integer_data_types
        for type2 in integer_data_types
    ] + [
        NodeBinding(AddChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                    float_add_template.reference_template, fork_transformer)
    ]

    rqs_conv2d_bindings = [
        NodeBinding(
            PULPConvChecker([
                pointer_class(type1),
                pointer_class(int8_t),
                pointer_class(int32_t),
                pointer_class(int32_t),
                pointer_class(int32_t)
            ], [pointer_class(type2)]), conv_template.pulp_conv2d_8_template, fork_transformer)
        for type1, type2 in zip([int8_t, int8_t, uint8_t, uint8_t], [int8_t, uint8_t, int8_t, uint8_t])
    ]

    # only the u8/u8/i8 kernel writes channels-first; the other
    # signatures stay on rqs_conv2d_bindings, whose parser gate rejects
    # them
    rqs_pw_conv2d_bindings = [
        NodeBinding(
            PULPConvChecker([
                pointer_class(uint8_t),
                pointer_class(int8_t),
                pointer_class(int32_t),
                pointer_class(int32_t),
                pointer_class(int32_t)
            ], [pointer_class(uint8_t)]), conv_template.pulp_pw_conv2d_8_template, fork_transformer)
    ]

    rqs_stem_conv2d_bindings = [
        NodeBinding(
            PULPConvChecker([
                pointer_class(uint8_t),
                pointer_class(int8_t),
                pointer_class(int32_t),
                pointer_class(int32_t),
                pointer_class(int32_t)
            ], [pointer_class(uint8_t)]), conv_template.pulp_stem_conv2d_8_template, fork_transformer)
    ]

    rqs_dw_conv2d_bindings = [
        NodeBinding(
            PULPConvChecker([
                pointer_class(type1),
                pointer_class(int8_t),
                pointer_class(int32_t),
                pointer_class(int32_t),
                pointer_class(int32_t)
            ], [pointer_class(type2)]), conv_template.pulp_dw_conv2d_8_template, fork_transformer)
        for type1, type2 in zip([int8_t, int8_t, uint8_t, uint8_t], [int8_t, uint8_t, int8_t, uint8_t])
    ]

    rqs_gemm_bindings = [
        NodeBinding(
            PULPLinearChecker(
                [pointer_class(type1),
                 pointer_class(int8_t),
                 pointer_class(int32_t),
                 pointer_class(int32_t)], [pointer_class(type2)]), gemm_template.pulp_gemm_8_template, fork_transformer)
        for type1, type2 in zip([int8_t, uint8_t, int8_t, uint8_t], [int8_t, uint8_t, uint8_t, int8_t])
    ]

    float_gemm_bindings = [
        NodeBinding(
            GEMMChecker(
                [pointer_class(float32_t), pointer_class(float32_t),
                 pointer_class(float32_t)], [pointer_class(float32_t)]), float_gemm_template.reference_template,
            fork_transformer)
    ]

    float_conv2d_bindings = [
        NodeBinding(
            ConvChecker(
                [pointer_class(float32_t), pointer_class(float32_t),
                 pointer_class(float32_t)], [pointer_class(float32_t)]),
            float_conv_template.reference2d_im2col_template, fork_transformer)
    ]

    float_dw_conv2d_bindings = [
        NodeBinding(
            ConvChecker([pointer_class(float_type),
                         pointer_class(float_type),
                         pointer_class(float_type)], [pointer_class(float_type)]),
            float_conv_template.reference_dw_2d_im2col_template, fork_transformer) for float_type in float_data_types
    ]

    float_conv_transpose2d_bindings = [
        NodeBinding(ConvChecker(
            [pointer_class(type), pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                    conv_transpose_template.reference2d_template, fork_transformer) for type in float_data_types
    ] + [
        NodeBinding(ConvChecker([pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                    conv_transpose_template.reference2d_template, fork_transformer) for type in float_data_types
    ]

    rqs_matrix_vec_bindings = [
        NodeBinding(
            PULPLinearChecker(
                [pointer_class(type1),
                 pointer_class(int8_t),
                 pointer_class(int32_t),
                 pointer_class(int32_t)], [pointer_class(type2)]), matrix_vector_template.reference_template,
            fork_transformer) for type1, type2 in zip([int8_t], [int8_t])
    ]

    rqs_tall_gemm_bindings = [
        NodeBinding(
            PULPLinearChecker(
                [pointer_class(type1),
                 pointer_class(int8_t),
                 pointer_class(int32_t),
                 pointer_class(int32_t)], [pointer_class(type2)]), tall_gemm_template.reference_template,
            fork_transformer) for type1, type2 in zip([int8_t], [int8_t])
    ]

    max_pool1d_bindings = [
        NodeBinding(PULPMaxPoolChecker([pointer_class(type)], [pointer_class(type)]),
                    max_pool_template.pulp_max_pool1d_8_template, fork_transformer) for type in [int8_t, uint8_t]
    ]

    max_pool2d_bindings = [
        NodeBinding(PULPMaxPoolChecker([pointer_class(type)], [pointer_class(type)]),
                    max_pool_template.pulp_max_pool2d_8_template, fork_transformer) for type in [int8_t, uint8_t]
    ] + [
        NodeBinding(PULPMaxPoolChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                    float_max_pool_template.reference_template, fork_transformer)
    ]

    rqs_conv1d_bindings = [
        NodeBinding(
            PULPConvChecker(
                [pointer_class(_type),
                 pointer_class(int8_t),
                 pointer_class(int32_t),
                 pointer_class(int32_t)], [pointer_class(_type)]),
            conv_template.pulp_conv1d_8_template,
            fork_transformer,
        ) for _type in (int8_t, uint8_t)
    ]

    dw_conv1d_binding = NodeBinding(
        PULPConvChecker([pointer_class(int8_t),
                         pointer_class(int8_t),
                         pointer_class(int32_t),
                         pointer_class(int32_t)], [pointer_class(int8_t)]), conv_template.pulp_dw_conv1d_8_template,
        fork_transformer)

    mat_mul_bindings = [
        NodeBinding(MatMulChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                    gemm_template.pulp_mm_8_template, cluster_transformer)
    ] + [
        NodeBinding(MatMulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                    float_mat_mul_template.reference_template, fork_transformer)
    ]

    reduce_mean_bindings = [
        NodeBinding(ReduceMeanChecker([pointer_class(type)], [pointer_class(type)]),
                    reduce_mean_template.reference_template, cluster_transformer) for type in integer_data_types
    ] + [
        NodeBinding(
            ReduceMeanChecker([pointer_class(float_type), pointer_class(integer_type)], [pointer_class(float_type)]),
            float_reduce_mean_template.reference_template, fork_transformer)
        for integer_type in signed_integer_data_types
        for float_type in float_data_types
    ]

    reduce_sum_bindings = [
        NodeBinding(ReduceMeanChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                    float_reduce_sum_template.reference_template, cluster_transformer)
    ]

    reduce_log_sum_exp_bindings = [
        NodeBinding(ReduceLogSumExpChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                    float_reduce_log_sum_exp_template.reference_template, fork_transformer)
    ]

    uniform_rqs_bindings = [
        NodeBinding(
            PULPRequantShiftChecker(
                [pointer_class(type), pointer_class(int32_t),
                 pointer_class(int32_t)], [pointer_class(int8_t)]), uniform_requant_shift_template.reference_template,
            fork_transformer) for type in integer_data_types
    ]

    rqs_bindings = [
        NodeBinding(
            PULPRequantShiftChecker(
                [pointer_class(type), pointer_class(int32_t),
                 pointer_class(int32_t)], [pointer_class(int8_t)]), requant_shift_template.reference_template,
            fork_transformer) for type in integer_data_types
    ] + [
        NodeBinding(
            PULPRequantShiftChecker(
                [pointer_class(type), pointer_class(int32_t),
                 pointer_class(int32_t)], [pointer_class(uint8_t)]), requant_shift_template.reference_template,
            fork_transformer) for type in integer_data_types
    ]

    softmax_bindings = [
        NodeBinding(SoftmaxChecker([pointer_class(_type)], [pointer_class(uint8_t)]),
                    i_softmax_template.reference_template, fork_transformer) for _type in [int8_t, uint8_t]
    ] + [
        NodeBinding(SoftmaxChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                    float_softmax_template.reference_template, fork_transformer)
    ]

    softmax_grad_bindings = [
        NodeBinding(SoftmaxChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                    float_softmax_template.reference_gradient_template, fork_transformer)
    ]

    softmax_cross_entropy_loss_bindings = [
        NodeBinding(
            SoftmaxCrossEntropyLossChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
            softmax_cross_entropy_loss_template.reference_template, fork_transformer) for type in integer_data_types
    ]

    softmax_cross_entropy_loss_grad_bindings = [
        NodeBinding(
            SoftmaxCrossEntropyLossChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
            softmax_cross_entropy_loss_template.reference_gradient_template, fork_transformer)
        for type in integer_data_types
    ]

    sgd_bindings = [
        NodeBinding(SGDChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                    sgd_template.reference_template, fork_transformer)
    ]

    transpose_bindings = [
        NodeBinding(TransposeChecker([pointer_class(type)], [pointer_class(type)]),
                    transpose_template.reference_template, fork_transformer) for type in integer_data_types
    ] + [
        NodeBinding(TransposeChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                    transpose_template.reference_template, fork_transformer)
    ]

    concat_bindings = [
        NodeBinding(ConcatChecker([pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                    concat_template.reference_template, cluster_transformer) for type in integer_data_types
    ] + [
        NodeBinding(ConcatChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                    concat_template.reference_template, cluster_transformer)
    ]

    i_rms_norm_bindings = [
        NodeBinding(LayerNormChecker([pointer_class(int8_t), pointer_class(int32_t)], [pointer_class(int8_t)]),
                    i_rms_norm_template.reference_template, fork_transformer)
    ]

    i_hardswish_bindings = [
        NodeBinding(HardswishChecker([pointer_class(int8_t)], [pointer_class(int32_t)]),
                    i_hardswish_template.reference_template, cluster_transformer)
    ]
    rqs_i_hardswish_bindings = [
        NodeBinding(
            RQHardswishChecker(
                [pointer_class(int8_t),
                 pointer_class(int32_t),
                 pointer_class(int32_t),
                 pointer_class(int32_t)], [pointer_class(int8_t)]), rqs_i_hardswish_template.reference_template,
            fork_transformer)
    ]

    i_rqs_gelu_bindings = [
        NodeBinding(
            GELUChecker([pointer_class(int8_t),
                         pointer_class(int32_t),
                         pointer_class(int32_t),
                         pointer_class(int32_t)], [pointer_class(int8_t)]), rqs_i_gelu_template.reference_template,
            cluster_transformer)
    ]

    mul_bindings = [
        NodeBinding(MulChecker([pointer_class(type_a), pointer_class(type_b)], [pointer_class(int32_t)]),
                    mul_template.reference_template, fork_transformer)
        for type_a, type_b in itertools.product(signed_integer_data_types, signed_integer_data_types)
    ] + [
        NodeBinding(MulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                    float_mul_template.reference_template, fork_transformer)
    ]

    relu_binding = NodeBinding(ReluChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                               float_relu_template.reference_template, fork_transformer)

    layernorm_binding = NodeBinding(
        LayerNormChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_layernorm_template.reference_template,
        fork_transformer)

    layernorm_grad_binding = NodeBinding(
        LayerNormChecker(
            [pointer_class(float32_t),
             pointer_class(float32_t),
             pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_layernorm_template.reference_grad_template,
        fork_transformer)

    float_gelu_binding = NodeBinding(
        GELUChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
        float_gelu_template.reference_template, fork_transformer)

    float_gelu_grad_binding = NodeBinding(
        GELUChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
        float_gelu_template.reference_grad_template, fork_transformer)

    gather_bindings = [
        NodeBinding(GatherChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
                    gather_template.reference_template, fork_transformer) for type in integer_data_types
    ]

    quant_bindings = [
        NodeBinding(QuantChecker([pointer_class(float32_t)], [pointer_class(int8_t)]),
                    quant_template.reference_template, fork_transformer),
    ]

    dequant_bindings = [
        NodeBinding(DequantChecker([pointer_class(int8_t)], [pointer_class(float32_t)]),
                    dequant_template.reference_template, fork_transformer),
    ] + [
        NodeBinding(DequantChecker([pointer_class(int32_t)], [pointer_class(float32_t)]),
                    dequant_template.reference_template, fork_transformer),
    ]

    rqs_conv1d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rqs_conv1d_bindings,
                                                                  tile_constraint = RQConv1DTileConstraint())

    rqs_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rqs_conv2d_bindings,
                                                                  tile_constraint = RQConv2DTileConstraint())

    rqs_pw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rqs_pw_conv2d_bindings,
                                                                     tile_constraint = RQPWConv2DTileConstraint())

    rqs_stem_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rqs_stem_conv2d_bindings,
                                                                       tile_constraint = RQStemConv2DTileConstraint())

    rqs_dw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rqs_dw_conv2d_bindings,
                                                                     tile_constraint = RQDWConv2DTileConstraint())

    conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = float_conv2d_bindings,
                                                              tile_constraint = Conv2DTileConstraint())

    conv_transpose2d_tiling_ready_bindings = tiling_ready_node_bindings(
        node_bindings = float_conv_transpose2d_bindings, tile_constraint = ConvTranspose2DTileConstraint())

    dw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = float_dw_conv2d_bindings,
                                                                 tile_constraint = DWConv2DTileConstraint())

    rqs_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rqs_gemm_bindings,
                                                                tile_constraint = GEMMTileConstraint())

    fp_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = float_gemm_bindings,
                                                               tile_constraint = FloatGEMMTileConstraint())

    rqs_matrix_vec_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rqs_matrix_vec_bindings,
                                                                      tile_constraint = GEMMTileConstraint())

    rqs_tall_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rqs_tall_gemm_bindings,
                                                                     tile_constraint = GEMMTileConstraint())

    mat_mul_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = mat_mul_bindings,
                                                               tile_constraint = MatMulTileConstraint())

    rq_add_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rq_add_bindings,
                                                              tile_constraint = AddTileConstraint())

    i_hardswish_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = i_hardswish_bindings,
                                                                   tile_constraint = UnaryTileConstraint())

    rqs_i_hardswish_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rqs_i_hardswish_bindings,
                                                                       tile_constraint = UnaryTileConstraint())

    flatten_bindings = copy.deepcopy(reshape_bindings)

    flatten_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = flatten_bindings,
                                                               tile_constraint = NOPTileConstraint())

    max_pool1d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = max_pool1d_bindings,
                                                                  tile_constraint = MaxPoolCTileConstraint())

    max_pool2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = max_pool2d_bindings,
                                                                  tile_constraint = MaxPoolCTileConstraint())

    rqs_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = rqs_bindings,
                                                           tile_constraint = RequantShiftTileConstraint())

    uniform_rqs_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = uniform_rqs_bindings,
                                                                   tile_constraint = UnaryTileConstraint())

    transpose_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = transpose_bindings,
                                                                 tile_constraint = TransposeTileConstraint())

    add_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = add_bindings,
                                                           tile_constraint = AddTileConstraint())

    softmax_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = softmax_bindings,
                                                               tile_constraint = iSoftmaxTileConstraint())

    concat_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = concat_bindings,
                                                              tile_constraint = ConcatTileConstraint())

    i_rms_norm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = i_rms_norm_bindings,
                                                                  tile_constraint = iRMSNormTileConstraint())

    i_rqs_gelu_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = i_rqs_gelu_bindings,
                                                                  tile_constraint = UnaryTileConstraint())

    mul_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = mul_bindings,
                                                           tile_constraint = MulTileConstraint())

    relu_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [relu_binding],
                                                            tile_constraint = UnaryTileConstraint())

    layernorm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [layernorm_binding],
                                                                 tile_constraint = LayernormTileConstraint())

    layernorm_grad_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [layernorm_grad_binding],
                                                                      tile_constraint = LayernormGradTileConstraint())

    fp_gelu_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [float_gelu_binding],
                                                               tile_constraint = UnaryTileConstraint())

    fp_gelu_grad_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [float_gelu_grad_binding],
                                                                    tile_constraint = GeluGradTileConstraint())

    gather_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gather_bindings,
                                                              tile_constraint = GatherTileConstraint())

    softmax_cross_entropy_tiling_ready_bindings = tiling_ready_node_bindings(
        node_bindings = softmax_cross_entropy_loss_bindings, tile_constraint = SoftmaxCrossEntropyTileConstraint())

    softmax_cross_entropy_grad_tiling_ready_bindings = tiling_ready_node_bindings(
        node_bindings = softmax_cross_entropy_loss_grad_bindings,
        tile_constraint = SoftmaxCrossEntropyGradTileConstraint())

    softmax_grad_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = softmax_grad_bindings,
                                                                    tile_constraint = SoftmaxGradTileConstraint())

    reduce_sum_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = reduce_sum_bindings,
                                                                  tile_constraint = ReduceSumTileConstraint())

    reduce_log_sum_exp_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = reduce_log_sum_exp_bindings,
                                                                          tile_constraint = UntiledTileConstraint())

    sgd_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = sgd_bindings,
                                                           tile_constraint = SGDTileConstraint())

    slice_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = slice_bindings,
                                                             tile_constraint = SliceTileConstraint())

    reduce_mean_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = reduce_mean_bindings,
                                                                   tile_constraint = ReduceMeanTileConstraint())

    batch_norm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = batch_norm_bindings,
                                                                  tile_constraint = UntiledTileConstraint())

    pad1d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pad1d_bindings,
                                                             tile_constraint = UntiledTileConstraint())

    pad2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pad2d_bindings,
                                                             tile_constraint = Pad2DTileConstraint())

    rq_add_mapper = NodeMapper(RQAddParser(), rq_add_tiling_ready_bindings)
    add_mapper = NodeMapper(AddParser(), add_tiling_ready_bindings)
    flatten_mapper = NodeMapper(FlattenParser(), flatten_tiling_ready_bindings)
    gelu_mapper = NodeMapper(GELUParser(), fp_gelu_tiling_ready_bindings)
    gelu_grad_mapper = NodeMapper(GELUGradParser(), fp_gelu_grad_tiling_ready_bindings)
    gather_mapper = NodeMapper(GatherParser(), gather_tiling_ready_bindings)
    mul_mapper = NodeMapper(MulParser(), mul_tiling_ready_bindings)
    pad1d_mapper = NodeMapper(Pad1DParser(), pad1d_tiling_ready_bindings)
    pad2d_mapper = NodeMapper(Pad2DParser(), pad2d_tiling_ready_bindings)
    reshape_mapper = NodeMapper(ReshapeParser(), flatten_tiling_ready_bindings)
    transpose_mapper = NodeMapper(TransposeParser(), transpose_tiling_ready_bindings)
    unsqueeze_mapper = NodeMapper(UnsqueezeParser(), flatten_tiling_ready_bindings)

    requant_shift_mapper = NodeMapper(RequantShiftParser(), rqs_tiling_ready_bindings)
    uniform_requant_shift_mapper = NodeMapper(UniformRequantShiftParser(), uniform_rqs_tiling_ready_bindings)

    reduce_mean_mapper = NodeMapper(PULPReduceMeanParser(), reduce_mean_tiling_ready_bindings)
    reduce_log_sum_exp_mapper = NodeMapper(ReduceLogSumExpParser(), reduce_log_sum_exp_tiling_ready_bindings)
    reduce_sum_mapper = NodeMapper(ReduceSumParser(), reduce_sum_tiling_ready_bindings)
    mat_mul_mapper = NodeMapper(MatMulParser(), mat_mul_tiling_ready_bindings)
    rq_integer_div_mapper = NodeMapper(RQIntegerDivParser(), [basic_rq_integer_div_binding])
    rq_gelu_int8_mapper = NodeMapper(RQSiGELUParser(), i_rqs_gelu_tiling_ready_bindings)

    conv1d_mapper = NodeMapper(PULPConv1DParser(), rqs_conv1d_tiling_ready_bindings)
    dw_conv1d_mapper = NodeMapper(PULPDWConv1DParser(), [dw_conv1d_binding])
    fp_conv2d_mapper = NodeMapper(PULPFPConv2DParser(), conv2d_tiling_ready_bindings)
    conv2d_mapper = NodeMapper(PULPConv2DParser(), rqs_conv2d_tiling_ready_bindings)
    pw_conv2d_mapper = NodeMapper(PULPPWConv2DParser(), rqs_pw_conv2d_tiling_ready_bindings)
    stem_conv2d_mapper = NodeMapper(PULPStemConv2DParser(), rqs_stem_conv2d_tiling_ready_bindings)
    fp_dw_conv2d_mapper = NodeMapper(PULPFPDWConv2DParser(), dw_conv2d_tiling_ready_bindings)
    dw_conv2d_mapper = NodeMapper(PULPDWConv2DParser(), rqs_dw_conv2d_tiling_ready_bindings)
    conv_transpose2d_mapper = NodeMapper(PULPConvTranspose2DParser(), conv_transpose2d_tiling_ready_bindings)
    gemm_mapper = NodeMapper(PULPGEMMParser(), rqs_gemm_tiling_ready_bindings)
    float_gemm_mapper = NodeMapper(GEMMParser(), fp_gemm_tiling_ready_bindings)
    matrix_vec_mapper = NodeMapper(PULPMatrixVecParser(), rqs_matrix_vec_tiling_ready_bindings)
    tall_gemm_mapper = NodeMapper(PULPTallGEMMParser(), rqs_tall_gemm_tiling_ready_bindings)
    max_pool1d_mapper = NodeMapper(MaxPool1DParser(), max_pool1d_tiling_ready_bindings)
    max_pool2d_mapper = NodeMapper(MaxPool2DParser(), max_pool2d_tiling_ready_bindings)
    layer_norm_mapper = NodeMapper(LayerNormParser(), layernorm_tiling_ready_bindings)
    layer_norm_grad_mapper = NodeMapper(LayerNormGradParser(), layernorm_grad_tiling_ready_bindings)
    relu_mapper = NodeMapper(ReluParser(), relu_tiling_ready_bindings)
    softmax_mapper = NodeMapper(SoftmaxParser(), softmax_tiling_ready_bindings)
    softmax_grad_mapper = NodeMapper(SoftmaxGradParser(), softmax_grad_tiling_ready_bindings)
    softmax_int8_mapper = NodeMapper(iSoftmaxParser(), softmax_tiling_ready_bindings)

    concat_mapper = NodeMapper(ConcatParser(), concat_tiling_ready_bindings)

    slice_mapper = NodeMapper(SliceParser(), slice_tiling_ready_bindings)

    i_rms_norm_mapper = NodeMapper(iRMSNormParser(), i_rms_norm_tiling_ready_bindings)

    i_hardswish_mapper = NodeMapper(iHardswishParser(), i_hardswish_tiling_ready_bindings)
    rqs_i_hardswish_mapper = NodeMapper(RQSiHardswishParser(), rqs_i_hardswish_tiling_ready_bindings)
    softmax_cross_entropy_loss_mapper = NodeMapper(SoftmaxCrossEntropyLossParser(),
                                                   softmax_cross_entropy_tiling_ready_bindings)
    softmax_cross_entropy_loss_grad_mapper = NodeMapper(SoftmaxCrossEntropyLossGradParser(),
                                                        softmax_cross_entropy_grad_tiling_ready_bindings)
    sgd_mapper = NodeMapper(SGDParser(), sgd_tiling_ready_bindings)
    quant_mapper = NodeMapper(QuantParser(), quant_bindings)
    dequant_mapper = NodeMapper(DequantParser(), dequant_bindings)
    gemm_dequant_mapper = NodeMapper(PULPGEMMParser(), basic_gemm_bindings)
    # the stem and pointwise gates are narrower, so both are tried
    # before the dense one
    rqs_conv_mappers = [
        stem_conv2d_mapper, pw_conv2d_mapper, conv2d_mapper, dw_conv2d_mapper, conv1d_mapper, dw_conv1d_mapper
    ]

    batch_normalization_mapper = NodeMapper(BatchNormParser(), batch_norm_tiling_ready_bindings)

    mapping = {
        'Conv': ConvLayer([fp_conv2d_mapper, fp_dw_conv2d_mapper]),
        'ConvTranspose': ConvTransposeLayer([conv_transpose2d_mapper]),
        'RequantizedConv': PULPRQSConvLayer(rqs_conv_mappers),
        'RequantizedGemm': PULPRQSGEMMLayer([matrix_vec_mapper, tall_gemm_mapper, gemm_mapper]),
        'Gemm': GEMMLayer([float_gemm_mapper, gemm_dequant_mapper]),
        'Gelu': GELULayer([gelu_mapper]),
        'GeluGrad': GELUGradLayer([gelu_grad_mapper]),
        'LayerNormalization': LayerNormLayer([layer_norm_mapper]),
        'LayerNormalizationGrad': LayerNormGradLayer([layer_norm_grad_mapper]),
        'MaxPool': MaxPoolLayer([max_pool1d_mapper, max_pool2d_mapper]),
        'RequantizediGELU': RQSiGELULayer([rq_gelu_int8_mapper]),
        'RQIntegerDiv': RQIntegerDivLayer([rq_integer_div_mapper]),
        'MatMul': MatMulLayer([mat_mul_mapper]),
        'IntegerMean': ReduceMeanLayer([reduce_mean_mapper]),
        'iSoftmax': SoftmaxLayer([softmax_int8_mapper]),
        'Softmax': SoftmaxLayer([softmax_mapper]),
        'ReduceMean': ReduceMeanLayer([reduce_mean_mapper]),
        'ReduceLogSumExp': ReduceLogSumExpLayer([reduce_log_sum_exp_mapper]),
        'ReduceSum': ReduceSumLayer([reduce_sum_mapper]),
        'RequantShift': RequantShiftLayer([uniform_requant_shift_mapper, requant_shift_mapper]),
        'Add': AddLayer([add_mapper]),
        'Flatten': ReshapeLayer([flatten_mapper]),
        'Gather': GatherLayer([gather_mapper]),
        'Mul': MulLayer([mul_mapper]),
        'Pad': PadLayer([pad1d_mapper, pad2d_mapper]),
        'Relu': ReluLayer([relu_mapper]),
        'Reshape': ReshapeLayer([reshape_mapper]),
        'Squeeze': ReshapeLayer([unsqueeze_mapper]),
        'Transpose': TransposeLayer([transpose_mapper]),
        'Unsqueeze': ReshapeLayer([unsqueeze_mapper]),
        'Slice': SliceLayer([slice_mapper]),
        'RequantizedAdd': AddLayer([rq_add_mapper]),
        'Concat': ConcatLayer([concat_mapper]),
        'iRMSNorm': iRMSNormLayer([i_rms_norm_mapper]),
        'iHardswish': iHardswishLayer([i_hardswish_mapper]),
        'RequantizediHardswish': RQSiHardswishLayer([rqs_i_hardswish_mapper]),
        'Quant': QuantLayer([quant_mapper]),
        'Dequant': QuantLayer([dequant_mapper]),
        'BatchNormalization': BatchNormalizationLayer([batch_normalization_mapper]),
        'SoftmaxGrad': SoftmaxGradLayer([softmax_grad_mapper]),
        'SoftmaxCrossEntropyLoss': SoftmaxCrossEntropyLossLayer([softmax_cross_entropy_loss_mapper]),
        'SoftmaxCrossEntropyLossGrad': SoftmaxCrossEntropyLossGradLayer([softmax_cross_entropy_loss_grad_mapper]),
        'SGD': SGDLayer([sgd_mapper])
    }

    for op, mappers in (soc_mappers or {}).items():
        mapping[op].maps.extend(mappers)

    return mapping
