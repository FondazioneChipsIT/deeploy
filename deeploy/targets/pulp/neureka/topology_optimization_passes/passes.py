# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Generator
from functools import partial

import numpy as np
import numpy.typing as npt
import onnx_graphsurgeon as gs

from deeploy.engines import EngineDiscolorationPass
from deeploy.passes import Match, NonBranchingMatcher, ReplaceSequentialPatternPass, SequentialPass, contextagnostic
from deeploy.stdlib.passes import RemoveGlobalOutputReshapePass, ReshapeConstOptPass, ReshapeMergePass, create_reshape
from deeploy.targets.pulp.neureka.hardware import NeurekaVersion


def _weight_encode(weight: npt.NDArray[np.uint8],
                   bits: int,
                   version: NeurekaVersion,
                   depthwise: bool = False) -> npt.NDArray[np.uint8]:
    """Unroll weight into expected memory format

    Expected weight shape is (cout, cin, H, W).
    The produced memory layout depends on the weight kernel shape:
      - 3x3: (cout, cin_major, Bits, H x W x cinMinor_3x3 packed into Weight Bandwidth bits),
      - 1x1: (cout, cin_major, Bits x H x W x cinMinor_1x1 packed into Weight Bandwidth bits),
    where cin_major is the ceil(cin / cin subtile <mode>) and cinMinor has to be padded with 0 to cin subtile <mode>.
    """
    cout, cin, height, width = weight.shape
    cin_subtile = (version.cin_subtile_3x3 if height == 3 else version.cin_subtile_1x1)

    # Pad cin to be divisible with CIN_SUBTILE
    if cin % cin_subtile != 0:
        cin_pad = cin_subtile - cin % cin_subtile
        weight = np.pad(
            weight,
            ((0, 0), (0, cin_pad), (0, 0), (0, 0)),
            "constant",
            constant_values = 0,
        )

    # Reshape into (cout, cinMajor, cinMinor, Flattened spatial, 1)
    # The 1 at the end is required by the unpacking
    cin_major = int(np.ceil(cin / cin_subtile))
    weight = weight.reshape(cout, cin_major, cin_subtile, height * width, 1)

    # Unpack 'bits' bits in little order, e.g. bits=4: 3 => [1, 1, 0, 0]
    # (cout, cinMajor, cinSubtile, Flattened spatial, Bits)
    weight = np.unpackbits(weight, axis = -1, count = bits, bitorder = "little")

    # Shuffle bits so that the final shape is:
    # (cout, cinMajor, Bits, Flattened spatial, cinSubtile)
    weight = weight.transpose(0, 1, 4, 3, 2)

    # Pack dimensions to fit into weight bandwidth
    if height == 3 and width == 3:
        # (cout * cinMajor * Bits, H * W * cinSubtile)
        weight = weight.reshape(-1, height * width * cin_subtile)
        # Pad only the last dimension to weight bandwidth size
        # (-1, Weight Bandwidth)
        weight = np.pad(
            weight,
            ((0, 0), (0, version.weight_bandwidth - weight.shape[-1])),
            "constant",
            constant_values = 0,
        )
    elif height == 1 and width == 1:
        # Tile cinSubtile into tiles of size 4
        # (cout, cinMajor, Bits, Flattened spatial, cinSubtileMajor, cinSubtileTile)
        weight = weight.reshape(cout, cin_major, bits, height * width, cin_subtile // 4,
                                4)  # cout, cinMajor, bits, 1, 8, 4
        # Pad bits to 8
        if bits < 8:
            # (cout, cinMajor, PaddedBits, Flattened spatial, cinSubtileMajor, cinSubtileTile)
            weight = np.pad(
                weight,
                ((0, 0), (0, 0), (0, 8 - bits), (0, 0), (0, 0), (0, 0)),
                mode = "constant",
                constant_values = 0,
            )
        # (cout, cinMajor, Flattened spatial, cinSubtileMajor, PaddedBits, cinSubtileTile)
        weight = weight.transpose(0, 1, 3, 4, 2, 5)
        # (-1, Weight Bandwidth)
        weight = weight.reshape(cout * cin_major, version.weight_bandwidth)  # cout*cinMajor, 256b

    # Prepare for packing
    # (-1, Weight Bandwidth Bytes, 8)
    weight_bandwidth_bytes = version.weight_bandwidth_bytes
    weight = np.stack(np.split(weight, weight_bandwidth_bytes, axis = -1), axis = -2)

    # Pack bits
    # (-1, Weight Bandwidth Bytes)
    weight = np.packbits(weight, axis = -1, bitorder = "little")

    if height == 1 and width == 1:
        # (cout, cinMajor, Weight Bandwidth Bytes)
        return weight.reshape(cout, cin_major, weight_bandwidth_bytes)
    return weight.reshape(cout, cin_major, bits, weight_bandwidth_bytes)


def _neureka_adjust_weight_memory_layout_fun(graph: gs.Graph, match: Match, name: str, default_channels_first: bool,
                                             neureka_engine_name: str, version: NeurekaVersion):
    matched_nodes = list(match.nodes_map.values())
    node = matched_nodes[0]

    if not ("engine" in node.attrs and node.attrs["engine"] == neureka_engine_name):
        return graph

    weight_tensor = node.inputs[1]

    if not isinstance(weight_tensor, gs.Constant):
        return graph

    # Adjust N-EUREKA's weights
    values = weight_tensor.values

    # Extract weight offset and translate weights by the offset
    weight_offset = values.min()
    values = values - weight_offset
    node.attrs["weight_offset"] = weight_offset

    if "channels_first" in node.attrs:
        channels_first = node.attrs["channels_first"]
    else:
        channels_first = default_channels_first

    # Weight encode expects channels first
    if not channels_first:
        values = values.transpose(0, 3, 1, 2)

    bits = 8  # Support only 8 bit weights for now
    if node.attrs['group'] == 1:
        weight_tensor.values = _weight_encode(values.astype(np.uint8), bits, version, depthwise = False)
    else:
        weight_tensor.values = _weight_encode(values.astype(np.uint8), bits, version, depthwise = True)
    weight_tensor.name = f"{name}_{weight_tensor.name}"

    return graph


@contextagnostic
class NeurekaAdjustWeightMemoryLayoutPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool, neureka_engine_name: str, version: NeurekaVersion):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['out'], op = 'RequantizedConv|Conv', name = 'node')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        super().__init__(
            graph,
            partial(_neureka_adjust_weight_memory_layout_fun,
                    default_channels_first = default_channels_first,
                    neureka_engine_name = neureka_engine_name,
                    version = version), "_NEUREKA_ADJUST_WEIGHT_MEMORY_LAYOUT_PASS",
            NonBranchingMatcher(regex_op = True))


def _spatial_factor_pairs(n: int) -> Generator[tuple[int, int], None, None]:
    """Yield every (a, b) with a * b == n and a >= b."""
    for b in range(1, math.isqrt(n) + 1):
        if n % b == 0:
            yield n // b, b


def _n_subtiles(height: int, width: int, subtile: int) -> int:
    """Number of subtile x subtile N-EUREKA HW subtiles needed to cover a (height, width) plane."""
    return math.ceil(height / subtile) * math.ceil(width / subtile)


def _best_spatial_reshape(n: int, subtile: int) -> tuple[int, int]:
    """Find the (height, width) factorization of n needing the fewest subtile x subtile HW subtiles.

    Ties are broken toward the more square-like factorization, since that also
    tends to reduce padding waste in the border subtiles.
    """
    best = (n, 1)
    best_cost = _n_subtiles(*best, subtile)
    best_balance = abs(best[0] - best[1])

    for candidate in _spatial_factor_pairs(n):
        cost = _n_subtiles(*candidate, subtile)
        balance = abs(candidate[0] - candidate[1])
        if cost < best_cost or (cost == best_cost and balance < best_balance):
            best, best_cost, best_balance = candidate, cost, balance

    return best


def _extract_spatial_dims(shape: list[int], channels_first: bool) -> list[int]:
    return shape[-2:] if channels_first else shape[-3:-1]


def _replace_spatial_dims(shape: list[int], new_spatial_dims: tuple[int, int], channels_first: bool) -> list[int]:
    if channels_first:
        return shape[:-2] + list(new_spatial_dims)
    return shape[:-3] + list(new_spatial_dims) + shape[-1:]


def _neureka_reshape_pointwise_convolution_fun(graph: gs.Graph, match: Match, name: str, default_channels_first: bool,
                                               neureka_engine_name: str, version: NeurekaVersion):
    matched_nodes = list(match.nodes_map.values())
    node = matched_nodes[0]

    if not all([
            node.attrs.get("engine") == neureka_engine_name,
            node.attrs["kernel_shape"] == [1, 1],
    ]):
        return graph

    channels_first = bool(node.attrs.get("channels_first", default_channels_first))

    _input = node.inputs[0]
    output = node.outputs[0]

    input_spatial_dims = _extract_spatial_dims(_input.shape, channels_first)
    output_spatial_dims = _extract_spatial_dims(output.shape, channels_first)
    if math.prod(input_spatial_dims) != math.prod(output_spatial_dims):
        return graph

    new_spatial_dims = _best_spatial_reshape(math.prod(input_spatial_dims), version.output_subtile)
    if tuple(input_spatial_dims) == new_spatial_dims:
        return graph

    new_input_shape = _replace_spatial_dims(_input.shape, new_spatial_dims, channels_first)
    input_reshape_node, reshaped_input = create_reshape(_input, name, new_input_shape)
    graph.nodes.append(input_reshape_node)
    node.inputs[0] = reshaped_input

    new_output_shape = _replace_spatial_dims(output.shape, new_spatial_dims, channels_first)
    reshaped_output = gs.Variable(output.name + "_Reshaped", dtype = output.dtype, shape = new_output_shape)
    output_reshape_node, _ = create_reshape(reshaped_output, name, output.shape, output)
    graph.nodes.append(output_reshape_node)
    node.outputs[0] = reshaped_output

    return graph


@contextagnostic
class NeurekaReshapePointwiseConvolutionPass(ReplaceSequentialPatternPass):
    """Reshape pointwise convolution's spatial dimensions so that they work better for N-EUREKA's hardware tiling"""

    def __init__(self, default_channels_first: bool, neureka_engine_name: str, version: NeurekaVersion):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['out'], op = 'RequantizedConv|Conv', name = 'node')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        super().__init__(
            graph,
            partial(_neureka_reshape_pointwise_convolution_fun,
                    default_channels_first = default_channels_first,
                    neureka_engine_name = neureka_engine_name,
                    version = version), "_NEUREKA_RESHAPE_POINTWISE_CONVOLUTION_PASS",
            NonBranchingMatcher(regex_op = True))


class ConvEngineDiscolorationPass(EngineDiscolorationPass):

    def __init__(self):
        pattern = gs.Graph()
        _input = gs.Variable(name = 'input')
        output = pattern.layer(inputs = [_input], outputs = ['output'], op = 'RequantizedConv|Conv', name = 'conv')
        pattern.outputs.append(output)
        pattern.inputs.append(_input)
        super().__init__(pattern, "_CONV_ENGINE_DISCOLORATION_PASS", matcher = NonBranchingMatcher(regex_op = True))


@contextagnostic
class NeurekaOptimizationPass(SequentialPass):

    def __init__(self, default_channels_first: bool, neureka_engine_name: str, version: NeurekaVersion):
        super().__init__(NeurekaAdjustWeightMemoryLayoutPass(default_channels_first, neureka_engine_name, version),
                         NeurekaReshapePointwiseConvolutionPass(default_channels_first, neureka_engine_name, version),
                         ReshapeMergePass(),
                         ReshapeConstOptPass(),
                         RemoveGlobalOutputReshapePass(),
                         name_prefix = '')
