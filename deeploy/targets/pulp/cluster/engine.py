# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import onnx_graphsurgeon as gs

from deeploy import DeploymentEngine, ONNXLayer, OperatorRepresentation, TopologyOptimizationPass
from deeploy.passes import Match
from deeploy.stdlib.passes import nchw_to_nhwc_dw_fun, nchw_to_nhwc_fun
from deeploy.targets.pulp.cluster.topology_optimization_passes.layout_passes import pulp_nchw_to_nhwc_conv_fun, \
    pulp_nchw_to_nhwc_dw_fun, pulp_nchw_to_nhwc_pw_fun

ConvLayoutFun = Callable[[gs.Graph, Match, str, bool], gs.Graph]


class PULPEngine(DeploymentEngine):
    """Engine of a PULP platform, with hooks the PULP deployer calls."""

    def optimizer_passes(self) -> list[TopologyOptimizationPass]:
        """Return this engine's passes to run before the layout pass.

        The deployer runs them after the platform's optimizer passes.

        Returns
        -------
        list[TopologyOptimizationPass]
            Passes to run. By default, none.
        """
        return []

    def conv_layout(self, step: str) -> ConvLayoutFun | None:
        """Return the layout function of a step for this engine's convs.

        `PULPNCHWtoNHWCPass` moves convolutions to the default layout in
        three steps: "depthwise", "pointwise", then "other". At each
        step, it applies the function of each convolution's engine.

        Parameters
        ----------
        step : str
            One of `CONV_LAYOUT_STEPS`.

        Returns
        -------
        ConvLayoutFun | None
            Function that rewrites a matched convolution, or None to
            leave it to a later step. By default, the layouts of the
            generic `NCHWtoNHWCPass`.
        """
        return {"depthwise": nchw_to_nhwc_dw_fun, "other": nchw_to_nhwc_fun}.get(step)

    def lowering_passes(self, default_channels_first: bool) -> list[TopologyOptimizationPass]:
        """Return this engine's passes to run after the layout pass.

        The deployer runs them last, after the layout and transpose
        passes.

        Parameters
        ----------
        default_channels_first : bool
            Default layout of the deployer.

        Returns
        -------
        list[TopologyOptimizationPass]
            Passes to run. By default, none.
        """
        return []

    def annotate(self, op_repr: OperatorRepresentation) -> None:
        """Add this engine's values to a node's operator representation.

        The deployer calls it at bind time for each node that runs on
        this engine.

        Parameters
        ----------
        op_repr : OperatorRepresentation
            Operator representation of the node.
        """


class PULPClusterEngine(PULPEngine):
    """The PULP cluster: XpulpV2 cores that share an L1 memory."""

    def __init__(self, name: str, mapping: dict[str, ONNXLayer], include_list: list[str], n_cores: int = 8) -> None:
        """Build the cluster engine of a platform.

        Parameters
        ----------
        name : str
            Name of the engine, unique per platform.
        mapping : dict[str, ONNXLayer]
            Operator mapping, built for the platform's DMAs.
        include_list : list[str]
            Headers of the cluster kernels and of the platform's SoC.
        n_cores : int
            Number of cluster cores the kernels run on.
        """
        super().__init__(name, mapping, include_list = include_list)
        self.n_cores = n_cores

    def conv_layout(self, step: str) -> ConvLayoutFun | None:
        return {
            "depthwise": pulp_nchw_to_nhwc_dw_fun,
            "pointwise": pulp_nchw_to_nhwc_pw_fun,
            "other": pulp_nchw_to_nhwc_conv_fun,
        }[step]

    def annotate(self, op_repr: OperatorRepresentation) -> None:
        op_repr["n_cores"] = self.n_cores
