# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import DeploymentEngine, ONNXLayer, OperatorRepresentation


class PULPEngine(DeploymentEngine):
    """Engine of a PULP platform, with hooks the PULP deployer calls."""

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

    def annotate(self, op_repr: OperatorRepresentation) -> None:
        op_repr["n_cores"] = self.n_cores
