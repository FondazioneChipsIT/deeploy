# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.targets.pulp.cluster.bindings import cluster_transformers
from deeploy.targets.pulp.soc.dma.l3_dma import l3_dma_hack
from deeploy.targets.pulp.soc.dma.mchan_dma import MchanDma

fork_transformer, cluster_transformer = cluster_transformers(MchanDma(), l3_dma_hack)
