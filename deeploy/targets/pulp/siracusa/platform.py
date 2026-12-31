# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.memory_hierarchy import MemoryHierarchy, MemoryLevel
from deeploy.targets.pulp.cluster.bindings import cluster_mapping
from deeploy.targets.pulp.cluster.engine import PULPClusterEngine, PULPEngine
from deeploy.targets.pulp.neureka.bindings import neureka_mapping
from deeploy.targets.pulp.neureka.engine import NeurekaEngine
from deeploy.targets.pulp.neureka.hardware import NEUREKA, NeurekaSoC
from deeploy.targets.pulp.pulpopen.platform import MemoryPULPPlatform, PULPPlatform
from deeploy.targets.pulp.siracusa.templates.allocate_template import siracusa_generic_global_init_template
from deeploy.targets.pulp.soc.buffers import PULPConstantBuffer
from deeploy.targets.pulp.soc.dma.l3_dma import l3_dma_hack
from deeploy.targets.pulp.soc.dma.mchan_dma import MchanDma

siracusa_mapping = cluster_mapping(MchanDma(), l3_dma_hack)

# SCHEREMO: stdint is included before pulp_nn_kernels.h because it is supposed to be included in there, but isn't...
siracusa_include_list = [
    "pmsis.h", "stdint.h", "pulp_nn_kernels.h", "DeeployPULPMath.h", "mchan_siracusa.h", "dory_mem.h", "bsp/ram.h",
    "perf_utils.h"
]

_SIRACUSA_NEUREKA_INIT_CODE = r"""
neureka_siracusa_conf_t conf = {.max_stall = 8};
neureka_nnx_init(neureka_siracusa_get_dev(), &conf);
// neureka_gvsoc_log_activate(neureka_siracusa_get_dev(),
//                            NEUREKA_GVSOC_LOG_LEVEL_ALL,
//                            NEUREKA_GVSOC_LOG_FORMAT_HEXADECIMAL);
"""

SIRACUSA_SOC = NeurekaSoC(header = "neureka_siracusa_bsp.h",
                          device = "neureka_siracusa_get_dev()",
                          init_code = _SIRACUSA_NEUREKA_INIT_CODE,
                          weight_memory_base = 0x10400000,
                          weight_memory_level = "WeightMemory_SRAM",
                          weight_memory_size = 4 * 1024 * 1024)


class SiracusaConstantBuffer(PULPConstantBuffer):
    """PULP constant buffer that can also live in Neureka's weight memory."""

    init_template = siracusa_generic_global_init_template


def siracusa_neureka(enable_strides: bool = False, use_weight_memory: bool = False) -> NeurekaEngine:
    """Build the Neureka engine of Siracusa.

    Parameters
    ----------
    enable_strides : bool
        Whether Neureka runs convolutions with strides other than 1.
    use_weight_memory : bool
        Whether the weights that fit go in Siracusa's weight memory,
        in its `.weightmem_sram` section.

    Returns
    -------
    NeurekaEngine
        Neureka with Siracusa's DMAs and SoC integration.
    """
    return NeurekaEngine("Neureka", neureka_mapping(MchanDma(), l3_dma_hack), NEUREKA, SIRACUSA_SOC, enable_strides,
                         use_weight_memory)


def _siracusa_engines(neureka: NeurekaEngine | None) -> list[PULPEngine]:
    cluster = PULPClusterEngine("PULPCluster", siracusa_mapping, siracusa_include_list)
    return [cluster] if neureka is None else [neureka, cluster]


class SiracusaPlatform(PULPPlatform):
    """Siracusa: the PULP cluster, optionally with Neureka."""

    def __init__(self, neureka: NeurekaEngine | None = None) -> None:
        """Build the Siracusa platform.

        Parameters
        ----------
        neureka : NeurekaEngine | None
            Neureka engine, for example from `siracusa_neureka`. It
            runs the convolutions it supports; the cluster runs the
            rest. None for the cluster alone.
        """
        super().__init__(_siracusa_engines(neureka), constant_buffer = SiracusaConstantBuffer)


class MemorySiracusaPlatform(MemoryPULPPlatform):
    """Siracusa with a memory hierarchy."""

    def __init__(self,
                 memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel,
                 neureka: NeurekaEngine | None = None) -> None:
        """Build the Siracusa platform with a memory hierarchy.

        Parameters
        ----------
        memory_hierarchy : MemoryHierarchy
            Memory levels of the platform.
        default_target_memory_level : MemoryLevel
            Level where kernels read and write their tensors.
        neureka : NeurekaEngine | None
            Neureka engine, as in `SiracusaPlatform`.
        """
        super().__init__(memory_hierarchy,
                         default_target_memory_level,
                         _siracusa_engines(neureka),
                         constant_buffer = SiracusaConstantBuffer)
