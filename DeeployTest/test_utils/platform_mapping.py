# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import onnx_graphsurgeon as gs

from deeploy import DeploymentPlatform, NetworkDeployer, TopologyOptimizer
from deeploy.data_types import Pointer
from deeploy.targets.chimera.platform import ChimeraPlatform
from deeploy.targets.cortexm.platform import CMSISPlatform
from deeploy.targets.gap9.deployer import GAP9Deployer
from deeploy.targets.gap9.platform import GAP9Platform
from deeploy.targets.generic.platform import GenericPlatform
from deeploy.targets.mempool.platform import MemPoolPlatform
from deeploy.targets.neureka.deployer import NeurekaDeployer
from deeploy.targets.neureka.platform import NeurekaPlatform
from deeploy.targets.pulpopen.deployer import PULPDeployer
from deeploy.targets.pulpopen.platform import PULPPlatform
from deeploy.targets.snitch.platform import SnitchPlatform
from deeploy.targets.softhier.platform import SoftHierPlatform
from deeploy.targets.xheep.platform import XHeepPlatform

_SIGNPROP_PLATFORMS = ["Apollo3", "Apollo4", "QEMU-ARM", "Generic", "MemPool", "SoftHier", "Xheep"]
_NONSIGNPROP_PLATFORMS = ["Siracusa", "Siracusa_w_neureka", "PULPOpen", "Snitch", "Chimera", "GAP9", "XDNA2"]
_PLATFORMS = _SIGNPROP_PLATFORMS + _NONSIGNPROP_PLATFORMS

_DEPLOYERS = [
    (NeurekaPlatform, NeurekaDeployer),
    (GAP9Platform, GAP9Deployer),
    (PULPPlatform, PULPDeployer),
    ((CMSISPlatform, ChimeraPlatform, GenericPlatform, MemPoolPlatform, SnitchPlatform, SoftHierPlatform,
      XHeepPlatform), NetworkDeployer),
]


def default_scheduler(graph: gs.Graph):
    return graph.nodes


def map_platform(platform_name: str) -> tuple[DeploymentPlatform, bool]:

    assert platform_name in _PLATFORMS,\
        "Platform's signprop preference is unknown! Add it in platformMapping.py."

    if platform_name in _SIGNPROP_PLATFORMS:
        sign_prop = True
    else:
        sign_prop = False

    if platform_name == "Apollo3" or platform_name == "Apollo4" or platform_name == "QEMU-ARM":
        platform = CMSISPlatform()

    elif platform_name == "MemPool":
        platform = MemPoolPlatform()

    elif platform_name == "Generic":
        platform = GenericPlatform()

    elif platform_name == "Siracusa" or platform_name == "PULPOpen":
        platform = PULPPlatform()

    elif platform_name == "GAP9":
        platform = GAP9Platform()

    elif platform_name == "Siracusa_w_neureka":
        platform = NeurekaPlatform()

    elif platform_name == "Snitch":
        platform = SnitchPlatform()

    elif platform_name == "SoftHier":
        platform = SoftHierPlatform()

    elif platform_name == "Chimera":
        platform = ChimeraPlatform()

    elif platform_name == "XDNA2":
        from deeploy.targets.xdna2.platform import XDNA2Platform
        platform = XDNA2Platform()

    elif platform_name == "Xheep":
        platform = XHeepPlatform()

    else:
        raise RuntimeError(f"Deployment platform {platform_name} is not implemented")

    return platform, sign_prop


def map_deployer(platform: DeploymentPlatform,
                 graph: gs.Graph,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer | None = None,
                 scheduler: Callable | None = None,
                 name: str | None = None,
                 default_channels_first: bool | None = None,
                 deeploy_state_dir: str | None = None,
                 input_offsets: dict[str, int] | None = None) -> NetworkDeployer:

    if scheduler is None:
        scheduler = default_scheduler

    if deeploy_state_dir is None:
        deeploy_state_dir = "deeployStates"

    if name is None:
        name = "DeeployNetwork"

    deployer_cls = next((deployer for platform_cls, deployer in _DEPLOYERS if isinstance(platform, platform_cls)), None)

    if deployer_cls is None:
        # Lazy-import XDNA2 to avoid requiring mlir-aie on non-XDNA2 platforms
        try:
            from deeploy.targets.xdna2.deployer import XDNA2Deployer
            from deeploy.targets.xdna2.platform import XDNA2Platform
        except ImportError:
            raise RuntimeError(f"Deployer for platform {platform} is not implemented")

        if not isinstance(platform, XDNA2Platform):
            raise RuntimeError(f"Deployer for platform {platform} is not implemented")

        deployer_cls = XDNA2Deployer

    return deployer_cls(graph,
                        platform,
                        input_types,
                        lowering_optimizer,
                        scheduler,
                        name = name,
                        default_channels_first = default_channels_first,
                        deeploy_state_dir = deeploy_state_dir,
                        input_offsets = input_offsets)
