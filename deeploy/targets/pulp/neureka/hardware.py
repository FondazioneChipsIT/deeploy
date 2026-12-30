# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass


@dataclass(frozen = True)
class NeurekaVersion:
    """Hardware parameters of a Neureka version.

    Attributes
    ----------
    output_subtile : int
        Height and width of the output subtile the engine computes at
        once.
    cin_subtile_1x1 : int
        Input channels of a subtile in 1x1 mode.
    cin_subtile_3x3 : int
        Input channels of a subtile in 3x3 mode.
    cout_subtile : int
        Output channels of a subtile.
    weight_bandwidth : int
        Weight bits the engine reads at once.
    """

    output_subtile: int
    cin_subtile_1x1: int
    cin_subtile_3x3: int
    cout_subtile: int
    weight_bandwidth: int

    @property
    def weight_bandwidth_bytes(self) -> int:
        """Weight bandwidth in bytes."""
        return self.weight_bandwidth // 8


@dataclass(frozen = True)
class NeurekaSoC:
    """Neureka's integration in one SoC.

    Attributes
    ----------
    header : str
        Header of Neureka's support for the SoC.
    device : str
        C expression that returns the device.
    init_code : str
        C code that initializes the device.
    """

    header: str
    device: str
    init_code: str


NEUREKA = NeurekaVersion(output_subtile = 6,
                         cin_subtile_1x1 = 32,
                         cin_subtile_3x3 = 28,
                         cout_subtile = 32,
                         weight_bandwidth = 256)

SIRACUSA_SOC = NeurekaSoC(header = "neureka_siracusa_bsp.h",
                          device = "neureka_siracusa_get_dev()",
                          init_code = r"""
neureka_siracusa_conf_t conf = {.max_stall = 8};
neureka_nnx_init(neureka_siracusa_get_dev(), &conf);
// neureka_gvsoc_log_activate(neureka_siracusa_get_dev(), NEUREKA_GVSOC_LOG_LEVEL_ALL, NEUREKA_GVSOC_LOG_FORMAT_HEXADECIMAL);
""")
