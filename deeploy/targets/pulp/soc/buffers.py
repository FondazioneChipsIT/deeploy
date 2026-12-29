# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy import ConstantBuffer, NodeTemplate, StructBuffer, TransientBuffer, VariableBuffer
from deeploy.stdlib.templates import allocate_template as basic_allocate_template
from deeploy.targets.pulp.soc.templates import allocate_template, free_template


class PULPVariableBuffer(VariableBuffer):

    init_template = allocate_template.pulp_l2_init_template
    # allocTemplate = AllocateTemplate.pulpL2AllocateTemplate
    # deallocTemplate = FreeTemplate.pulpL2LocalTemplate

    alloc_template = allocate_template.pulp_generic_allocate
    dealloc_template = free_template.pulp_generic_free

    def _buffer_representation(self):

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        return {
            "type": self._instance,
            "name": self.name,
            "size": int(np.prod(self.shape)),
            "_memoryLevel": memory_level
        }


class PULPTransientBuffer(TransientBuffer):

    init_template = allocate_template.pulp_l2_init_template
    alloc_template = allocate_template.pulp_generic_allocate
    dealloc_template = free_template.pulp_generic_free

    # allocTemplate = AllocateTemplate.pulpL2AllocateTemplate
    # deallocTemplate = FreeTemplate.pulpL2GlobalTemplate

    def _buffer_representation(self):

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        return {"type": self._type, "name": self.name, "size": self.size, "_memoryLevel": memory_level}


class PULPConstantBuffer(ConstantBuffer):

    init_template = allocate_template.pulp_generic_global_init_template
    alloc_template = allocate_template.pulp_l2_global_allocate_template
    dealloc_template = free_template.pulp_l2_global_template

    def _buffer_representation(self):
        op_repr = super()._buffer_representation()

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        op_repr["_memoryLevel"] = memory_level

        return op_repr


class PULPStructBuffer(StructBuffer):

    init_template = basic_allocate_template.reference_struct_init_template
    alloc_template = basic_allocate_template.reference_struct_allocate_template
    dealloc_template = NodeTemplate("")
