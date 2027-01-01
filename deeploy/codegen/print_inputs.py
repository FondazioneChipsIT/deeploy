# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.codegen.introspective_code_transformation import IntrospectiveCodeTransformationMixIn
from deeploy.ir.context import NO_VERBOSITY, CodeGenVerbosity, CodeTransformationPass, ConstantBuffer, ExecutionBlock, \
    NetworkContext, NodeTemplate, StructBuffer, TransientBuffer, VariableBuffer

_debug_print_template = NodeTemplate("""
<%
import numpy as np
accessStr = ""
dimStr = ""
for idx, dim in enumerate(bufferShape):
    accessStr += "[" + f"print_iter_{idx}" + "]"
    if idx > 0:
        dimStr += "[" + f"{dim}" + "]"
formatSpecifier = "%*i"
if "float" in bufferType.referenced_type.type_name or "double" in bufferType.referenced_type.type_name:
    formatSpecifier = "%*.6f"
%>
printf("${nodeName} ${bufferName}: ${bufferType.referenced_type.type_name}, ${bufferShape}, %p\\n", ${bufferName});
% for idx, dim in enumerate(bufferShape):
printf("[");
for (int print_iter_${idx}=0; print_iter_${idx} < ${dim}; print_iter_${idx}++){
% endfor
printf("${formatSpecifier},", 4, ((${bufferType.referenced_type.type_name} (*)${dimStr})${bufferName})${accessStr});
% for dim in bufferShape:
}
printf("], \\n");
%endfor
""")


class _PrintGeneration(CodeTransformationPass, IntrospectiveCodeTransformationMixIn):
    """Base of the passes that print tensors around an operation

    Subclasses choose the tensors in `_prints`, and set `print_after`
    to print after the operation instead of before it.
    """

    print_after = False

    def _prints(self, ctxt: NetworkContext, buffer: VariableBuffer, name: str) -> bool:
        """Return whether to print this tensor

        Parameters
        ----------
        ctxt : NetworkContext
            The network context containing buffer information.
        buffer : VariableBuffer
            The tensor, with references resolved to the buffer they
            point to.
        name : str
            The name of the operation.

        Returns
        -------
        bool
            Whether the pass prints the tensor
        """
        raise NotImplementedError

    def _get_rep_dict(self, ctxt: NetworkContext, ref: str, name: str):
        """Create the template variables to print a tensor

        Parameters
        ----------
        ctxt : NetworkContext
            The network context containing buffer information.
        ref : str
            The reference name of the tensor.
        name : str
            The name of the operation.

        Returns
        -------
        dict or None
            None if the pass does not print the tensor, otherwise the
            buffer name, type and shape and the operation name
        """
        _buf = ctxt.lookup(ref)
        refbuf = _buf

        while hasattr(_buf, "_reference_name"):
            _buf = ctxt.lookup(_buf._reference_name)

        if not self._prints(ctxt, _buf, name):
            return None

        return {"bufferName": refbuf.name, "bufferType": _buf._type, "bufferShape": _buf.shape, "nodeName": name}

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = NO_VERBOSITY) -> tuple[NetworkContext, ExecutionBlock]:
        """Add print statements for the chosen tensors of an operation

        Parameters
        ----------
        ctxt : NetworkContext
            The network context containing buffer and type information.
        execution_block : ExecutionBlock
            The execution block to instrument.
        name : str
            The name of the operation being instrumented.
        verbose : CodeGenVerbosity, optional
            The verbosity level for code generation. Default is _NoVerbosity.

        Returns
        -------
        Tuple[NetworkContext, ExecutionBlock]
            The unchanged network context and the execution block with
            the print statements
        """

        references = self.extract_dynamic_references(ctxt,
                                                     execution_block,
                                                     unroll_structs = True,
                                                     include_global_references = True)

        add = execution_block.add_right if self.print_after else execution_block.add_left
        for ref in references:
            rep = self._get_rep_dict(ctxt, ref, name)
            if rep is not None:
                add(_debug_print_template, rep)

        return ctxt, execution_block


class PrintInputGeneration(_PrintGeneration):
    """
    Code transformation pass for generating debug print statements for input tensors.

    This class extends CodeTransformationPass to automatically insert debug
    printing code that displays the contents of input tensors before operation
    execution. It's useful for debugging, verification, and analysis of neural
    network operations by showing the actual data values being processed.

    The generated print statements include tensor metadata (name, type, shape,
    memory address) and formatted tensor contents with proper indexing for
    multi-dimensional arrays.

    Notes
    -----
    This transformation only processes tensors that are actual inputs to the
    operation (not transient, constant, or struct buffers) and that have the
    operation in their user list. The printing is added before the operation
    execution.

    The generated C code uses nested loops to iterate through all tensor
    dimensions and prints values with appropriate formatting based on the
    data type (integer vs floating-point).
    """

    def _prints(self, ctxt: NetworkContext, buffer: VariableBuffer, name: str) -> bool:
        """Print the non-transient, non-constant, non-struct tensors
        that the operation uses"""
        return not isinstance(buffer, (TransientBuffer, ConstantBuffer, StructBuffer)) and name in buffer._users


class PrintOutputGeneration(_PrintGeneration):
    """
    Code transformation pass for generating debug print statements for output tensors.

    This class extends CodeTransformationPass to automatically insert debug
    printing code that displays the contents of output tensors after operation
    execution. It's useful for debugging, verification, and analysis of neural
    network operations by showing the actual data values produced.

    The class complements PrintInputGeneration by focusing on outputs rather
    than inputs, providing a complete view of data flow through operations.

    Notes
    -----
    This transformation only processes tensors that are actual outputs from
    the operation (not used by the current operation, but either used by
    other operations or global buffers). The printing is added after the
    operation execution.

    Output tensors are identified by checking that the operation is NOT in
    their user list, indicating the operation produces rather than consumes
    the tensor.
    """

    print_after = True

    def _prints(self, ctxt: NetworkContext, buffer: VariableBuffer, name: str) -> bool:
        """Print the non-transient, non-constant, non-struct tensors
        that the operation does not use, unless they are unused
        local tensors"""
        if isinstance(buffer, (TransientBuffer, ConstantBuffer, StructBuffer)) or name in buffer._users:
            return False
        return buffer._users != [] or ctxt.is_global(buffer.name)


class PrintConstantGeneration(_PrintGeneration):
    """
    Code transformation pass for generating debug print statements for constant tensors.

    This class extends CodeTransformationPass to automatically insert debug
    printing code that displays the contents of constant tensors used by
    operations. It's useful for debugging, verification, and analysis of
    neural network weights, biases, and other constant parameters.

    Constant tensors represent model parameters and other immutable data
    that don't change during execution. Printing these values helps verify
    that the correct parameters are loaded and accessible during operation
    execution.

    Notes
    -----
    This transformation only processes ConstantBuffer instances that have
    users (are actually referenced by operations). The printing is added
    before the operation execution to show the constant values being used.

    This is particularly useful for debugging quantization issues, parameter
    loading problems, and weight/bias verification in neural networks.
    """

    def _prints(self, ctxt: NetworkContext, buffer: VariableBuffer, name: str) -> bool:
        """Print the constant tensors that have users"""
        return isinstance(buffer, ConstantBuffer) and buffer._users != []
