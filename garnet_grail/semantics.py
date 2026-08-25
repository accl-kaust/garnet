"""Garnet-owned semantic templates and native Lassen/Lake encoders."""

import re
from dataclasses import dataclass
from typing import Mapping, Tuple

from .model import Allocation, Bind, ComponentSpec, FabricError, Resource, Template


@dataclass(frozen=True)
class PeOperation:
    id: str
    operation: str
    helper: str
    inputs: Tuple[str, ...]
    output: str
    symmetric: bool = False
    required_bind: str = ""
    immediate: bool = False


# This is Lassen's public ``lassen.asm`` vocabulary. The semantic opcode and
# the helper which owns its exact instruction layout intentionally live here,
# never in Grail.
PE_OPERATIONS = (
    PeOperation("add", "ADD", "add", ("data0", "data1"), "res", True),
    PeOperation("sub", "SUB", "sub", ("data0", "data1"), "res"),
    PeOperation("adc", "ADC", "adc", ("data0", "data1", "bit0"), "res"),
    PeOperation("sbc", "SBC", "sbc", ("data0", "data1", "bit0"), "res"),
    PeOperation("muladd", "MUL_ADD", "muladd", ("data0", "data1", "data2"), "res"),
    PeOperation("mulsub", "MUL_SUB", "mulsub", ("data0", "data1", "data2"), "res"),
    PeOperation("mul", "MUL", "umult0", ("data0", "data1"), "res", True),
    PeOperation("mul_hi", "MUL_HI", "umult1", ("data0", "data1"), "res", True),
    PeOperation("mul_hihi", "MUL_HIHI", "umult2", ("data0", "data1"), "res", True),
    PeOperation("smul", "SMUL", "smult0", ("data0", "data1"), "res", True),
    PeOperation("smul_hi", "SMUL_HI", "smult1", ("data0", "data1"), "res", True),
    PeOperation("smul_hihi", "SMUL_HIHI", "smult2", ("data0", "data1"), "res", True),
    PeOperation("and", "AND", "and_", ("data0", "data1"), "res", True),
    PeOperation("or", "OR", "or_", ("data0", "data1"), "res", True),
    PeOperation("xor", "XOR", "xor", ("data0", "data1"), "res", True),
    PeOperation("shl", "SHL", "lsl", ("data0", "data1"), "res"),
    PeOperation("lshr", "LSHR", "lsr", ("data0", "data1"), "res"),
    PeOperation("ashr", "ASHR", "asr", ("data0", "data1"), "res"),
    PeOperation("mulshr", "MULSHR", "mulshr", ("data0", "data1", "data2"), "res"),
    PeOperation("select", "SELECT", "sel", ("data0", "data1", "bit0"), "res"),
    PeOperation("abs", "ABS", "abs", ("data0",), "res"),
    PeOperation("umin", "UMIN", "umin", ("data0", "data1"), "res", True),
    PeOperation("umax", "UMAX", "umax", ("data0", "data1"), "res", True),
    PeOperation("smin", "SMIN", "smin", ("data0", "data1"), "res", True),
    PeOperation("smax", "SMAX", "smax", ("data0", "data1"), "res", True),
    PeOperation("eq", "EQ", "eq", ("data0", "data1"), "res_p", True),
    PeOperation("ne", "NE", "ne", ("data0", "data1"), "res_p", True),
    PeOperation("ult", "ULT", "ult", ("data0", "data1"), "res_p"),
    PeOperation("ule", "ULE", "ule", ("data0", "data1"), "res_p"),
    PeOperation("ugt", "UGT", "ugt", ("data0", "data1"), "res_p"),
    PeOperation("uge", "UGE", "uge", ("data0", "data1"), "res_p"),
    PeOperation("slt", "SLT", "slt", ("data0", "data1"), "res_p"),
    PeOperation("sle", "SLE", "sle", ("data0", "data1"), "res_p"),
    PeOperation("sgt", "SGT", "sgt", ("data0", "data1"), "res_p"),
    PeOperation("sge", "SGE", "sge", ("data0", "data1"), "res_p"),
    PeOperation("fadd", "FADD", "fp_add", ("data0", "data1"), "res", True),
    PeOperation("fsub", "FSUB", "fp_sub", ("data0", "data1"), "res"),
    PeOperation("fmul", "FMUL", "fp_mul", ("data0", "data1"), "res", True),
    PeOperation("fgt", "FGT", "fp_gt", ("data0", "data1"), "res_p"),
    PeOperation("fge", "FGE", "fp_ge", ("data0", "data1"), "res_p"),
    PeOperation("flt", "FLT", "fp_lt", ("data0", "data1"), "res_p"),
    PeOperation("fle", "FLE", "fp_le", ("data0", "data1"), "res_p"),
    PeOperation("feq", "FEQ", "fp_eq", ("data0", "data1"), "res_p", True),
    PeOperation("fne", "FNE", "fp_neq", ("data0", "data1"), "res_p", True),
    PeOperation("fmax", "FMAX", "fp_max", ("data0", "data1"), "res", True),
    PeOperation("frelu", "FRELU", "fp_relu", ("data0",), "res"),
    PeOperation("const", "CONST", "const", (), "res", required_bind="value"),
    PeOperation("lut", "LUT", "lut", ("bit0", "bit1", "bit2"), "res_p", required_bind="value"),
)

# Native immediate modes are separate target templates with the same semantic
# operation. Grail supplies an unencoded integer; Lassen owns mode/opcode bits.
PE_IMMEDIATE_BASES = {
    "add", "sub", "and", "or", "xor", "shl", "lshr", "ashr", "mul",
    "eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge",
}


def pe_component_spec(port_map: Mapping[str, str], pin_widths: Mapping[str, int]):
    resources = tuple(
        Resource(pin, "pin", width=pin_widths[pin])
        for pin in sorted(set(port_map.values()))
        if pin in pin_widths
    )
    pins = {item.id for item in resources}
    templates = []
    encoders = {}
    for operation in PE_OPERATIONS:
        semantic_inputs = tuple(operation.inputs)
        if any(name not in port_map for name in semantic_inputs + (operation.output,)):
            continue
        inputs = tuple((port_map[name], 0) for name in semantic_inputs)
        output = port_map[operation.output]
        if any(pin not in pins for pin, _ in inputs) or output not in pins:
            continue
        allocations = (Allocation("issue", at=0),) + tuple(
            Allocation(pin, at=offset) for pin, offset in inputs + ((output, 1),)
        )
        symmetric = ()
        if operation.symmetric and len(inputs) == 2:
            symmetric = ((inputs[0][0], inputs[1][0]),)
        binds = (
            (Bind(operation.required_bind, "node_literal"),)
            if operation.required_bind
            else ()
        )
        templates.append(
            Template(
                operation.id,
                "exec",
                operation.operation,
                inputs,
                ((output, 1),),
                allocations,
                symmetric,
                binds,
            )
        )
        encoders[operation.id] = operation
        if operation.id in PE_IMMEDIATE_BASES and len(inputs) == 2:
            immediate_pin = "immediate"
            if immediate_pin not in pins:
                width = pin_widths[inputs[1][0]]
                resources += (Resource(immediate_pin, "pin", width=width),)
                pins.add(immediate_pin)
            immediate_id = operation.id + "_immediate"
            immediate_inputs = (inputs[0], (immediate_pin, 0))
            templates.append(
                Template(
                    immediate_id,
                    "exec",
                    operation.operation,
                    immediate_inputs,
                    ((output, 1),),
                    (Allocation("issue", at=0),) + tuple(
                        Allocation(pin, at=offset)
                        for pin, offset in immediate_inputs + ((output, 1),)
                    ),
                    (),
                    (),
                    ((immediate_pin, "value"),),
                )
            )
            encoders[immediate_id] = PeOperation(
                immediate_id,
                operation.operation,
                operation.helper,
                (semantic_inputs[0], "immediate"),
                operation.output,
                immediate=True,
            )
    resources += (Resource("issue", "internal", capacity=1),)
    return (
        ComponentSpec(
            "LassenPE",
            resources,
            tuple(templates),
            {"native": "lassen.asm", "latency": 1},
        ),
        encoders,
    )


def encode_pe(operation: PeOperation, binds: Mapping[str, int]):
    try:
        from lassen import asm
    except ImportError as error:
        raise FabricError("Lassen native assembler is unavailable") from error
    helper = getattr(asm, operation.helper, None)
    if helper is None:
        raise FabricError(f"Lassen assembler has no helper {operation.helper}")
    if operation.required_bind:
        return helper(binds[operation.required_bind])
    if operation.immediate:
        return helper(rb_mode=asm.Mode_t.CONST, rb_const=binds["value"])
    return helper()

def pack_pe(instruction):
    """Assemble one Lassen instruction for native cores that require packed bits."""
    try:
        from peak.assembler import Assembler
    except ImportError as error:
        raise FabricError("Peak native instruction assembler is unavailable") from error
    return Assembler(type(instruction)).assemble(instruction)


@dataclass(frozen=True)
class ControllerContract:
    name: str
    max_dimensions: int
    write: bool = False
    read: bool = False
    mux_write: bool = False
    extras: Tuple[str, ...] = ()

    def binds(self):
        result = [f"{self.name}_enable", f"{self.name}_dimensionality", f"{self.name}_cycle_start"]
        for field in ("extent", "cycle_stride"):
            result.extend(f"{self.name}_{field}_{index}" for index in range(self.max_dimensions))
        if self.write:
            result.append(f"{self.name}_write_enable")
            result.extend(f"{self.name}_write_stride_{index}" for index in range(self.max_dimensions))
        if self.read:
            result.append(f"{self.name}_read_enable")
            result.extend(f"{self.name}_read_stride_{index}" for index in range(self.max_dimensions))
        if self.mux_write:
            result.append(f"{self.name}_mux_write_enable")
            result.extend(f"{self.name}_mux_write_stride_{index}" for index in range(self.max_dimensions))
        result.extend(f"{self.name}_{field}" for field in self.extras)
        return tuple(result)


MEMORY_CONTROLLERS = (
    ControllerContract("in2agg_0", 6, write=True),
    ControllerContract("in2agg_1", 6, write=True),
    ControllerContract(
        "agg2sram_0", 6, write=True, read=True, mux_write=True,
        extras=("controller_mode", "delay", "agg_read_padding"),
    ),
    ControllerContract(
        "agg2sram_1", 6, write=True, read=True, mux_write=True,
        extras=("controller_mode", "delay", "agg_read_padding"),
    ),
    ControllerContract("sram2tb_0", 6, write=True, read=True, mux_write=True),
    ControllerContract("sram2tb_1", 6, write=True, read=True, mux_write=True),
    ControllerContract("tb2out_0", 6, read=True, extras=("tb_share",)),
    ControllerContract("tb2out_1", 6, read=True, extras=("tb_share",)),
    ControllerContract("stencil_valid", 6),
)

POND_CONTROLLERS = (
    ControllerContract("in2regfile_0", 4, write=True),
    ControllerContract("in2regfile_1", 4, write=True),
    ControllerContract("regfile2out_0", 4, read=True),
    ControllerContract("regfile2out_1", 4, read=True),
)


def controller_binds(kind):
    contracts = POND_CONTROLLERS if kind == "pond" else MEMORY_CONTROLLERS
    result = ["stencil_delay", "chain_en", "chain_idx"]
    for contract in contracts:
        result.extend(contract.binds())
    return tuple(result)


def _mode_port_remap(port_remap, modes):
    if not isinstance(port_remap, Mapping):
        raise FabricError("Lake core port remap must be an object")
    if port_remap and all(isinstance(value, str) for value in port_remap.values()):
        return port_remap
    by_name = {str(name).lower(): value for name, value in port_remap.items()}
    selected = []
    for mode in modes:
        mapping = by_name.get(str(mode).lower())
        if mapping is None:
            continue
        if not isinstance(mapping, Mapping):
            raise FabricError(f"Lake mode {mode} port remap must be an object")
        selected.append(mapping)
    if not selected:
        raise FabricError(f"Lake modes {modes} have no semantic port remap")
    result = {}
    for mapping in selected:
        for semantic, native in mapping.items():
            if not isinstance(semantic, str) or not isinstance(native, str):
                raise FabricError("Lake semantic port remap entries must be strings")
            previous = result.get(semantic)
            if previous is not None and previous != native:
                raise FabricError(f"Lake semantic port {semantic} has mode-dependent wiring")
            result[semantic] = native
    return result


def _resolve_native_port(native, native_ports):
    if native in native_ports:
        return native
    matches = [name for name in native_ports if name.endswith(native)]
    if len(matches) != 1:
        raise FabricError(f"Lake semantic port resolves to {len(matches)} native ports: {native}")
    return matches[0]


def controller_component_spec(kind, native_ports, native_to_resource, modes, port_remap):
    resources = tuple(
        Resource(native_to_resource[name], "pin", width=width)
        for name, (_, width) in sorted(native_ports.items())
    )
    resources += (Resource("issue", "internal", capacity=1),)
    remap = _mode_port_remap(port_remap, modes)
    data_ports = {"input": {}, "output": {}}
    for semantic, candidate in sorted(remap.items()):
        match = re.fullmatch(r"data_(in|out)(?:_pond)?_([0-9]+)", semantic.lower())
        if match is None:
            continue
        direction = "input" if match.group(1) == "in" else "output"
        index = int(match.group(2))
        native = _resolve_native_port(candidate, native_ports)
        if native_ports[native][0] != direction:
            raise FabricError(f"Lake semantic port {semantic} has wrong native direction")
        resource = native_to_resource[native]
        previous = data_ports[direction].get(index)
        if previous is not None and previous != resource:
            raise FabricError(f"Lake semantic data port {semantic} is ambiguous")
        data_ports[direction][index] = resource
    stencil_resource = None
    if kind == "memory":
        mappings = [remap]
        if isinstance(port_remap, Mapping):
            mappings.extend(
                value
                for value in port_remap.values()
                if isinstance(value, Mapping)
            )
        for mapping in mappings:
            for semantic, candidate in mapping.items():
                if str(semantic).lower() != "stencil_valid":
                    continue
                native = _resolve_native_port(candidate, native_ports)
                if native_ports[native][0] != "output":
                    raise FabricError("Lake stencil_valid has wrong native direction")
                resource = native_to_resource[native]
                if stencil_resource is not None and stencil_resource != resource:
                    raise FabricError("Lake stencil_valid has mode-dependent wiring")
                stencil_resource = resource
    for direction, indexed in data_ports.items():
        if sorted(indexed) != list(range(len(indexed))):
            raise FabricError(f"Lake {direction} data port indices must be contiguous from zero")
    has_inputs = bool(data_ports["input"])
    has_outputs = bool(data_ports["output"])
    if has_inputs != has_outputs:
        raise FabricError(f"live {kind} mode has an incomplete schedulable data plane")
    if not has_inputs and (kind != "memory" or stencil_resource is None):
        raise FabricError(f"live {kind} mode has no schedulable data input/output ports")
    bind_contract = tuple(
        Bind(name, "node_parameter", parameter=name)
        for name in controller_binds(kind)
    )
    templates = []
    if stencil_resource is not None:
        templates.append(
            Template(
                "configure_i0_o0_valid",
                "exec",
                "MEMORY",
                (),
                ((stencil_resource, 0),),
                (
                    Allocation("issue", at=0),
                    Allocation(stencil_resource, at=0),
                ),
                binds=bind_contract,
                attrs={"modes": ",".join(modes)},
            )
        )
    input_counts = range(1, len(data_ports["input"]) + 1) if has_inputs else ()
    output_counts = range(1, len(data_ports["output"]) + 1) if has_outputs else ()
    for input_count in input_counts:
        inputs = tuple(
            (data_ports["input"][index], 0) for index in range(input_count)
        )
        for output_count in output_counts:
            data_outputs = tuple(
                (data_ports["output"][index], 0) for index in range(output_count)
            )
            valid_options = (
                (False, True) if stencil_resource is not None else (False,)
            )
            for with_valid in valid_options:
                outputs = data_outputs + (
                    ((stencil_resource, 0),) if with_valid else ()
                )
                suffix = "_valid" if with_valid else ""
                templates.append(
                    Template(
                        f"configure_i{input_count}_o{output_count}{suffix}",
                        "exec",
                        "POND" if kind == "pond" else "MEMORY",
                        inputs,
                        outputs,
                        (Allocation("issue", at=0),) + tuple(
                            Allocation(pin, at=offset)
                            for pin, offset in inputs + outputs
                        ),
                        binds=bind_contract,
                        attrs={"modes": ",".join(modes)},
                    )
                )
    return ComponentSpec(
        "GarnetPond" if kind == "pond" else "GarnetMemory",
        resources,
        tuple(templates),
        {"native": "Lake.get_bitstream", "ports": ",".join(sorted(native_to_resource))},
    )


def _deployment_integer(deployment, key, where):
    if key not in deployment:
        raise FabricError(f"{where} requires deployment value {key}")
    value = deployment[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise FabricError(f"deployment {key} must be an integer")
    return value


def encode_controller(kind, binds, deployment, *, input_count, output_count):
    contracts = POND_CONTROLLERS if kind == "pond" else MEMORY_CONTROLLERS
    stencil_delay = binds["stencil_delay"]
    if stencil_delay < 0:
        raise FabricError(f"{kind} stencil_delay must be nonnegative")
    if (
        isinstance(input_count, bool)
        or not isinstance(input_count, int)
        or input_count < 0
        or isinstance(output_count, bool)
        or not isinstance(output_count, int)
        or output_count < 0
    ):
        raise FabricError("controller port counts must be nonnegative integers")
    allowed_deployment = {"init"}
    config = {}
    selected_controllers = (
        (("in2regfile", input_count, "input"), ("regfile2out", output_count, "output"))
        if kind == "pond"
        else (("in2agg", input_count, "input"), ("tb2out", output_count, "output"))
    )
    for prefix, selected_count, direction in selected_controllers:
        for index in range(selected_count):
            name = f"{prefix}_{index}_enable"
            if name not in binds:
                raise FabricError(
                    f"{kind} selected {direction} port {index} has no controller"
                )
            if binds[name] != 1:
                raise FabricError(
                    f"{kind} selected {direction} port {index} requires "
                    f"{prefix}_{index}_enable"
                )
            data_direction = "write" if direction == "input" else "read"
            direction_enable = f"{prefix}_{index}_{data_direction}_enable"
            if direction_enable not in binds or binds[direction_enable] != 1:
                raise FabricError(
                    f"{kind} selected {direction} port {index} requires "
                    f"{direction_enable}"
                )
        for contract in contracts:
            match = re.fullmatch(rf"{prefix}_([0-9]+)", contract.name)
            if match is None:
                continue
            index = int(match.group(1))
            enabled = binds[f"{contract.name}_enable"]
            if enabled not in (0, 1):
                raise FabricError(f"{contract.name}_enable must be 0 or 1")
            if index < selected_count:
                continue
            if enabled:
                raise FabricError(
                    f"{kind} {contract.name} enables disconnected "
                    f"{direction} port {index}"
                )
            for data_direction in ("write", "read", "mux_write"):
                direction_enable = f"{contract.name}_{data_direction}_enable"
                if direction_enable in binds and binds[direction_enable] != 0:
                    raise FabricError(
                        f"{kind} {contract.name} enables disconnected "
                        f"{direction} port {index}"
                    )
    for contract in contracts:
        prefix = contract.name
        enabled = binds[f"{prefix}_enable"]
        if enabled not in (0, 1):
            raise FabricError(f"{prefix}_enable must be 0 or 1")
        if not enabled:
            continue
        dimensions = binds[f"{prefix}_dimensionality"]
        if dimensions < 1 or dimensions > contract.max_dimensions:
            raise FabricError(
                f"{prefix}_dimensionality must be in 1..{contract.max_dimensions}"
            )
        extents = [
            binds[f"{prefix}_extent_{index}"] for index in range(dimensions)
        ]
        if any(value < 1 for value in extents):
            raise FabricError(f"{prefix} enabled extents must be positive")
        entry = {
            "cycle_starting_addr": [binds[f"{prefix}_cycle_start"]],
            "cycle_stride": [
                binds[f"{prefix}_cycle_stride_{index}"]
                for index in range(dimensions)
            ],
            "dimensionality": dimensions,
            "extent": extents,
        }
        for direction, supported in (
            ("write", contract.write),
            ("read", contract.read),
            ("mux_write", contract.mux_write),
        ):
            if not supported:
                continue
            enabled_direction = binds[f"{prefix}_{direction}_enable"]
            if enabled_direction not in (0, 1):
                raise FabricError(f"{prefix}_{direction}_enable must be 0 or 1")
            if not enabled_direction:
                continue
            allowed_deployment.add(f"{prefix}_{direction}_start")
            entry[f"{direction}_data_starting_addr"] = [
                _deployment_integer(
                    deployment, f"{prefix}_{direction}_start", prefix
                )
            ]
            entry[f"{direction}_data_stride"] = [
                binds[f"{prefix}_{direction}_stride_{index}"]
                for index in range(dimensions)
            ]
        native_extra_names = {
            "controller_mode": "mode",
            "delay": "delay",
            "agg_read_padding": "agg_read_padding",
            "tb_share": "tb_share",
        }
        for extra in contract.extras:
            entry[native_extra_names[extra]] = [binds[f"{prefix}_{extra}"]]
        config[prefix] = entry
    result = {
        "mode": "pond" if kind == "pond" else "lake",
        "stencil_delay": stencil_delay,
    }
    if config:
        result["config"] = config
    chain_enable = binds["chain_en"]
    if chain_enable not in (0, 1):
        raise FabricError("chain_en must be 0 or 1")
    if chain_enable:
        result["chain_en"] = chain_enable
        result["chain_idx"] = binds["chain_idx"]
    if "init" in deployment:
        result["init"] = deployment["init"]
    unknown_deployment = sorted(set(deployment) - allowed_deployment)
    if unknown_deployment:
        raise FabricError(
            f"{kind} deployment has unsupported values {unknown_deployment}"
        )
    return result
