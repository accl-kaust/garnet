"""Garnet-owned semantic templates and native Lassen/Lake encoders."""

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
            result.extend(f"{self.name}_write_stride_{index}" for index in range(self.max_dimensions))
        if self.read:
            result.extend(f"{self.name}_read_stride_{index}" for index in range(self.max_dimensions))
        if self.mux_write:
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
    ControllerContract("sram2tb_0", 6, write=True, read=True),
    ControllerContract("sram2tb_1", 6, write=True, read=True),
    ControllerContract("tb2out_0", 6, read=True, extras=("tb_share",)),
    ControllerContract("tb2out_1", 6, read=True, extras=("tb_share",)),
)

POND_CONTROLLERS = (
    ControllerContract("in2regfile_0", 4, write=True),
    ControllerContract("in2regfile_1", 4, write=True),
    ControllerContract("regfile2out_0", 4, read=True),
    ControllerContract("regfile2out_1", 4, read=True),
)


def controller_binds(kind):
    contracts = POND_CONTROLLERS if kind == "pond" else MEMORY_CONTROLLERS
    result = ["mode", "chain_en", "chain_idx"]
    for contract in contracts:
        result.extend(contract.binds())
    return tuple(result)


def controller_component_spec(kind, pins, modes):
    resources = tuple(Resource(name, "pin", width=width) for name, width in sorted(pins.items()))
    resources += (Resource("issue", "internal", capacity=1),)
    pin_names = tuple(name for name, _ in sorted(pins.items()))
    template = Template(
        "configure",
        "exec",
        "POND" if kind == "pond" else "MEMORY",
        (),
        (),
        (Allocation("issue", at=0),),
        binds=tuple(
            Bind(name, "node_parameter", parameter=name)
            for name in controller_binds(kind)
        ),
        attrs={"modes": ",".join(modes)},
    )
    return ComponentSpec(
        "GarnetPond" if kind == "pond" else "GarnetMemory",
        resources,
        (template,),
        {"native": "Lake.get_bitstream", "ports": ",".join(pin_names)},
    )


def _deployment_integer(deployment, key, where):
    if key not in deployment:
        raise FabricError(f"{where} requires deployment value {key}")
    value = deployment[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise FabricError(f"deployment {key} must be an integer")
    return value


def encode_controller(kind, modes, binds, deployment):
    contracts = POND_CONTROLLERS if kind == "pond" else MEMORY_CONTROLLERS
    mode_index = binds["mode"]
    if mode_index < 0 or mode_index >= len(modes):
        raise FabricError(
            f"{kind} mode index {mode_index} is outside live modes 0..{len(modes) - 1}"
        )
    config = {}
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
        extents = [binds[f"{prefix}_extent_{index}"] for index in range(dimensions)]
        if any(value < 1 for value in extents):
            raise FabricError(f"{prefix} enabled extents must be positive")
        entry = {
            "cycle_starting_addr": [binds[f"{prefix}_cycle_start"]],
            "cycle_stride": [binds[f"{prefix}_cycle_stride_{index}"] for index in range(dimensions)],
            "dimensionality": dimensions,
            "extent": extents,
        }
        if contract.write:
            entry["write_data_starting_addr"] = [
                _deployment_integer(deployment, f"{prefix}_write_start", prefix)
            ]
            entry["write_data_stride"] = [
                binds[f"{prefix}_write_stride_{index}"] for index in range(dimensions)
            ]
        if contract.read:
            entry["read_data_starting_addr"] = [
                _deployment_integer(deployment, f"{prefix}_read_start", prefix)
            ]
            entry["read_data_stride"] = [
                binds[f"{prefix}_read_stride_{index}"] for index in range(dimensions)
            ]
        if contract.mux_write:
            entry["mux_write_data_starting_addr"] = [
                _deployment_integer(deployment, f"{prefix}_mux_write_start", prefix)
            ]
            entry["mux_write_data_stride"] = [
                binds[f"{prefix}_mux_write_stride_{index}"] for index in range(dimensions)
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
    result = {"mode": modes[mode_index]}
    if config:
        result["config"] = config
    if binds["chain_en"]:
        result["chain_en"] = binds["chain_en"]
        result["chain_idx"] = binds["chain_idx"]
    if "init" in deployment:
        result["init"] = deployment["init"]
    return result
