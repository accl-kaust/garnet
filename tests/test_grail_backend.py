import os
import subprocess
import sys
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from garnet_grail import (
    FabricError,
    GarnetDesign,
    MappingDecision,
    MappingIO,
    MappingPackage,
)


class SwitchBoxSide(Enum):
    NORTH = 3
    SOUTH = 1
    EAST = 0
    WEST = 2


class SwitchBoxIO(Enum):
    SB_IN = 0
    SB_OUT = 1


class Node:
    def __init__(self, x, y, width):
        self.x = x
        self.y = y
        self.width = width
        self._out = []
        self._in = []

    def add_edge(self, other):
        self._out.append(other)
        other._in.append(self)

    def __iter__(self):
        return iter(self._out)

    def get_conn_in(self):
        return list(self._in)


class PortNode(Node):
    def __init__(self, name, x, y, width):
        super().__init__(x, y, width)
        self.name = name


class SwitchBoxNode(Node):
    def __init__(self, x, y, track, width, side, io):
        super().__init__(x, y, width)
        self.track = track
        self.side = side
        self.io = io


class RegisterNode(Node):
    def __init__(self, name, x, y, track, width):
        super().__init__(x, y, width)
        self.name = name
        self.track = track


class RegisterMuxNode(Node):
    def __init__(self, x, y, track, width, side):
        super().__init__(x, y, width)
        self.track = track
        self.side = side
        self.name = f"{side.value}_{track}"


class FakePort:
    def __init__(self, name):
        self._name = name

    def qualified_name(self):
        return self._name


class FakeTag:
    def __init__(self, name):
        self.tag_name = name


class FakeCore:
    def __init__(self, kind, inputs, outputs):
        self.kind = kind
        self._inputs = [FakePort(name) for name in inputs]
        self._outputs = [FakePort(name) for name in outputs]
        self.ready_valid = True
        self.new_pond = kind == "pond"

    def inputs(self):
        return list(self._inputs)

    def outputs(self):
        return list(self._outputs)

    def name(self):
        return {"pe": "PE", "memory": "MemCore", "pond": "PondCore", "io": "IOCoreReadyValid"}[self.kind]

    def pnr_info(self):
        return {
            "pe": FakeTag("p"),
            "memory": FakeTag("m"),
            "pond": FakeTag("M"),
            "io": [FakeTag("I"), FakeTag("i")],
        }[self.kind]

    def get_modes_supported(self):
        return {"memory": ["UB", "ROM", "stencil_valid"], "pond": ["UB"]}.get(self.kind, [])

    def get_port_remap(self):
        if self.kind == "pe":
            return {
                "alu": {
                    "data0": "PE_input_width_17_num_0",
                    "data1": "PE_input_width_17_num_1",
                    "data2": "PE_input_width_17_num_2",
                    "bit0": "PE_input_width_1_num_0",
                    "bit1": "PE_input_width_1_num_1",
                    "bit2": "PE_input_width_1_num_2",
                    "res": "PE_output_width_17_num_0",
                    "res_p": "PE_output_width_1_num_0",
                }
            }
        if self.kind == "memory":
            return {
                "UB": {
                    "data_in_0": "PE_input_width_17_num_0",
                    "data_out_0": "PE_output_width_17_num_0",
                },
                "STENCIL_VALID": {
                    "stencil_valid": "PE_output_width_1_num_0",
                },
            }
        if self.kind == "pond":
            return {
                "UB": {
                    "data_in_0": "PondTop_input_width_17_num_0",
                    "data_out_0": "PondTop_output_width_17_num_0",
                }
            }
        return {}


class FakeSwitchBox:
    def __init__(self, nodes):
        self._nodes = [node for node in nodes if isinstance(node, SwitchBoxNode)]
        self.registers = {node.name: node for node in nodes if isinstance(node, RegisterNode)}
        self.reg_muxs = {node.name: node for node in nodes if isinstance(node, RegisterMuxNode)}

    def get_all_sbs(self):
        return list(self._nodes)


class FakeGraphTile:
    def __init__(self, x, y, core, nodes, inputs, outputs, additional_cores=()):
        self.x = x
        self.y = y
        self.core = core
        self.additional_cores = [(item, None) for item in additional_cores]
        self.ports = {node.name: node for node in nodes if isinstance(node, PortNode)}
        self.inputs = set(inputs)
        self.outputs = set(outputs)
        self.switchbox = FakeSwitchBox(nodes)


class FakeGraph:
    def __init__(self, width, tiles):
        self.bit_width = width
        self._tiles = {(tile.x, tile.y): tile for tile in tiles}

    def __iter__(self):
        return iter(self._tiles)

    def __getitem__(self, coord):
        return self._tiles[coord]

    def is_original_tile(self, x, y):
        return (x, y) in self._tiles


class FakeTileCircuit:
    def __init__(self, core, additional_cores=()):
        self.core = core
        self.additional_cores = list(additional_cores)


class FakeInterconnect:
    def __init__(self, graphs, tile_circuits):
        self._graphs = graphs
        self.tile_circuits = tile_circuits
        self.route_configs = {}
        self.route_calls = []
        self.placement_calls = []
        self.placement_results = {}

    def get_bit_widths(self):
        return list(self._graphs)

    def get_graph(self, width):
        return self._graphs[width]

    def get_node_bitstream_config(self, source, destination):
        self.route_calls.append((source, destination))
        return list(self.route_configs.get((source, destination), [(0x1000 + len(self.route_calls), 1)]))

    def configure_placement(
        self,
        x,
        y,
        instruction,
        node_name=None,
        pnr_tag=None,
        node_num=None,
        active_core_ports=None,
        **kwargs,
    ):
        self.placement_calls.append(
            {
                "x": x,
                "y": y,
                "instruction": instruction,
                "node_name": node_name,
                "pnr_tag": pnr_tag,
                "node_num": node_num,
                "active_core_ports": active_core_ports,
            }
        )
        return list(self.placement_results.get((x, y, pnr_tag), [(0x2000 + len(self.placement_calls), 2)]))

    def get_skip_addr(self):
        return {0xDEAD}


class FakeGarnet:
    def __init__(self, interconnect):
        self.interconnect = interconnect
        self.width = 3
        self.height = 1
        self.ready_valid = True
        self.io_sides = ["North"]
        self.pond_fix_calls = []
        self.pond_fix_result = []

    def fix_pond_flush_bug(self, placement, routing):
        self.pond_fix_calls.append((placement, routing))
        return list(self.pond_fix_result)


def _tile_network(core, width, *, registered=False, predicate=False, x=0, additional=()):
    suffix = "1" if predicate else "17"
    output = PortNode(f"PE_output_width_{suffix}_num_0", x, 0, width)
    sb_out = SwitchBoxNode(x, 0, 0, width, SwitchBoxSide.EAST, SwitchBoxIO.SB_OUT)
    sb_in = SwitchBoxNode(x, 0, 0, width, SwitchBoxSide.WEST, SwitchBoxIO.SB_IN)
    output.add_edge(sb_out)
    nodes = [output, sb_out, sb_in]
    if predicate:
        alternate = PortNode("predicate_alternate_source", x, 0, width)
        alternate.add_edge(sb_out)
        nodes.append(alternate)
    if registered:
        register = RegisterNode("T0_EAST", x, 0, 0, width)
        mux = RegisterMuxNode(x, 0, 0, width, SwitchBoxSide.EAST)
        sb_out.add_edge(register)
        sb_out.add_edge(mux)
        register.add_edge(mux)
        mux.add_edge(sb_in)
        nodes.extend([register, mux])
    else:
        sb_out.add_edge(sb_in)
    return (
        FakeGraphTile(x, 0, core, nodes, inputs=(), outputs=(output.name,), additional_cores=additional),
        nodes,
    )


def make_live_garnet(
    *, core_kind="pe", registered=True, with_pond=False, core_type=FakeCore
):
    core = core_type(
        core_kind,
        inputs=(
            "PE_input_width_17_num_0", "PE_input_width_17_num_1", "PE_input_width_17_num_2",
            "PE_input_width_1_num_0", "PE_input_width_1_num_1", "PE_input_width_1_num_2",
        ),
        outputs=("PE_output_width_17_num_0", "PE_output_width_1_num_0"),
    )
    pond = FakeCore("pond", ("PondTop_input_width_17_num_0",), ("PondTop_output_width_17_num_0",)) if with_pond else None
    wide_tile, wide_nodes = _tile_network(core, 17, registered=registered, additional=(() if pond is None else (pond,)))
    bit_tile, bit_nodes = _tile_network(core, 1, predicate=True)
    graphs = {1: FakeGraph(1, [bit_tile]), 17: FakeGraph(17, [wide_tile])}
    interconnect = FakeInterconnect(
        graphs,
        {(0, 0): FakeTileCircuit(core, () if pond is None else (pond,))},
    )
    return FakeGarnet(interconnect), interconnect, wide_nodes, bit_nodes


def mapping_document(design, decisions=(), io=(), **updates):
    normalized = []
    for index, decision in enumerate(decisions):
        entry = dict(decision)
        entry.setdefault("node", f"node-{index}")
        normalized.append(entry)
    document = {
        "schema": "cgra-mapping/1",
        "fabric": design.fingerprint,
        "ii": 1,
        "contexts": 1,
        "decisions": normalized,
        "io": list(io),
        "provenance": {"generator": "Grail.emit_mapping/1", "dfg": "focused-test"},
    }
    document.update(updates)
    return document


def find_instance(document, kind, **attrs):
    return next(
        item for item in document["instances"]
        if item["attrs"].get("native_kind") == kind
        and all(item["attrs"].get(key) == value for key, value in attrs.items())
    )


def find_template(document, instance, template):
    return next(
        item for item in document["types"][instance["type"]]["templates"]
        if item["id"] == template
    )


def bind_names(template):
    return {bind["name"] for bind in template.get("binds", [])}


def zero_binds(template):
    return {name: "0" for name in bind_names(template)}


@pytest.fixture
def fake_lassen(monkeypatch):
    asm = ModuleType("lassen.asm")
    asm.Mode_t = SimpleNamespace(CONST="CONST")
    names = (
        "add", "sub", "umult0", "smult0", "lsl", "lsr", "asr", "and_", "or_", "xor",
        "sel", "abs", "umin", "umax", "smin", "smax", "eq", "ne", "ult", "ule", "ugt",
        "uge", "slt", "sle", "sgt", "sge", "fp_add", "fp_mul", "muladd", "const", "lut",
    )
    for name in names:
        setattr(asm, name, lambda *args, _name=name, **kwargs: (_name, args, kwargs))
    lassen = ModuleType("lassen")
    lassen.asm = asm
    monkeypatch.setitem(sys.modules, "lassen", lassen)
    monkeypatch.setitem(sys.modules, "lassen.asm", asm)
    return asm


def test_soc_rtl_defaults_to_onyx_when_which_soc_is_unset(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    git = fake_bin / "git"
    git.write_text(
        "#!/bin/sh\n"
        "[ \"$1\" = clone ] && /usr/bin/mkdir -p \"$3\"\n",
        encoding="utf-8",
    )
    git.chmod(0o755)
    for command in ("make", "cp", "mv"):
        stub = fake_bin / command
        stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        stub.chmod(0o755)
    environment = dict(os.environ)
    environment.pop("WHICH_SOC", None)
    environment["PATH"] = f"{fake_bin}:/usr/bin:/bin"
    script = (
        Path(__file__).parents[1]
        / "mflowgen"
        / "common"
        / "soc-rtl-v2"
        / "run.sh"
    )

    result = subprocess.run(
        ["bash", str(script)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "unbound variable" not in result.stderr


def test_stencil_valid_only_memory_emits_zero_data_controller_template():
    core_type = type(
        "StencilValidOnlyCore",
        (FakeCore,),
        {
            "get_modes_supported": lambda self: ["stencil_valid"],
            "get_port_remap": lambda self: {
                "STENCIL_VALID": {
                    "stencil_valid": "PE_output_width_1_num_0",
                }
            },
        },
    )
    core = core_type("memory", (), ("PE_output_width_1_num_0",))
    valid = PortNode("PE_output_width_1_num_0", 0, 0, 1)
    tile = FakeGraphTile(
        0,
        0,
        core,
        [valid],
        inputs=(),
        outputs=(valid.name,),
    )
    interconnect = FakeInterconnect(
        {1: FakeGraph(1, [tile])},
        {(0, 0): FakeTileCircuit(core)},
    )
    design = GarnetDesign(FakeGarnet(interconnect))
    document = design.fabric_document()
    memory = find_instance(document, "memory")
    template = find_template(document, memory, "configure_i0_o0_valid")
    binds = zero_binds(template)
    binds.update(
        {
            "stencil_valid_enable": "1",
            "stencil_valid_dimensionality": "1",
            "stencil_valid_extent_0": "1",
            "stencil_valid_cycle_stride_0": "1",
        }
    )

    design.lower_mapping(
        mapping_document(
            design,
            decisions=[
                {
                    "node": "valid-node",
                    "instance": memory["id"],
                    "template": template["id"],
                    "time": 0,
                    "binds": binds,
                }
            ],
        ),
        compress=False,
    )

    assert template["ins"] == []
    assert len(template["outs"]) == 1
    instruction = interconnect.placement_calls[-1]["instruction"]
    assert set(instruction["config"]) == {"stencil_valid"}



def test_standard_memory_exposes_pointwise_valid_only_execution():
    garnet, interconnect, _, _ = make_live_garnet(
        core_kind="memory",
        registered=False,
    )
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    memory = find_instance(document, "memory")
    template = find_template(document, memory, "configure_i0_o0_valid")
    binds = zero_binds(template)
    binds.update(
        {
            "stencil_valid_enable": "1",
            "stencil_valid_dimensionality": "1",
            "stencil_valid_extent_0": "1",
            "stencil_valid_cycle_stride_0": "1",
        }
    )

    design.lower_mapping(
        mapping_document(
            design,
            decisions=[
                {
                    "node": "pointwise-valid",
                    "instance": memory["id"],
                    "template": template["id"],
                    "time": 0,
                    "binds": binds,
                }
            ],
        ),
        compress=False,
    )

    instruction = interconnect.placement_calls[-1]["instruction"]
    assert set(instruction["config"]) == {"stencil_valid"}


def test_live_graph_emits_complete_conformant_fabric_with_distinct_bit_and_data_networks():
    garnet, _, wide_nodes, bit_nodes = make_live_garnet()
    design = GarnetDesign(garnet)
    document = design.fabric_document()

    assert document["schema"] == "cgra-fabric/1"
    assert document["meta"]["context_count"] == 1
    assert document["meta"]["fingerprint"] == design.fingerprint
    assert document["attrs"]["context_count"] == 1
    assert {
        item["attrs"]["network_width"] for item in document["instances"]
        if item["attrs"].get("native_kind") == "route"
    } == {1, 16}
    assert any(item["attrs"].get("native_width") == 17 for item in document["instances"])
    route_instances = [item for item in document["instances"] if item["attrs"].get("native_kind") == "route"]
    assert len(route_instances) == len(wide_nodes) + len(bit_nodes)
    assert all(
        template["role"] == "route" and len(template["ins"]) == len(template["outs"]) == 1
        for instance in route_instances
        for template in document["types"][instance["type"]]["templates"]
    )
    pins = [pin for net in document["nets"] for pin in net["pins"]]
    assert len(pins) == len(set(pins))
    assert GarnetDesign(garnet).fingerprint == design.fingerprint


def test_live_control_ports_are_excluded_from_schedulable_fabric():
    garnet, _, _, _ = make_live_garnet()
    tile = garnet.interconnect.get_graph(1)[(0, 0)]
    flush = PortNode("flush", 0, 0, 1)
    tile.ports["flush"] = flush
    tile.inputs = tuple(tile.inputs) + ("flush",)
    garnet.interconnect.tile_circuits[(0, 0)].core._inputs.append(FakePort("flush"))

    document = GarnetDesign(garnet).fabric_document()

    assert all("flush" not in instance["id"] for instance in document["instances"])
    assert all(
        "flush" not in pin
        for net in document["nets"]
        for pin in net["pins"]
    )
    pe = find_instance(document, "pe")
    pe_type = document["types"][pe["type"]]
    assert all(resource["id"] != "flush" for resource in pe_type["resources"])


def test_legacy_pond_with_null_mode_list_uses_native_pond_contract():
    pond_type = type(
        "PondCore",
        (FakeCore,),
        {
            "get_modes_supported": lambda self: None,
            "get_port_remap": lambda self: {
                "data_in_pond_0": "PondTop_input_width_17_num_0",
                "data_out_pond_0": "PondTop_output_width_17_num_0",
            },
        },
    )
    garnet, _, _, _ = make_live_garnet()
    garnet.interconnect.tile_circuits[(0, 0)].additional_cores = [
        pond_type(
            "pond",
            ("PondTop_input_width_17_num_0",),
            ("PondTop_output_width_17_num_0",),
        )
    ]

    document = GarnetDesign(garnet).fabric_document()

    assert find_instance(document, "pond")


def test_pe_mapping_uses_lassen_instruction_and_native_placement_encoder(fake_lassen):
    garnet, interconnect, _, _ = make_live_garnet(registered=False)
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    pe = find_instance(document, "pe")
    find_template(document, pe, "add")

    package = mapping_document(
        design,
        decisions=[{"instance": pe["id"], "template": "add", "time": 0}],
    )
    result = design.lower_mapping(package, compress=False)

    call = interconnect.placement_calls[-1]
    assert call["instruction"][0] == "add"
    assert call["pnr_tag"] == "p"
    assert call["active_core_ports"][f"p{call['node_num']}"]
    assert call["node_name"] == "node-0"
    assert result.bitstream == ((0x2001, 2),)


def test_pe_active_ports_exclude_colocated_pond_ports(fake_lassen):
    garnet, interconnect, _, _ = make_live_garnet(registered=False, with_pond=True)
    tile = interconnect.get_graph(17)[(0, 0)]
    pond_output = PortNode("PondTop_output_width_17_num_0", 0, 0, 17)
    destination = next(
        node for node in tile.switchbox.get_all_sbs()
        if node.io is SwitchBoxIO.SB_OUT
    )
    pond_output.add_edge(destination)
    tile.ports[pond_output.name] = pond_output
    tile.outputs = tuple(tile.outputs) + (pond_output.name,)
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    pe = find_instance(document, "pe")
    route_instance, route_template = design.fabric_ids_for_edge(
        pond_output, destination
    )

    design.lower_mapping(
        mapping_document(
            design,
            decisions=[
                {
                    "node": "pe-node",
                    "instance": pe["id"],
                    "template": "add",
                    "time": 0,
                },
                {
                    "node": "pond-route",
                    "instance": route_instance,
                    "template": route_template,
                    "time": 0,
                },
            ],
        ),
        compress=False,
    )

    call = next(
        item for item in interconnect.placement_calls
        if item["pnr_tag"] == "p"
    )
    active = call["active_core_ports"][f"p{call['node_num']}"]
    assert pond_output.name not in active
    assert all(name.startswith("PE_") for name in active)


def test_core_combiner_receives_native_packed_pe_instruction(
    fake_lassen, monkeypatch
):
    core_type = type("CoreCombinerCore", (FakeCore,), {})
    garnet, interconnect, _, _ = make_live_garnet(
        registered=False,
        core_type=core_type,
    )
    monkeypatch.setattr(
        "garnet_grail.design.pack_pe",
        lambda instruction: ("packed", instruction),
    )
    design = GarnetDesign(garnet)
    pe = find_instance(design.fabric_document(), "pe")

    design.lower_mapping(
        mapping_document(
            design,
            decisions=[
                {
                    "node": "pe-node",
                    "instance": pe["id"],
                    "template": "add",
                    "time": 0,
                }
            ],
        ),
        compress=False,
    )

    assert interconnect.placement_calls[-1]["instruction"][0] == "packed"


def test_predicate_route_resolves_the_native_one_bit_edge():
    garnet, interconnect, _, bit_nodes = make_live_garnet(registered=False)
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    destination = next(node for node in bit_nodes if isinstance(node, SwitchBoxNode) and node.io is SwitchBoxIO.SB_OUT)
    route_instance, template_id = design.fabric_ids_for_edge(bit_nodes[0], destination)

    design.lower_mapping(
        mapping_document(design, decisions=[{"instance": route_instance, "template": template_id, "time": 0}]),
        compress=False,
    )

    assert interconnect.route_calls == [(bit_nodes[0], destination)]
    instance = next(item for item in document["instances"] if item["id"] == route_instance)
    assert instance["attrs"]["network_width"] == 1


def test_registered_track_route_declares_and_lowers_one_cycle_timing():
    garnet, interconnect, wide_nodes, _ = make_live_garnet(registered=True)
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    register = next(node for node in wide_nodes if isinstance(node, RegisterNode))
    mux = next(node for node in wide_nodes if isinstance(node, RegisterMuxNode))
    source = register.get_conn_in()[0]
    register_instance, register_template = design.fabric_ids_for_edge(source, register)
    mux_instance, mux_template = design.fabric_ids_for_edge(register, mux)
    instance = next(item for item in document["instances"] if item["id"] == register_instance)

    assert find_template(document, instance, register_template)["outs"] == [["out", 1]]
    design.lower_mapping(
        mapping_document(
            design,
            decisions=[
                {"instance": register_instance, "template": register_template, "time": 7},
                {"instance": mux_instance, "template": mux_template, "time": 8},
            ],
        ),
        compress=False,
    )
    assert interconnect.route_calls == [(register, mux)]


def test_io_mapping_uses_directional_endpoint_and_native_io_configuration():
    io = FakeCore("io", ("f2io_17", "f2io_1"), ("io2f_17", "io2f_1"))
    input_port = PortNode("io2f_17", 0, 0, 17)
    output_port = PortNode("f2io_17", 0, 0, 17)
    tile = FakeGraphTile(0, 0, io, [input_port, output_port], inputs=("f2io_17",), outputs=("io2f_17",))
    interconnect = FakeInterconnect({17: FakeGraph(17, [tile])}, {(0, 0): FakeTileCircuit(io)})
    design = GarnetDesign(FakeGarnet(interconnect))
    document = design.fabric_document()
    endpoint = find_instance(document, "io", direction="input")

    package = mapping_document(
        design,
        decisions=[{"node": "source", "instance": endpoint["id"], "template": "input", "time": 0}],
        io=[{"node": "source", "instance": endpoint["id"], "time": 0, "direction": "input"}],
    )
    design.lower_mapping(package, deployment={"source": {}}, compress=False)

    assert interconnect.placement_calls[-1]["pnr_tag"] == "I"
    assert interconnect.placement_calls[-1]["node_name"] == "source"
    wrong = mapping_document(
        design,
        io=[{"node": "sink", "instance": endpoint["id"], "time": 0, "direction": "output"}],
    )
    with pytest.raises(FabricError, match="non-output"):
        design.lower_mapping(wrong, compress=False)


def test_pond_mapping_flattens_fixed_semantics_and_gets_addresses_only_from_deployment():
    garnet, interconnect, _, bit_nodes = make_live_garnet(with_pond=True)
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    pond = find_instance(document, "pond")
    template = find_template(document, pond, "configure_i1_o1")
    destination = next(
        node for node in bit_nodes if len(node.get_conn_in()) > 1
    )
    source = destination.get_conn_in()[0]
    route_instance, route_template = design.fabric_ids_for_edge(
        source, destination
    )
    garnet.pond_fix_result = [(0xF00D, 0x10)]
    assert {"stencil_delay", "in2regfile_0_dimensionality", "in2regfile_0_extent_0", "regfile2out_0_cycle_start"} <= bind_names(template)
    assert template["ins"] and template["outs"]
    assert all(bind["source"] == "node_parameter" and bind["parameter"] == bind["name"] for bind in template["binds"])
    binds = zero_binds(template)
    binds.update({
        "in2regfile_0_enable": "1", "in2regfile_0_dimensionality": "1",
        "in2regfile_0_cycle_start": "1", "in2regfile_0_extent_0": "16",
        "in2regfile_0_write_enable": "1", "in2regfile_0_cycle_stride_0": "1", "in2regfile_0_write_stride_0": "1",
        "regfile2out_0_enable": "1", "regfile2out_0_dimensionality": "1",
        "regfile2out_0_cycle_start": "17", "regfile2out_0_extent_0": "16",
        "regfile2out_0_read_enable": "1", "regfile2out_0_cycle_stride_0": "1", "regfile2out_0_read_stride_0": "1",
    })
    package = mapping_document(
        design,
        decisions=[
            {
                "node": "pond-node",
                "instance": pond["id"],
                "template": "configure_i1_o1",
                "time": 0,
                "binds": binds,
            },
            {
                "node": "route-node",
                "instance": route_instance,
                "template": route_template,
                "time": 0,
            },
        ],
    )
    physical_deployment = {
        pond["id"]: {
            "in2regfile_0_write_start": 0,
            "regfile2out_0_read_start": 0,
        }
    }
    with pytest.raises(FabricError, match="DFG nodes"):
        design.lower_mapping(
            package,
            deployment=physical_deployment,
            compress=False,
        )
    deployment = {
        "pond-node": {
            "in2regfile_0_write_start": 0,
            "regfile2out_0_read_start": 0,
        }
    }

    native = design.lower_mapping(package, deployment=deployment, compress=False)

    call = next(
        call for call in interconnect.placement_calls
        if call["pnr_tag"] == "M"
    )
    instruction = call["instruction"]
    assert instruction["mode"] == "pond"
    assert instruction["config"]["regfile2out_0"]["read_data_starting_addr"] == [0]
    assert call["node_name"] == "pond-node"
    assert native.bitstream == (
        (0x1001, 1),
        (0xF00D, 0x10),
        (0x2001, 2),
    )
    placement, routing = garnet.pond_fix_calls[-1]
    assert placement == {"M0": (0, 0)}
    assert list(routing.values()) == [[[source, destination]]]


def test_pond_rejects_preload_combined_with_controller_configuration():
    pond_type = type(
        "PondCore",
        (FakeCore,),
        {
            "get_modes_supported": lambda self: None,
            "get_port_remap": lambda self: {
                "data_in_pond_0": "PondTop_input_width_17_num_0",
                "data_out_pond_0": "PondTop_output_width_17_num_0",
            },
        },
    )
    garnet, interconnect, _, _ = make_live_garnet()
    garnet.interconnect.tile_circuits[(0, 0)].additional_cores = [
        pond_type(
            "pond",
            ("PondTop_input_width_17_num_0",),
            ("PondTop_output_width_17_num_0",),
        )
    ]
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    pond = find_instance(document, "pond")
    template = find_template(document, pond, "configure_i1_o1")

    with pytest.raises(FabricError, match="cannot combine init preload"):
        design.lower_mapping(
            mapping_document(
                design,
                decisions=[
                    {
                        "node": "pond-node",
                        "instance": pond["id"],
                        "template": "configure_i1_o1",
                        "time": 0,
                        "binds": zero_binds(template),
                    }
                ],
            ),
            deployment={"pond-node": {"init": [11, 22]}},
            compress=False,
        )
    assert not interconnect.placement_calls


def test_pond_rejects_controller_for_disconnected_physical_port():
    garnet, _, _, _ = make_live_garnet(with_pond=True)
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    pond = find_instance(document, "pond")
    template = find_template(document, pond, "configure_i1_o1")
    binds = zero_binds(template)
    binds.update(
        {
            "in2regfile_0_enable": "1",
            "in2regfile_0_dimensionality": "1",
            "in2regfile_0_extent_0": "1",
            "regfile2out_0_enable": "1",
            "regfile2out_0_dimensionality": "1",
            "regfile2out_0_extent_0": "1",
            "in2regfile_0_write_enable": "1",
            "regfile2out_0_read_enable": "1",
            "in2regfile_1_enable": "1",
            "in2regfile_1_dimensionality": "1",
            "in2regfile_1_extent_0": "1",
        }
    )

    with pytest.raises(FabricError, match="disconnected input port 1"):
        design.lower_mapping(
            mapping_document(
                design,
                decisions=[
                    {
                        "node": "pond-node",
                        "instance": pond["id"],
                        "template": "configure_i1_o1",
                        "time": 0,
                        "binds": binds,
                    }
                ],
            ),
            compress=False,
        )


def test_selected_pond_ports_require_matching_controllers():
    garnet, _, _, _ = make_live_garnet(with_pond=True)
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    pond = find_instance(document, "pond")
    template = find_template(document, pond, "configure_i1_o1")

    with pytest.raises(
        FabricError,
        match="selected input port 0 requires in2regfile_0_enable",
    ):
        design.lower_mapping(
            mapping_document(
                design,
                decisions=[
                    {
                        "node": "pond-node",
                        "instance": pond["id"],
                        "template": template["id"],
                        "time": 0,
                        "binds": zero_binds(template),
                    }
                ],
            ),
            compress=False,
        )
    binds = zero_binds(template)
    binds.update(
        {
            "in2regfile_0_enable": "1",
            "in2regfile_0_dimensionality": "1",
            "in2regfile_0_extent_0": "1",
            "regfile2out_0_enable": "1",
            "regfile2out_0_dimensionality": "1",
            "regfile2out_0_extent_0": "1",
        }
    )
    with pytest.raises(
        FabricError,
        match="selected input port 0 requires in2regfile_0_write_enable",
    ):
        design.lower_mapping(
            mapping_document(
                design,
                decisions=[
                    {
                        "node": "pond-node",
                        "instance": pond["id"],
                        "template": template["id"],
                        "time": 0,
                        "binds": binds,
                    }
                ],
            ),
            compress=False,
        )


def test_memory_mapping_flattens_fixed_semantics_and_calls_native_lake_encoder():
    garnet, interconnect, _, _ = make_live_garnet(core_kind="memory", registered=False)
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    memory = find_instance(document, "memory")
    template = find_template(document, memory, "configure_i1_o1_valid")
    assert {"stencil_delay", "in2agg_0_extent_0", "in2agg_0_extent_5", "tb2out_0_read_stride_0", "stencil_valid_extent_0"} <= bind_names(template)
    assert template["ins"] and template["outs"]
    assert all(bind["source"] == "node_parameter" and bind["parameter"] == bind["name"] for bind in template["binds"])
    binds = zero_binds(template)
    binds.update({
        "in2agg_0_enable": "1", "in2agg_0_dimensionality": "2",
        "in2agg_0_cycle_start": "0", "in2agg_0_extent_0": "8", "in2agg_0_extent_1": "4",
        "in2agg_0_write_enable": "1", "in2agg_0_cycle_stride_0": "1", "in2agg_0_cycle_stride_1": "8",
        "in2agg_0_write_stride_0": "1", "in2agg_0_write_stride_1": "8",
        "tb2out_0_enable": "1", "tb2out_0_dimensionality": "2",
        "tb2out_0_cycle_start": "4", "tb2out_0_extent_0": "8", "tb2out_0_extent_1": "4",
        "tb2out_0_read_enable": "1", "tb2out_0_cycle_stride_0": "1", "tb2out_0_cycle_stride_1": "8",
        "tb2out_0_read_stride_0": "1", "tb2out_0_read_stride_1": "8",
        "stencil_valid_enable": "1", "stencil_valid_dimensionality": "2",
        "stencil_valid_cycle_start": "905", "stencil_valid_extent_0": "900",
        "stencil_valid_extent_1": "100", "stencil_valid_cycle_stride_0": "1",
        "stencil_valid_cycle_stride_1": "8190",
        "stencil_delay": "3",
    })
    deployment = {
        "memory-node": {"in2agg_0_write_start": 0, "tb2out_0_read_start": 0}
    }

    design.lower_mapping(
        mapping_document(
            design,
            decisions=[{"node": "memory-node", "instance": memory["id"], "template": "configure_i1_o1_valid", "time": 0, "binds": binds}],
        ),
        deployment=deployment,
        compress=False,
    )

    instruction = interconnect.placement_calls[-1]["instruction"]
    assert instruction["mode"] == "lake"
    assert instruction["config"]["in2agg_0"]["cycle_stride"] == [1, 8]
    assert instruction["config"]["tb2out_0"]["read_data_stride"] == [1, 8]
    assert instruction["stencil_delay"] == 3
    assert interconnect.placement_calls[-1]["node_name"] == "memory-node"
    assert instruction["config"]["stencil_valid"]["extent"] == [900, 100]
    disconnected = dict(binds)
    disconnected.update(
        {
            "in2agg_1_enable": "1",
            "in2agg_1_dimensionality": "1",
            "in2agg_1_extent_0": "1",
        }
    )
    with pytest.raises(FabricError, match="disconnected input port 1"):
        design.lower_mapping(
            mapping_document(
                design,
                decisions=[
                    {
                        "node": "memory-node",
                        "instance": memory["id"],
                        "template": "configure_i1_o1_valid",
                        "time": 0,
                        "binds": disconnected,
                    }
                ],
            ),
            deployment=deployment,
            compress=False,
        )


def test_mapping_reader_rejects_malformed_package_and_fingerprint():
    garnet, _, _, _ = make_live_garnet()
    design = GarnetDesign(garnet)
    malformed = mapping_document(design)
    malformed["extra"] = True
    with pytest.raises(FabricError, match="keys must be exactly"):
        MappingPackage.from_dict(malformed)

    node_less = mapping_document(
        design,
        decisions=[{"instance": "x", "template": "y", "time": 0}],
    )
    node_less["decisions"][0].pop("node")
    with pytest.raises(FabricError, match="unsupported or missing"):
        MappingPackage.from_dict(node_less)

    bad_bind = mapping_document(
        design,
        decisions=[{"instance": "x", "template": "y", "time": 0, "binds": {"value": "0x10"}}],
    )
    with pytest.raises(FabricError, match="decimal string"):
        MappingPackage.from_dict(bad_bind)

    with pytest.raises(FabricError, match="node must be a nonempty string"):
        MappingDecision("", "instance", "template", 0)
    with pytest.raises(FabricError, match="binds.value must be an integer"):
        MappingDecision("node", "instance", "template", 0, {"value": True})
    with pytest.raises(FabricError, match="time must be an integer"):
        MappingDecision("node", "instance", "template", -1)
    with pytest.raises(FabricError, match="direction must be input or output"):
        MappingIO("node", "instance", 0, "sideways")

    decision = MappingDecision("node", "instance", "template", 0, {"value": 7})
    io = MappingIO("source", "endpoint", 0, "input")
    with pytest.raises(FabricError, match="provenance.generator"):
        MappingPackage(
            design.fingerprint,
            1,
            1,
            (decision,),
            (io,),
            {"generator": "other", "dfg": "graph"},
        )
    with pytest.raises(FabricError, match="duplicate committed decision"):
        MappingPackage(
            design.fingerprint,
            1,
            1,
            (decision, decision),
            (),
            {"generator": "Grail.emit_mapping/1", "dfg": "graph"},
        )

    with pytest.raises(FabricError, match="does not match"):
        design.lower_mapping(mapping_document(design, fabric="sha256:" + "0" * 64), compress=False)


def test_native_configuration_fragments_or_and_preloads_retain_order(fake_lassen):
    garnet, interconnect, _, _ = make_live_garnet(registered=False)
    design = GarnetDesign(garnet)
    document = design.fabric_document()
    pe = find_instance(document, "pe")
    interconnect.placement_results[(0, 0, "p")] = [
        (0xCAFE, 0x01),
        (0xCAFE, 0x04),
        (0xDEAD, 11),
        (0xDEAD, 22),
    ]

    native = design.lower_mapping(
        mapping_document(
            design,
            decisions=[
                {
                    "node": "pe-node",
                    "instance": pe["id"],
                    "template": "add",
                    "time": 0,
                }
            ],
        ),
        compress=True,
    )

    assert native.bitstream == (
        (0xCAFE, 0x05),
        (0xDEAD, 11),
        (0xDEAD, 22),
    )


def test_native_fragments_from_distinct_claims_or_at_shared_address():
    garnet, interconnect, wide_nodes, bit_nodes = make_live_garnet(registered=True)
    design = GarnetDesign(garnet)
    configurable = {}
    for destination in wide_nodes + bit_nodes:
        for source in destination.get_conn_in():
            if len(destination.get_conn_in()) > 1:
                item = (
                    source,
                    destination,
                    *design.fabric_ids_for_edge(source, destination),
                )
                configurable.setdefault(item[2], item)
    first, second = tuple(configurable.values())[:2]
    interconnect.route_configs[(first[0], first[1])] = [(0xCAFE, 1)]
    interconnect.route_configs[(second[0], second[1])] = [(0xCAFE, 2)]

    native = design.lower_mapping(
        mapping_document(
            design,
            decisions=[
                {"instance": first[2], "template": first[3], "time": 0},
                {"instance": second[2], "template": second[3], "time": 0},
            ],
        ),
        compress=True,
    )

    assert native.bitstream == ((0xCAFE, 3),)


def test_static_route_rejects_multiple_semantic_selections():
    garnet, _, wide_nodes, _ = make_live_garnet(registered=True)
    design = GarnetDesign(garnet)
    destination = next(
        node for node in wide_nodes
        if len(node.get_conn_in()) > 1
    )
    selections = [
        design.fabric_ids_for_edge(source, destination)
        for source in destination.get_conn_in()
    ]

    with pytest.raises(FabricError, match="multiple semantic selections"):
        design.lower_mapping(
            mapping_document(
                design,
                decisions=[
                    {
                        "node": f"route-{index}",
                        "instance": instance,
                        "template": template,
                        "time": 0,
                    }
                    for index, (instance, template) in enumerate(selections)
                ],
            ),
            compress=False,
        )
