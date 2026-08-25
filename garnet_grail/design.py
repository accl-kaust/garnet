"""Live Garnet/Canal fabric discovery and native mapping lowering."""

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Union

from .mapping import MappingPackage
from .model import Allocation, ComponentSpec, FabricError, Resource, Template
from .semantics import (
    controller_component_spec,
    encode_controller,
    encode_pe,
    pe_component_spec,
    pack_pe,
)

FABRIC_SCHEMA = "cgra-fabric/1"
CONTEXT_COUNT = 1


@dataclass(frozen=True)
class NativeBitstream:
    """Conflict-checked native Garnet address/data writes."""

    fabric: str
    ii: int
    bitstream: tuple


@dataclass
class _RuntimeInstance:
    spec: ComponentSpec
    kind: str
    x: Optional[int] = None
    y: Optional[int] = None
    core: object = None
    tag: Optional[str] = None
    node_num: Optional[int] = None
    modes: tuple = ()
    pe_encoders: Optional[dict] = None
    native_ports: Optional[dict] = None
    io_direction: Optional[str] = None


@dataclass(frozen=True)
class _RouteChoice:
    source: object
    destination: object


class GarnetDesign:
    """One elaborated Garnet object owns fabric discovery and native packing.

    ``garnet.interconnect`` is never reconstructed. The bridge walks its live
    Canal graphs and live cores, emits stable IDs, consumes only
    ``cgra-mapping/1` decisions, and calls the object's existing configuration
    APIs. Static spatial configuration has one context.
    """

    def __init__(self, garnet):
        if garnet is None or not hasattr(garnet, "interconnect"):
            raise FabricError("GarnetDesign requires a live Garnet object with interconnect")
        interconnect = garnet.interconnect
        for method in (
            "get_bit_widths",
            "get_graph",
            "get_node_bitstream_config",
            "configure_placement",
            "get_skip_addr",
        ):
            if not callable(getattr(interconnect, method, None)):
                raise FabricError(f"live Garnet interconnect lacks {method}")
        if not callable(getattr(garnet, "fix_pond_flush_bug", None)):
            raise FabricError("live Garnet object lacks fix_pond_flush_bug")
        self.garnet = garnet
        self.interconnect = interconnect
        self._instances = {}
        self._node_instance = {}
        self._edge_ids = {}
        self._route_choices = {}
        self._types = {}
        self._core_records = []
        self._document = self._compose()
        self.fingerprint = self._fingerprint(self._document)
        self._document["meta"]["fingerprint"] = self.fingerprint

    @staticmethod
    def _logical_width(native_width):
        # Canal's ready/valid graph bundles one control bit with a 16-bit data
        # lane. Grail schedules only the data plane; native resolution retains
        # the 17-bit graph object.
        return 16 if native_width == 17 else native_width

    @staticmethod
    def _schedulable_port(name):
        return str(name).lower() not in {
            "clk",
            "clk_en",
            "config",
            "config_en",
            "flush",
            "reset",
            "stall",
        }

    @staticmethod
    def _slug(value):
        result = re.sub(r"[^A-Za-z0-9_]+", "_", str(value)).strip("_").lower()
        return result or "unnamed"

    @staticmethod
    def _enum_name(value):
        return getattr(value, "name", str(value).split(".")[-1]).lower()

    @classmethod
    def _node_key(cls, node, native_width):
        kind = type(node).__name__
        logical_width = cls._logical_width(native_width)
        network = (
            f"w{logical_width}"
            if logical_width == native_width
            else f"w{logical_width}n{native_width}"
        )
        prefix = f"{network}.x{node.x}.y{node.y}"
        if kind == "PortNode":
            detail = "port." + cls._slug(node.name)
        elif kind == "SwitchBoxNode":
            detail = (
                f"sb.t{node.track}.{cls._enum_name(node.side)}."
                f"{cls._enum_name(node.io)}"
            )
        elif kind == "RegisterNode":
            detail = f"reg.t{node.track}.{cls._slug(node.name)}"
        elif kind == "RegisterMuxNode":
            detail = f"rmux.t{node.track}.{cls._enum_name(node.side)}"
        else:
            raise FabricError(
                f"unsupported live Canal node {kind} at ({node.x}, {node.y})"
            )
        return f"route.{prefix}.{detail}"

    @staticmethod
    def _fingerprint(document):
        structural = {
            key: value
            for key, value in document.items()
            if key not in ("meta", "tech")
        }
        canonical = json.dumps(
            structural,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()

    @classmethod
    def _type_id(cls, spec):
        wire = json.dumps(spec.to_wire(), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(wire.encode()).hexdigest()[:12]
        return f"{cls._slug(spec.name)}_{digest}"

    @staticmethod
    def _port_name(port):
        qualified = getattr(port, "qualified_name", None)
        value = qualified() if callable(qualified) else getattr(port, "name", port)
        return str(value)

    @classmethod
    def _port_width(cls, port, name):
        match = re.search(r"width_([0-9]+)", name)
        if match is None:
            match = re.search(r"(?:^|_)(1|16|17)(?:_|$)", name)
        if match is not None:
            return cls._logical_width(int(match.group(1)))
        try:
            width = len(port)
        except TypeError:
            width = getattr(port, "N", None)
        if isinstance(width, int) and not isinstance(width, bool) and width > 0:
            return cls._logical_width(width)
        return None

    @staticmethod
    def _core_list(tile):
        result = []
        main = getattr(tile, "core", None)
        if main is not None:
            result.append(main)
        for entry in getattr(tile, "additional_cores", ()):
            core = entry
            if isinstance(entry, tuple) and entry and hasattr(entry[0], "pnr_info"):
                core = entry[0]
            if core is not None:
                result.append(core)
        return result

    @staticmethod
    def _tags(core):
        info = core.pnr_info()
        if not isinstance(info, list):
            info = [info]
        return tuple(str(item.tag_name) for item in info)

    @classmethod
    def _core_kind(cls, core):
        tags = set(cls._tags(core))
        name = str(core.name()).lower() if callable(getattr(core, "name", None)) else type(core).__name__.lower()
        if tags & {"I", "i", "U", "u", "V", "v"} and not tags & {"p", "m", "M"}:
            return "io"
        if "M" in tags or "pond" in name or bool(getattr(core, "new_pond", False)):
            return "pond"
        if "m" in tags or "mem" in name:
            return "memory"
        if "p" in tags or "pe" in name:
            return "pe"
        raise FabricError(
            f"unsupported live Garnet core {type(core).__name__} with PNR tags {sorted(tags)}"
        )

    @classmethod
    def _core_modes(cls, core, kind):
        get_modes = getattr(core, "get_modes_supported", None)
        raw_modes = get_modes() if callable(get_modes) else ()
        modes = tuple(str(mode) for mode in raw_modes) if raw_modes else ()
        if modes:
            return modes
        # The legacy PondCore predates Lake's get_modes_supported API. Its live
        # class is nevertheless an authoritative fixed UB/pond controller.
        if kind == "pond" and type(core).__name__ == "PondCore":
            return ("pond",)
        raise FabricError(f"live {kind} core {type(core).__name__} declares no native modes")

    @classmethod
    def _native_core_ports(cls, core):
        result = {}
        for direction, accessor in (("input", "inputs"), ("output", "outputs")):
            method = getattr(core, accessor, None)
            if not callable(method):
                continue
            for port in method():
                name = cls._port_name(port)
                if not cls._schedulable_port(name):
                    continue
                width = cls._port_width(port, name)
                if width is None:
                    continue
                previous = result.get(name)
                if previous is not None and previous != (direction, width):
                    raise FabricError(f"core port {name} has inconsistent direction/width")
                result[name] = (direction, width)
        return result

    @classmethod
    def _resource_names(cls, native_ports):
        result = {}
        claimed = {}
        for native in sorted(native_ports):
            resource = cls._slug(native)
            previous = claimed.get(resource)
            if previous is not None and previous != native:
                raise FabricError(
                    f"native core ports {previous} and {native} collide as {resource}"
                )
            claimed[resource] = native
            result[native] = resource
        return result

    @classmethod
    def _pe_port_map(cls, core, native_to_resource):
        result = {}
        get_remap = getattr(core, "get_port_remap", None)
        if callable(get_remap):
            remap = get_remap()
            if isinstance(remap, Mapping):
                alu = remap.get("alu", remap)
                if isinstance(alu, Mapping):
                    for semantic, native in alu.items():
                        if isinstance(native, str) and native in native_to_resource:
                            result[str(semantic)] = native_to_resource[native]
        for semantic in ("data0", "data1", "data2", "bit0", "bit1", "bit2", "res", "res_p"):
            if semantic in result:
                continue
            for native, resource in native_to_resource.items():
                if native == semantic or native.endswith("_" + semantic):
                    result[semantic] = resource
                    break
        return result

    def _add_instance(self, instances, instance_id, spec, attrs, runtime):
        if instance_id in self._instances:
            raise FabricError(f"duplicate target-issued instance id {instance_id}")
        type_id = self._type_id(spec)
        wire = spec.to_wire()
        previous = self._types.get(type_id)
        if previous is not None and previous != wire:
            raise FabricError(f"fabric type digest collision for {type_id}")
        self._types[type_id] = wire
        instances.append({"id": instance_id, "type": type_id, "attrs": attrs})
        runtime.spec = spec
        self._instances[instance_id] = runtime

    def _discover_graphs(self):
        graphs = {}
        nodes = {}
        node_tiles = {}
        native_widths = sorted(self.interconnect.get_bit_widths())
        if not native_widths:
            raise FabricError("live Garnet interconnect has no Canal graphs")
        for native_width in native_widths:
            if isinstance(native_width, bool) or not isinstance(native_width, int) or native_width < 1:
                raise FabricError(f"invalid live graph width {native_width!r}")
            graph = self.interconnect.get_graph(native_width)
            graphs[native_width] = graph
            for coord in sorted(tuple(item) for item in graph):
                x, y = coord
                if hasattr(graph, "is_original_tile") and not graph.is_original_tile(x, y):
                    continue
                tile = graph[coord]
                discovered = []
                discovered.extend(
                    node
                    for name, node in getattr(tile, "ports", {}).items()
                    if self._schedulable_port(name)
                )
                switchbox = getattr(tile, "switchbox", None)
                if switchbox is not None:
                    get_sbs = getattr(switchbox, "get_all_sbs", None)
                    if callable(get_sbs):
                        discovered.extend(get_sbs())
                    discovered.extend(getattr(switchbox, "registers", {}).values())
                    discovered.extend(getattr(switchbox, "reg_muxs", {}).values())
                for node in discovered:
                    key = id(node)
                    if key in nodes and nodes[key][0] != native_width:
                        raise FabricError("one Canal node appears in multiple width graphs")
                    nodes[key] = (native_width, node)
                    node_tiles[key] = tile
        return graphs, nodes, node_tiles, native_widths

    def _route_spec(self, node, predecessors, logical_width):
        latency = 1 if type(node).__name__ == "RegisterNode" else 0
        resources = tuple(
            Resource(f"in{index}", "pin", width=logical_width)
            for index in range(len(predecessors))
        )
        resources += (Resource("out", "pin", width=logical_width),)
        resources += (Resource("mux", "internal", capacity=1),)
        if latency:
            resources += (Resource("register", "internal", capacity=1),)
        templates = []
        for index, _ in enumerate(predecessors):
            allocations = [Allocation("mux", at=0), Allocation(f"in{index}", at=0)]
            allocations.append(Allocation("out", at=latency))
            if latency:
                allocations.append(Allocation("register", span=(0, 1)))
            templates.append(
                Template(
                    f"select_{index}",
                    "route",
                    "ROUTE",
                    ((f"in{index}", 0),),
                    (("out", latency),),
                    tuple(allocations),
                    hop_weight=latency,
                )
            )
        return ComponentSpec(
            f"Canal{type(node).__name__}W{logical_width}N{len(predecessors)}L{latency}",
            resources,
            tuple(templates),
            {
                "native_node": type(node).__name__,
                "network_width": logical_width,
                "latency": latency,
            },
        )

    @staticmethod
    def _pad_spec(direction, width):
        if direction == "input":
            resources = (
                Resource("out", "pin", width=width),
                Resource("issue", "internal", capacity=1),
            )
            template = Template(
                "input",
                "exec",
                "INPUT",
                (),
                (("out", 0),),
                (Allocation("issue", at=0), Allocation("out", at=0)),
            )
        else:
            resources = (
                Resource("in", "pin", width=width),
                Resource("issue", "internal", capacity=1),
            )
            template = Template(
                "output",
                "exec",
                "OUTPUT",
                (("in", 0),),
                (),
                (Allocation("issue", at=0), Allocation("in", at=0)),
            )
        return ComponentSpec(f"GarnetIO{direction.title()}W{width}", resources, (template,))

    def _compose(self):
        graphs, nodes, node_tiles, native_widths = self._discover_graphs()
        instances = []
        links = []
        transport = {}

        # Route resources are the live graph nodes. A core-output PortNode gets
        # one synthetic predecessor pin representing its native core port.
        predecessor_map = {}
        for key, (native_width, node) in nodes.items():
            tile = node_tiles[key]
            predecessors = list(node.get_conn_in())
            is_core_output = (
                type(node).__name__ == "PortNode"
                and node.name in set(getattr(tile, "outputs", ()))
            )
            if is_core_output:
                if predecessors:
                    raise FabricError(f"core output port {node.name} has graph predecessors")
                predecessors = [None]
            predecessors.sort(
                key=lambda item: "" if item is None else self._node_key(item, native_width)
            )
            predecessor_map[key] = tuple(predecessors)
            instance_id = self._node_key(node, native_width)
            logical_width = self._logical_width(native_width)
            spec = self._route_spec(node, predecessors, logical_width)
            self._add_instance(
                instances,
                instance_id,
                spec,
                {
                    "native_kind": "route",
                    "node_kind": type(node).__name__,
                    "network_width": logical_width,
                    "native_width": native_width,
                    "x": node.x,
                    "y": node.y,
                },
                _RuntimeInstance(spec, "route", node.x, node.y),
            )
            self._node_instance[key] = instance_id
            for index, source in enumerate(predecessors):
                template_id = f"select_{index}"
                self._route_choices[(instance_id, template_id)] = _RouteChoice(source, node)
                if source is not None:
                    self._edge_ids[(id(source), id(node))] = (instance_id, template_id)
                    source_instance = self._node_instance.get(id(source))
                    if source_instance is None:
                        source_instance = self._node_key(source, native_width)
                    links.append(
                        (
                            f"{source_instance}.out",
                            f"{instance_id}.in{index}",
                            logical_width,
                        )
                    )

        # Live tile circuits are the authoritative core inventory. One object is
        # emitted once even though Canal has a graph for each network width.
        tag_counts = defaultdict(int)
        core_by_coord = defaultdict(list)
        for (x, y), tile in sorted(self.interconnect.tile_circuits.items()):
            for index, core in enumerate(self._core_list(tile)):
                kind = self._core_kind(core)
                native_ports = self._native_core_ports(core)
                record = {
                    "x": x,
                    "y": y,
                    "index": index,
                    "core": core,
                    "kind": kind,
                    "tags": self._tags(core),
                    "ports": native_ports,
                }
                self._core_records.append(record)
                core_by_coord[(x, y)].append(record)
                if kind == "io":
                    continue
                native_to_resource = self._resource_names(native_ports)
                pin_widths = {
                    native_to_resource[name]: width
                    for name, (_, width) in native_ports.items()
                }
                if kind == "pe":
                    semantic_ports = self._pe_port_map(core, native_to_resource)
                    spec, pe_encoders = pe_component_spec(semantic_ports, pin_widths)
                    if not spec.templates:
                        raise FabricError(
                            f"live PE at ({x}, {y}) exposes no resolvable Lassen templates"
                        )
                    tag = "p"
                    modes = ()
                else:
                    live_modes = self._core_modes(core, kind)
                    if kind == "memory":
                        selected = tuple(
                            mode for mode in live_modes if mode.lower() == "ub"
                        )
                        if not selected:
                            selected = tuple(
                                mode for mode in live_modes if mode.lower() == "lake"
                            )
                        if not selected and live_modes == ("stencil_valid",):
                            selected = live_modes
                    else:
                        selected = tuple(
                            mode for mode in live_modes
                            if mode.lower() in ("pond", "ub")
                        )
                        if not selected and len(live_modes) == 1:
                            selected = live_modes
                    if len(selected) != 1:
                        raise FabricError(
                            f"live {kind} at ({x}, {y}) has no unique supported "
                            f"controller mode in {live_modes}"
                        )
                    modes = selected
                    get_remap = getattr(core, "get_port_remap", None)
                    if not callable(get_remap):
                        raise FabricError(
                            f"live {kind} core at ({x}, {y}) has no semantic port remap"
                        )
                    spec = controller_component_spec(
                        kind,
                        native_ports,
                        native_to_resource,
                        modes,
                        get_remap(),
                    )
                    pe_encoders = None
                    tag = "M" if kind == "pond" else "m"
                node_num = tag_counts[tag]
                tag_counts[tag] += 1
                instance_id = f"core.x{x}.y{y}.{'main' if index == 0 else f'extra{index - 1}'}"
                runtime = _RuntimeInstance(
                    spec,
                    kind,
                    x,
                    y,
                    core,
                    tag,
                    node_num,
                    modes,
                    pe_encoders,
                    native_to_resource,
                )
                self._add_instance(
                    instances,
                    instance_id,
                    spec,
                    {
                        "native_kind": kind,
                        "native_class": type(core).__name__,
                        "pnr_tag": tag,
                        "x": x,
                        "y": y,
                        "slot": index,
                    },
                    runtime,
                )
                record["instance"] = instance_id
                record["runtime"] = runtime

        # Join native core ports to graph PortNodes. IO cores become directional
        # endpoint instances rather than exposing controller/transport state.
        io_counts = defaultdict(int)
        for key, (native_width, node) in sorted(
            nodes.items(), key=lambda item: self._node_key(item[1][1], item[1][0])
        ):
            if type(node).__name__ != "PortNode":
                continue
            tile = node_tiles[key]
            is_output = node.name in set(getattr(tile, "outputs", ()))
            is_input = node.name in set(getattr(tile, "inputs", ()))
            if not (is_output or is_input):
                continue
            matches = []
            for record in core_by_coord[(node.x, node.y)]:
                ports = record["ports"]
                expected = "output" if is_output else "input"
                if node.name in ports and ports[node.name][0] == expected:
                    matches.append(record)
            if len(matches) != 1:
                raise FabricError(
                    f"live graph port {node.name} at ({node.x}, {node.y}) resolves to {len(matches)} cores"
                )
            record = matches[0]
            route_instance = self._node_instance[key]
            logical_width = self._logical_width(native_width)
            if record["kind"] == "io":
                direction = "input" if is_output else "output"
                endpoint = (
                    f"io.x{node.x}.y{node.y}.w{logical_width}."
                    f"{direction}.{self._slug(node.name)}"
                )
                spec = self._pad_spec(direction, logical_width)
                tag = (
                    "i" if native_width == 1 else
                    "u" if "U" in record["tags"] and "I" not in record["tags"] else
                    "v" if "V" in record["tags"] and "I" not in record["tags"] else
                    "I"
                )
                if native_width != 1:
                    tag = tag.upper()
                node_num = io_counts[tag]
                io_counts[tag] += 1
                self._add_instance(
                    instances,
                    endpoint,
                    spec,
                    {
                        "native_kind": "io",
                        "direction": direction,
                        "network_width": logical_width,
                        "native_width": native_width,
                        "native_port": node.name,
                        "x": node.x,
                        "y": node.y,
                    },
                    _RuntimeInstance(
                        spec,
                        "io",
                        node.x,
                        node.y,
                        record["core"],
                        tag,
                        node_num,
                        io_direction=direction,
                    ),
                )
                transport[endpoint] = [node.name, io_counts[tag] - 1]
                if direction == "input":
                    links.append((f"{endpoint}.out", f"{route_instance}.in0", logical_width))
                else:
                    links.append((f"{route_instance}.out", f"{endpoint}.in", logical_width))
                continue

            runtime = record.get("runtime")
            if runtime is None or node.name not in runtime.native_ports:
                raise FabricError(
                    f"schedulable core port {node.name} has no emitted resource at ({node.x}, {node.y})"
                )
            core_ref = f"{record['instance']}.{runtime.native_ports[node.name]}"
            if is_output:
                links.append((core_ref, f"{route_instance}.in0", logical_width))
            else:
                links.append((f"{route_instance}.out", core_ref, logical_width))

        # A producer pin may fan out, but every pin belongs to exactly one net.
        nets_by_source = {}
        pin_owner = {}
        for source, destination, width in sorted(links):
            previous = pin_owner.get(source)
            if previous is not None and previous != source:
                raise FabricError(f"fabric pin {source} belongs to multiple nets")
            pin_owner[source] = source
            previous_source = pin_owner.get(destination)
            if previous_source is not None and previous_source != source:
                raise FabricError(f"fabric pin {destination} belongs to multiple nets")
            pin_owner[destination] = source
            entry = nets_by_source.setdefault(source, {"w": width, "pins": {source}})
            if entry["w"] != width:
                raise FabricError(f"fabric net {source} mixes widths")
            entry["pins"].add(destination)
        nets = [
            {"w": entry["w"], "pins": sorted(entry["pins"])}
            for _, entry in sorted(nets_by_source.items())
            if len(entry["pins"]) >= 2
        ]

        coordinates = list(self.interconnect.tile_circuits)
        cols = max(x for x, _ in coordinates) + 1
        rows = max(y for _, y in coordinates) + 1
        return {
            "schema": FABRIC_SCHEMA,
            "meta": {
                "generator": "StanfordAHA/garnet GarnetDesign",
                "name": "garnet",
                "context_count": CONTEXT_COUNT,
                "data_width": 16,
            },
            "types": dict(sorted(self._types.items())),
            "instances": sorted(instances, key=lambda item: item["id"]),
            "nets": sorted(nets, key=lambda item: tuple(item["pins"])),
            "attrs": {
                "context_count": CONTEXT_COUNT,
                "data_width": 16,
                "native_bit_widths": ",".join(str(width) for width in native_widths),
                "ready_valid": bool(getattr(self.garnet, "ready_valid", False)),
            },
            "transport": {"io_ports": dict(sorted(transport.items()))},
            "grid": {"rows": rows, "cols": cols, "topology": "Canal"},
        }

    def fabric_document(self):
        """Return a detached JSON-safe ``cgra-fabric/1`` document."""
        return json.loads(json.dumps(self._document))

    def write_fabric(self, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            json.dump(self._document, stream, indent=2, sort_keys=True)
            stream.write("\n")
        return path

    def fabric_ids_for_edge(self, source, destination):
        """Resolve one live Canal edge to its stable fabric instance/template IDs."""
        try:
            return self._edge_ids[(id(source), id(destination))]
        except KeyError as error:
            raise FabricError("nodes are not a live edge of this GarnetDesign") from error

    @staticmethod
    def _mapping(mapping):
        if isinstance(mapping, (str, Path)):
            return MappingPackage.read(mapping)
        if isinstance(mapping, Mapping):
            return MappingPackage.from_dict(dict(mapping))
        if isinstance(mapping, MappingPackage):
            return mapping
        raise TypeError("mapping must be MappingPackage, dict, or JSON path")

    @staticmethod
    def _deployment(deployment):
        if deployment is None:
            return {}
        if not isinstance(deployment, Mapping):
            raise TypeError("deployment must be a mapping keyed by DFG node ID")
        result = {}
        for node, values in deployment.items():
            if not isinstance(node, str) or not node or not isinstance(values, Mapping):
                raise FabricError("deployment entries must map nonempty DFG node IDs to objects")
            result[node] = dict(values)
        return result

    @staticmethod
    def _template(runtime, template_id):
        for template in runtime.spec.templates:
            if template.id == template_id:
                return template
        return None

    @staticmethod
    def _expected_binds(template):
        return {bind.name for bind in template.binds} | {
            bind for _, bind in template.immediates
        }

    def _active_ports(self, decisions):
        active = defaultdict(set)
        for decision in decisions:
            route = self._route_choices.get((decision.instance, decision.template))
            if route is not None:
                for node in (route.source, route.destination):
                    if node is not None and type(node).__name__ == "PortNode":
                        active[(node.x, node.y)].add(node.name)
                continue
            runtime = self._instances[decision.instance]
            if runtime.kind != "pe":
                continue
            template = self._template(runtime, decision.template)
            resource_to_native = {
                resource: native for native, resource in runtime.native_ports.items()
            }
            for resource, _ in template.inputs + template.outputs:
                native = resource_to_native.get(resource)
                if native is not None:
                    active[(runtime.x, runtime.y)].add(native)
        return active

    @staticmethod
    def _native_fragments(configs):
        result = []
        for origin, entries in configs:
            if entries is None:
                raise FabricError(f"native encoder {origin} returned no configuration")
            for entry in entries:
                if not isinstance(entry, tuple) or len(entry) != 2:
                    raise FabricError(
                        f"native encoder {origin} returned malformed entry {entry!r}"
                    )
                if any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in entry
                ):
                    raise FabricError(
                        f"native encoder {origin} returned non-integer entry {entry!r}"
                    )
                result.append(entry)
        return result

    def _configure_core(self, runtime, instruction, active_ports, node_name):
        active_key = f"{runtime.tag}{runtime.node_num}"
        active_core_ports = None
        if runtime.kind == "pe":
            ports = sorted(
                name
                for name in active_ports.get((runtime.x, runtime.y), ())
                if name in runtime.native_ports
            )
            if not ports:
                raise FabricError(
                    f"PE {active_key} has no active native ports in committed decisions"
                )
            active_core_ports = {active_key: ports}
        fifo_dump = {
            "input_fifo_bypass": {},
            "output_fifo_bypass": {},
            "prim_outfifo_bypass": {},
        }
        return self.interconnect.configure_placement(
            runtime.x,
            runtime.y,
            instruction,
            node_name=node_name,
            pnr_tag=runtime.tag,
            node_num=runtime.node_num,
            active_core_ports=active_core_ports,
            PE_fifos_bypass_config=None,
            PE_fifos_bypass_dump=fifo_dump,
        )

    def lower_mapping(self, mapping, *, deployment=None, compress=True):
        """Strictly lower one Grail mapping through native Canal/Lake APIs.

        Fixed compile-time Lake/Pond scalars arrive as declared decision binds.
        ``deployment`` is the only explicit side interface: it owns local buffer
        addresses, optional SRAM contents, and IO launch/configuration facts.
        This method never opens ``design_top.json`` and never reconstructs
        semantics from placement, routes, or packed configuration.
        """
        package = self._mapping(mapping)
        deployment = self._deployment(deployment)
        if package.fabric != self.fingerprint:
            raise FabricError(
                f"mapping fabric {package.fabric} does not match Garnet design {self.fingerprint}"
            )
        if package.contexts != CONTEXT_COUNT:
            raise FabricError(
                f"mapping declares {package.contexts} contexts; static Garnet has {CONTEXT_COUNT}"
            )
        if package.ii != 1:
            raise FabricError("static Garnet configuration requires ii=1")

        decisions = sorted(
            package.decisions,
            key=lambda item: (
                item.node,
                item.instance,
                item.template,
                item.time,
                tuple(sorted(item.binds.items())),
            ),
        )
        grouped = defaultdict(list)
        route_decisions = []
        route_by_instance = {}
        io_decisions = []
        for decision in decisions:
            runtime = self._instances.get(decision.instance)
            if runtime is None:
                raise FabricError(f"mapping decision names unknown instance {decision.instance}")
            template = self._template(runtime, decision.template)
            if template is None:
                raise FabricError(
                    f"instance {decision.instance} has no template {decision.template}"
                )
            expected = self._expected_binds(template)
            if set(decision.binds) != expected:
                raise FabricError(
                    f"{decision.instance}.{decision.template} requires binds {sorted(expected)}, "
                    f"got {sorted(decision.binds)}"
                )
            if runtime.kind == "route":
                if decision.instance in route_by_instance:
                    raise FabricError(
                        f"static route {decision.instance} has multiple semantic selections"
                    )
                route_by_instance[decision.instance] = decision
                route_decisions.append(decision)
            elif runtime.kind == "io":
                io_decisions.append(decision)
            else:
                grouped[decision.instance].append(decision)

        io_by_instance = {}
        seen_io_nodes = set()
        for io in package.io:
            runtime = self._instances.get(io.instance)
            if runtime is None or runtime.kind != "io" or runtime.io_direction != io.direction:
                raise FabricError(
                    f"I/O node {io.node} targets non-{io.direction} endpoint {io.instance}"
                )
            if io.instance in io_by_instance or io.node in seen_io_nodes:
                raise FabricError("each mapping.io node and endpoint must be unique")
            io_by_instance[io.instance] = io
            seen_io_nodes.add(io.node)
        io_decision_by_instance = {}
        for decision in io_decisions:
            if decision.instance in io_decision_by_instance:
                raise FabricError(
                    f"static I/O endpoint {decision.instance} has multiple executions"
                )
            io_decision_by_instance[decision.instance] = decision
        if set(io_by_instance) != set(io_decision_by_instance):
            raise FabricError("mapping.io and I/O execution decisions must match exactly")
        for instance_id, io in io_by_instance.items():
            decision = io_decision_by_instance[instance_id]
            if decision.node != io.node or decision.time != io.time:
                raise FabricError(
                    f"I/O decision {instance_id} disagrees with mapping.io node/time"
                )

        execution_nodes = {}
        for instance_id, committed in grouped.items():
            nodes = {decision.node for decision in committed}
            if len(nodes) != 1:
                raise FabricError(
                    f"static core {instance_id} is assigned multiple DFG nodes"
                )
            execution_nodes[instance_id] = next(iter(nodes))
        deployable_nodes = {
            node
            for instance_id, node in execution_nodes.items()
            if self._instances[instance_id].kind in ("memory", "pond")
        } | {io.node for io in io_by_instance.values()}
        unknown_deployment = sorted(set(deployment) - deployable_nodes)
        if unknown_deployment:
            raise FabricError(
                f"deployment names unmapped or non-deployable DFG nodes {unknown_deployment}"
            )

        active_ports = self._active_ports(decisions)
        native_configs = []
        for decision in route_decisions:
            choice = self._route_choices[(decision.instance, decision.template)]
            if choice.source is None:
                continue
            if choice.destination not in choice.source:
                raise FabricError(
                    f"resolved live edge disappeared for {decision.instance}.{decision.template}"
                )
            # Canal creates no mux/config field for a single-predecessor node.
            if len(choice.destination.get_conn_in()) <= 1:
                continue
            entries = self.interconnect.get_node_bitstream_config(
                choice.source, choice.destination
            )
            native_configs.append(
                (f"{decision.instance}.{decision.template}", entries)
            )

        pond_placement = {
            f"M{self._instances[instance_id].node_num}": (
                self._instances[instance_id].x,
                self._instances[instance_id].y,
            )
            for instance_id in grouped
            if self._instances[instance_id].kind == "pond"
        }
        native_routing = {}
        for index, decision in enumerate(route_decisions):
            choice = self._route_choices[(decision.instance, decision.template)]
            if choice.source is not None:
                native_routing[f"route{index}"] = [
                    [choice.source, choice.destination]
                ]
        native_configs.append(
            (
                "fix_pond_flush_bug",
                self.garnet.fix_pond_flush_bug(
                    pond_placement,
                    native_routing,
                ),
            )
        )
        for instance_id, committed in sorted(grouped.items()):
            runtime = self._instances[instance_id]
            signatures = {
                (item.template, tuple(sorted(item.binds.items()))) for item in committed
            }
            if len(signatures) != 1:
                raise FabricError(
                    f"static core {instance_id} has conflicting execution configurations"
                )
            decision = committed[0]
            if runtime.kind == "pe":
                operation = runtime.pe_encoders[decision.template]
                instruction = encode_pe(operation, decision.binds)
                if type(runtime.core).__name__ == "CoreCombinerCore":
                    instruction = pack_pe(instruction)
            elif runtime.kind in ("memory", "pond"):
                if runtime.kind == "memory":
                    exposes_valid = decision.template.endswith("_valid")
                    enables_valid = decision.binds["stencil_valid_enable"]
                    if enables_valid not in (0, 1) or bool(enables_valid) != exposes_valid:
                        raise FabricError(
                            f"{decision.instance}.{decision.template} stencil_valid "
                            "output disagrees with stencil_valid_enable"
                        )
                match = re.fullmatch(
                    r"configure_i([0-9]+)_o([0-9]+)(?:_valid)?",
                    decision.template,
                )
                if match is None:
                    raise FabricError(
                        f"controller template {decision.template} has invalid port selection"
                    )
                controller_deployment = deployment.get(decision.node, {})
                if (
                    runtime.kind == "pond"
                    and type(runtime.core).__name__ == "PondCore"
                    and "init" in controller_deployment
                ):
                    raise FabricError(
                        "legacy Pond native encoder cannot combine init preload "
                        "with controller configuration"
                    )
                instruction = encode_controller(
                    runtime.kind,
                    decision.binds,
                    controller_deployment,
                    input_count=int(match.group(1)),
                    output_count=int(match.group(2)),
                )
            else:
                raise FabricError(f"unsupported execution kind {runtime.kind}")
            entries = self._configure_core(
                runtime,
                instruction,
                active_ports,
                decision.node,
            )
            native_configs.append((instance_id, entries))

        for instance_id, io in sorted(io_by_instance.items()):
            runtime = self._instances[instance_id]
            instruction = deployment.get(io.node, {})
            entries = self._configure_core(
                runtime, instruction, active_ports, io.node
            )
            native_configs.append((instance_id, entries))

        bitstream = self._native_fragments(native_configs)
        if compress:
            try:
                from cgra import compress_config_data
            except ImportError as error:
                raise FabricError("Garnet native bitstream compressor is unavailable") from error
            bitstream = compress_config_data(
                bitstream,
                skip_compression=self.interconnect.get_skip_addr(),
            )
        return NativeBitstream(self.fingerprint, package.ii, tuple(bitstream))

    def write_bitstream(self, path, native, glb_tile_mem_size):
        """Write with Garnet's existing capacity check and bitstream format."""
        if isinstance(native, NativeBitstream):
            if native.fabric != self.fingerprint:
                raise FabricError("native bitstream belongs to a different Garnet design")
            bitstream = native.bitstream
        else:
            bitstream = tuple(native)
        if (
            isinstance(glb_tile_mem_size, bool)
            or not isinstance(glb_tile_mem_size, int)
            or glb_tile_mem_size < 1
        ):
            raise FabricError("glb_tile_mem_size must be a positive integer")
        try:
            from garnet import write_out_bitstream
        except ImportError as error:
            raise FabricError("Garnet native bitstream writer is unavailable") from error
        write_out_bitstream(str(path), list(bitstream), glb_tile_mem_size)
        return Path(path)
