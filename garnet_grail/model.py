"""Typed declarations for Garnet's architecture-neutral fabric boundary."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple


class FabricError(ValueError):
    """The live fabric, mapping package, or native lowering is inconsistent."""


@dataclass(frozen=True)
class Resource:
    id: str
    kind: str
    width: Optional[int] = None
    capacity: Optional[int] = None

    def __post_init__(self):
        if not self.id:
            raise FabricError("resource id must not be empty")
        if self.kind == "pin":
            if not isinstance(self.width, int) or self.width < 1 or self.capacity is not None:
                raise FabricError(f"pin {self.id}: needs a positive width and no capacity")
        elif self.kind == "internal":
            if not isinstance(self.capacity, int) or self.capacity < 1 or self.width is not None:
                raise FabricError(f"internal {self.id}: needs positive capacity and no width")
        else:
            raise FabricError(f"resource {self.id}: kind must be pin or internal")

    def to_wire(self):
        result = {"id": self.id, "kind": self.kind}
        result["width" if self.kind == "pin" else "cap"] = (
            self.width if self.kind == "pin" else self.capacity
        )
        return result


@dataclass(frozen=True)
class Allocation:
    resource: str
    units: int = 1
    at: Optional[int] = None
    span: Optional[Tuple[int, int]] = None

    def __post_init__(self):
        if not self.resource or isinstance(self.units, bool) or not isinstance(self.units, int) or self.units < 1:
            raise FabricError("allocation needs a resource and positive integer units")
        if (self.at is None) == (self.span is None):
            raise FabricError(f"allocation {self.resource}: needs exactly one of at or span")
        if self.at is not None and (
            isinstance(self.at, bool) or not isinstance(self.at, int) or self.at < 0
        ):
            raise FabricError(f"allocation {self.resource}: at must be nonnegative")
        if self.span is not None:
            lo, hi = self.span
            if any(isinstance(value, bool) or not isinstance(value, int) for value in self.span) or lo < 0 or hi < lo:
                raise FabricError(f"allocation {self.resource}: invalid span {self.span}")

    def to_wire(self):
        result = {"res": self.resource, "n": self.units}
        result["at" if self.at is not None else "span"] = (
            self.at if self.at is not None else list(self.span)
        )
        return result

@dataclass(frozen=True)
class Bind:
    name: str
    source: str
    parameter: Optional[str] = None

    def __post_init__(self):
        if not self.name or self.source not in ("node_literal", "node_parameter"):
            raise FabricError("bind needs a name and node_literal/node_parameter source")
        if self.source == "node_parameter":
            if not self.parameter:
                raise FabricError(f"node_parameter bind {self.name} needs a parameter key")
        elif self.parameter is not None:
            raise FabricError(f"node_literal bind {self.name} cannot name a parameter")

    def to_wire(self):
        result = {"name": self.name, "source": self.source}
        if self.parameter is not None:
            result["parameter"] = self.parameter
        return result



@dataclass(frozen=True)
class Template:
    id: str
    role: str
    operation: str
    inputs: Tuple[Tuple[str, int], ...] = ()
    outputs: Tuple[Tuple[str, int], ...] = ()
    allocations: Tuple[Allocation, ...] = ()
    symmetric: Tuple[Tuple[str, ...], ...] = ()
    binds: Tuple[Bind, ...] = ()
    immediates: Tuple[Tuple[str, str], ...] = ()
    hop_weight: Optional[int] = None
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.id or self.role not in ("exec", "route") or not self.operation:
            raise FabricError("template needs id, exec/route role, and operation")
        if self.role == "route":
            if len(self.inputs) != 1 or len(self.outputs) != 1:
                raise FabricError(f"route {self.id}: needs one input and one output")
            if not isinstance(self.hop_weight, int) or isinstance(self.hop_weight, bool) or self.hop_weight < 0:
                raise FabricError(f"route {self.id}: needs nonnegative hop_weight")
            if self.binds or self.immediates:
                raise FabricError(f"route {self.id}: cannot declare binds or immediates")
        elif self.hop_weight is not None:
            raise FabricError(f"execution {self.id}: cannot declare hop_weight")
        bind_names = [entry.name for entry in self.binds]
        if len(set(bind_names)) != len(bind_names):
            raise FabricError(f"template {self.id}: duplicate bind")
        immediate_inputs = [entry[0] for entry in self.immediates]
        immediate_binds = [entry[1] for entry in self.immediates]
        if (
            len(set(immediate_inputs)) != len(immediate_inputs)
            or len(set(immediate_binds)) != len(immediate_binds)
            or set(immediate_binds) & set(bind_names)
        ):
            raise FabricError(f"template {self.id}: invalid immediate declaration")
        declared_inputs = {name for name, _ in self.inputs}
        if not set(immediate_inputs) <= declared_inputs:
            raise FabricError(f"template {self.id}: immediate input is not declared")
        for name, offset in self.inputs + self.outputs:
            if not name or isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                raise FabricError(f"template {self.id}: invalid pin timing")
        if any(offset != 0 for _, offset in self.inputs):
            raise FabricError(f"template {self.id}: input offsets must be zero")

    def to_wire(self):
        result = {
            "id": self.id,
            "role": self.role,
            "op": self.operation,
            "ins": [list(item) for item in self.inputs],
            "outs": [list(item) for item in self.outputs],
            "am": [item.to_wire() for item in self.allocations],
        }
        if self.symmetric:
            result["sym"] = [list(group) for group in self.symmetric]
        if self.binds:
            result["binds"] = [bind.to_wire() for bind in self.binds]
        if self.immediates:
            result["immediates"] = [
                {"input": input_pin, "bind": bind}
                for input_pin, bind in self.immediates
            ]
        if self.hop_weight is not None:
            result["hop_weight"] = self.hop_weight
        if self.attrs:
            result["attrs"] = dict(self.attrs)
        return result


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    resources: Tuple[Resource, ...]
    templates: Tuple[Template, ...]
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        resource_ids = [item.id for item in self.resources]
        template_ids = [item.id for item in self.templates]
        if not self.name or len(resource_ids) != len(set(resource_ids)):
            raise FabricError(f"component {self.name}: invalid or duplicate resource id")
        if len(template_ids) != len(set(template_ids)):
            raise FabricError(f"component {self.name}: duplicate template id")
        resources = {item.id: item for item in self.resources}
        pins = {item.id for item in self.resources if item.kind == "pin"}
        for template in self.templates:
            for allocation in template.allocations:
                resource = resources.get(allocation.resource)
                if resource is None:
                    raise FabricError(
                        f"component {self.name} template {template.id}: unknown resource {allocation.resource}"
                    )
                if resource.kind == "internal" and allocation.units > resource.capacity:
                    raise FabricError(
                        f"component {self.name} template {template.id}: isolated allocation exceeds capacity"
                    )
            for pin, _ in template.inputs + template.outputs:
                if pin not in pins:
                    raise FabricError(
                        f"component {self.name} template {template.id}: unknown pin {pin}"
                    )
            for group in template.symmetric:
                if len(group) < 2 or not set(group).issubset({pin for pin, _ in template.inputs}):
                    raise FabricError(f"component {self.name} template {template.id}: invalid symmetry")

    def to_wire(self):
        result = {
            "resources": [resource.to_wire() for resource in self.resources],
            "templates": [template.to_wire() for template in self.templates],
        }
        if self.attrs:
            result["attrs"] = dict(self.attrs)
        return result
