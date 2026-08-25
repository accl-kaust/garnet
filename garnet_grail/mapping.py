"""Strict reader for Grail's generic ``cgra-mapping/1`` package."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Tuple, Union

from .model import FabricError

MAPPING_SCHEMA = "cgra-mapping/1"


def _integer(value, where, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise FabricError(f"{where} must be an integer >= {minimum}")
    return value


def _string(value, where):
    if not isinstance(value, str) or not value:
        raise FabricError(f"{where} must be a nonempty string")
    return value


def _bind(value, where):
    if not isinstance(value, str):
        raise FabricError(f"{where} must be a decimal string")
    digits = value[1:] if value.startswith("-") else value
    if not digits or not digits.isascii() or not digits.isdecimal():
        raise FabricError(f"{where} must be a decimal string")
    result = 0
    for start in range(0, len(digits), 9):
        chunk = digits[start : start + 9]
        result = result * (10 ** len(chunk)) + int(chunk, 10)
    return -result if value.startswith("-") else result


@dataclass(frozen=True)
class MappingDecision:
    node: str
    instance: str
    template: str
    time: int
    binds: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class MappingIO:
    node: str
    instance: str
    time: int
    direction: str


@dataclass(frozen=True)
class MappingPackage:
    fabric: str
    ii: int
    contexts: int
    decisions: Tuple[MappingDecision, ...]
    io: Tuple[MappingIO, ...]
    provenance: Mapping[str, Any]

    @classmethod
    def from_dict(cls, document):
        if not isinstance(document, dict):
            raise FabricError("mapping package must be an object")
        expected_keys = {
            "schema", "fabric", "ii", "contexts", "decisions", "io", "provenance"
        }
        if set(document) != expected_keys:
            raise FabricError(
                f"mapping package keys must be exactly {sorted(expected_keys)}, got {sorted(document)}"
            )
        if document.get("schema") != MAPPING_SCHEMA:
            raise FabricError(f"unsupported mapping schema {document.get('schema')!r}")
        fabric = _string(document.get("fabric"), "fabric")
        ii = _integer(document.get("ii"), "ii", 1)
        contexts = _integer(document.get("contexts"), "contexts", 1)
        if ii > contexts:
            raise FabricError(f"ii {ii} exceeds declared context capacity {contexts}")

        raw_decisions = document.get("decisions")
        if not isinstance(raw_decisions, list):
            raise FabricError("decisions must be an array")
        decisions = []
        seen = set()
        for index, raw in enumerate(raw_decisions):
            where = f"decisions[{index}]"
            if not isinstance(raw, dict):
                raise FabricError(f"{where} must be an object")
            required = {"node", "instance", "template", "time"}
            if set(raw) not in (required, required | {"binds"}):
                raise FabricError(f"{where} has unsupported or missing fields")
            raw_binds = raw.get("binds", {})
            if not isinstance(raw_binds, dict):
                raise FabricError(f"{where}.binds must be an object")
            binds = {
                _string(name, f"{where}.binds key"): _bind(value, f"{where}.binds.{name}")
                for name, value in raw_binds.items()
            }
            decision = MappingDecision(
                _string(raw.get("node"), f"{where}.node"),
                _string(raw.get("instance"), f"{where}.instance"),
                _string(raw.get("template"), f"{where}.template"),
                _integer(raw.get("time"), f"{where}.time"),
                binds,
            )
            identity = (
                decision.node,
                decision.instance,
                decision.template,
                decision.time,
                tuple(sorted(decision.binds.items())),
            )
            if identity in seen:
                raise FabricError(f"{where} duplicates a committed decision")
            seen.add(identity)
            decisions.append(decision)

        raw_io = document.get("io")
        if not isinstance(raw_io, list):
            raise FabricError("io must be an array")
        io = []
        for index, raw in enumerate(raw_io):
            where = f"io[{index}]"
            if (
                not isinstance(raw, dict)
                or set(raw) != {"node", "instance", "time", "direction"}
                or raw.get("direction") not in ("input", "output")
            ):
                raise FabricError(f"{where} must be an input/output object")
            io.append(
                MappingIO(
                    _string(raw.get("node"), f"{where}.node"),
                    _string(raw.get("instance"), f"{where}.instance"),
                    _integer(raw.get("time"), f"{where}.time"),
                    raw["direction"],
                )
            )

        provenance = document.get("provenance")
        if not isinstance(provenance, dict) or set(provenance) != {"generator", "dfg"}:
            raise FabricError("provenance must contain exactly generator and dfg")
        _string(provenance["generator"], "provenance.generator")
        _string(provenance["dfg"], "provenance.dfg")
        if provenance["generator"] != "Grail.emit_mapping/1":
            raise FabricError("provenance.generator must be Grail.emit_mapping/1")
        return cls(fabric, ii, contexts, tuple(decisions), tuple(io), provenance)

    @classmethod
    def read(cls, source: Union[str, Path]):
        with Path(source).open(encoding="utf-8") as stream:
            return cls.from_dict(json.load(stream))
