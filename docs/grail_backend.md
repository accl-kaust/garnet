# Grail architecture bridge

`garnet_grail` exports the schedulable data plane of a live, elaborated Garnet
interconnect as `cgra-fabric/1`, then lowers a matching `cgra-mapping/1` package
through Garnet's native route and core encoders.

## Export

```python
from garnet import Garnet
from garnet_grail import GarnetDesign

chip = Garnet(...)
design = GarnetDesign(chip)
design.write_fabric("garnet.fabric.json")
```

A live `Garnet` is the sole architecture authority. The bridge does not reopen
`design_top.json` and does not infer architecture from packed configurations.
It walks every available Canal graph, tile circuit, core, and additional core.
The exported fingerprint covers the structural `fabric` object; `meta` and
`tech` are descriptive and do not affect it.

## Generator variants

The bridge follows the elaborated interconnect, not Garnet CLI intent. In the
current Onyx generator, both sparse and `--dense-only` tile construction use a
fixed four-column rotation of three `p` cores followed by one `m` core.
Consequently, `--mem-ratio` does not change the live Onyx tile mix and must not
be treated as an architecture variant. Amber's separate generator does use its
memory-ratio parameter.

Default sparse Onyx `p` cores are `CoreCombinerCore` instances whose native
mode set includes `alu` alongside sparse modes. The bridge deliberately exports
the native `alu` boundary as Lassen PE templates; it does not advertise the
other sparse modes. Dense-only Onyx continues to export its native
`OnyxDensePE` ALU boundary.

The ready/valid graph's 17-bit native links represent a 16-bit schedulable
payload. The bridge records both widths and exports payload width 16. The
predicate graph remains width 1. Route instances cover core ports, switch-box
nodes, connection-box ports, register muxes, and pipeline registers. A route
into a pipeline register has one-cycle latency; other routes have zero-cycle
latency.

## Direct binds

Every direct bind declares its source explicitly:

```json
{"name": "value", "source": "node_literal"}
{"name": "in2agg_0_extent_0", "source": "node_parameter", "parameter": "in2agg_0_extent_0"}
```

Mapping decisions still provide bind values as decimal strings keyed by bind
name. PE `CONST` and `LUT` use `node_literal`. Lake memory and pond controller
parameters use `node_parameter`; there is no literal fallback.

Fixed controller vectors are flattened to stable scalar names. Unused
controllers, directions, and dimensions are disabled with `*_enable`,
`*_write_enable`/`*_read_enable`/`*_mux_write_enable`, and
`*_dimensionality` binds. Memory and pond templates match live data-port
arities. Memory templates ending in `_valid` expose `stencil_valid` after all
data outputs; `configure_i0_o0_valid` represents valid-only pointwise
execution without allocating data controllers. `stencil_delay` is forwarded
as a nonnegative native parameter.
Unsupported operations and unknown, missing, or extra binds fail before native
configuration is generated.

## Lowering

```python
mapping = json.load(open("mapping.json"))
native = design.lower_mapping(mapping, deployment=deployment)
design.write_bitstream("out.bs", native, glb_tile_mem_size=256 * 1024)
```

Lowering requires the mapping fingerprint and context count to match the live
fabric. Every decision must carry its stable source DFG `node`; no legacy
node-less package is accepted. The bridge validates every instance, template,
time, pin, and bind, then uses `Interconnect.get_node_bitstream_config`,
`configure_placement`, `get_skip_addr`, and the normal Garnet bitstream writer.
Conflicting semantic claims are rejected before encoding. Native configuration
fragments remain ordered for Garnet's compressor: ordinary same-address fields
are OR-composed, while skip-compression SRAM writes may repeat.

`deployment` is an explicit target-side dictionary keyed by the mandatory
source DFG `decision.node` (or `mapping.io.node`), never by a physical fabric
instance. This direct association prohibits signature matching and sidecar
inference. Deployment carries physical facts deliberately outside mapping
binds: Lake local-buffer `*_write_start`, `*_read_start`, and
`*_mux_write_start` addresses, plus optional variable-length SRAM `init`
content. Legacy Pond rejects combining `init` with controller configuration
because its native preload path discards the controller configuration.
Controller and buffer names, configuration addresses, packed words, bitstream
compression, and launch policy never enter `cgra-fabric/1` or
`cgra-mapping/1`.
