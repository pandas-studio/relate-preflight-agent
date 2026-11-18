# Development log

Work done during the contest period (from 2026-11-11 18:00 PST). Times are KST.

## 2026-11-18
- Feasibility spikes, run before this repository existed: unmodified Toolgraph 0.4.1 against `relate serve --bolt` (Relate CLI v1.1.0) passed 386 of its 388 Neo4j-path tests; the two failures are a READ access mode that Relate's Bolt surface does not enforce and a missing deprecation notification. Relate's MCP `read_cypher` ran a full-text query and refused five write shapes. Embedded vector and pre-tokenized Korean full-text indexes worked. These will be re-measured with committed probe scripts under `spikes/`.
- Repository created locally.
