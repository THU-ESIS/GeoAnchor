# OSM-SCB

This directory contains the OSM Spatial Cognition Benchmark (OSM-SCB) for
structured geospatial question answering. The paper protocol is provided
alongside the earlier public release.

## Paper protocol

| File | Questions | JSONL records | Subtasks | Content |
| --- | ---: | ---: | ---: | --- |
| `paper_named.jsonl` | 1,704 | 6,816 | 13 | Place names retained |
| `paper_anonymous.jsonl` | 1,729 | 6,916 | 13 | Place names replaced with entity labels |

Each logical question has four answer-option orders, identified by
`rotation_id` 0 through 3. The named evaluation contains 688 Attribute
Retrieval (A), 801 Spatial Relations (R), and 215 Compositional Reasoning (C)
questions. The name-anonymized analysis contains 25 additional R.area
questions. Task identifiers use the A/R/C taxonomy in the paper.

The 13 subtasks are `A.area`, `A.coast`, `A.poi`, `A.coord`, `R.dir`,
`R.area`, `R.dist`, `R.contain`, `R.adj`, `C.hop1`, `C.hop2`, `C.hop3`, and
`C.path`.

## Earlier release

The files `named.jsonl` and `anonymous.jsonl` retain the earlier 12-subtask
release for compatibility. Each contains 1,012 logical questions in four
option orders, or 4,048 records. `id_named.jsonl`, `id_anonymous.jsonl`,
`ood_named.jsonl`, and `ood_anonymous.jsonl` are subsets of that earlier
release. Use `paper_named.jsonl` to reproduce the paper's main evaluation.
