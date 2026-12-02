# Reflow evaluation

This repository holds the evaluation of the paper "Not Every Object Flows: Preprocessing Object-Centric Event Data Based on Relationships and Behavior".
Reflow itself is implemented in the `reflow` module of the `process_mining` crate in Rust4PM (https://github.com/aarkue/rust4pm).
The binaries here run it on nine logs and write the numbers of the paper to `results/`.

## Logs

The binaries read the logs from `logs/` under the file names below (`REFLOW_LOGS` overrides the directory).
`bpic2017-no-W.xml.gz` is included in this repository.
The other eight are the OCEL 2.0 XML files from the OCEL 2.0 standard site; rename a download where its file name differs from the table.

| File | Log | Source |
|---|---|---|
| `01_o2c.xml` | LRMS order-to-cash | https://www.ocel-standard.org/ |
| `02_p2p.xml` | LRMS procure-to-pay | https://www.ocel-standard.org/ |
| `03_hiring.xml` | LRMS hiring | https://www.ocel-standard.org/ |
| `04_hospital.xml` | LRMS hospital | https://www.ocel-standard.org/ |
| `ocel2-p2p-updated.xml` | Procure-to-Pay | https://www.ocel-standard.org/ |
| `ContainerLogistics.xml` | Container Logistics | https://www.ocel-standard.org/ |
| `socel2_hinge.xml` | Hinge | https://www.ocel-standard.org/ |
| `order-management.xml` | Order Management | https://www.ocel-standard.org/ |
| `bpic2017-no-W.xml.gz` | BPIC2017 | https://data.4tu.nl/articles/_/12696884/1 |

`bpic2017-no-W.xml.gz` is an OCEL 2.0 conversion of the BPI Challenge 2017 log (https://data.4tu.nl/articles/_/12696884/1, CC BY 4.0) with the object types `Application`, `Offer` and `Case_R`, without the `W_` events.

## Running

Each binary writes one file to `results/` (`REFLOW_RESULTS` overrides the directory).

- `cargo run --release --bin cross` writes `results/cross.json`, the numbers of Table 1 with the deletion baseline and the orderings.
- `cargo run --release --bin expansion` writes `results/expansion.json`, the expansion case.
- `cargo run --release --bin quality` writes `results/quality.json`, the fitness and precision under the ordering abstraction.
- `cargo run --release --bin quality_lenses` adds the fitness and precision under the model-based and the OC-DECLARE abstraction to `results/quality.json`. Run it after `quality`.
- `cargo run --release --bin runtime` writes `results/runtime.json`, the runtimes and participation counts. Run it on an idle machine.
- `cargo run --release --bin ground_truth` writes `results/ground_truth.json`, the check against the orderings that the generating nets of Order Management and Container Logistics enforce, listed in `ground_truth/`.
