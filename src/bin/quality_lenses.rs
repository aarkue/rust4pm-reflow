//! Fitness and precision under the model-based and the OC-DECLARE abstraction, merged into
//! `results/quality.json` under `lenses.<imf|dec>`.

use process_mining::analysis::object_centric::reflow::{reflow_with, ReflowOptions};
use process_mining::core::event_data::object_centric::linked_ocel::SlimLinkedOCEL;
use process_mining::{Importable, OCEL};
use reflow_eval::data::LogData;
use reflow_eval::lenses::{DeclareAbstraction, TreeAbstraction};
use reflow_eval::quality::{replay_tagged, summarize};
use reflow_eval::{logs_dir, results_dir, selected, stem, write};
use serde_json::{json, Value};

fn main() {
    let out_path = results_dir().join("quality.json");
    let mut doc: Value =
        serde_json::from_str(&std::fs::read_to_string(&out_path).expect("run quality first"))
            .unwrap();
    for (_, file) in selected() {
        let stem = stem(file);
        eprintln!("== {stem}");
        let ocel = OCEL::import_from_path(logs_dir().join(file)).expect("import");
        let log = SlimLinkedOCEL::from_ocel(ocel.clone());
        let data = LogData::new(&ocel);
        let opts = ReflowOptions::default();
        let mut lenses = serde_json::Map::new();
        for name in ["imf", "dec"] {
            let result = match name {
                "imf" => reflow_with(&log, &opts, &TreeAbstraction::new(&data)),
                _ => reflow_with(&log, &opts, &DeclareAbstraction::new(&data, &log)),
            };
            let tagged = result.tag(&log);
            eprintln!("  {name}: {} flow cells", result.stats.flow);
            let annotated = summarize(&replay_tagged(&log, &tagged, opts.theta));
            lenses.insert(
                name.into(),
                json!({ "flow_cells": result.stats.flow, "annotated": annotated }),
            );
        }
        doc["logs"][&stem]["lenses"] = Value::Object(lenses);
        write("quality.json", &doc);
    }
}
