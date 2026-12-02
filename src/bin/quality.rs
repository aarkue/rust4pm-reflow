//! Fitness and precision under the ordering abstraction, written to `results/quality.json`.

use process_mining::analysis::object_centric::reflow::{reflow, ReflowOptions};
use reflow_eval::quality::{load, replay_tagged, summarize};
use reflow_eval::{logs_dir, selected, stem, write};
use serde_json::json;

fn main() {
    let mut logs = serde_json::Map::new();
    for (_, file) in selected() {
        let stem = stem(file);
        eprintln!("== {stem}");
        let log = load(&logs_dir().join(file));
        let options = ReflowOptions::default();
        let tagged = reflow(&log, &options).tag(&log);
        let annotated = summarize(&replay_tagged(&log, &tagged, options.theta));
        logs.insert(stem, json!({ "annotated": annotated }));
        write(
            "quality.json",
            &json!({
                "protocol": "per type: IMf 0.2 with guard_empty_cut_parts (reflow_eval::ocpn_options) on the recorded log vs. the reduced model, both aligned (standard costs, max_states 10M) against the recorded flattening; fitness = alignment log fitness, precision = 0.7 escaping-edges precision with EscapingEdgesOptions::pm4py (as pm4py.precision_alignments); means weighted by objects over the types both models score. 'annotated' = annotated net with the non-flow cells as places.",
                "logs": logs,
            }),
        );
    }
}
