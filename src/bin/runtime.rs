//! Runtimes as the median of three runs, and participation counts, written to
//! `results/runtime.json`. Other load on the machine changes the times.

use std::time::Instant;

use process_mining::analysis::object_centric::reflow::{reflow, ReflowOptions};
use process_mining::core::process_models::object_centric::ocdfg::discover_ocdfg;
use process_mining::discovery::object_centric::ocpn::discover_ocpn_from;
use reflow_eval::quality::{load, participations};
use reflow_eval::{expansion_options, logs_dir, ocpn_options, selected, stem, write};
use serde_json::json;

fn median3<T>(mut f: impl FnMut() -> T) -> (f64, T) {
    let mut times = [0.0f64; 3];
    let mut last = None;
    for t in &mut times {
        let t0 = Instant::now();
        let r = f();
        *t = t0.elapsed().as_secs_f64();
        last = Some(r);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (times[1], last.unwrap())
}

fn main() {
    let mut logs = Vec::new();
    let (mut rec_total, mut red_total) = (0usize, 0usize);
    for (_, file) in selected() {
        let stem = stem(file);
        let path = logs_dir().join(file);
        let (import_s, log) = median3(|| load(&path));
        let (reflow_s, result) = median3(|| reflow(&log, &ReflowOptions::default()));
        let (expand_s, _) = median3(|| reflow(&log, &expansion_options()));
        let flow = result.flow_log(&log);
        let (ocpn_rec, _) = median3(|| discover_ocpn_from(&log, ocpn_options()));
        let (ocpn_red, _) = median3(|| discover_ocpn_from(&flow, ocpn_options()));
        let (dfg_rec, _) = median3(|| discover_ocdfg(&log).object_type_to_dfg.len());
        let (dfg_red, _) = median3(|| discover_ocdfg(&flow).object_type_to_dfg.len());
        let (rec, red) = (participations(&log), participations(&flow));
        rec_total += rec;
        red_total += red;
        println!(
            "{stem:<22} import {import_s:.3}s reflow {reflow_s:.3}s (+exp {expand_s:.3}s) ocpn {ocpn_rec:.3}->{ocpn_red:.3}s ocdfg {dfg_rec:.3}->{dfg_red:.3}s e2o {rec}->{red}"
        );
        logs.push(json!({
            "log": stem,
            "seconds_median3": {
                "import": import_s, "reflow": reflow_s, "reflow_expand": expand_s,
                "ocpn_discovery_recorded": ocpn_rec, "ocpn_discovery_reduced": ocpn_red,
                "ocdfg_discovery_recorded": dfg_rec, "ocdfg_discovery_reduced": dfg_red,
            },
            "participations": { "recorded": rec, "reduced": red },
        }));
    }
    let share = 1.0 - red_total as f64 / rec_total as f64;
    println!(
        "corpus participations {rec_total} -> {red_total}, {:.1}% fewer",
        share * 100.0
    );
    write(
        "runtime.json",
        &json!({
            "note": "reflow = reflow() under default options (ordering abstraction, heuristic search) from the imported log, schema discovery included",
            "logs": logs,
            "corpus_participations": { "recorded": rec_total, "reduced": red_total, "fewer_share": share },
        }),
    );
}
