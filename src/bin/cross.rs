//! The recorded log, whole-type deletion and Reflow under the three behavioral abstractions
//! (Table 1), written to `results/cross.json`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::time::Instant;

use process_mining::analysis::object_centric::reflow::{
    reflow, reflow_with, Abstraction, CellState, OrderingAbstraction, ReflowOptions, ReflowResult,
    SearchStrategy,
};
use process_mining::core::event_data::object_centric::linked_ocel::SlimLinkedOCEL;
use process_mining::core::event_data::object_centric::OCEL;
use process_mining::core::process_models::object_centric::ocdfg::discover_ocdfg;
use process_mining::discovery::object_centric::ocpn::discover_ocpn_from;
use process_mining::Importable;
use reflow_eval::{
    data::LogData,
    deletion::{divergent_types, filter_ocel},
    lenses::{DeclareAbstraction, TreeAbstraction},
    orderings::{linked, ordering_facts, pairs, Cell},
    simplify::simplified_arcs,
};
use serde_json::{json, Value};

type Pair = (String, String);

fn ocpn_arcs(log: &SlimLinkedOCEL) -> (usize, usize) {
    let net = discover_ocpn_from(log, reflow_eval::ocpn_options());
    let raw = net.nets.values().map(|n| n.net.arcs().count()).sum();
    (simplified_arcs(net.nets.values()), raw)
}

fn ocdfg_arcs(log: &SlimLinkedOCEL) -> usize {
    discover_ocdfg(log)
        .object_type_to_dfg
        .values()
        .map(|d| d.directly_follows_relations.len())
        .sum()
}

fn layer_json(
    name: &str,
    r: &ReflowResult,
    locel: &SlimLinkedOCEL,
    target_len: usize,
    secs: f64,
    lens_secs: f64,
    lens: &dyn Abstraction,
) -> (Value, HashSet<Cell>) {
    let flow_named: HashSet<Cell> = r
        .cells
        .iter()
        .filter(|c| c.state == CellState::Flow)
        .map(|c| (c.activity.clone(), c.object_type.clone()))
        .collect();
    let count = |s: CellState| {
        r.cells
            .iter()
            .filter(|c| c.state == s && c.recorded)
            .count()
    };
    let fl = r.flow_log(locel);
    let (ocpn, ocpn_raw) = ocpn_arcs(&fl);
    let ord = linked(locel, &OrderingAbstraction, &flow_named);
    let (d, c) = ord.drawn_chained();
    let own = linked(locel, lens, &flow_named);
    let entailed = own.entailed();
    assert_eq!(
        entailed,
        own.facts.len(),
        "{name}: the flow layer must entail every fact of its abstraction"
    );
    assert_eq!(
        r.stats.entailed, r.stats.facts,
        "{name}: search reports a non-preserving layer"
    );
    assert!(!r.stats.limit_reached, "{name}: work limit reached");
    let mut by_kind: BTreeMap<&str, (usize, BTreeSet<Pair>)> = BTreeMap::new();
    for ((k, _, a, b), _, _) in &own.facts {
        let e = by_kind.entry(k).or_default();
        e.0 += 1;
        e.1.insert((a.clone(), b.clone()));
    }
    let kinds: BTreeMap<&str, Value> = by_kind
        .into_iter()
        .map(|(k, (typed, distinct))| (k, json!({"typed": typed, "distinct": distinct.len()})))
        .collect();
    let facts_len = own.facts.len();
    let mut flow_list: Vec<&Cell> = flow_named.iter().collect();
    flow_list.sort();
    println!(
        "  {name:4} flow {:3} impl {:3} inv {:3} | OCPN {:4} (raw {:4}) | OC-DFG {:4} | drawn {:3} chained {:3} of {:3} | facts {:4} entailed {:4} | {:.2}s (+lens {:.2}s) seed {:?} rep {}",
        count(CellState::Flow),
        count(CellState::Implied),
        count(CellState::Involved),
        ocpn,
        ocpn_raw,
        ocdfg_arcs(&fl),
        d,
        c,
        target_len,
        facts_len,
        entailed,
        secs,
        lens_secs,
        r.stats.seed,
        r.stats.repaired,
    );
    (
        json!({
            "cells_flowing": count(CellState::Flow),
            "implied": count(CellState::Implied),
            "involved": count(CellState::Involved),
            "ocpn_arcs": ocpn,
            "ocpn_arcs_unsimplified": ocpn_raw,
            "ocdfg_arcs": ocdfg_arcs(&fl),
            "orderings": {"drawn": d, "chained": c, "total": target_len},
            "facts": {"total": facts_len, "entailed_by_flow_layer": entailed, "by_kind": kinds, "stats_facts": r.stats.facts, "capped": own.capped + ord.capped, "search_capped": r.stats.capped_paths},
            "runtime_seconds": secs,
            "lens_seconds": lens_secs,
            "seed": format!("{:?}", r.stats.seed),
            "repaired": r.stats.repaired,
            "limit_reached": r.stats.limit_reached,
            "flow_layer": flow_list,
        }),
        flow_named,
    )
}

fn main() {
    let dir = reflow_eval::logs_dir();
    let mut logs = Vec::new();
    for (label, file) in reflow_eval::selected() {
        println!("{label} ({file})");
        let ocel = OCEL::import_from_path(dir.join(file)).expect("import");
        let locel = SlimLinkedOCEL::from_ocel(ocel.clone());
        let data = LogData::new(&ocel);
        let ord_facts = ordering_facts(&data);
        let target = pairs(&ord_facts);
        let recorded: HashSet<Cell> = data.recorded.iter().cloned().collect();
        let opts = ReflowOptions::default();

        let (rec_ocpn, rec_raw) = ocpn_arcs(&locel);
        let rec_ocdfg = ocdfg_arcs(&locel);
        let rec_linked = linked(&locel, &OrderingAbstraction, &recorded);
        assert_eq!(
            rec_linked.target("order"),
            target,
            "library and eval orderings differ"
        );
        let (rd, rc) = rec_linked.drawn_chained();
        println!(
            "  rec  cells {:3} | OCPN {:4} (raw {:4}) | OC-DFG {:4} | orderings {:3} (drawn {rd} chained {rc}) | ordering facts {}",
            recorded.len(),
            rec_ocpn,
            rec_raw,
            rec_ocdfg,
            target.len(),
            ord_facts.len()
        );

        let (dropped, divergence) = divergent_types(&ocel);
        let dropped_set: HashSet<String> = dropped.iter().cloned().collect();
        let del_cells: HashSet<Cell> = recorded
            .iter()
            .filter(|(_, t)| !dropped_set.contains(t))
            .cloned()
            .collect();
        let del_log = SlimLinkedOCEL::from_ocel(filter_ocel(&ocel, &dropped_set));
        let (del_ocpn, del_raw) = ocpn_arcs(&del_log);
        let del_ocdfg = ocdfg_arcs(&del_log);
        let (dd, dc) = linked(&locel, &OrderingAbstraction, &del_cells).drawn_chained();
        let acts_kept: BTreeSet<&String> = del_cells.iter().map(|(a, _)| a).collect();
        println!(
            "  del  cells {:3} | OCPN {:4} (raw {:4}) | OC-DFG {:4} | drawn {dd} chained {dc} | dropped {:?} | activities lost {}",
            del_cells.len(),
            del_ocpn,
            del_raw,
            del_ocdfg,
            dropped,
            data.activities.len() - acts_kept.len()
        );

        let t = Instant::now();
        let r_ord = reflow(&locel, &opts);
        let s_ord = t.elapsed().as_secs_f64();
        let (mut ord_json, _) = layer_json(
            "ord",
            &r_ord,
            &locel,
            target.len(),
            s_ord,
            0.0,
            &OrderingAbstraction,
        );
        let t = Instant::now();
        let r_exact = reflow(
            &locel,
            &ReflowOptions {
                search: SearchStrategy::Exact,
                max_work: 40 * ReflowOptions::default().max_work,
                ..ReflowOptions::default()
            },
        );
        let s_exact = t.elapsed().as_secs_f64();
        println!(
            "  exact search: arcs {} (heuristic {}) limit {} seed {:?} ({s_exact:.2}s)",
            r_exact.stats.arcs_flow,
            r_ord.stats.arcs_flow,
            r_exact.stats.limit_reached,
            r_exact.stats.seed
        );
        ord_json["exact"] = json!({
            "arcs_flow": r_exact.stats.arcs_flow,
            "heuristic_arcs_flow": r_ord.stats.arcs_flow,
            "limit_reached": r_exact.stats.limit_reached,
            "seed": format!("{:?}", r_exact.stats.seed),
            "entailed": r_exact.stats.entailed,
            "facts": r_exact.stats.facts,
            "seconds": s_exact,
            "max_work": 40 * ReflowOptions::default().max_work,
        });

        let t = Instant::now();
        let tree = TreeAbstraction::new(&data);
        let s_tree_lens = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let r_imf = reflow_with(&locel, &opts, &tree);
        let s_imf = t.elapsed().as_secs_f64();
        let (imf_json, _) = layer_json(
            "imf",
            &r_imf,
            &locel,
            target.len(),
            s_imf,
            s_tree_lens,
            &tree,
        );

        let t = Instant::now();
        let dec = DeclareAbstraction::new(&data, &locel);
        let s_dec_lens = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let r_dec = reflow_with(&locel, &opts, &dec);
        let s_dec = t.elapsed().as_secs_f64();
        let left_out: usize = dec.models.values().map(|m| m.left_out).sum();
        println!("  dec arcs left out: {left_out}");
        let (dec_json, _) =
            layer_json("dec", &r_dec, &locel, target.len(), s_dec, s_dec_lens, &dec);

        let trees: BTreeMap<&String, &String> =
            tree.models.iter().map(|(t, m)| (t, &m.tree)).collect();
        logs.push(json!({
            "log": label,
            "file": file,
            "activities": data.activities.len(),
            "rec": {
                "cells_flowing": recorded.len(),
                "ocpn_arcs": rec_ocpn,
                "ocpn_arcs_unsimplified": rec_raw,
                "ocdfg_arcs": rec_ocdfg,
                "orderings": {"total": target.len(), "drawn": rd, "chained": rc},
                "ordering_facts": ord_facts.len(),
            },
            "del": {
                "dropped": dropped,
                "divergence": divergence,
                "cells_flowing": del_cells.len(),
                "ocpn_arcs": del_ocpn,
                "ocpn_arcs_unsimplified": del_raw,
                "ocdfg_arcs": del_ocdfg,
                "orderings": {"drawn": dd, "chained": dc, "shown": dd + dc, "total": target.len()},
                "activities_lost": data.activities.len() - acts_kept.len(),
            },
            "ord": ord_json,
            "imf": imf_json,
            "dec": dec_json,
            "imf_trees": trees,
        }));
    }
    let out = json!({
        "ocpn_discovery": "reflow_eval::ocpn_options() (IMf 0.2 with guard_empty_cut_parts), arcs after simplify_silent per type net",
        "reflow_options": serde_json::to_value(ReflowOptions::default()).unwrap(),
        "logs": logs,
    });
    let name = if reflow_eval::is_subset() {
        "cross.partial.json"
    } else {
        "cross.json"
    };
    reflow_eval::write(name, &out);
}
