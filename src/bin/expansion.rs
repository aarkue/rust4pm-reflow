//! The expansion case under the ordering abstraction, written to `results/expansion.json`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use process_mining::analysis::object_centric::reflow::{
    qualifier_is_added, reflow, reflow_with, Abstraction, AbstractionInput, Fact,
    OrderingAbstraction, ReflowOptions, ReflowResult, ADDED_QUALIFIER,
};
use process_mining::core::event_data::object_centric::linked_ocel::{
    LinkedOCELAccess, SlimLinkedOCEL,
};
use process_mining::core::event_data::object_centric::OCEL;
use process_mining::core::process_models::object_centric::ocdfg::discover_ocdfg;
use process_mining::discovery::object_centric::ocpn::discover_ocpn_from;
use process_mining::Importable;
use reflow_eval::{
    data::{LogData, Trace},
    orderings::{linked, ordering_facts, pairs, Cell},
    simplify::simplified_arcs,
};
use serde_json::{json, Value};

fn ocpn_arcs(log: &SlimLinkedOCEL) -> usize {
    let net = discover_ocpn_from(log, reflow_eval::ocpn_options());
    simplified_arcs(net.nets.values())
}

fn ocdfg_arcs(log: &SlimLinkedOCEL) -> usize {
    discover_ocdfg(log)
        .object_type_to_dfg
        .values()
        .map(|d| d.directly_follows_relations.len())
        .sum()
}

/// The admitted cells by name, with their tuples `(event id, object id)`.
fn admitted(result: &ReflowResult) -> Vec<(Cell, Vec<(String, String)>)> {
    let v = serde_json::to_value(result).unwrap();
    let acts = &result.activities;
    let types = &result.object_types;
    v["added"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            let c = &a["cell"];
            let cell = (
                acts[c[0].as_u64().unwrap() as usize].clone(),
                types[c[1].as_u64().unwrap() as usize].clone(),
            );
            let tuples = a["tuples"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| {
                    (
                        t[0].as_str().unwrap().to_string(),
                        t[1].as_str().unwrap().to_string(),
                    )
                })
                .collect();
            (cell, tuples)
        })
        .collect()
}

/// Ordering facts with membership as entailment, so expansion admits every candidate cell that
/// shows a new ordering fact. Only its admitted cells are read.
struct Saturating;

impl Abstraction for Saturating {
    fn facts(&self, input: &AbstractionInput<'_>) -> Vec<Fact> {
        OrderingAbstraction.facts(input)
    }
}

/// The traces of the log with `tuples` written, by type, plus the cells they need.
fn with_written(
    base: &HashMap<String, (String, Trace)>,
    ev_by_id: &HashMap<&str, (i64, &str)>,
    data: &LogData,
    adm: &[(Cell, Vec<(String, String)>)],
) -> LogData {
    let mut per_object = base.clone();
    for (cell, tuples) in adm {
        for (e, o) in tuples {
            let (ts, _) = ev_by_id[e.as_str()];
            per_object
                .get_mut(o)
                .unwrap()
                .1
                .push((ts, e.clone(), cell.0.clone()));
        }
    }
    let mut traces: BTreeMap<String, Vec<Trace>> = BTreeMap::new();
    for (_, (t, mut tr)) in per_object {
        tr.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        traces.entry(t).or_default().push(tr);
    }
    let mut recorded = data.recorded.clone();
    recorded.extend(adm.iter().map(|(c, _)| c.clone()));
    LogData {
        activities: data.activities.clone(),
        types: data.types.clone(),
        traces,
        recorded,
    }
}

/// The log with the admitted participations of all candidate cells, since the facts of the
/// expansion case are about them. A tagged log keeps only those of flowing cells.
fn with_admitted(locel: &SlimLinkedOCEL, adm: &[(Cell, Vec<(String, String)>)]) -> SlimLinkedOCEL {
    let mut out = locel.clone();
    for (_, tuples) in adm {
        for (e, o) in tuples {
            let (e, o) = (
                locel.get_ev_by_id(e).unwrap(),
                locel.get_ob_by_id(o).unwrap(),
            );
            out.add_e2o(e, o, ADDED_QUALIFIER.to_string());
        }
    }
    out
}

fn flow_cells(result: &ReflowResult) -> HashSet<Cell> {
    result
        .flow_layer()
        .map(|(a, t)| (a.to_string(), t.to_string()))
        .collect()
}

fn main() {
    let dir = reflow_eval::logs_dir();
    let mut logs = Vec::new();
    let (mut tot_rec, mut tot_exp) = ((0, 0), (0, 0));
    for (label, file) in reflow_eval::selected() {
        println!("{label} ({file})");
        let ocel = OCEL::import_from_path(dir.join(file)).expect("import");
        let locel = SlimLinkedOCEL::from_ocel(ocel.clone());
        let data = LogData::new(&ocel);
        let rec_facts = ordering_facts(&data);
        let rec_target = pairs(&rec_facts);

        let ev_by_id: HashMap<&str, (i64, &str)> = ocel
            .events
            .iter()
            .map(|e| {
                (
                    e.id.as_str(),
                    (e.time.timestamp_millis(), e.event_type.as_str()),
                )
            })
            .collect();
        let mut per_object: HashMap<String, (String, Trace)> = ocel
            .objects
            .iter()
            .map(|o| (o.id.clone(), (o.object_type.clone(), Vec::new())))
            .collect();
        for e in &ocel.events {
            let mut seen = BTreeSet::new();
            for r in &e.relationships {
                if !seen.insert(r.object_id.as_str()) {
                    continue;
                }
                if let Some(x) = per_object.get_mut(&r.object_id) {
                    x.1.push((
                        e.time.timestamp_millis(),
                        e.id.clone(),
                        e.event_type.clone(),
                    ));
                }
            }
        }
        let lifetime: HashMap<String, Option<(i64, i64)>> = per_object
            .iter()
            .map(|(id, (_, tr))| {
                let lo = tr.iter().map(|x| x.0).min();
                let hi = tr.iter().map(|x| x.0).max();
                (id.clone(), lo.zip(hi))
            })
            .collect();

        let red = reflow(&locel, &ReflowOptions::default());
        let exp = reflow(&locel, &reflow_eval::expansion_options());
        assert!(!exp.stats.limit_reached, "expansion reached the work limit");
        let red_flow = flow_cells(&red);
        let exp_flow = flow_cells(&exp);
        let adm = admitted(&exp);

        let mut outside = 0usize;
        let mut all_tuples = 0usize;
        let mut cells_json = Vec::new();
        for (cell, tuples) in &adm {
            let out_here = tuples
                .iter()
                .filter(|(e, o)| {
                    let (ts, _) = ev_by_id[e.as_str()];
                    !lifetime[o].is_some_and(|(lo, hi)| lo <= ts && ts <= hi)
                })
                .count();
            outside += out_here;
            all_tuples += tuples.len();
            cells_json.push(json!({
                "activity": cell.0, "object_type": cell.1, "tuples": tuples.len(),
                "outside_lifetime": out_here, "kept": exp_flow.contains(cell),
            }));
        }
        let exp_data = with_written(&per_object, &ev_by_id, &data, &adm);
        let sat = reflow_with(&locel, &reflow_eval::expansion_options(), &Saturating);
        let sat_adm = admitted(&sat);
        let sat_data = with_written(&per_object, &ev_by_id, &data, &sat_adm);
        let sat_facts = ordering_facts(&sat_data);
        let sat_target = pairs(&sat_facts);
        let recorded_cells: HashSet<Cell> = data.recorded.iter().cloned().collect();
        let sat_tagged = with_admitted(&locel, &sat_adm);
        let sat_exp = linked(&sat_tagged, &OrderingAbstraction, &exp_flow);
        assert_eq!(
            sat_exp.target("order"),
            sat_target,
            "saturated orderings differ"
        );
        let (sd, sc) = sat_exp.drawn_chained();
        let (srd, src) = linked(&sat_tagged, &OrderingAbstraction, &recorded_cells).drawn_chained();
        println!("  saturated target: expansion layer drawn {sd} chained {sc}; recorded cells drawn {srd} chained {src}");
        let sat_beyond = sat_target.difference(&rec_target).count();
        println!(
            "  saturated: {} candidate cells showing a new fact {:?}, orderings {} (beyond {sat_beyond})",
            sat_adm.len(),
            sat_adm.iter().map(|(c, t)| format!("{} / {} ({})", c.0, c.1, t.len())).collect::<Vec<_>>(),
            sat_target.len()
        );
        let exp_facts = ordering_facts(&exp_data);
        let exp_target = pairs(&exp_facts);
        let beyond: BTreeSet<_> = exp_target.difference(&rec_target).cloned().collect();
        let lost: BTreeSet<_> = rec_target.difference(&exp_target).cloned().collect();

        let exp_tagged = with_admitted(&locel, &adm);
        let exp_linked = linked(&exp_tagged, &OrderingAbstraction, &exp_flow);
        assert_eq!(
            exp_linked.target("order"),
            exp_target,
            "expanded orderings differ"
        );
        assert_eq!(
            exp_linked.entailed(),
            exp_linked.facts.len(),
            "expansion layer not preserving"
        );
        let (ed, ec) = exp_linked.drawn_chained();
        let (rd_e, rc_e) = linked(&exp_tagged, &OrderingAbstraction, &red_flow).drawn_chained();
        let (rd, rc) = linked(&locel, &OrderingAbstraction, &red_flow).drawn_chained();

        let flow_log = exp.flow_log(&locel);
        let plus: usize = flow_log
            .get_all_evs()
            .map(|e| {
                flow_log
                    .get_e2o(e)
                    .filter(|(q, _)| qualifier_is_added(q))
                    .count()
            })
            .sum();
        let kept_tuples: usize = adm
            .iter()
            .filter(|(c, _)| exp_flow.contains(c))
            .map(|(_, t)| t.len())
            .sum();
        let rec_arcs = (ocpn_arcs(&locel), ocdfg_arcs(&locel));
        let red_arcs = (
            ocpn_arcs(&red.flow_log(&locel)),
            ocdfg_arcs(&red.flow_log(&locel)),
        );
        let exp_arcs = (ocpn_arcs(&flow_log), ocdfg_arcs(&flow_log));
        tot_rec = (tot_rec.0 + rec_arcs.0, tot_rec.1 + rec_arcs.1);
        tot_exp = (tot_exp.0 + exp_arcs.0, tot_exp.1 + exp_arcs.1);

        let kept: Vec<_> = adm
            .iter()
            .filter(|(c, _)| exp_flow.contains(c))
            .map(|(c, _)| format!("{} / {}", c.0, c.1))
            .collect();
        println!(
            "  admitted {} (tuples {all_tuples}, outside lifetime {outside}) kept {} {:?}\n  orderings rec {} exp {} beyond {} lost {} | exp layer drawn {ed} chained {ec} | red layer on exp {} ({rd_e}+{rc_e}) on rec {} ({rd}+{rc})\n  arcs rec {:?} red {:?} exp {:?} | + tuples in flow log {plus} (kept tuples {kept_tuples}) | stats.limit {}",
            adm.len(),
            kept.len(),
            kept,
            rec_target.len(),
            exp_target.len(),
            beyond.len(),
            lost.len(),
            rd_e + rc_e,
            rd + rc,
            rec_arcs,
            red_arcs,
            exp_arcs,
            exp.stats.limit_reached,
        );
        let pair = |s: &BTreeSet<(String, String)>| -> Vec<Value> {
            s.iter().map(|(a, b)| json!([a, b])).collect()
        };
        logs.push(json!({
            "log": label, "file": file,
            "admitted": cells_json, "tuples": all_tuples, "outside_lifetime": outside,
            "kept": kept,
            "orderings": {
                "recorded": rec_target.len(), "expanded": exp_target.len(),
                "beyond": beyond.len(), "beyond_pairs": pair(&beyond), "lost": pair(&lost),
                "expansion_layer": {"drawn": ed, "chained": ec},
                "reduction_layer_on_expanded": {"drawn": rd_e, "chained": rc_e},
                "reduction_layer_on_recorded": {"drawn": rd, "chained": rc},
            },
            "arcs": {
                "recorded": {"ocpn": rec_arcs.0, "ocdfg": rec_arcs.1},
                "reduction": {"ocpn": red_arcs.0, "ocdfg": red_arcs.1},
                "expansion": {"ocpn": exp_arcs.0, "ocdfg": exp_arcs.1},
            },
            "saturated": {
                "cells": sat_adm.iter().map(|(c, t)| json!({"activity": c.0, "object_type": c.1, "tuples": t.len()})).collect::<Vec<_>>(),
                "orderings": sat_target.len(), "beyond": sat_beyond,
                "expansion_layer": {"drawn": sd, "chained": sc},
                "recorded_cells": {"drawn": srd, "chained": src},
            },
            "added_in_flow_log": plus, "kept_tuples": kept_tuples,
            "limit_reached": exp.stats.limit_reached,
        }));
    }
    let share = |r: usize, e: usize| 100.0 * (1.0 - e as f64 / r as f64);
    println!(
        "corpus arcs rec {:?} exp {:?}: removed OCPN {:.1}% OC-DFG {:.1}%",
        tot_rec,
        tot_exp,
        share(tot_rec.0, tot_exp.0),
        share(tot_rec.1, tot_exp.1)
    );
    let out = json!({
        "logs": logs,
        "corpus": {
            "recorded": {"ocpn": tot_rec.0, "ocdfg": tot_rec.1},
            "expansion": {"ocpn": tot_exp.0, "ocdfg": tot_exp.1},
            "removed_ocpn_percent": share(tot_rec.0, tot_exp.0),
            "removed_ocdfg_percent": share(tot_rec.1, tot_exp.1),
        },
        "reflow_options": "reflow_eval::expansion_options(): expand, default max_work (ordering abstraction)",
    });
    reflow_eval::write("expansion.json", &out);
}
