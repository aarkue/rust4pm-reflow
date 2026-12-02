//! Checks the flow layers of Order Management and Container Logistics against the orderings of
//! their generating nets in `ground_truth/`, written to `results/ground_truth.json`.

use std::collections::{HashMap, HashSet};

use process_mining::analysis::object_centric::reflow::{
    flow_projection, qualifier_is_added, reflow, OrderingAbstraction, ReflowOptions,
};
use process_mining::core::event_data::object_centric::linked_ocel::{
    LinkedOCELAccess, SlimLinkedOCEL,
};
use reflow_eval::orderings::linked;
use reflow_eval::quality::load;
use reflow_eval::{expansion_options, logs_dir, stem, write};
use serde_json::{json, Value};

type Pair = (String, String);

const GROUND_TRUTH: &[(&str, &str)] = &[
    ("order-management.xml", "order-management.footprint.json"),
    (
        "ContainerLogistics.xml",
        "container-logistics.footprint.json",
    ),
];

fn drawn(log: &SlimLinkedOCEL) -> (HashSet<Pair>, HashMap<String, HashSet<Pair>>) {
    let mut all = HashSet::new();
    let mut per = HashMap::new();
    for (t, trs) in traces_by_type(log) {
        let o = orders(&trs);
        all.extend(o.iter().cloned());
        per.insert(t, o);
    }
    (all, per)
}

/// Directly-follows arcs (type, a, b) over the traces, ties ordered by activity name.
fn df(log: &SlimLinkedOCEL) -> HashSet<(String, String, String)> {
    let mut out = HashSet::new();
    for (t, trs) in traces_by_type(log) {
        for tr in trs {
            for w in tr.windows(2) {
                out.insert((t.clone(), w[0].1.clone(), w[1].1.clone()));
            }
        }
    }
    out
}

fn cells(log: &SlimLinkedOCEL) -> HashSet<(String, String)> {
    let mut out = HashSet::new();
    for e in log.get_all_evs() {
        for (_, o) in log.get_e2o(e) {
            out.insert((
                log.get_ev_type_of(e).to_string(),
                log.get_ob_type_of(*o).to_string(),
            ));
        }
    }
    out
}

fn names(v: impl IntoIterator<Item = Pair>) -> Vec<Value> {
    let mut v: Vec<Pair> = v.into_iter().collect();
    v.sort();
    v.into_iter().map(|(a, b)| json!([a, b])).collect()
}

fn reversed(shown: &HashSet<Pair>, enforced: &HashSet<Pair>) -> Vec<Value> {
    names(
        shown
            .iter()
            .filter(|(a, b)| enforced.contains(&(b.clone(), a.clone())))
            .cloned(),
    )
}

/// Per object, recorded events plus the participations expansion added to the flow projection.
fn expanded_traces(
    log: &SlimLinkedOCEL,
    flow: &SlimLinkedOCEL,
) -> HashMap<String, Vec<Vec<(i64, String)>>> {
    let mut per: HashMap<String, (String, Vec<(i64, String)>)> = HashMap::new();
    for o in log.get_all_obs() {
        let tr = log
            .get_e2o_rev_evs(o)
            .map(|e| {
                (
                    log.get_ev_time(e).timestamp_millis(),
                    log.get_ev_type_of(e).to_string(),
                )
            })
            .collect();
        per.insert(
            log.get_ob_id(o).to_string(),
            (log.get_ob_type_of(o).to_string(), tr),
        );
    }
    for e in flow.get_all_evs() {
        for (q, o) in flow.get_e2o(e) {
            if qualifier_is_added(q) {
                if let Some(x) = per.get_mut(flow.get_ob_id(*o)) {
                    x.1.push((
                        flow.get_ev_time(e).timestamp_millis(),
                        flow.get_ev_type_of(e).to_string(),
                    ));
                }
            }
        }
    }
    let mut out: HashMap<String, Vec<Vec<(i64, String)>>> = HashMap::new();
    for (_, (t, mut tr)) in per {
        if tr.is_empty() {
            continue;
        }
        tr.sort();
        out.entry(t).or_default().push(tr);
    }
    out
}

fn traces_by_type(log: &SlimLinkedOCEL) -> HashMap<String, Vec<Vec<(i64, String)>>> {
    let mut out: HashMap<String, Vec<Vec<(i64, String)>>> = HashMap::new();
    for o in log.get_all_obs() {
        let mut tr: Vec<(i64, String)> = log
            .get_e2o_rev_evs(o)
            .map(|e| {
                (
                    log.get_ev_time(e).timestamp_millis(),
                    log.get_ev_type_of(e).to_string(),
                )
            })
            .collect();
        if tr.is_empty() {
            continue;
        }
        tr.sort();
        out.entry(log.get_ob_type_of(o).to_string())
            .or_default()
            .push(tr);
    }
    out
}

/// An object votes for (a, b) when its first `a` is strictly before its last `b`. A type orders
/// (a, b) when some object votes for it and none for (b, a).
fn orders(traces: &[Vec<(i64, String)>]) -> HashSet<(String, String)> {
    let mut votes: HashMap<(String, String), (usize, usize)> = HashMap::new();
    for tr in traces {
        let mut first: HashMap<&str, i64> = HashMap::new();
        let mut last: HashMap<&str, i64> = HashMap::new();
        for (t, a) in tr {
            first
                .entry(a)
                .and_modify(|x| *x = (*x).min(*t))
                .or_insert(*t);
            last.entry(a)
                .and_modify(|x| *x = (*x).max(*t))
                .or_insert(*t);
        }
        for a in first.keys() {
            for b in first.keys() {
                if a < b {
                    let v = votes.entry((a.to_string(), b.to_string())).or_default();
                    if first[a] < last[b] {
                        v.0 += 1;
                    }
                    if first[b] < last[a] {
                        v.1 += 1;
                    }
                }
            }
        }
    }
    let mut out = HashSet::new();
    for ((a, b), (f, w)) in votes {
        if f > 0 && w == 0 {
            out.insert((a, b));
        } else if w > 0 && f == 0 {
            out.insert((b, a));
        }
    }
    out
}

/// Transitive closure without reflexive pairs.
fn closure(pairs: &HashSet<(String, String)>) -> HashSet<(String, String)> {
    let mut out = pairs.clone();
    loop {
        let add: Vec<(String, String)> = out
            .iter()
            .flat_map(|(a, b)| {
                out.iter()
                    .filter(move |(c, d)| b == c && a != d)
                    .map(move |(_, d)| (a.clone(), d.clone()))
            })
            .filter(|p| !out.contains(p))
            .collect();
        if add.is_empty() {
            return out;
        }
        out.extend(add);
    }
}

fn main() {
    let gt_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("ground_truth");
    let mut out = Vec::new();
    for (file, fp_file) in GROUND_TRUTH {
        let log = load(&logs_dir().join(file));
        let fp: Value =
            serde_json::from_str(&std::fs::read_to_string(gt_dir.join(fp_file)).unwrap()).unwrap();
        let acts: HashSet<String> = log.get_ev_types().map(str::to_string).collect();

        let mut by_type: Vec<(String, Pair)> = Vec::new();
        let mut unmatched = Vec::new();
        for (t, spec) in fp["types"].as_object().unwrap() {
            for p in spec["enforced"].as_array().into_iter().flatten() {
                let (a, b) = (
                    p[0].as_str().unwrap().to_string(),
                    p[1].as_str().unwrap().to_string(),
                );
                if acts.contains(&a) && acts.contains(&b) {
                    by_type.push((t.clone(), (a, b)));
                } else {
                    unmatched.push(format!("{a} < {b}"));
                }
            }
        }
        let enforced: HashSet<Pair> = by_type.iter().map(|x| x.1.clone()).collect();
        let enforced_closed = closure(&enforced);

        let result = reflow(&log, &ReflowOptions::default());
        let flow = result.flow_log(&log);
        let (_, rec_per) = drawn(&log);
        let cells_where = |flowing: bool| -> HashSet<(String, String)> {
            result
                .cells
                .iter()
                .filter(|c| {
                    c.recorded
                        && (!flowing
                            || result
                                .flow_layer()
                                .any(|(a, t)| a == c.activity && t == c.object_type))
                })
                .map(|c| (c.activity.clone(), c.object_type.clone()))
                .collect()
        };
        let rec_l = linked(&log, &OrderingAbstraction, &cells_where(false));
        let red_l = linked(&log, &OrderingAbstraction, &cells_where(true));
        let set =
            |b: std::collections::BTreeSet<Pair>| -> HashSet<Pair> { b.into_iter().collect() };
        let (rec_drawn, red_drawn) = (set(rec_l.drawn("order")), set(red_l.drawn("order")));
        let (rec_shown, red_shown) = (set(rec_l.shown("order")), set(red_l.shown("order")));

        let mut rows = Vec::new();
        for (t, p) in &by_type {
            let red = if red_drawn.contains(p) {
                "drawn"
            } else if red_shown.contains(p) {
                "chained"
            } else {
                "lost"
            };
            let rec = if rec_drawn.contains(p) {
                "drawn"
            } else if rec_shown.contains(p) {
                "chained"
            } else {
                "lost"
            };
            let own = rec_per.get(t).is_some_and(|o| o.contains(p));
            println!(
                "  {t:<20} {:<28} < {:<28} owner orders {own:<5} recorded {rec:<7} reduced {red}",
                p.0, p.1
            );
            rows.push(json!({"type": t, "pair": [p.0, p.1], "owner_type_orders": own, "recorded": rec, "reduced": red}));
        }

        // Counted over distinct pairs, since a footprint may list one pair under several types.
        let n_drawn = enforced.iter().filter(|p| red_drawn.contains(*p)).count();
        let n_chained = enforced
            .iter()
            .filter(|p| !red_drawn.contains(*p) && red_shown.contains(*p))
            .count();
        let n_lost = enforced.len() - n_drawn - n_chained;
        let kept = cells(&flow);
        let rec_df = df(&log);
        let red_df = df(&flow);
        let spliced: Vec<Value> = red_df
            .iter()
            .filter(|(t, a, b)| {
                !(rec_df.contains(&(t.clone(), a.clone(), b.clone()))
                    && kept.contains(&(a.clone(), t.clone()))
                    && kept.contains(&(b.clone(), t.clone())))
            })
            .map(|(t, a, b)| json!([t, a, b]))
            .collect();

        let exp = reflow(&log, &expansion_options());
        let exp_tagged = exp.tag(&log);
        let exp_flow = flow_projection(&exp_tagged);
        let mut exp_drawn = HashSet::new();
        for (_, trs) in expanded_traces(&log, &exp_flow) {
            exp_drawn.extend(orders(&trs));
        }
        let added: HashSet<Pair> = exp_drawn.difference(&rec_drawn).cloned().collect();
        let confirmed: HashSet<Pair> = added
            .iter()
            .filter(|p| enforced.contains(*p))
            .cloned()
            .collect();
        let confirmed_closed: HashSet<Pair> = added
            .iter()
            .filter(|p| enforced_closed.contains(*p))
            .cloned()
            .collect();
        let contra: Vec<Value> = reversed(&added, &enforced);
        let contra_closed: Vec<Value> = reversed(&added, &enforced_closed);

        println!(
            "{file}: enforced {} (closure {}), reduced: drawn {n_drawn} chained {n_chained} lost {n_lost}; \
             reversed shown recorded {} reduced {} (closure {} / {}); spliced DF {}; \
             expansion: {} added cells, {} added orderings, confirmed {} (closure {}), contradicted {} (closure {})",
            enforced.len(), enforced_closed.len(),
            reversed(&rec_shown, &enforced).len(), reversed(&red_shown, &enforced).len(),
            reversed(&rec_shown, &enforced_closed).len(), reversed(&red_shown, &enforced_closed).len(),
            spliced.len(), exp.stats.added, added.len(), confirmed.len(), confirmed_closed.len(), contra.len(), contra_closed.len(),
        );
        out.push(json!({
            "log": stem(file),
            "footprint": fp_file,
            "footprint_pairs_not_in_log": unmatched,
            "enforced": enforced.len(),
            "enforced_under_closure": enforced_closed.len(),
            "reduction": {
                "drawn": n_drawn, "chained": n_chained, "lost": n_lost, "pairs": rows,
                "orderings_shown_recorded": rec_shown.len(), "orderings_shown_reduced": red_shown.len(),
                "reversed_recorded": reversed(&rec_shown, &enforced),
                "reversed_reduced": reversed(&red_shown, &enforced),
                "reversed_recorded_closure": reversed(&rec_shown, &enforced_closed),
                "reversed_reduced_closure": reversed(&red_shown, &enforced_closed),
                "directly_follows_recorded": rec_df.len(), "directly_follows_reduced": red_df.len(),
                "spliced_directly_follows": spliced,
            },
            "expansion": {
                "added_cells": exp.stats.added,
                "added_orderings": names(added.iter().cloned()),
                "confirmed": names(confirmed), "confirmed_under_closure": names(confirmed_closed),
                "contradicted": contra, "contradicted_under_closure": contra_closed,
            },
        }));
    }
    write(
        "ground_truth.json",
        &json!({
            "note": "drawn = some type orders the pair and flows at both activities; chained = an ordering fact of the log about the pair is entailed by the flow layer under the linked entailment, not drawn; schema-route delivery is not credited. Expansion orderings: Def. orders on recorded traces plus the '+' participations of the expansion-case flow projection, minus the recorded orderings.",
            "logs": out,
        }),
    );
}
