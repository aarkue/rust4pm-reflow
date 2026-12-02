//! Fitness and precision per object type against the flattening of the recorded log, averaged
//! weighted by the number of objects.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use process_mining::analysis::object_centric::reflow::{annotated_ocpn, AnnotatedOcpnOptions};
use process_mining::conformance::case_centric::alignments::{
    align_variants, compute_fitness, AlignmentOptions, VariantAlignmentResult,
};
use process_mining::conformance::case_centric::precision::{
    escaping_edges_precision, EscapingEdgesOptions,
};
use process_mining::core::event_data::case_centric::utils::activity_projection::EventLogActivityProjection;
use process_mining::core::event_data::object_centric::linked_ocel::{
    LinkedOCELAccess, SlimLinkedOCEL,
};
use process_mining::core::event_data::object_centric::utils::flatten::flatten_ocel_on;
use process_mining::core::process_models::case_centric::petri_net::{ArcType, Marking};
use process_mining::core::process_models::object_centric::ocpn::ObjectCentricPetriNet;
use process_mining::discovery::object_centric::ocpn::discover_ocpn_from;
use process_mining::{AcceptingPetriNet, Importable, PetriNet};
use serde_json::{json, Value};

use crate::ocpn_options;

pub fn load(path: &Path) -> SlimLinkedOCEL {
    SlimLinkedOCEL::import_from_path(path).expect("import log")
}

pub fn participations(log: &SlimLinkedOCEL) -> usize {
    log.get_all_evs()
        .map(|e| {
            log.get_e2o(e)
                .map(|(_, o)| *o)
                .collect::<HashSet<_>>()
                .len()
        })
        .sum()
}

#[derive(Debug, Clone)]
pub enum Score {
    Scored {
        fitness: Option<f64>,
        precision: Option<f64>,
        unaligned_traces: u64,
        search_limit_reached: bool,
        error: Option<String>,
    },
    /// The net has no labelled transition, so every event is a log move.
    Emptied,
}

impl Score {
    pub fn fitness(&self) -> Option<f64> {
        match self {
            Score::Scored { fitness, .. } => *fitness,
            Score::Emptied => None,
        }
    }
    pub fn precision(&self) -> Option<f64> {
        match self {
            Score::Scored { precision, .. } => *precision,
            Score::Emptied => None,
        }
    }
    fn json(&self) -> Value {
        match self {
            Score::Scored {
                fitness,
                precision,
                unaligned_traces,
                search_limit_reached,
                error,
            } => json!({
                "fitness": fitness, "precision": precision,
                "unaligned_traces": unaligned_traces, "search_limit_reached": search_limit_reached,
                "error": error,
            }),
            Score::Emptied => json!("emptied"),
        }
    }
}

fn alignment_options() -> AlignmentOptions {
    AlignmentOptions {
        max_states: Some(10_000_000),
        retry_out_of_memory: true,
        ..Default::default()
    }
}

fn labelled(net: &AcceptingPetriNet) -> usize {
    net.net
        .transitions()
        .filter(|(_, t)| t.label.is_some())
        .count()
}

pub fn score(net: &AcceptingPetriNet, log: &EventLogActivityProjection) -> Score {
    if labelled(net) == 0 {
        return Score::Emptied;
    }
    let opts = alignment_options();
    let aligned: Vec<VariantAlignmentResult> = align_variants(net, log, &opts);
    let fitness = compute_fitness(net, &aligned, &opts)
        .ok()
        .map(|f| f.log_fitness);
    // Precision as pm4py's `precision_alignments` computes it.
    let measured = escaping_edges_precision(net, log, &EscapingEdgesOptions::pm4py());
    let (precision, unaligned, limit) = match measured {
        Ok(p) => (
            Some(p.precision),
            p.unaligned_traces,
            p.search_limit_reached,
        ),
        Err(_) => (
            None,
            aligned
                .iter()
                .filter(|v| v.result.is_err())
                .map(|v| v.frequency)
                .sum(),
            false,
        ),
    };
    let error = aligned
        .iter()
        .find_map(|v| v.result.as_ref().err().map(|e| format!("{e:?}")));
    Score::Scored {
        fitness,
        precision,
        unaligned_traces: unaligned,
        search_limit_reached: limit,
        error,
    }
}

/// The net with one place and a self-loop transition per activity, which permits every trace.
pub fn flower(log: &EventLogActivityProjection) -> AcceptingPetriNet {
    let mut net = PetriNet::new();
    let p = net.add_place(None);
    for a in &log.activities {
        let t = net.add_transition(Some(a.clone()), None);
        net.add_arc(ArcType::place_to_transition(p, t), None);
        net.add_arc(ArcType::transition_to_place(t, p), None);
    }
    let mut m = Marking::new();
    m.add(p, 1);
    AcceptingPetriNet::new(net, m.clone(), m)
}

#[derive(Debug, Clone)]
pub struct TypeScores {
    pub objects: usize,
    pub recorded: Score,
    pub reduced: Score,
    /// The flower over the type's activities, the floor of adjusted precision.
    pub floor: Score,
    /// Whether the reduced model had no net for the type and the flower stood in.
    pub reduced_is_flower: bool,
    pub arcs_recorded: usize,
    pub arcs_reduced: usize,
}

/// A type without a net in `after` is replayed as its flower.
pub fn replay(
    recorded: &SlimLinkedOCEL,
    before: &ObjectCentricPetriNet,
    after: &ObjectCentricPetriNet,
) -> BTreeMap<String, TypeScores> {
    let mut types: Vec<String> = recorded.get_ob_types().map(str::to_string).collect();
    types.sort();
    let mut out = BTreeMap::new();
    for ot in types {
        let flat = flatten_ocel_on(recorded, &ot);
        let proj: EventLogActivityProjection = (&flat).into();
        let objects = flat.traces.len();
        if objects == 0 || proj.activities.is_empty() {
            continue;
        }
        let floor_net = flower(&proj);
        let rec = before.nets.get(&ot);
        let red = after.nets.get(&ot);
        let red_net = red.cloned().unwrap_or_else(|| floor_net.clone());
        let ts = TypeScores {
            objects,
            recorded: rec.map(|n| score(n, &proj)).unwrap_or(Score::Emptied),
            reduced: score(&red_net, &proj),
            floor: score(&floor_net, &proj),
            reduced_is_flower: red.is_none(),
            arcs_recorded: rec.map_or(0, |n| n.net.arcs().count()),
            arcs_reduced: red.map_or(0, |n| n.net.arcs().count()),
        };
        eprintln!(
            "    {ot:<24} n={objects:<6} fit {:?} -> {:?}   prec {:?} -> {:?}   floor {:?}",
            ts.recorded.fitness(),
            ts.reduced.fitness(),
            ts.recorded.precision(),
            ts.reduced.precision(),
            ts.floor.precision()
        );
        out.insert(ot, ts);
    }
    out
}

/// A type whose flower is this close to 1 leaves no room for adjusted precision.
const FLOOR_HEADROOM: f64 = 0.01;

/// Object-weighted means over the types both models score.
pub fn summarize(scores: &BTreeMap<String, TypeScores>) -> Value {
    let weighted =
        |pick: &dyn Fn(&TypeScores) -> Option<(f64, f64)>| -> (Option<f64>, Option<f64>) {
            let rows: Vec<(f64, f64, f64)> = scores
                .values()
                .filter_map(|t| pick(t).map(|(b, a)| (t.objects as f64, b, a)))
                .collect();
            let w: f64 = rows.iter().map(|r| r.0).sum();
            if w == 0.0 {
                return (None, None);
            }
            (
                Some(rows.iter().map(|r| r.0 * r.1).sum::<f64>() / w),
                Some(rows.iter().map(|r| r.0 * r.2).sum::<f64>() / w),
            )
        };
    let (fit_b, fit_a) = weighted(&|t| Some((t.recorded.fitness()?, t.reduced.fitness()?)));
    let (prec_b, prec_a) = weighted(&|t| Some((t.recorded.precision()?, t.reduced.precision()?)));
    let (adj_b, adj_a) = weighted(&|t| {
        let f = t.floor.precision()?;
        if 1.0 - f <= FLOOR_HEADROOM {
            return None;
        }
        Some((
            (t.recorded.precision()? - f) / (1.0 - f),
            (t.reduced.precision()? - f) / (1.0 - f),
        ))
    });
    let rel = |b: Option<f64>, a: Option<f64>| match (b, a) {
        (Some(b), Some(a)) if b > 0.0 => Some((a - b) / b),
        _ => None,
    };
    let types: serde_json::Map<String, Value> = scores
        .iter()
        .map(|(ot, t)| {
            (
                ot.clone(),
                json!({
                    "objects": t.objects,
                    "recorded": t.recorded.json(),
                    "reduced": t.reduced.json(),
                    "floor": t.floor.json(),
                    "reduced_is_flower": t.reduced_is_flower,
                    "arcs": { "recorded": t.arcs_recorded, "reduced": t.arcs_reduced },
                }),
            )
        })
        .collect();
    let failed: Vec<&String> = scores
        .iter()
        .filter(|(_, t)| {
            [&t.recorded, &t.reduced].iter().any(|s| {
                matches!(
                    s,
                    Score::Scored { fitness: None, .. }
                        | Score::Scored {
                            precision: None,
                            ..
                        }
                )
            })
        })
        .map(|(k, _)| k)
        .collect();
    json!({
        "weighted": {
            "fitness": { "recorded": fit_b, "reduced": fit_a, "relative_change": rel(fit_b, fit_a) },
            "precision": { "recorded": prec_b, "reduced": prec_a, "relative_change": rel(prec_b, prec_a) },
            "adjusted_precision": { "recorded": adj_b, "reduced": adj_a, "change": adj_a.zip(adj_b).map(|(a, b)| a - b) },
        },
        "types_not_scored": failed,
        "types": types,
    })
}

/// The reduced model is the annotated net with the non-flow cells as places. An involved cell is
/// a self-loop place at its transition, an implied cell a projected copy of its carrier's net.
pub fn replay_tagged(
    recorded: &SlimLinkedOCEL,
    tagged: &SlimLinkedOCEL,
    theta: f64,
) -> BTreeMap<String, TypeScores> {
    let before = discover_ocpn_from(recorded, ocpn_options());
    let opts = AnnotatedOcpnOptions {
        discovery: ocpn_options(),
        places: true,
    };
    let after = annotated_ocpn(tagged, theta, &opts).ocpn;
    replay(recorded, &before, &after)
}
