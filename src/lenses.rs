//! The model-based (process tree) and the OC-DECLARE behavioral abstraction, as
//! [`Abstraction`]s for `reflow_with`.

use process_mining::analysis::object_centric::reflow::{
    Abstraction, AbstractionInput, Composition, Fact, FactKind, Step,
};
use process_mining::core::event_data::case_centric::utils::activity_projection::EventLogActivityProjection;
use process_mining::core::event_data::object_centric::linked_ocel::SlimLinkedOCEL;
use process_mining::core::process_models::case_centric::process_tree::{
    LeafLabel, Node, OperatorType,
};
use process_mining::core::process_models::object_centric::oc_declare::{
    OCDeclareArc, OCDeclareArcType, ObjectTypeAssociation,
};
use process_mining::discovery::case_centric::inductive_miner::{
    discover_inductive_tree, InductiveMiner,
};
use process_mining::discovery::object_centric::oc_declare::{
    discover_oc_declare, O2OMode, OCDeclareDiscoveryOptions, OCDeclareReductionMode,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::data::LogData;

pub const NEVER: FactKind = FactKind("never");
pub const LOOPED: FactKind = FactKind("looped");

/// OC-DECLARE facts, `<arc type>-<label>`. An `EF` or `AS` fact `(a, b)` is the arc from `a` to
/// `b`. An `EP` fact `(a, b)` is the arc from `b` to `a`, i.e., the earlier activity comes
/// first. Every `b`-event is preceded by an `a`-event.
pub const EF_EACH: FactKind = FactKind("EF-each");
pub const EF_ALL: FactKind = FactKind("EF-all");
pub const EF_ANY: FactKind = FactKind("EF-any");
pub const EP_EACH: FactKind = FactKind("EP-each");
pub const EP_ALL: FactKind = FactKind("EP-all");
pub const EP_ANY: FactKind = FactKind("EP-any");
pub const AS_EACH: FactKind = FactKind("AS-each");
pub const AS_ALL: FactKind = FactKind("AS-all");
pub const AS_ANY: FactKind = FactKind("AS-any");

pub const IMF_NOISE: f64 = 0.2;
pub const DECLARE_NOISE: f64 = 0.2;
pub const DECLARE_COUNTS_FOR_GENERATION: (Option<usize>, Option<usize>) = (Some(1), None);
pub const DECLARE_COUNTS_FOR_FILTER: (Option<usize>, Option<usize>) = (Some(1), Some(20));

type Pair = (String, String);

fn unordered(a: &str, b: &str) -> Pair {
    if a < b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

#[derive(Debug, Clone, Default)]
pub struct TreeModel {
    pub ordered: BTreeSet<Pair>,
    /// Unordered pairs, by name, an exclusive choice separates with no loop above.
    pub never: BTreeSet<Pair>,
    /// Unordered pairs a loop cut separates, or a sequence inside a loop body.
    pub looped: BTreeSet<Pair>,
    pub tree: String,
}

/// Mines the sublog of every type with a recorded cell with `IMf`, ties of a trace broken by
/// event id.
pub fn tree_models(data: &LogData, noise: f64) -> BTreeMap<String, TreeModel> {
    let mut out = BTreeMap::new();
    for t in &data.types {
        if data.recorded_activities(t).is_empty() {
            continue;
        }
        let activities = data.activities.clone();
        let act_to_index: HashMap<String, usize> = activities
            .iter()
            .enumerate()
            .map(|(i, a)| (a.clone(), i))
            .collect();
        let mut variants: HashMap<Vec<usize>, u64> = HashMap::new();
        for tr in data.traces.get(t).into_iter().flatten() {
            let v: Vec<usize> = tr.iter().map(|(_, _, a)| act_to_index[a]).collect();
            *variants.entry(v).or_default() += 1;
        }
        let mut traces: Vec<(Vec<usize>, u64)> = variants.into_iter().collect();
        traces.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let proj = EventLogActivityProjection {
            activities,
            act_to_index,
            traces,
        };
        let tree = discover_inductive_tree(&proj, InductiveMiner::Log(crate::imf_options(noise)));
        let mut m = TreeModel {
            tree: tree.to_string(),
            ..Default::default()
        };
        walk(&tree.root, false, false, &mut m);
        out.insert(t.clone(), m);
    }
    out
}

fn is_tau(n: &Node) -> bool {
    matches!(n, Node::Leaf(l) if l.activity_label == LeafLabel::Tau)
}

/// Collects the facts of a tree, with the cuts read off the tree's shape, since 0.7 does not
/// report them. A sequence node is a sequence cut and an exclusive choice node an
/// exclusive-choice cut (an optional-empty-traces choice has a single labeled child, so it
/// separates no pair). A loop node is a loop cut unless a child is silent, as in the tau-loop and
/// flower fall throughs.
///
/// `top_loop` is whether a loop sits strictly above `node`. Returns the labels below `node`.
fn walk(node: &Node, top_loop: bool, under_parallel: bool, m: &mut TreeModel) -> BTreeSet<String> {
    match node {
        Node::Leaf(l) => match &l.activity_label {
            LeafLabel::Activity(a) => BTreeSet::from([a.clone()]),
            LeafLabel::Tau => BTreeSet::new(),
        },
        Node::Operator(op) => {
            let ty = op.operator_type;
            let is_loop = ty == OperatorType::Loop;
            let child_top_loop = top_loop || is_loop;
            let child_under_parallel = under_parallel
                || !matches!(
                    ty,
                    OperatorType::Sequence | OperatorType::ExclusiveChoice | OperatorType::Loop
                );
            let loop_cut = is_loop && !op.children.iter().any(is_tau);
            let own_loop_cut = !under_parallel && !top_loop && loop_cut;
            let sequence_in_loop = !under_parallel && top_loop && ty == OperatorType::Sequence;
            let own_xor_cut = !under_parallel && !top_loop && ty == OperatorType::ExclusiveChoice;
            let kids: Vec<BTreeSet<String>> = op
                .children
                .iter()
                .map(|c| walk(c, child_top_loop, child_under_parallel, m))
                .collect();
            for i in 0..kids.len() {
                for j in (i + 1)..kids.len() {
                    for x in &kids[i] {
                        for y in &kids[j] {
                            if x == y {
                                continue;
                            }
                            if !child_top_loop && ty == OperatorType::Sequence {
                                m.ordered.insert((x.clone(), y.clone()));
                            }
                            if own_xor_cut {
                                m.never.insert(unordered(x, y));
                            }
                            if own_loop_cut || sequence_in_loop {
                                m.looped.insert(unordered(x, y));
                            }
                        }
                    }
                }
            }
            kids.into_iter().flatten().collect()
        }
    }
}

fn index_of(names: &[String]) -> HashMap<&str, usize> {
    names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect()
}

pub struct TreeAbstraction {
    pub models: BTreeMap<String, TreeModel>,
}

impl TreeAbstraction {
    pub fn new(data: &LogData) -> Self {
        TreeAbstraction {
            models: tree_models(data, IMF_NOISE),
        }
    }
}

impl Abstraction for TreeAbstraction {
    fn facts(&self, input: &AbstractionInput<'_>) -> Vec<Fact> {
        let acts = index_of(input.activities());
        let types = input.object_types().to_vec();
        let mut out = Vec::new();
        for t in input.types() {
            let Some(m) = self.models.get(&types[t]) else {
                continue;
            };
            let mut push = |kind: FactKind, a: &str, b: &str| {
                let (Some(&a), Some(&b)) = (acts.get(a), acts.get(b)) else {
                    return;
                };
                if input.is_candidate(a, t) && input.is_candidate(b, t) {
                    out.push(Fact {
                        kind,
                        object_type: t,
                        activities: [a, b],
                    });
                }
            };
            for (a, b) in &m.ordered {
                push(FactKind::ORDER, a, b);
            }
            for (a, b) in &m.never {
                push(NEVER, a, b);
            }
            for (a, b) in &m.looped {
                push(LOOPED, a, b);
            }
        }
        out
    }

    fn composition(&self, kind: FactKind) -> Composition {
        if kind == FactKind::ORDER {
            Composition::Before
        } else {
            Composition::Visible
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct DeclareModel {
    pub facts: BTreeSet<(FactKind, String, String)>,
    /// Arcs without a label part for the type or with a minimum count below one.
    pub left_out: usize,
}

/// The fact kind of `arc` for type `t`, from the strictest label part that contains `t`.
fn kind_of(arc: &OCDeclareArc, t: &str) -> Option<FactKind> {
    let names = |parts: &[ObjectTypeAssociation]| {
        parts
            .iter()
            .any(|a| matches!(a, ObjectTypeAssociation::Simple { object_type } if object_type == t))
    };
    if !arc.counts.0.is_some_and(|c| c >= 1) {
        return None;
    }
    let l = &arc.label;
    let label = if names(&l.all) {
        0
    } else if names(&l.each) {
        1
    } else if names(&l.any) {
        2
    } else {
        return None;
    };
    let kinds = match arc.arc_type {
        OCDeclareArcType::EF => [EF_ALL, EF_EACH, EF_ANY],
        OCDeclareArcType::EP => [EP_ALL, EP_EACH, EP_ANY],
        OCDeclareArcType::AS => [AS_ALL, AS_EACH, AS_ANY],
        OCDeclareArcType::DF | OCDeclareArcType::DP => return None,
    };
    Some(kinds[label])
}

/// Discovers the constraints of every type with a recorded cell, over its recorded activities
/// and that type alone.
pub fn declare_models(data: &LogData, locel: &SlimLinkedOCEL) -> BTreeMap<String, DeclareModel> {
    let mut out = BTreeMap::new();
    for t in &data.types {
        let acts = data.recorded_activities(t);
        if acts.is_empty() {
            continue;
        }
        let options = OCDeclareDiscoveryOptions {
            noise_threshold: DECLARE_NOISE,
            o2o_mode: O2OMode::None,
            acts_to_use: Some(acts.iter().cloned().collect()),
            object_types_to_use: Some(vec![t.clone()]),
            counts_for_generation: DECLARE_COUNTS_FOR_GENERATION,
            counts_for_filter: DECLARE_COUNTS_FOR_FILTER,
            reduction: OCDeclareReductionMode::None,
            refinement: false,
            considered_arrow_types: [
                OCDeclareArcType::AS,
                OCDeclareArcType::EF,
                OCDeclareArcType::EP,
            ]
            .into_iter()
            .collect(),
        };
        let arcs = discover_oc_declare(locel, options);
        let mut m = DeclareModel::default();
        for arc in &arcs {
            let from = arc.from.as_str().to_string();
            let to = arc.to.as_str().to_string();
            if from == to {
                continue;
            }
            match kind_of(arc, t) {
                Some(k) if arc.arc_type == OCDeclareArcType::EP => m.facts.insert((k, to, from)),
                Some(k) => m.facts.insert((k, from, to)),
                None => {
                    m.left_out += 1;
                    continue;
                }
            };
        }
        out.insert(t.clone(), m);
    }
    out
}

/// The OC-DECLARE abstraction, with every arc as a fact with its direction and label.
///
/// An `each` fact follows along a path of facts that state at least as much per object, i.e.,
/// `each` or `all` facts of its own arc type, for `AS` also `EF` facts and `EP` facts run
/// backward. `all` and `any` facts follow only from themselves.
pub struct DeclareAbstraction {
    pub models: BTreeMap<String, DeclareModel>,
}

impl DeclareAbstraction {
    pub fn new(data: &LogData, locel: &SlimLinkedOCEL) -> Self {
        DeclareAbstraction {
            models: declare_models(data, locel),
        }
    }
}

impl Abstraction for DeclareAbstraction {
    fn facts(&self, input: &AbstractionInput<'_>) -> Vec<Fact> {
        let acts = index_of(input.activities());
        let types = input.object_types().to_vec();
        let mut out = Vec::new();
        for t in input.types() {
            let Some(m) = self.models.get(&types[t]) else {
                continue;
            };
            let mut push = |kind: FactKind, a: &str, b: &str| {
                let (Some(&a), Some(&b)) = (acts.get(a), acts.get(b)) else {
                    return;
                };
                if input.is_candidate(a, t) && input.is_candidate(b, t) {
                    out.push(Fact {
                        kind,
                        object_type: t,
                        activities: [a, b],
                    });
                }
            };
            for (k, a, b) in &m.facts {
                push(*k, a, b);
            }
        }
        out
    }

    fn composition(&self, kind: FactKind) -> Composition {
        match kind {
            EF_EACH => Composition::Response,
            EP_EACH => Composition::Precedence,
            AS_EACH => Composition::Coexistence,
            _ => Composition::Visible,
        }
    }

    fn steps(&self, kind: FactKind) -> Vec<Step> {
        let step = |kind, reversed| Step { kind, reversed };
        match kind {
            EF_EACH => vec![step(EF_EACH, false), step(EF_ALL, false)],
            EP_EACH => vec![step(EP_EACH, false), step(EP_ALL, false)],
            // An `EP` fact `(a, b)` states that every `b`-event has an `a`-event, at any time.
            AS_EACH => vec![
                step(AS_EACH, false),
                step(AS_ALL, false),
                step(EF_EACH, false),
                step(EF_ALL, false),
                step(EP_EACH, true),
                step(EP_ALL, true),
            ],
            _ => vec![step(kind, false)],
        }
    }
}
