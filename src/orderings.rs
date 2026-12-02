//! The orderings of a log and which of them a set of cells draws or chains.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::data::LogData;

pub type Cell = (String, String);

/// `(object type, a, b)` facts. An object votes for `(a, b)` when its first `a` event is strictly
/// before its last `b` event. A type orders `(a, b)` when one object votes for it and none for
/// `(b, a)`.
pub fn ordering_facts(data: &LogData) -> BTreeSet<(String, String, String)> {
    let mut out = BTreeSet::new();
    for (t, traces) in &data.traces {
        let mut votes: HashSet<(&str, &str)> = HashSet::new();
        for tr in traces {
            let mut first: HashMap<&str, i64> = HashMap::new();
            let mut last: HashMap<&str, i64> = HashMap::new();
            for (ts, _, a) in tr {
                first.entry(a.as_str()).or_insert(*ts);
                last.insert(a.as_str(), *ts);
            }
            for (a, fa) in &first {
                for (b, lb) in &last {
                    if a != b && fa < lb {
                        votes.insert((a, b));
                    }
                }
            }
        }
        for (a, b) in &votes {
            if !votes.contains(&(*b, *a)) {
                out.insert((t.clone(), a.to_string(), b.to_string()));
            }
        }
    }
    out
}

pub fn pairs(facts: &BTreeSet<(String, String, String)>) -> BTreeSet<(String, String)> {
    facts
        .iter()
        .map(|(_, a, b)| (a.clone(), b.clone()))
        .collect()
}

/// A fact by name `(kind, type, a, b)`, whether a flow layer makes it visible, and whether the
/// layer entails it.
pub type LinkedFact = ((&'static str, String, String, String), bool, bool);

pub struct Linked {
    pub facts: Vec<LinkedFact>,
    pub capped: usize,
}

impl Linked {
    pub fn entailed(&self) -> usize {
        self.facts.iter().filter(|f| f.2).count()
    }

    pub fn target(&self, kind: &str) -> BTreeSet<(String, String)> {
        self.pairs(kind, |_| true)
    }

    /// Pairs some type shows with a visible fact of `kind`.
    pub fn drawn(&self, kind: &str) -> BTreeSet<(String, String)> {
        self.pairs(kind, |f| f.1)
    }

    /// Pairs some fact of `kind` the layer entails is about.
    pub fn shown(&self, kind: &str) -> BTreeSet<(String, String)> {
        self.pairs(kind, |f| f.2)
    }

    fn pairs(&self, kind: &str, keep: impl Fn(&LinkedFact) -> bool) -> BTreeSet<(String, String)> {
        self.facts
            .iter()
            .filter(|f| f.0 .0 == kind && keep(f))
            .map(|f| (f.0 .2.clone(), f.0 .3.clone()))
            .collect()
    }

    /// Ordering pairs drawn, and shown but not drawn, as `(drawn, chained)`.
    pub fn drawn_chained(&self) -> (usize, usize) {
        let d = self.drawn("order");
        let s = self.shown("order");
        (d.len(), s.difference(&d).count())
    }
}

/// Checks the flow layer `flow`, cells by name, against the facts `lens` extracts from `log`,
/// including the participations a tagged log marks as added.
pub fn linked(
    log: &process_mining::core::event_data::object_centric::linked_ocel::SlimLinkedOCEL,
    lens: &dyn process_mining::analysis::object_centric::reflow::Abstraction,
    flow: &HashSet<Cell>,
) -> Linked {
    use process_mining::analysis::object_centric::reflow::linked_check;
    use process_mining::core::event_data::object_centric::linked_ocel::LinkedOCELAccess;
    let mut acts: Vec<String> = log.get_ev_types().map(|t| t.to_string()).collect();
    acts.sort();
    acts.dedup();
    let mut types: Vec<String> = log.get_ob_types().map(|t| t.to_string()).collect();
    types.sort();
    types.dedup();
    let ai: HashMap<&str, usize> = acts
        .iter()
        .enumerate()
        .map(|(i, a)| (a.as_str(), i))
        .collect();
    let ti: HashMap<&str, usize> = types
        .iter()
        .enumerate()
        .map(|(i, a)| (a.as_str(), i))
        .collect();
    let flow_idx: HashSet<(usize, usize)> = flow
        .iter()
        .filter_map(|(a, t)| Some((*ai.get(a.as_str())?, *ti.get(t.as_str())?)))
        .collect();
    let c = linked_check(log, lens, &flow_idx);
    Linked {
        facts: c
            .facts
            .iter()
            .zip(c.visible.iter().zip(&c.entailed))
            .map(|(f, (v, e))| {
                (
                    (
                        f.kind.0,
                        types[f.object_type].clone(),
                        acts[f.activities[0]].clone(),
                        acts[f.activities[1]].clone(),
                    ),
                    *v,
                    *e,
                )
            })
            .collect(),
        capped: c.capped,
    }
}
