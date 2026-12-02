//! What the abstractions and the deletion baseline read off a log, by name.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use process_mining::core::event_data::object_centric::OCEL;

/// One object's events as `(timestamp in milliseconds, event id, activity)`, sorted by
/// timestamp and then event id.
pub type Trace = Vec<(i64, String, String)>;

pub struct LogData {
    pub activities: Vec<String>,
    pub types: Vec<String>,
    /// Object type -> the traces of its objects, an object without events as an empty trace.
    pub traces: BTreeMap<String, Vec<Trace>>,
    /// `(activity, object type)` cells some event records.
    pub recorded: BTreeSet<(String, String)>,
}

impl LogData {
    pub fn new(ocel: &OCEL) -> Self {
        let type_of: HashMap<&str, &str> = ocel
            .objects
            .iter()
            .map(|o| (o.id.as_str(), o.object_type.as_str()))
            .collect();
        let mut per_object: HashMap<&str, Vec<(i64, String, String)>> = HashMap::new();
        let mut recorded = BTreeSet::new();
        for e in &ocel.events {
            let mut seen: BTreeSet<&str> = BTreeSet::new();
            for r in &e.relationships {
                let Some(t) = type_of.get(r.object_id.as_str()) else {
                    continue;
                };
                if !seen.insert(r.object_id.as_str()) {
                    continue;
                }
                recorded.insert((e.event_type.clone(), t.to_string()));
                per_object.entry(r.object_id.as_str()).or_default().push((
                    e.time.timestamp_millis(),
                    e.id.clone(),
                    e.event_type.clone(),
                ));
            }
        }
        let mut traces: BTreeMap<String, Vec<Trace>> = BTreeMap::new();
        for o in &ocel.objects {
            let mut evs = per_object.remove(o.id.as_str()).unwrap_or_default();
            evs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            traces.entry(o.object_type.clone()).or_default().push(evs);
        }
        let mut activities: Vec<String> = ocel.event_types.iter().map(|t| t.name.clone()).collect();
        activities.sort();
        activities.dedup();
        let mut types: Vec<String> = ocel.object_types.iter().map(|t| t.name.clone()).collect();
        types.sort();
        types.dedup();
        LogData {
            activities,
            types,
            traces,
            recorded,
        }
    }

    pub fn recorded_activities(&self, object_type: &str) -> BTreeSet<String> {
        self.recorded
            .iter()
            .filter(|(_, t)| t == object_type)
            .map(|(a, _)| a.clone())
            .collect()
    }
}
