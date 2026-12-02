//! The whole-type deletion baseline, which deletes a type that diverges at enough activities.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use process_mining::core::event_data::object_centric::OCEL;

/// Share of its activities at which a type must diverge to be deleted.
pub const DIVERGENCE_SHARE: f64 = 0.5;
/// A type participating in fewer activities is never deleted.
pub const MIN_ACTIVITIES: usize = 2;

/// The deleted types, and per type `(activities it diverges at, activities it participates in)`.
///
/// A cell `(a, ot)` diverges when one object of `ot` is involved in two events of `a` together
/// with different sets of objects of the other types.
pub fn divergent_types(ocel: &OCEL) -> (Vec<String>, BTreeMap<String, (usize, usize)>) {
    let type_of: HashMap<&str, &str> = ocel
        .objects
        .iter()
        .map(|o| (o.id.as_str(), o.object_type.as_str()))
        .collect();
    let mut seen: HashMap<(&str, &str), HashMap<&str, u64>> = HashMap::new();
    let mut diverges: HashSet<(&str, &str)> = HashSet::new();
    let mut attends: HashSet<(&str, &str)> = HashSet::new();
    for e in &ocel.events {
        let mut by_type: HashMap<&str, Vec<&str>> = HashMap::new();
        for r in &e.relationships {
            if let Some(t) = type_of.get(r.object_id.as_str()) {
                by_type.entry(t).or_default().push(r.object_id.as_str());
            }
        }
        for (t, mine) in &by_type {
            let cell = (e.event_type.as_str(), *t);
            attends.insert(cell);
            if diverges.contains(&cell) {
                continue;
            }
            let mut others: Vec<&str> = by_type
                .iter()
                .filter(|(tt, _)| *tt != t)
                .flat_map(|(_, v)| v.iter().copied())
                .collect();
            others.sort_unstable();
            let mut h = DefaultHasher::new();
            others.hash(&mut h);
            let digest = h.finish();
            let per_obj = seen.entry(cell).or_default();
            for o in mine {
                match per_obj.get(o) {
                    Some(prev) if *prev != digest => {
                        diverges.insert(cell);
                    }
                    None => {
                        per_obj.insert(o, digest);
                    }
                    _ => {}
                }
            }
            if diverges.contains(&cell) {
                seen.remove(&cell);
            }
        }
    }
    let mut per_type: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (_, t) in &attends {
        per_type.entry((*t).to_string()).or_insert((0, 0)).1 += 1;
    }
    for (_, t) in &diverges {
        per_type.entry((*t).to_string()).or_insert((0, 0)).0 += 1;
    }
    let dropped: Vec<String> = per_type
        .iter()
        .filter(|(_, (div, tot))| {
            *tot >= MIN_ACTIVITIES && (*div as f64) >= DIVERGENCE_SHARE * (*tot as f64)
        })
        .map(|(t, _)| t.clone())
        .collect();
    (dropped, per_type)
}

/// The log without the objects of `dropped` and every relation to them.
pub fn filter_ocel(ocel: &OCEL, dropped: &HashSet<String>) -> OCEL {
    let gone: HashSet<&str> = ocel
        .objects
        .iter()
        .filter(|o| dropped.contains(&o.object_type))
        .map(|o| o.id.as_str())
        .collect();
    let mut out = ocel.clone();
    out.objects.retain(|o| !dropped.contains(&o.object_type));
    for o in &mut out.objects {
        o.relationships
            .retain(|r| !gone.contains(r.object_id.as_str()));
    }
    for e in &mut out.events {
        e.relationships
            .retain(|r| !gone.contains(r.object_id.as_str()));
    }
    out.object_types.retain(|t| !dropped.contains(&t.name));
    out
}
