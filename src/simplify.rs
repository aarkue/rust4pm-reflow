//! Simplification of the silent transitions of a Petri net before its arcs are counted. Every
//! rule scans silent transitions in id order, so the result depends on the net alone.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use process_mining::core::process_models::case_centric::petri_net::{
    AcceptingPetriNet, ArcType, Marking,
};

/// Weighted neighbors of a transition, `(place, weight)`.
type Neighbors = Vec<(u32, u32)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum End {
    P(u32),
    T(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SArc {
    pub from: End,
    pub to: End,
    pub weight: u32,
}

impl SArc {
    fn contains(&self, n: End) -> bool {
        self.from == n || self.to == n
    }
}

#[derive(Debug, Clone, Default)]
pub struct SNet {
    pub places: BTreeSet<u32>,
    pub transitions: BTreeMap<u32, Option<String>>,
    pub arcs: Vec<SArc>,
    pub initial: Option<HashMap<u32, u64>>,
    pub finals: Option<Vec<HashMap<u32, u64>>>,
}

fn marking_map(m: &Marking) -> HashMap<u32, u64> {
    m.iter()
        .filter(|(_, n)| *n > 0)
        .map(|(p, n)| (p.index() as u32, u64::from(n)))
        .collect()
}

impl SNet {
    /// Places and transitions share one id space.
    pub fn from_accepting(net: &AcceptingPetriNet) -> Self {
        let n_places = net.net.num_places() as u32;
        let t_id = |t: usize| n_places + t as u32;
        let s = SNet {
            places: (0..n_places).collect(),
            transitions: net
                .net
                .transitions()
                .map(|(id, t)| (t_id(id.index()), t.label.clone()))
                .collect(),
            arcs: net
                .net
                .arcs()
                .map(|a| match a.from_to {
                    ArcType::PlaceTransition(p, t) => SArc {
                        from: End::P(p.index() as u32),
                        to: End::T(t_id(t.index())),
                        weight: a.weight,
                    },
                    ArcType::TransitionPlace(t, p) => SArc {
                        from: End::T(t_id(t.index())),
                        to: End::P(p.index() as u32),
                        weight: a.weight,
                    },
                })
                .collect(),
            initial: Some(marking_map(&net.initial_marking)),
            finals: Some(vec![marking_map(&net.final_marking)]),
        };
        s
    }

    pub fn arc_count(&self) -> usize {
        self.arcs.len()
    }

    fn add_transition(&mut self) -> u32 {
        let id = self
            .places
            .iter()
            .chain(self.transitions.keys())
            .max()
            .map_or(0, |m| m + 1);
        self.transitions.insert(id, None);
        id
    }

    /// Pushes a second arc between the same nodes instead of merging.
    fn add_arc(&mut self, from: End, to: End, weight: u32) {
        self.arcs.push(SArc { from, to, weight });
    }

    fn remove_transition(&mut self, t: u32) {
        self.transitions.remove(&t);
        self.arcs.retain(|a| !a.contains(End::T(t)));
    }

    fn in_final(&self, p: u32) -> bool {
        self.finals
            .iter()
            .flatten()
            .any(|m| m.get(&p).copied().unwrap_or(0) > 0)
    }

    fn in_initial(&self, p: u32) -> bool {
        self.initial
            .as_ref()
            .map(|m| m.get(&p).copied().unwrap_or(0) > 0)
            .unwrap_or(false)
    }

    /// Returns the place merges `(removed, kept)` in the order they happened.
    pub fn simplify_silent(&mut self) -> Vec<(u32, u32)> {
        let mut merges = Vec::new();
        loop {
            let mut changed = false;

            let mut pre: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
            let mut post: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
            let mut place_out: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut place_in: HashMap<u32, Vec<u32>> = HashMap::new();
            for a in &self.arcs {
                match (a.from, a.to) {
                    (End::P(p), End::T(t)) => {
                        pre.entry(t).or_default().push((p, a.weight));
                        place_out.entry(p).or_default().push(t);
                    }
                    (End::T(t), End::P(p)) => {
                        post.entry(t).or_default().push((p, a.weight));
                        place_in.entry(p).or_default().push(t);
                    }
                    _ => unreachable!("arcs join a place and a transition"),
                }
            }

            let tau_ids: Vec<u32> = self
                .transitions
                .iter()
                .filter(|(_, l)| l.is_none())
                .map(|(id, _)| *id)
                .collect();

            // Self-loop tau.
            for t in &tau_ids {
                let mut a = pre.get(t).cloned().unwrap_or_default();
                let mut b = post.get(t).cloned().unwrap_or_default();
                a.sort_unstable();
                b.sort_unstable();
                if !a.is_empty() && a == b {
                    self.remove_transition(*t);
                    changed = true;
                }
            }
            if changed {
                continue;
            }

            // Unconditional fork.
            for t in &tau_ids {
                if !self.transitions.contains_key(t) {
                    continue;
                }
                let Some(ins) = pre.get(t) else { continue };
                if ins.len() != 1 {
                    continue;
                }
                let (p, w) = ins[0];
                if w != 1 {
                    continue;
                }
                if place_in.get(&p).is_some_and(|v| !v.is_empty()) {
                    continue;
                }
                if place_out.get(&p).map(Vec::len) != Some(1) {
                    continue;
                }
                let Some(init) = &self.initial else { continue };
                if init.get(&p).copied().unwrap_or(0) != 1 {
                    continue;
                }
                if self.in_final(p) {
                    continue;
                }
                let Some(outs) = post.get(t).cloned() else {
                    continue;
                };
                if outs.is_empty() {
                    continue;
                }
                self.remove_transition(*t);
                self.places.remove(&p);
                if let Some(m) = &mut self.initial {
                    m.remove(&p);
                    for (q, wq) in &outs {
                        *m.entry(*q).or_default() += u64::from(*wq);
                    }
                }
                changed = true;
                break;
            }
            if changed {
                continue;
            }

            // Unconditional join.
            for t in &tau_ids {
                if !self.transitions.contains_key(t) {
                    continue;
                }
                let Some(outs) = post.get(t) else { continue };
                if outs.len() != 1 {
                    continue;
                }
                let (q, w) = outs[0];
                if w != 1 {
                    continue;
                }
                if place_out.get(&q).is_some_and(|v| !v.is_empty()) {
                    continue;
                }
                if place_in.get(&q).map(Vec::len) != Some(1) {
                    continue;
                }
                if self.initial.as_ref().is_some_and(|m| m.contains_key(&q)) {
                    continue;
                }
                let Some(fms) = &self.finals else { continue };
                if fms.is_empty() || fms.iter().any(|m| m.get(&q).copied().unwrap_or(0) != 1) {
                    continue;
                }
                let Some(ins) = pre.get(t).cloned() else {
                    continue;
                };
                if ins.is_empty() {
                    continue;
                }
                self.remove_transition(*t);
                self.places.remove(&q);
                if let Some(fms) = &mut self.finals {
                    for m in fms {
                        if m.remove(&q).is_some() {
                            for (p, wp) in &ins {
                                *m.entry(*p).or_default() += u64::from(*wp);
                            }
                        }
                    }
                }
                changed = true;
                break;
            }
            if changed {
                continue;
            }

            // Series tau.
            for t in &tau_ids {
                let (Some(a), Some(b)) = (pre.get(t), post.get(t)) else {
                    continue;
                };
                if a.len() != 1 || b.len() != 1 {
                    continue;
                }
                let (p, wp) = a[0];
                let (q, wq) = b[0];
                if p == q || wp != 1 || wq != 1 {
                    continue;
                }
                let p_exclusive = place_out.get(&p).map(Vec::len) == Some(1) && !self.in_final(p);
                let q_exclusive = place_in.get(&q).map(Vec::len) == Some(1) && !self.in_initial(q);
                let (gone, kept) = if p_exclusive {
                    (p, q)
                } else if q_exclusive {
                    (q, p)
                } else {
                    continue;
                };
                self.remove_transition(*t);
                self.places.remove(&gone);
                for arc in &mut self.arcs {
                    if arc.from == End::P(gone) {
                        arc.from = End::P(kept);
                    }
                    if arc.to == End::P(gone) {
                        arc.to = End::P(kept);
                    }
                }
                merges.push((gone, kept));
                let move_tokens = |m: &mut HashMap<u32, u64>| {
                    if let Some(n) = m.remove(&gone) {
                        *m.entry(kept).or_default() += n;
                    }
                };
                if let Some(m) = &mut self.initial {
                    move_tokens(m);
                }
                if let Some(fs) = &mut self.finals {
                    for m in fs {
                        move_tokens(m);
                    }
                }
                changed = true;
                break;
            }
            if changed {
                continue;
            }

            // Dual series.
            'dual: for t1 in &tau_ids {
                if !self.transitions.contains_key(t1) {
                    continue;
                }
                let Some(outs) = post.get(t1) else { continue };
                for (p_mid, w) in outs {
                    if *w != 1 {
                        continue;
                    }
                    let only_in = place_in.get(p_mid).map(Vec::len) == Some(1);
                    let only_out = place_out.get(p_mid).map(Vec::len) == Some(1);
                    if !only_in || !only_out {
                        continue;
                    }
                    let t2 = place_out[p_mid][0];
                    if t2 == *t1 || self.transitions.get(&t2).is_some_and(|l| l.is_some()) {
                        continue;
                    }
                    let t2_only_p = pre.get(&t2).map(|a| a.as_slice()) == Some(&[(*p_mid, 1)][..]);
                    let t1_only_p = post.get(t1).map(|a| a.as_slice()) == Some(&[(*p_mid, 1)][..]);
                    if !t2_only_p && !t1_only_p {
                        continue;
                    }
                    if pre
                        .get(&t2)
                        .map(|a| a.iter().filter(|(x, _)| x == p_mid).count())
                        != Some(1)
                    {
                        continue;
                    }
                    let marked = self
                        .initial
                        .iter()
                        .chain(self.finals.iter().flatten())
                        .any(|m| m.get(p_mid).copied().unwrap_or(0) > 0);
                    if marked {
                        continue;
                    }
                    let merged = self.add_transition();
                    let mut add: BTreeMap<(bool, u32), u32> = BTreeMap::new();
                    for (pl, w) in pre.get(t1).into_iter().flatten() {
                        *add.entry((true, *pl)).or_default() += w;
                    }
                    for (pl, w) in pre.get(&t2).into_iter().flatten() {
                        if pl != p_mid {
                            *add.entry((true, *pl)).or_default() += w;
                        }
                    }
                    for (pl, w) in post.get(t1).into_iter().flatten() {
                        if pl != p_mid {
                            *add.entry((false, *pl)).or_default() += w;
                        }
                    }
                    for (pl, w) in post.get(&t2).into_iter().flatten() {
                        *add.entry((false, *pl)).or_default() += w;
                    }
                    for ((is_in, pl), w) in add {
                        if is_in {
                            self.add_arc(End::P(pl), End::T(merged), w);
                        } else {
                            self.add_arc(End::T(merged), End::P(pl), w);
                        }
                    }
                    let p_mid = *p_mid;
                    let t1 = *t1;
                    self.transitions.remove(&t1);
                    self.transitions.remove(&t2);
                    self.places.remove(&p_mid);
                    self.arcs.retain(|a| {
                        !a.contains(End::T(t1))
                            && !a.contains(End::T(t2))
                            && !a.contains(End::P(p_mid))
                    });
                    changed = true;
                    break 'dual;
                }
            }
            if changed {
                continue;
            }

            // Duplicate tau.
            let mut seen: HashSet<(Neighbors, Neighbors)> = HashSet::new();
            for id in &tau_ids {
                if !self.transitions.contains_key(id) {
                    continue;
                }
                let mut a = pre.get(id).cloned().unwrap_or_default();
                let mut b = post.get(id).cloned().unwrap_or_default();
                a.sort_unstable();
                b.sort_unstable();
                if !seen.insert((a, b)) {
                    self.remove_transition(*id);
                    changed = true;
                    break;
                }
            }
            if changed {
                continue;
            }

            // Disconnected, unmarked places.
            let connected: HashSet<End> = self.arcs.iter().flat_map(|a| [a.from, a.to]).collect();
            let marked: HashSet<u32> = self
                .initial
                .iter()
                .flat_map(|m| m.keys())
                .chain(self.finals.iter().flatten().flat_map(|m| m.keys()))
                .copied()
                .collect();
            let before = self.places.len();
            self.places
                .retain(|p| connected.contains(&End::P(*p)) || marked.contains(p));
            if self.places.len() != before {
                changed = true;
            }

            if !changed {
                break;
            }
        }
        merges
    }
}

pub fn simplified_arcs<'a>(nets: impl IntoIterator<Item = &'a AcceptingPetriNet>) -> usize {
    nets.into_iter()
        .map(|n| {
            let mut s = SNet::from_accepting(n);
            s.simplify_silent();
            s.arc_count()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn net(arcs: &[(End, End)], taus: &[u32], labeled: &[u32]) -> SNet {
        let mut s = SNet::default();
        for (a, b) in arcs {
            for e in [a, b] {
                if let End::P(p) = e {
                    s.places.insert(*p);
                }
            }
            s.arcs.push(SArc {
                from: *a,
                to: *b,
                weight: 1,
            });
        }
        for t in taus {
            s.transitions.insert(*t, None);
        }
        for t in labeled {
            s.transitions.insert(*t, Some(format!("L{t}")));
        }
        s.initial = Some(HashMap::new());
        s.finals = Some(vec![HashMap::new()]);
        s
    }

    #[test]
    fn series_tau_fuses() {
        use End::*;
        // producer(10) -> p0 -> tau(11) -> p1 -> consumer(12)
        let mut s = net(
            &[(T(10), P(0)), (P(0), T(11)), (T(11), P(1)), (P(1), T(12))],
            &[11],
            &[10, 12],
        );
        let merges = s.simplify_silent();
        assert_eq!(merges, vec![(0, 1)]);
        assert_eq!(s.arc_count(), 2);
    }

    #[test]
    fn duplicate_tau_drops_labeled_twin_stays() {
        use End::*;
        let mut s = net(
            &[
                (P(0), T(10)),
                (T(10), P(1)),
                (P(0), T(11)),
                (T(11), P(1)),
                (P(0), T(12)),
                (T(12), P(1)),
            ],
            &[10, 11],
            &[12],
        );
        s.simplify_silent();
        assert_eq!(s.transitions.len(), 2);
        assert!(s.transitions.contains_key(&12));
    }

    #[test]
    fn self_loop_tau_removed() {
        use End::*;
        let mut s = net(&[(P(0), T(10)), (T(10), P(0))], &[10], &[]);
        s.initial = Some(HashMap::from([(0, 1)]));
        s.simplify_silent();
        assert!(s.transitions.is_empty());
        assert!(s.arcs.is_empty());
        assert!(s.places.contains(&0));
    }
}
