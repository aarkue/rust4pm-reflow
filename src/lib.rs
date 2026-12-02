//! Evaluation of Reflow, as implemented in the `reflow` module of `process_mining`.

pub mod data;
pub mod deletion;
pub mod lenses;
pub mod orderings;
pub mod quality;
pub mod simplify;

use std::path::{Path, PathBuf};

use process_mining::analysis::object_centric::reflow::ReflowOptions;
use process_mining::discovery::case_centric::inductive_miner::{
    InductiveMiner, InductiveMinerOptions,
};
use process_mining::discovery::object_centric::ocpn::OcpnDiscoveryOptions;
use serde_json::Value;

/// IMf, used for every discovered net and for the trees of the model-based abstraction.
///
/// With `guard_empty_cut_parts`, a cut part that IMf's filtering empties falls through instead of
/// becoming tau, so every activity of a sublog stays in its model. Without it, IMf drops rare
/// activities (e.g., Reject Order for the customers of LRMS O2C) from the recorded and the
/// reduced models alike.
pub fn imf_options(noise: f64) -> InductiveMinerOptions {
    InductiveMinerOptions {
        guard_empty_cut_parts: true,
        ..InductiveMinerOptions::imf(noise)
    }
}

pub fn ocpn_options() -> OcpnDiscoveryOptions {
    OcpnDiscoveryOptions {
        miner: InductiveMiner::Log(imf_options(0.2)),
        ..OcpnDiscoveryOptions::default()
    }
}

pub fn expansion_options() -> ReflowOptions {
    ReflowOptions {
        expand: true,
        ..ReflowOptions::default()
    }
}

/// The corpus as `(label, file name in logs_dir())`.
pub const CORPUS: &[(&str, &str)] = &[
    ("Order Mgmt.", "order-management.xml"),
    ("Container Log.", "ContainerLogistics.xml"),
    ("Procure-to-Pay", "ocel2-p2p-updated.xml"),
    ("Hinge", "socel2_hinge.xml"),
    ("LRMS O2C", "01_o2c.xml"),
    ("LRMS P2P", "02_p2p.xml"),
    ("LRMS Hiring", "03_hiring.xml"),
    ("LRMS Hospital", "04_hospital.xml"),
    ("BPIC2017", "bpic2017-no-W.xml.gz"),
];

/// The corpus entries whose file name contains one of the command-line arguments, or all of
/// them without arguments.
pub fn selected() -> Vec<(&'static str, &'static str)> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    CORPUS
        .iter()
        .filter(|(_, f)| args.is_empty() || args.iter().any(|a| f.contains(a.as_str())))
        .copied()
        .collect()
}

pub fn is_subset() -> bool {
    std::env::args().len() > 1
}

/// `REFLOW_LOGS`, or `logs/` of this repository.
pub fn logs_dir() -> PathBuf {
    std::env::var("REFLOW_LOGS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("logs"))
}

/// `REFLOW_RESULTS`, or `results/` of this repository.
pub fn results_dir() -> PathBuf {
    std::env::var("REFLOW_RESULTS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("results"))
}

pub fn stem(file: &str) -> String {
    let s = file.strip_suffix(".gz").unwrap_or(file);
    Path::new(s)
        .file_stem()
        .map(|x| x.to_string_lossy().into_owned())
        .unwrap_or_default()
}

pub fn write(name: &str, doc: &Value) {
    let dir = results_dir();
    std::fs::create_dir_all(&dir).expect("results dir");
    let p = dir.join(name);
    std::fs::write(&p, serde_json::to_string_pretty(doc).unwrap()).expect("write results");
    eprintln!("written {}", p.display());
}
