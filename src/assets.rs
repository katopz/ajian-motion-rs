//! Embedded engine assets: the 18 example clips, both catalogs, rig.json,
//! and the 6.3 phase-network weights — the ported engine is
//! self-contained, byte-exact copies of the upstream files under
//! `assets/`.

use std::sync::OnceLock;

/// The 30 examples that 6.5 added, each naming a preset. Only the catalog is
/// here: their clips come from controllers that are not ported.
pub const EXPANDED_JSON: &[u8] = include_bytes!("../assets/examples/expanded/index.json");
pub const CATALOG_JSON: &[u8] = include_bytes!("../assets/examples/index.json");
const MODEL_JSON: &[u8] = include_bytes!("../assets/model/synthetic.json");

pub const EXAMPLE_IDS: [&str; 18] = [
    "run",
    "walk",
    "sprint",
    "06-wave",
    "04-shoes",
    "tray-stop",
    "run-hello",
    "raise-cup",
    "offer-left",
    "set-cup",
    "forward",
    "back",
    "left",
    "right",
    "open",
    "align",
    "sit",
    "chop-wrist",
];

pub fn example_bytes(id: &str) -> &'static [u8] {
    match id {
        "04-shoes" => include_bytes!("../assets/examples/04-shoes.json"),
        "06-wave" => include_bytes!("../assets/examples/06-wave.json"),
        "align" => include_bytes!("../assets/examples/align.json"),
        "back" => include_bytes!("../assets/examples/back.json"),
        "chop-wrist" => include_bytes!("../assets/examples/chop-wrist.json"),
        "forward" => include_bytes!("../assets/examples/forward.json"),
        "left" => include_bytes!("../assets/examples/left.json"),
        "offer-left" => include_bytes!("../assets/examples/offer-left.json"),
        "open" => include_bytes!("../assets/examples/open.json"),
        "raise-cup" => include_bytes!("../assets/examples/raise-cup.json"),
        "right" => include_bytes!("../assets/examples/right.json"),
        "run" => include_bytes!("../assets/examples/run.json"),
        "run-hello" => include_bytes!("../assets/examples/run-hello.json"),
        "set-cup" => include_bytes!("../assets/examples/set-cup.json"),
        "sit" => include_bytes!("../assets/examples/sit.json"),
        "sprint" => include_bytes!("../assets/examples/sprint.json"),
        "tray-stop" => include_bytes!("../assets/examples/tray-stop.json"),
        "walk" => include_bytes!("../assets/examples/walk.json"),
        _ => panic!("unknown example {id}"),
    }
}

static RIG: OnceLock<crate::rig::Rig> = OnceLock::new();

/// The shared rig (built once; every lane reads the same tables).
pub fn rig() -> &'static crate::rig::Rig {
    RIG.get_or_init(crate::rig::build)
}

/// The shared phase network (decoded on first use).
pub fn model() -> &'static crate::net::PhaseNetwork {
    static MODEL: OnceLock<crate::net::PhaseNetwork> = OnceLock::new();
    MODEL.get_or_init(|| crate::net::PhaseNetwork::load(MODEL_JSON))
}
