//! Dispatch the straight, switchback, and platform flights. Only stairFlow
//! applies the final arm regulation. All three families expose their scenery.
use super::{clock, corner, energy, field, foot, legs, prepare, regulate, turn, Branch, Clock};
use crate::{
    format::AjianError,
    linalg::{np_round, Vec3},
    stride::{refuse, skills::Response, state::Col},
};
use serde_json::{json, Value};

pub(in crate::stride) fn solve(mode: &str, cfg: &Value) -> Result<Response, AjianError> {
    match mode {
        "StairSingle" => single(cfg),
        "StairAngle" => corner::solve(cfg),
        "StairTurn" | "CompactRecovery" | "ThroughReturn" => {
            let up = branch(cfg, mode, true)?;
            let down = branch(cfg, mode, false)?;
            let finish =
                up.at + (0.438 * field(cfg, "turn_time", 0.987) + field(cfg, "wait", 0.075));
            let plan = (mode == "StairTurn")
                .then(|| regulate::turn_plan(&up.clock, &down.clock, cfg, finish, down.at));
            let mut out = turn::run(cfg, up, down)?;
            if let Some(p) = plan {
                regulate::regulate(&mut out.rows, &p, cfg)?;
            }
            Ok(out)
        }
        // The plain return neither plans short steps nor powers out of them.
        #[cfg(feature = "skills-ways")]
        "QuickReturn" => {
            let mut plain = cfg.clone();
            plain["small_steps"] = json!(0);
            solve("ThroughReturn", &plain)
        }
        _ => refuse("Unknown stair controller"),
    }
}

/// A straight flight with both landings, on one clock.
#[cfg(feature = "skills-ways")]
pub(in crate::stride) struct Run {
    pub rows: Vec<Col>,
    pub phase: Col,
    /// Seconds of the contact on the landing before the first riser, and of
    /// every contact after it.
    pub contacts: Col,
    /// How many of these stand on a riser.
    pub risers: usize,
}

#[cfg(feature = "skills-ways")]
pub(in crate::stride) fn run(path: &Value, cfg: &Value) -> Result<Run, AjianError> {
    let mut c = clock::flight(path, cfg, false)?;
    let rows = rows(&mut c, path, cfg, "CompactRecovery")?;
    Ok(Run {
        rows,
        phase: c.a.phi[c.a.window.clone()].to_vec(),
        contacts: c.times[(-c.k[0]) as usize..].to_vec(),
        risers: c.n,
    })
}

fn rows(c: &mut Clock, path: &Value, cfg: &Value, mode: &str) -> Result<Vec<Col>, AjianError> {
    let (v, preload) = prepare(c, path);
    if mode != "StairSingle" {
        energy::tune(c, cfg);
    }
    let feet = [-1., 1.].map(|s| foot::stair_foot(c, &v, s));
    legs::step_rows(c, feet, preload, cfg, mode)
}

fn single(cfg: &Value) -> Result<Response, AjianError> {
    let mut c = clock::clock(cfg)?;
    let mut rows = rows(&mut c, cfg, cfg, "StairSingle")?;
    let events = regulate::single_cues(&c);
    regulate::regulate(&mut rows, &regulate::single_plan(&c), cfg)?;
    Ok(Response {
        rows,
        events,
        props: flight_props(&c),
    })
}

pub(super) fn flight_props(c: &Clock) -> Value {
    // Drop the schedule's 19 padded contacts on each side of the clip.
    let path = &c.center[19..c.center.len() - 19];
    let half = path[path.len() - 1][0] * 0.5;
    let lo = path.iter().map(|p| p[2] - 1.78).fold(-1., f64::min);
    let hi = path
        .iter()
        .map(|p| p[2] + 1.67)
        .fold((c.levels.len() - 2) as f64 * c.tread + 1.3, f64::max);
    ledges(
        &c.levels,
        c.tread,
        lo,
        hi,
        1.69,
        Some((half, 1.98 + 2. * half.abs())),
    )
}

fn branch(cfg: &Value, mode: &str, up: bool) -> Result<Branch, AjianError> {
    let get = |k, d| field(cfg, k, d);
    let high = get("highest", 10.) as usize;
    let extra = get("extra", 7.) as usize;
    let stride = get("stride", 2.) as usize;
    if !(5..=22).contains(&high) || !(3..=10).contains(&extra) || !(1..=2).contains(&stride) {
        return refuse("Invalid switchback stair count or stride");
    }
    let mut count = high + extra;
    if up && stride == 2 && high % 2 == 1 && count.is_multiple_of(2) {
        count += 1;
    }
    let mid = if up { high.div_ceil(stride) } else { extra + 1 };
    let descend = get("descend", 0.219);
    let period = if up {
        get("period", 0.254)
    } else {
        descend.max(0.224)
    };
    let path = json!({
    "count":count,"tread":get("tread",0.317),"rise":get("rise",0.153)*if up{1.}else{-1.},
    "skip":if up{stride}else{1},"period":period,"tempo":if up{1.}else{period/descend},
    "speed":get("speed",2.97)*if up{1.}else{0.916},
    "before":if up{get("before",5.)}else{3.},"after":if up{3.}else{get("after",6.)},
    "left_lead":mid.is_multiple_of(2)!=up,"gait":"run","assertive":0.932,
    "effort":get("sprint",0.745)*if up{1.}else{0.729},"hz":get("hz",60.),
    "seed":cfg["seed"].as_u64().unwrap_or(271)+if up{0}else{51801}
    });
    let mut c = clock::flight(&path, cfg, false)?;
    let ix = mid + (-c.k[0]) as usize;
    if c.foot[ix] != if up { -1. } else { 1. } {
        return refuse("Invalid switchback support foot");
    }
    let at = c.times[ix];
    let rows = rows(&mut c, &path, cfg, mode)?;
    let t = c.a.t[c.a.window.clone()].to_vec();
    Ok(Branch {
        rows,
        at,
        t,
        clock: c,
    })
}

pub(super) fn turn_props(cfg: &Value, lo: f64) -> Value {
    let count = (field(cfg, "highest", 10.) + field(cfg, "extra", 7.)) as usize;
    let tread = field(cfg, "tread", 0.317);
    let rise = field(cfg, "rise", 0.153);
    let levels: Col = (0..=count).map(|k| k as f64 * rise).collect();
    ledges(
        &levels,
        tread,
        lo,
        (count - 1) as f64 * tread + 1.23,
        1.82,
        None,
    )
}

pub(in crate::stride) fn block(c: Vec3, size: Vec3, rgb: Vec3) -> Value {
    let round = |x| np_round(x, 6);
    json!({"c":c.map(round),"size":size.map(round),"rgb":rgb})
}
pub(in crate::stride) fn environment(blocks: Vec<Value>) -> Value {
    let identity = [0, 0, 0, 0, 0, 0, 1];
    json!({"environment":{"shape":"assembly","parameter":1,"parts":blocks,"xyz_xyzw":[identity,identity]}})
}

fn ledges(
    levels: &[f64],
    tread: f64,
    lo: f64,
    hi: f64,
    width: f64,
    last: Option<(f64, f64)>,
) -> Value {
    let zs: Col = (0..levels.len() - 1).map(|i| i as f64 * tread).collect();
    environment(platforms(&zs, levels, lo, hi, width, last, None, true))
}
#[allow(clippy::too_many_arguments)]
pub(in crate::stride) fn platforms(
    zs: &[f64],
    levels: &[f64],
    lo: f64,
    hi: f64,
    width: f64,
    last: Option<(f64, f64)>,
    first: Option<(f64, f64)>,
    edges: bool,
) -> Vec<Value> {
    let n = zs.len();
    let mut blocks = Vec::new();
    for (i, &h) in levels.iter().enumerate() {
        let a = if i == 0 { lo } else { zs[i - 1] };
        let b = if i == n { hi } else { zs[i] };
        let prev = levels[i.saturating_sub(1)];
        let next = levels[(i + 1).min(n)];
        let top = h - 0.05;
        let bottom = (top - 0.09).min(prev.min(next) - 0.061);
        let (mid, w) = last
            .filter(|_| i == n)
            .or(first.filter(|_| i == 0))
            .unwrap_or((0., width));
        let cap = if i % 2 == 1 {
            [0.826, 0.838, 0.776]
        } else {
            [0.853, 0.855, 0.795]
        };
        blocks.push(block(
            [mid, (h + top) * 0.5, (a + b) * 0.5],
            [w, 0.05, b - a],
            cap,
        ));
        blocks.push(block(
            [mid, (top + bottom) * 0.5, (a + b) * 0.5],
            [w - 0.003, top - bottom, (b - a) - 0.002],
            [0.633, 0.699, 0.668],
        ));
        if !edges {
            continue;
        }
        if h > prev + 0.016 || h > next + 0.016 {
            let pos = if h > prev + 0.016 {
                a + 0.023
            } else {
                b - 0.023
            };
            blocks.push(block(
                [mid, h + 0.00036, pos],
                [w - 0.036, 0.001, 0.020],
                [0.655, 0.729, 0.678],
            ));
        }
        if b - a > 1.1 {
            for j in 1..=((b - a) / 0.69) as usize {
                let pos = a + j as f64 * 0.69;
                if pos < b - 0.17 {
                    blocks.push(block(
                        [mid, h + 0.00023, pos],
                        [w - 0.003, 0.0007, 0.005],
                        [0.746, 0.791, 0.726],
                    ));
                }
            }
        }
    }
    blocks
}
