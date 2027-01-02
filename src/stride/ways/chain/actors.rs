//! Ask a controller for each obstacle of the line, once per lead side.
use super::track::{Action, Stage, Track};
use crate::{
    format::AjianError,
    stride::{
        field, refuse, skill_air::flight, skill_cover, skill_ladder, skill_rail,
        skill_stairs::steps, skills::Response, state::Col, vectors::*,
    },
};
use serde_json::{json, Value};

/// What a part of the line leaves out.
fn defaults(kind: &str) -> Option<Value> {
    Some(match kind {
        "Rail" => json!({
            "height":0.866,"depth":0.162,"style":"auto","speed":3.725,"exit_speed":0.,
            "approach":0.,"departure":0.,"arm":1.,"energy":1.,"life":0.851,"exchange":false,
            "drop":0.,"drive":-1.
        }),
        "Leap" => json!({
            "width":1.42,"drop":0.,"high":0.144,"speed":3.484,"exit_speed":0.,"angle":0.,
            "approach":0.,"departure":0.,"run_up":0.,"life":0.914,"energy":1.,"arm":1.,
            "loose":0.,"drive":-1.,"build_speed":false
        }),
        "StepOff" => json!({
            "speed":3.786,"exit_speed":0.,"angle":0.,"approach":0.,"departure":0.,"drop":0.827,
            "arm":1.,"life":0.862,"energy":1.,"drive":-1.
        }),
        "Ladder" => json!({
            "rungs":8,"spacing":0.301,"cadence":133.,"speed":3.22,"exit_speed":1.235,
            "approach":0.,"departure":0.,"take_second":false,"handrail":true,"life":0.842,
            "arm":1.
        }),
        "Shelter" => json!({
            "height":1.714,"look":"edge","speed":3.72,"power":0.72,"run_in":1.256,"angle":0.,
            "clear":0.304,"lean":1.,"wait":0.699,"duration":0.747,"after":1.125,"tempo":1.,
            "eye":0.,"brace":true,"release":false,"life":0.872
        }),
        "Treads" => json!({
            "count":8,"rise":0.153,"tread":0.31,"skip":1,"speed":3.763,"exit_speed":3.62,
            "short":2,"beat":0.,"before":9,"after":10
        }),
        _ => return None,
    })
}

pub(super) fn kind(part: &Value) -> Result<&str, AjianError> {
    match part["kind"].as_str() {
        Some(kind) if defaults(kind).is_some() => Ok(kind),
        _ => refuse("unsupported family"),
    }
}

/// The settings shared by all parts of a line.
pub(super) struct Shared {
    pub seed: u64,
    pub hz: f64,
    pub pace: f64,
}

/// Generate part `k`, on the named lead side or on both.
pub(super) fn tracks(
    part: &Value,
    k: usize,
    last: bool,
    q: &Shared,
) -> Result<Vec<Track>, AjianError> {
    let kind = kind(part)?;
    let mut cfg = defaults(kind).expect("a known part");
    for (name, value) in part.as_object().expect("a part with a kind") {
        let name = match (kind, name.as_str()) {
            (_, "kind") => continue,
            // A jump calls its obstacle `kind` itself.
            ("Leap", "surface") => "kind",
            (_, name) => name,
        };
        if cfg.get(name).is_none()
            && !matches!(
                name,
                "kind" | "left" | "first_right" | "seed" | "before" | "after"
            )
        {
            return refuse(format!("unknown setting {name} for {kind}"));
        }
        cfg[name] = value.clone();
    }
    for name in ["speed", "exit_speed"] {
        if let Some(v) = cfg[name].as_f64().filter(|v| *v != 0.) {
            cfg[name] = json!(v * q.pace);
        }
    }
    for (name, default) in [
        ("before", if k == 0 { 1.796 } else { 2.267 }),
        ("after", if last { 1.867 } else { 2.416 }),
    ] {
        if cfg.get(name).is_none() {
            cfg[name] = json!(default);
        }
    }
    let own = cfg["seed"].as_u64().unwrap_or(0);
    cfg["seed"] = json!(q.seed + 1061 * k as u64 + own);
    cfg["hz"] = json!(q.hz as u64);
    if kind == "Shelter" && !last {
        return refuse("a shelter must be the last action");
    }
    let lead = if kind == "Ladder" {
        "first_right"
    } else {
        "left"
    };
    let sides = match cfg.get(lead) {
        None => vec![false, true],
        Some(Value::Bool(side)) => vec![*side],
        _ => return refuse("the lead side is a boolean"),
    };
    sides
        .into_iter()
        .map(|side| {
            cfg[lead] = json!(side);
            let action = match kind {
                "Rail" => rail(&cfg, side),
                "Leap" | "StepOff" => crossing(kind, &cfg, side),
                "Ladder" => ladder(&cfg, side),
                "Shelter" => shelter(&cfg, side),
                _ => treads(&cfg, side),
            }?;
            Track::new(action)
        })
        .collect()
}

/// The phase on the left foot's clock, whichever foot leads.
fn on_left(phase: Col, side: bool) -> Option<Col> {
    let shift = if side { 0.5 } else { 0. };
    Some(phase.iter().map(|x| x + shift).collect())
}

fn events(response: &Response) -> Vec<(String, f64)> {
    response
        .events
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|e| Some((e[0].as_str()?.to_string(), e[1].as_f64()?)))
        .collect()
}

/// The obstacle without the floor of its own clip.
fn obstacle(response: &Response, count: usize) -> Vec<Value> {
    let parts = response.props["environment"]["parts"]
        .as_array()
        .expect("a stage of parts");
    parts[parts.len() - count..].to_vec()
}

fn rail(cfg: &Value, left: bool) -> Result<Action, AjianError> {
    let (response, rail) = skill_rail::solve_on_course(cfg)?;
    let turn = |key| field(cfg, key, 0.) * RAD;
    Ok(Action {
        hz: cfg["hz"].as_f64().unwrap_or(60.),
        begin: rail.onset,
        end: rail.landing,
        arrive: turn("approach"),
        leave: turn("departure"),
        level: -rail.drop,
        margin: [0.553, 0.612],
        events: events(&response),
        stage: Stage::Ridge {
            lip: rail.plan.z + rail.plan.p.depth / 2.,
            parts: obstacle(&response, 4),
        },
        entry: on_left(rail.plan.early.phase, left),
        exit: on_left(rail.stream.phase, left),
        rows: response.rows,
    })
}

fn crossing(kind: &str, cfg: &Value, left: bool) -> Result<Action, AjianError> {
    let flown = flight::fly(kind, cfg)?;
    let turn = |key| (field(cfg, "angle", 0.) + field(cfg, key, 0.)) * RAD;
    let stage = match (kind, cfg["kind"].as_str()) {
        ("StepOff", _) => Stage::Drop,
        (_, Some("bar")) => Stage::Bar(obstacle(&flown.response, 2)),
        (_, None | Some("gap")) => Stage::Void(field(cfg, "width", 0.)),
        _ => return refuse("a leap crosses a gap or a bar"),
    };
    Ok(Action {
        hz: cfg["hz"].as_f64().unwrap_or(60.),
        begin: flown.onset,
        end: flown.landing,
        arrive: turn("approach"),
        leave: turn("departure"),
        level: -field(cfg, "drop", 0.),
        margin: [0.528, 0.586],
        events: events(&flown.response),
        stage,
        entry: on_left(flown.early, left),
        exit: on_left(flown.late, left),
        rows: flown.response.rows,
    })
}

fn ladder(cfg: &Value, right: bool) -> Result<Action, AjianError> {
    let climb = skill_ladder::climb(cfg)?;
    let (t0, d) = (climb.onset, climb.duration);
    let turn = |key| field(cfg, key, 0.) * RAD;
    let rungs = field(cfg, "rungs", 8.) as usize;
    Ok(Action {
        hz: cfg["hz"].as_f64().unwrap_or(60.),
        begin: t0,
        end: t0 + d,
        arrive: turn("approach"),
        leave: turn("departure"),
        level: climb.height,
        margin: [0.68, 1.02],
        events: [
            ("第一脚上梯", t0),
            ("双手接力", t0 + 0.47 * d),
            ("登上平台", t0 + d),
            ("离梯转向", t0 + d + 0.684),
        ]
        .map(|(name, t)| (name.to_string(), t))
        .to_vec(),
        stage: Stage::Ladder(obstacle(&climb.response, 8 + rungs)),
        entry: on_left(climb.early, right),
        exit: on_left(climb.late, right),
        rows: climb.response.rows,
    })
}

fn shelter(cfg: &Value, left: bool) -> Result<Action, AjianError> {
    if field(cfg, "speed", 0.) <= 0. {
        return refuse("a moving approach is needed");
    }
    let arrival = skill_cover::arrive(cfg, true)?;
    Ok(Action {
        hz: cfg["hz"].as_f64().unwrap_or(60.),
        begin: arrival.cut,
        end: arrival.end,
        arrive: field(cfg, "angle", 0.) * RAD,
        leave: 0.,
        level: 0.,
        margin: [0.837, 0.],
        events: events(&arrival.response),
        stage: Stage::Wall(obstacle(&arrival.response, 8)),
        entry: on_left(arrival.phase, left),
        exit: None,
        rows: arrival.response.rows,
    })
}

/// A flight of stairs with two or three short steps on the lower landing.
fn treads(cfg: &Value, left: bool) -> Result<Action, AjianError> {
    let get = |key: &str| {
        cfg[key]
            .as_f64()
            .ok_or_else(|| AjianError::Message(format!("expected a number in {key}")))
    };
    let (count, rise, tread) = (get("count")?, get("rise")?, get("tread")?);
    let (speed, exit_speed) = (get("speed")?, get("exit_speed")?);
    let (skip, short, beat) = (get("skip")?, get("short")?, get("beat")?);
    let (before, after) = (get("before")?, get("after")?);
    let whole = |v: f64, lo: f64, hi: f64| v.fract() == 0. && (lo..=hi).contains(&v);
    if !(2.435..=5.184).contains(&speed) || !(2.407..=4.78).contains(&exit_speed) {
        return refuse("use a supported entry and exit speed on a stair flight");
    }
    if !whole(count, 4., 27.) || !whole(skip, 1., 2.) || count % skip != 0. {
        return refuse("the number of rises must be divisible by the stair stride");
    }
    if !(0.123..=0.183).contains(&rise.abs())
        || !(0.285..=0.34).contains(&tread)
        || !whole(short, 2., 3.)
    {
        return refuse("stair dimensions or recovery step count outside domain");
    }
    if !whole(before, 6., 16.) || !whole(after, 8., 16.) {
        return refuse("reserve complete steps on both landings");
    }
    if rise < 0. && skip != 1. {
        return refuse("take adjacent treads on the way down");
    }
    if beat != 0. && !(0.204..=0.331).contains(&beat) {
        return refuse("invalid stair period");
    }
    let up = rise > 0.;
    let period = match (beat != 0., up, skip > 1.) {
        (true, ..) => beat,
        (_, true, true) => 0.254,
        (_, true, false) => 0.238,
        _ => 0.221,
    };
    let path = json!({
        "count":count,"rise":rise,"tread":tread,"skip":skip,"period":period.max(0.224),
        "tempo":period.max(0.224) / period,"speed":if up { 2.876 } else { 2.643 },
        "before":before,"after":after,"left_lead":left,"gait":"run","assertive":0.932,
        "effort":if up { 0.732 } else { 0.561 },"seed":cfg["seed"],"hz":cfg["hz"]
    });
    let plan = json!({
        "small_steps":short,"approach":speed,"runout":exit_speed,"stride":skip,
        "level_speed":if up { exit_speed } else { speed },
        "period":if up { period } else { 0.254 },"descend":if up { 0.222 } else { period }
    });
    let run = steps::run(&path, &plan)?;
    let at = |k: usize| run.contacts[k];
    let n = run.risers;
    let count = count as usize;
    let mut marks = vec![
        ("最后平地支撑", at(0)),
        (if up { "迈上首阶" } else { "收步下阶" }, at(1)),
        (if up { "登上平台" } else { "踏上平地" }, at(n)),
    ];
    let short = short as usize;
    if !up {
        marks.extend([("第一个短步", at(n + 1)), ("恢复步幅", at(n + short))]);
    }
    marks.push(("重新加速", at(n + if up { 2 } else { short + 1 })));
    Ok(Action {
        hz: cfg["hz"].as_f64().unwrap_or(60.),
        begin: at(0),
        end: at(n),
        arrive: 0.,
        leave: 0.,
        level: count as f64 * rise,
        margin: [
            0.736,
            if up {
                0.822
            } else {
                0.892 + 0.094 * short as f64
            },
        ],
        events: marks.iter().map(|(n, t)| (n.to_string(), *t)).collect(),
        stage: Stage::Flight { count, rise, tread },
        entry: Some(run.phase.clone()),
        exit: Some(run.phase),
        rows: run.rows,
    })
}
