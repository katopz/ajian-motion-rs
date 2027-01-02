//! Upstream's `movement/presets.py`: the 500 presets, the ids
//! that 6.5.1 retired and still answers to, and the on-demand controllers of 6.5. Generation is opt-in and separate from lookup.

use crate::cli::CliError;
use crate::conversational_hands::casefold;
use serde_json::Value;

const COMPATIBILITY: &[u8] = include_bytes!("../assets/skills65/compatibility.json");
const INPUTS: &[u8] = include_bytes!("../assets/skills65/inputs.json");
const LIBRARY: &[u8] = include_bytes!("../assets/skills65/library.json");
const PRESETS: &[u8] = include_bytes!("../assets/skills65/presets.json");
pub(crate) const UNPORTED: &str = "The full-body controllers of 6.5 are not ported yet. \
     Generate this one with the original motion.py";

fn parse(data: &[u8]) -> Value {
    serde_json::from_slice(data).expect("embedded JSON")
}

/// `catalog`: the published presets, then the retired ids with their old settings.
pub(crate) fn catalog() -> Value {
    let mut all = parse(PRESETS);
    let entries = all.as_object_mut().expect("a map");
    if let Value::Object(aliases) = parse(COMPATIBILITY) {
        for (key, mut info) in aliases {
            entries.insert(key, info["recipe"].take());
        }
    }
    all
}

fn refuse<T>(text: &str) -> Result<T, CliError> {
    Err(CliError::Arg(text.into()))
}

/// The names `--generate` and `--describe` take, sorted as upstream lists them.
pub(crate) fn controllers() -> Vec<String> {
    let inputs = parse(INPUTS);
    let mut names: Vec<String> = inputs.as_object().expect("a map").keys().cloned().collect();
    names.sort();
    names
}

/// `--describe`.
pub(crate) fn describe(name: &str) -> String {
    crate::jsonw::pretty(&parse(INPUTS)[name]) + "\n"
}

/// `--show`.
pub(crate) fn show(key: &str) -> Result<String, CliError> {
    match catalog().get(key) {
        // An empty key reads as no key there, and the search then has no text.
        _ if key.is_empty() => Err(CliError::Uncaught(
            "AttributeError: 'NoneType' object has no attribute 'casefold'".into(),
        )),
        Some(recipe) => Ok(crate::jsonw::pretty(recipe) + "\n"),
        None => refuse("Unknown preset. Search with --find first."),
    }
}

/// `--find`: every term, in any field of the row.
pub(crate) fn find(text: &str) -> Result<String, CliError> {
    let needle = casefold(text);
    let terms: Vec<&str> = needle
        .split(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
        .filter(|term| !term.is_empty())
        .collect();
    let mut out = String::new();
    for row in parse(LIBRARY).as_array().expect("a list") {
        let field = |name: &str| row[name].as_str().expect("library text");
        let mut fields: Vec<String> = ["key", "mode", "name", "title", "en", "ja", "group"]
            .map(|name| field(name).to_string())
            .into();
        let family = row["family"].as_object().expect("library family");
        fields.extend(family.values().map(|v| v.as_str().unwrap_or("").into()));
        if row["section"] == "npc" {
            fields.push("NPC daily life 日常 暮らし".into());
        }
        // `str(featured or '')`
        fields.push(match &row["featured"] {
            Value::Number(n) if n.as_f64() != Some(0.0) => n.to_string(),
            Value::String(s) => s.clone(),
            _ => String::new(),
        });
        let all = casefold(&fields.join(" "));
        if terms.iter().all(|term| all.contains(term)) {
            let (key, mode) = (field("key"), field("mode"));
            let (en, name) = (field("en"), field("name"));
            out.push_str(&format!("{key:<34} {mode:<18} {en} {name}\n"));
        }
    }
    if out.is_empty() {
        return refuse("No results. Try --find suitcase, --find stair or --find bucket");
    }
    Ok(out)
}

/// `render`: generate a preset, or an on-demand controller as `@name`.
pub(crate) fn render(key: &str, changes: &[String]) -> Result<Value, CliError> {
    if !key.starts_with('@') && catalog().get(key).is_none() {
        return refuse("Unknown preset. Try --find or --show.");
    }
    let mut names: Vec<&str> = Vec::new();
    #[cfg(feature = "skills-move")]
    let mut settings = Vec::new();
    let mut finite = true;
    for pair in changes {
        match pair.split_once('=') {
            Some((name, value))
                if !name.is_empty() && !value.is_empty() && !names.contains(&name) =>
            {
                names.push(name);
                finite &= json_is_finite(value);
                #[cfg(feature = "skills-move")]
                settings.push((name, scalar(value)));
            }
            _ => return refuse("Use one --set key=value per setting."),
        }
    }
    if !finite {
        return refuse("Out of range float values are not JSON compliant");
    }
    #[cfg(feature = "skills-move")]
    if supported(key) {
        return crate::stride::render_move(key, &settings)
            .map_err(|e| CliError::Arg(e.to_string()));
    }
    refuse(UNPORTED)
}

/// What `--set` leaves of a value: JSON where it parses, else the text itself.
#[cfg(feature = "skills-move")]
fn scalar(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| text.into())
}

/// `parameters` of `skills65/solve.py`: the settings to report, and the same
/// ones for the solver. Python counts `true` as 1 there, and any other number
/// than 0 as true.
#[cfg(feature = "skills-move")]
pub(crate) fn change(
    preset: &Value,
    changes: &[(&str, Value)],
) -> Result<(Value, Value), crate::format::AjianError> {
    let refuse = |text: String| {
        let text = format!("ValueError: {text}");
        Err(crate::format::AjianError::Message(text))
    };
    let mut shown = preset["params"].clone();
    let mut solved = shown.clone();
    let deep = preset["mode"] == "FreeTerrain";
    for (name, value) in changes {
        let nested = deep && shown.get(name).is_none();
        let old = if nested { &shown["params"] } else { &shown }.get(name);
        let Some(old) = old.filter(|v| !v.is_array() && !v.is_object()) else {
            return refuse(format!(
                "Expected an editable scalar from --show, got {name}"
            ));
        };
        if value.is_array() || value.is_object() {
            return refuse(format!("Expected a finite scalar for {name}"));
        }
        let counts = |v: &Value| v.is_number() || v.is_boolean();
        if counts(old) && !counts(value) {
            return refuse(format!("Expected a number for {name}"));
        }
        let plain = match (old, value) {
            (Value::Number(_), Value::Bool(v)) => u8::from(*v).into(),
            (Value::Bool(_), Value::Number(v)) => (v.as_f64() != Some(0.)).into(),
            _ => value.clone(),
        };
        for (cfg, value) in [(&mut shown, value.clone()), (&mut solved, plain)] {
            let cfg = if nested { &mut cfg["params"] } else { cfg };
            cfg[*name] = value;
        }
    }
    let inner = if deep { &shown["params"] } else { &Value::Null };
    for cfg in [&shown, inner] {
        let whole = |key: &str, lo: u64, hi: u64| {
            let value = cfg.get(key)?;
            let fits = value.as_u64().is_some_and(|v| (lo..=hi).contains(&v));
            (!fits).then_some(())
        };
        if whole("hz", 24, 120).is_some() {
            return refuse("Use an integer frame rate from 24 to 120".into());
        }
        if whole("seed", 0, u32::MAX.into()).is_some() {
            return refuse("Use a non-negative integer seed under 2^32".into());
        }
    }
    Ok((shown, solved))
}

/// Whether Python's `json.loads`, which reads `NaN`, `Infinity` and `1e999`,
/// leaves a plain number that `json.dumps(allow_nan=False)` takes.
fn json_is_finite(text: &str) -> bool {
    let text = text.trim_matches([' ', '\t', '\n', '\r']);
    if matches!(text, "NaN" | "Infinity" | "-Infinity") {
        return false;
    }
    let digits = text.strip_prefix('-').unwrap_or(text).as_bytes();
    let number = match digits {
        [b'0', next, ..] => matches!(next, b'.' | b'e' | b'E'),
        [first, ..] => first.is_ascii_digit(),
        [] => false,
    } && !text.contains(".e")
        && !text.contains(".E")
        && !text.ends_with('.');
    // Without a point or an exponent it is an integer, of any size.
    let whole = digits.iter().all(u8::is_ascii_digit);
    !number || whole || text.parse::<f64>().map_or(true, f64::is_finite)
}

/// Feature, whether this build has it, and the families that it generates.
/// A family is listed once every preset in it matches upstream. Until then, and
/// for ids that another group generates, list the full id: that one wins.
#[cfg(feature = "skills-move")]
const GROUPS: &[(&str, bool, &[&str])] = &[
    ("move", true, &["move"]),
    (
        "actions",
        cfg!(feature = "skills-actions"),
        &["cover", "balance", "regain"],
    ),
    (
        "steps",
        cfg!(feature = "skills-steps"),
        &["stairFlow", "quickSteps", "sprintSteps"],
    ),
    (
        "air",
        cfg!(feature = "skills-air"),
        &["climb", "jump", "cross"],
    ),
    (
        "traversal",
        cfg!(feature = "skills-traversal"),
        &["vault", "flight", "wallLand", "absorb"],
    ),
    (
        "pickup",
        cfg!(feature = "skills-pickup"),
        &["pick", "pass", "along", "gather", "@pickup-run"],
    ),
    (
        "interaction",
        cfg!(feature = "skills-interaction"),
        &["door", "threshold", "drawer"],
    ),
    (
        "terrain",
        cfg!(feature = "skills-terrain"),
        &["terrain", "passby", "stridePick"],
    ),
    (
        "seating",
        cfg!(feature = "skills-seating"),
        &[
            "sit",
            "stool",
            "seating/EasySoft14",
            "seating/FirstTaskI5a",
            "seating/SideExitLearn14",
            "seating/SteadyLearn14",
            "seating/StepSoft14",
        ],
    ),
    ("labor", cfg!(feature = "skills-labor"), &["carry"]),
    (
        "yard",
        cfg!(feature = "skills-yard"),
        &["bench", "hands", "shovel", "laborFlow", "yard"],
    ),
    ("ways", cfg!(feature = "skills-ways"), &["ways", "step", "chain"]),
    (
        "obstacle",
        cfg!(feature = "skills-obstacle"),
        &["wallWalk", "entry"],
    ),
    ("freight", cfg!(feature = "skills-freight"), &[]),
    ("daily", cfg!(feature = "skills-daily"), RESIDENTS),
    ("solo", cfg!(feature = "skills-solo"), &[]),
    ("sports", cfg!(feature = "skills-sports"), &[]),
];

/// The domains of `src/stride/daily`, one line each.
#[cfg(feature = "skills-move")]
const RESIDENTS: &[&str] = &["daily"];

/// Presets that their family's line does not switch on. Two carry a `program`,
/// unlike the rest of their families. The autograph draws its ink at unrounded
/// sizes, whose last bit comes from the matrix library under numpy.
#[cfg(feature = "skills-move")]
const APART: &[&str] = &["yard/RakeEase17", "bends/DriveAgain", "daily/Autograph"];

#[cfg(feature = "skills-move")]
fn supported(key: &str) -> bool {
    group_of(key).is_some()
}

/// The enabled feature, without its `skills-`, that generates `key`.
#[cfg(feature = "skills-move")]
pub(crate) fn group_of(key: &str) -> Option<&'static str> {
    let listed = |name: &str| {
        GROUPS
            .iter()
            .find(|(_, _, families)| families.contains(&name))
    };
    let family = key.split_once('/').map_or("", |(family, _)| family);
    let (group, on, _) = match listed(key) {
        None if APART.contains(&key) => None,
        found => found.or_else(|| listed(family)),
    }?;
    on.then_some(*group)
}

#[cfg(feature = "skills-move")]
pub(crate) fn move_preset(key: &str) -> Option<&'static Value> {
    static CATALOG: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    static ON_DEMAND: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    if !supported(key) {
        return None;
    }
    match key.strip_prefix('@') {
        Some(name) => ON_DEMAND.get_or_init(|| parse(INPUTS)).get(name),
        None => CATALOG.get_or_init(catalog).get(key),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "skills-move")]
    #[test]
    fn disabled_groups_are_refused() {
        for (group, on, names) in GROUPS {
            for name in *names {
                let key = match name.contains(['/', '@']) {
                    true => name.to_string(),
                    false => format!("{name}/Any"),
                };
                assert_eq!(group_of(&key), on.then_some(*group), "{key}");
            }
        }
    }

    #[cfg(feature = "skills-move")]
    #[test]
    fn settings_change_as_python_would_take_them() {
        use serde_json::json;
        let preset = json!({"mode":"FreeTerrain","params":{"surface":"trail","focus":1.0,
            "params":{"hz":60,"seed":1,"left_lead":false,"lane":[]}}});
        let set = |name: &str, value: Value| change(&preset, &[(name, value)]);
        let (shown, solved) = set("left_lead", json!(1)).unwrap();
        assert_eq!(shown["params"]["left_lead"], 1);
        assert_eq!(solved["params"]["left_lead"], true);
        let (shown, solved) = set("focus", json!(true)).unwrap();
        assert_eq!(
            (&shown["focus"], &solved["focus"]),
            (&json!(true), &json!(1))
        );
        for (name, value, text) in [
            (
                "lane",
                json!(1),
                "Expected an editable scalar from --show, got lane",
            ),
            (
                "speed",
                json!(1),
                "Expected an editable scalar from --show, got speed",
            ),
            ("hz", json!("x"), "Expected a number for hz"),
            (
                "hz",
                json!(60.0),
                "Use an integer frame rate from 24 to 120",
            ),
            (
                "seed",
                json!(-1),
                "Use a non-negative integer seed under 2^32",
            ),
            (
                "surface",
                json!([1]),
                "Expected a finite scalar for surface",
            ),
        ] {
            let error = set(name, value).unwrap_err().to_string();
            assert_eq!(error, format!("ValueError: {text}"));
        }
        assert!(matches!(scalar("trail"), Value::String(_)) && scalar("1.5") == 1.5);
    }

    #[test]
    fn library_presets_and_examples_agree() {
        let presets = parse(PRESETS);
        let library = parse(LIBRARY);
        assert_eq!(presets.as_object().unwrap().len(), 500);
        assert_eq!(library.as_array().unwrap().len(), 500);
        for row in library.as_array().unwrap() {
            assert!(presets.get(row["key"].as_str().unwrap()).is_some());
        }
        assert_eq!(find("").ok().unwrap().lines().count(), 500);
    }

    #[test]
    fn retired_ids_keep_their_settings_and_are_not_listed() {
        let (all, published) = (catalog(), parse(PRESETS));
        let retired = parse(COMPATIBILITY);
        let retired = retired.as_object().unwrap();
        assert_eq!((retired.len(), all.as_object().unwrap().len()), (11, 511));
        for (key, info) in retired {
            assert!(published.get(key).is_none());
            assert!(published
                .get(info["representative"].as_str().unwrap())
                .is_some());
            assert_eq!(all[key], info["recipe"]);
            assert!(!find("").ok().unwrap().contains(&format!("{key} ")));
        }
    }

    #[test]
    fn daily_life_is_found_by_its_section() {
        for text in ["npc", "暮らし", "NPC daily"] {
            assert_eq!(find(text).ok().unwrap().lines().count(), 180, "{text}");
        }
    }

    #[test]
    fn numbers_json_would_refuse() {
        for text in ["NaN", " -Infinity ", "1e999", "-2.5E400"] {
            assert!(!json_is_finite(text), "{text}");
        }
        let many_digits = "9".repeat(400);
        for text in ["1", "nan", "inf", "1.e999", "01e999", "x", "", &many_digits] {
            assert!(json_is_finite(text), "{text}");
        }
    }
}
