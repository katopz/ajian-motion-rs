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
fn catalog() -> Value {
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

/// `render`, up to where upstream starts the controller.
pub(crate) fn render(preset: Option<&str>, changes: &[String]) -> Result<Value, CliError> {
    if preset.is_some_and(|key| catalog().get(key).is_none()) {
        return refuse("Unknown preset. Try --find or --show.");
    }
    let mut names: Vec<&str> = Vec::new();
    let mut finite = true;
    for pair in changes {
        match pair.split_once('=') {
            Some((name, value))
                if !name.is_empty() && !value.is_empty() && !names.contains(&name) =>
            {
                names.push(name);
                finite &= json_is_finite(value);
            }
            _ => return refuse("Use one --set key=value per setting."),
        }
    }
    if !finite {
        return refuse("Out of range float values are not JSON compliant");
    }
    #[cfg(feature = "skills-move")]
    if let Some(key) = preset.filter(|k| supported(k)) {
        if !changes.is_empty() {
            return refuse("Move presets currently require their original settings");
        }
        return crate::stride::render_move(key).map_err(|e| CliError::Arg(e.to_string()));
    }
    refuse(UNPORTED)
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

#[cfg(feature = "skills-move")]
fn supported(key: &str) -> bool {
    if cfg!(feature = "skills-interaction")
        && matches!(
            key.split_once('/'),
            Some(("door" | "threshold" | "drawer", _))
        )
    {
        return true;
    }
    if cfg!(feature = "skills-pickup")
        && matches!(
            key.split_once('/'),
            Some(("pick" | "pass" | "along" | "gather", _))
        )
    {
        return true;
    }
    if cfg!(feature = "skills-traversal")
        && matches!(
            key.split_once('/'),
            Some(("vault" | "flight" | "wallLand" | "absorb", _))
        )
    {
        return true;
    }
    key.starts_with("move/")
        || (cfg!(feature = "skills-air")
            && matches!(key.split_once('/'), Some(("climb" | "jump" | "cross", _))))
        || (cfg!(feature = "skills-steps")
            && matches!(
                key.split_once('/'),
                Some(("stairFlow" | "quickSteps" | "sprintSteps", _))
            ))
        || (cfg!(feature = "skills-actions")
            && matches!(
                key.split_once('/'),
                Some(("cover" | "balance" | "regain", _))
            ))
}
#[cfg(feature = "skills-move")]
pub(crate) fn move_preset(key: &str) -> Option<&'static Value> {
    static CATALOG: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    if !supported(key) {
        return None;
    }
    CATALOG.get_or_init(catalog).get(key)
}

#[cfg(test)]
mod tests {
    use super::*;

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
