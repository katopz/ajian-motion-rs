//! The motion.py CLI surface, replicated: argparse-compatible flag parsing
//! (including unique-prefix abbreviation), the same command graph and
//! error conditions, and byte-identical outputs. Usage prose is ours
//! (documented drift); exit codes and error CONDITIONS are the contract.

use crate::check;
use crate::compose;
use crate::export;
use crate::format::{self, AjianError, DEFAULT_KEYS, KEY_COUNTS};
use crate::presets;
use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};

pub struct CliOutcome {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

#[derive(Default)]
struct Args {
    example: Option<String>,
    input: Option<PathBuf>,
    scene: Option<PathBuf>,
    route: Option<PathBuf>,
    list: bool,
    generate: Option<String>,
    describe: Option<String>,
    find: Option<String>,
    show: Option<String>,
    preset: Option<String>,
    set: Vec<String>,
    check: Option<PathBuf>,
    keys: Option<usize>,
    speed: Option<f64>,
    turn: Option<f64>,
    seed: Option<i128>,
    seconds: Option<f64>,
    vrm: Option<PathBuf>,
    avoidance: Option<f64>,
    out: Option<PathBuf>,
}

fn catalog() -> Vec<(String, Value)> {
    use crate::assets::{CATALOG_JSON, EXPANDED_JSON};
    [CATALOG_JSON, EXPANDED_JSON]
        .into_iter()
        .flat_map(|data| serde_json::from_slice::<Vec<Value>>(data).expect("embedded catalog"))
        .map(|e| (e["id"].as_str().unwrap().to_string(), e))
        .collect()
}

/// Every option, in the order upstream adds them; the ambiguity message lists
/// its candidates in this order.
const KNOWN: [&str; 22] = [
    "-h",
    "--help",
    "--example",
    "--input",
    "--scene",
    "--route",
    "--list",
    "--generate",
    "--describe",
    "--find",
    "--show",
    "--preset",
    "--set",
    "--check",
    "--keys",
    "--speed",
    "--turn",
    "--seed",
    "--seconds",
    "--vrm",
    "--avoidance",
    "--out",
];
/// The mutually exclusive group, one of which is required.
const SOURCES: [&str; 11] = [
    "--example",
    "--input",
    "--scene",
    "--route",
    "--list",
    "--generate",
    "--describe",
    "--find",
    "--show",
    "--preset",
    "--check",
];

enum Parsed {
    Help,
    Run(Box<Args>),
}

/// How argparse reads one argument before it consumes any.
enum Token<'a> {
    Value(&'a str),
    Flag(&'static str, Option<&'a str>),
    Unknown(&'a str),
    /// A bare `--`: everything after it is a value.
    Rest,
}

/// `ArgumentParser._parse_optional`.
fn classify(arg: &str) -> Result<Token<'_>, String> {
    if !arg.starts_with('-') || arg == "-" {
        return Ok(Token::Value(arg));
    }
    if let Some(flag) = KNOWN.into_iter().find(|k| *k == arg) {
        return Ok(Token::Flag(flag, None));
    }
    let (name, inline) = match arg.split_once('=') {
        Some((name, value)) => (name, Some(value)),
        None => (arg, None),
    };
    let matches: Vec<&'static str> = match KNOWN.into_iter().find(|k| *k == name) {
        Some(exact) => vec![exact],
        None if name.starts_with("--") => {
            KNOWN.into_iter().filter(|k| k.starts_with(name)).collect()
        }
        None => Vec::new(),
    };
    match matches[..] {
        [flag] => Ok(Token::Flag(flag, inline)),
        [] if is_negative_number(arg) || arg.contains(' ') => Ok(Token::Value(arg)),
        [] => Ok(Token::Unknown(arg)),
        _ => Err(format!(
            "ambiguous option: {arg} could match {}",
            matches.join(", ")
        )),
    }
}

/// argparse's `^-\d+$|^-\d*\.\d+$`, the only dash-led values it accepts.
fn is_negative_number(arg: &str) -> bool {
    let digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    let body = arg.strip_prefix('-').unwrap_or("");
    match body.split_once('.') {
        None => !body.is_empty() && digits(body),
        Some((whole, part)) => digits(whole) && !part.is_empty() && digits(part),
    }
}

/// Drop the surrounding space and the single underscores between digits that
/// Python's `int()` and `float()` accept.
fn plain_number(text: &str) -> Option<String> {
    let text = text.trim();
    let bytes = text.as_bytes();
    let digit = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_digit);
    let sound = (0..bytes.len()).all(|i| bytes[i] != b'_' || i > 0 && digit(i - 1) && digit(i + 1));
    sound.then(|| text.replace('_', ""))
}

fn py_float(text: &str) -> Option<f64> {
    plain_number(text)?.parse().ok()
}

/// Python `int(text)`; a value beyond `i128` saturates.
fn py_int(text: &str) -> Option<i128> {
    let text = plain_number(text)?;
    let (negative, digits) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, &text[..]),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let far = if negative { i128::MIN } else { i128::MAX };
    Some(text.parse().unwrap_or(far))
}

/// `pathlib.Path(text)`, whose spelling the refusals quote: no doubled slashes,
/// no `.` parts, and `.` for an empty path.
fn py_path(text: &str) -> PathBuf {
    let root = match text.len() - text.trim_start_matches('/').len() {
        0 => "",
        2 => "//",
        _ => "/",
    };
    let parts: Vec<&str> = text
        .split('/')
        .filter(|part| !matches!(*part, "" | "."))
        .collect();
    match format!("{root}{}", parts.join("/")) {
        path if path.is_empty() => ".".into(),
        path => path.into(),
    }
}

/// Parse argv the way argparse would.
fn parse_args(argv: &[String], examples: &[&str], controllers: &[&str]) -> Result<Parsed, String> {
    let mut tokens = Vec::with_capacity(argv.len());
    let mut rest = false;
    for arg in argv {
        tokens.push(match arg.as_str() {
            arg if rest => Token::Value(arg),
            "--" => {
                rest = true;
                Token::Rest
            }
            arg => classify(arg)?,
        });
    }
    let mut a = Args::default();
    let mut source: Option<&str> = None;
    let mut extras: Vec<&str> = Vec::new();
    let mut tokens = tokens.into_iter().peekable();
    while let Some(token) = tokens.next() {
        let (flag, inline) = match token {
            Token::Flag(flag, inline) => (flag, inline),
            Token::Value(arg) | Token::Unknown(arg) => {
                extras.push(arg);
                continue;
            }
            Token::Rest => {
                extras.push("--");
                continue;
            }
        };
        if matches!(flag, "-h" | "--help" | "--list") {
            if let Some(v) = inline {
                let flag = if flag == "--list" { flag } else { "-h/--help" };
                return Err(format!("argument {flag}: ignored explicit argument '{v}'"));
            }
        }
        if matches!(flag, "-h" | "--help") {
            return Ok(Parsed::Help);
        }
        let value = match (flag, inline) {
            ("--list", _) => "",
            (_, Some(v)) => v,
            _ => match tokens.next_if(|t| matches!(t, Token::Value(_))) {
                Some(Token::Value(v)) => v,
                _ => return Err(format!("argument {flag}: expected one argument")),
            },
        };
        let path = || Some(py_path(value));
        let float = || {
            py_float(value)
                .map(Some)
                .ok_or_else(|| format!("argument {flag}: invalid float value: '{value}'"))
        };
        let int = || {
            py_int(value).ok_or_else(|| format!("argument {flag}: invalid int value: '{value}'"))
        };
        let choice = |known: &[&str]| {
            if known.contains(&value) {
                return Ok(value.to_string());
            }
            let known: Vec<String> = known.iter().map(|c| format!("'{c}'")).collect();
            Err(format!(
                "argument {flag}: invalid choice: '{value}' (choose from {})",
                known.join(", ")
            ))
        };
        match flag {
            "--example" => a.example = Some(choice(examples)?),
            "--generate" => a.generate = Some(choice(controllers)?),
            "--describe" => a.describe = Some(choice(controllers)?),
            "--find" => a.find = Some(value.to_string()),
            "--show" => a.show = Some(value.to_string()),
            "--preset" => a.preset = Some(value.to_string()),
            "--set" => a.set.push(value.to_string()),
            "--input" => a.input = path(),
            "--scene" => a.scene = path(),
            "--route" => a.route = path(),
            "--list" => a.list = true,
            "--check" => a.check = path(),
            "--vrm" => a.vrm = path(),
            "--out" => a.out = path(),
            "--speed" => a.speed = float()?,
            "--turn" => a.turn = float()?,
            "--seconds" => a.seconds = float()?,
            "--avoidance" => a.avoidance = float()?,
            "--seed" => a.seed = Some(int()?),
            "--keys" => {
                let n = int()?;
                let known = KEY_COUNTS.into_iter().find(|k| *k as i128 == n);
                a.keys = Some(known.ok_or_else(|| {
                    format!("argument --keys: invalid choice: {n} (choose from 7, 13, 21)")
                })?);
            }
            _ => unreachable!("every KNOWN flag is handled"),
        }
        if SOURCES.contains(&flag) {
            if let Some(first) = source.filter(|f| *f != flag) {
                return Err(format!(
                    "argument {flag}: not allowed with argument {first}"
                ));
            }
            source = Some(flag);
        }
    }
    if source.is_none() {
        return Err(format!(
            "one of the arguments {} is required",
            SOURCES.join(" ")
        ));
    }
    if !extras.is_empty() {
        return Err(format!("unrecognized arguments: {}", extras.join(" ")));
    }
    Ok(Parsed::Run(Box::new(a)))
}

fn usage() -> String {
    // The captured argparse usage block, byte-exact (goldens pin it): the
    // original names itself motion.py and wraps at 80 columns, its width when
    // COLUMNS is unset and stderr is not a terminal.
    concat!(
        "usage: motion.py [-h]\n",
        "                 [--example {run,walk,sprint,06-wave,04-shoes,tray-stop,run-hello,raise-cup,offer-left,set-cup,forward,back,left,right,open,align,sit,chop-wrist,stairs-flow,sprint-return,vault-dash,push-door,relaxed-shift,stairs-down,ladder-walk,fruit-pass,uneven-steps,sit-walk,rolling-trail,spring-jump,wipe-tray,drawer-reach,give-way,walk-pace,about-face,balance-step,duck-walk,look-back-in,jump-gap,high-seat,sweep,rake,rolling-pin,stir,hand-pump,bank-walk,table-pass,parkour-steps}]\n",
        "                 [--input INPUT] [--scene SCENE] [--route ROUTE] [--list]\n",
        "                 [--generate {basket,bucket,crate,labor-EarthBasket,labor-Fixture,labor-TrayExchange,labor-Yardwork,luggage-LuggageSupport,luggageFlow-LuggageSupport,pail-PailBalance,pickup,pickup-run,shovel,stairStudy-StairAngle,stairStudy-StairSingle,stairStudy-StairTurn,suitcase}]\n",
        "                 [--describe {basket,bucket,crate,labor-EarthBasket,labor-Fixture,labor-TrayExchange,labor-Yardwork,luggage-LuggageSupport,luggageFlow-LuggageSupport,pail-PailBalance,pickup,pickup-run,shovel,stairStudy-StairAngle,stairStudy-StairSingle,stairStudy-StairTurn,suitcase}]\n",
        "                 [--find TEXT] [--show ID] [--preset ID] [--set NAME=VALUE]\n",
        "                 [--check CHECK] [--keys {7,13,21}] [--speed SPEED]\n",
        "                 [--turn TURN] [--seed SEED] [--seconds SECONDS] [--vrm VRM]\n",
        "                 [--avoidance AVOIDANCE] [--out OUT]"
    )
    .to_string()
}

fn error(msg: &str) -> CliOutcome {
    CliOutcome {
        exit_code: 2,
        stdout: String::new(),
        stderr: format!("{}\nmotion.py: error: {}\n", usage(), msg),
    }
}

/// An uncaught upstream exception: exit 1. The CPython traceback frames embed
/// the original interpreter's file paths, so only its final line is printed.
fn uncaught(line: &str) -> CliOutcome {
    CliOutcome {
        exit_code: 1,
        stdout: String::new(),
        stderr: format!("{line}\n"),
    }
}

/// Run the CLI with the given argv; writes files for --out.
pub fn run_cli(argv: &[String]) -> CliOutcome {
    let mut warnings = Vec::new();
    let mut outcome = match run_inner(argv, &mut warnings) {
        Ok(stdout) => CliOutcome {
            exit_code: 0,
            stdout,
            stderr: String::new(),
        },
        Err(CliError::Arg(msg)) => error(&msg),
        Err(CliError::Uncaught(line)) => uncaught(&line),
    };
    // Python shows each distinct warning once per source line.
    let mut shown = String::new();
    for (i, w) in warnings.iter().enumerate() {
        if !warnings[..i].contains(w) {
            shown.push_str(&format!("UserWarning: {w}\n"));
        }
    }
    outcome.stderr.insert_str(0, &shown);
    outcome
}

pub(crate) enum CliError {
    Arg(String),
    Uncaught(String),
}

impl From<AjianError> for CliError {
    fn from(e: AjianError) -> Self {
        CliError::Uncaught(e.uncaught_line())
    }
}

/// CPython's class and spelling of an `open` failure.
fn os_text(e: &std::io::Error, path: &Path) -> (&'static str, String) {
    let class = match e.kind() {
        std::io::ErrorKind::NotFound => "FileNotFoundError",
        std::io::ErrorKind::PermissionDenied => "PermissionError",
        std::io::ErrorKind::IsADirectory => "IsADirectoryError",
        std::io::ErrorKind::NotADirectory => "NotADirectoryError",
        std::io::ErrorKind::AlreadyExists => "FileExistsError",
        _ => "OSError",
    };
    let text = e.to_string();
    let reason = text.split(" (os error").next().unwrap_or(&text);
    let code = e.raw_os_error().unwrap_or(0);
    (
        class,
        format!("[Errno {code}] {reason}: '{}'", path.display()),
    )
}

fn os_error(e: &std::io::Error, path: &Path) -> CliError {
    let (class, text) = os_text(e, path);
    CliError::Uncaught(format!("{class}: {text}"))
}

/// `format.read`.
fn read(path: &Path) -> Result<Value, CliError> {
    let data = std::fs::read(path).map_err(|e| os_error(&e, path))?;
    Ok(format::read_bytes(&data)?)
}

/// Exclusive create: a file that appeared since the check for it is never
/// clobbered.
fn write_new(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::File::create_new(path)
        .and_then(|mut f| f.write_all(bytes))
        .map_err(|e| os_error(&e, path))
}

/// `path.suffix.lower()` without its dot.
fn suffix(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase()
}

/// The embedded bytes behind a catalog row (its `path` minus dir and suffix).
fn catalog_asset(entry: &Value) -> &'static [u8] {
    let path = entry["path"].as_str().expect("catalog path");
    crate::assets::example_bytes(
        path.trim_start_matches("examples/")
            .trim_end_matches(".json"),
    )
}

/// The command graph; returns what goes to stdout.
fn run_inner(argv: &[String], warnings: &mut Vec<String>) -> Result<String, CliError> {
    let refuse = |msg: &str| Err(CliError::Arg(msg.into()));
    let cat = catalog();
    let ids: Vec<&str> = cat.iter().map(|(k, _)| k.as_str()).collect();
    let controllers = presets::controllers();
    let names: Vec<&str> = controllers.iter().map(String::as_str).collect();
    let args = match parse_args(argv, &ids, &names).map_err(CliError::Arg)? {
        Parsed::Help => return Ok(usage() + "\n"),
        Parsed::Run(args) => args,
    };
    if let Some(name) = &args.describe {
        return Ok(presets::describe(name));
    }
    if args.preset.as_ref().is_some_and(|key| key.starts_with('@')) {
        return refuse("Use --generate for on-demand controllers");
    }
    let preset = preset_of(&args, &cat);
    if !args.set.is_empty() && preset.is_none() && args.generate.is_none() {
        return refuse("--set needs a preset or a 6.5 example");
    }
    if let Some(key) = &args.show {
        return presets::show(key);
    }
    if let Some(text) = &args.find {
        return presets::find(text);
    }
    if args.list {
        return Ok(listing(&cat));
    }
    if let Some(clip) = &args.check {
        return check_clip(clip, &args);
    }
    let kind = args.out.as_deref().map(suffix).unwrap_or_default();
    if args.vrm.is_some() {
        if kind != "npz" {
            return refuse("VRM output requires .npz");
        }
        if args.avoidance.is_some_and(|av| !(0.0..=1.0).contains(&av)) {
            return refuse("Avoidance must be in [0,1]");
        }
    } else if args.avoidance.is_some() {
        return refuse("--avoidance requires --vrm");
    } else if !matches!(kind.as_str(), "json" | "bvh") {
        return Err(CliError::Arg(AjianError::OutSuffix.to_string()));
    }
    let path = args.out.as_deref().expect("a suffix came from it");
    if path.exists() {
        return Err(CliError::Arg(AjianError::OutExists.to_string()));
    }
    let result = render(&args, &cat, warnings)?;
    // `--avoidance` stops at the range check above: upstream derives a skirt
    // clearance from it that never reaches the frames.
    let bytes = if let Some(vrm) = &args.vrm {
        let model = std::fs::read(vrm).map_err(|e| os_error(&e, vrm))?;
        export::vrm_npz(&result, &model)?
    } else if kind == "bvh" {
        export::bvh_text(&result)?.into_bytes()
    } else {
        crate::jsonw::dumps(&result).into_bytes()
    };
    write_new(path, &bytes)?;
    let count = |key: &str| result[key].as_array().map_or(0, Vec::len);
    Ok(format!(
        "{} {} frames, {} key poses\n",
        result["controller"].as_str().unwrap_or("6.3"),
        count("poses"),
        count("inputTicks"),
    ))
}

/// The preset asked for: `--preset`, or what stands behind a 6.5 example. An
/// empty name counts as none.
fn preset_of<'a>(args: &'a Args, cat: &'a [(String, Value)]) -> Option<&'a str> {
    let named = args.preset.as_deref().filter(|key| !key.is_empty());
    named.or_else(|| {
        let id = args.example.as_ref()?;
        cat.iter().find(|(k, _)| k == id)?.1["preset"].as_str()
    })
}

fn listing(cat: &[(String, Value)]) -> String {
    cat.iter()
        .map(|(key, e)| {
            format!(
                "{:0>2} {key:<15} {:<7} {}\n",
                e["number"].as_u64().expect("catalog number"),
                e["solver"].as_str().expect("catalog solver"),
                e["title"].as_str().expect("catalog title"),
            )
        })
        .collect()
}

/// `--check`: the report on stdout, the measurements in the optional `--out`.
fn check_clip(clip: &Path, args: &Args) -> Result<String, CliError> {
    if let Some(out) = &args.out {
        if suffix(out) != "json" || out.exists() {
            return Err(CliError::Arg(
                "Choose an unused .json path for the measurements".into(),
            ));
        }
    }
    let other = args.keys.is_some()
        || args.speed.is_some()
        || args.seconds.is_some()
        || args.turn.is_some()
        || args.seed.is_some()
        || args.vrm.is_some()
        || args.avoidance.is_some();
    if other {
        return Err(CliError::Arg("--check takes only --out".into()));
    }
    let found = check::measure(&read(clip)?)?;
    let name = clip.file_name().unwrap_or_default().to_string_lossy();
    let text = check::report(&name, &found) + "\n";
    if let Some(out) = &args.out {
        write_new(out, crate::jsonw::dumps(&found).as_bytes())?;
    }
    Ok(text)
}

/// The finished track behind the chosen source.
fn render(
    args: &Args,
    cat: &[(String, Value)],
    warnings: &mut Vec<String>,
) -> Result<Value, CliError> {
    let entry = args
        .example
        .as_ref()
        .and_then(|id| cat.iter().find(|(k, _)| k == id));
    let preset = preset_of(args, cat);
    let solver = match entry {
        _ if preset.is_some() || args.generate.is_some() => "skill",
        _ if args.route.is_some() => "route",
        Some((_, e)) => e["solver"].as_str().expect("catalog solver"),
        None => "poses",
    };
    let refuse = |e: AjianError| Err(CliError::Arg(e.to_string()));
    if solver != "gait" && (args.speed.is_some() || args.seconds.is_some() || args.turn.is_some()) {
        return refuse(AjianError::SpeedOnNonGait);
    }
    if !matches!(solver, "gait" | "route") && args.seed.is_some() {
        return refuse(AjianError::SeedOnNonGait);
    }
    if solver != "poses" && args.keys.is_some() {
        return refuse(AjianError::KeysOnNonPoses);
    }
    if solver == "skill" {
        let on_demand = args.generate.as_ref().map(|name| format!("@{name}"));
        let key = on_demand.as_deref().or(preset);
        return presets::render(key.expect("a skill has one"), &args.set);
    }
    // Only these two solvers report a refused value as a usage error.
    let usage = |e: AjianError| match e.is_value_error() {
        true => CliError::Arg(e.to_string()),
        false => e.into(),
    };
    if let Some(route) = &args.route {
        let data = std::fs::read(route).map_err(|e| CliError::Arg(os_text(&e, route).1))?;
        let recipe = format::read_bytes(&data).map_err(usage)?;
        return crate::stride::route(&recipe, args.seed).map_err(usage);
    }
    let keys = args.keys.unwrap_or(DEFAULT_KEYS);
    if let Some(scene) = &args.scene {
        let scene = read(scene)?;
        if args.keys.is_some() && compose::has_event(&scene, "walk")? {
            return refuse(AjianError::WalkSceneKeys);
        }
        return Ok(compose::render_scene(&scene, keys, warnings)?);
    }
    let track = match (entry, &args.input) {
        (Some((id, _)), _) if solver == "gait" => {
            return format::gait(id, args.speed, args.seconds, args.turn, args.seed).map_err(usage);
        }
        (Some((_, e)), _) => format::read_bytes(catalog_asset(e))?,
        (None, Some(input)) => read(input)?,
        // `--preset ""`
        (None, None) => {
            return Err(CliError::Uncaught(
                "TypeError: 'NoneType' object is not subscriptable".into(),
            ))
        }
    };
    if solver == "clip" {
        let mut track = track;
        track["controller"] = serde_json::json!("template");
        return Ok(track);
    }
    if args.keys.is_some() && track.get("grid").is_some() {
        return refuse(AjianError::GridHasKeys);
    }
    Ok(format::rebuild(&track, keys, 60.0)?)
}

pub fn main_entry() -> i32 {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let outcome = run_cli(&argv);
    if !outcome.stdout.is_empty() {
        print!("{}", outcome.stdout);
        let _ = std::io::stdout().flush();
    }
    if !outcome.stderr.is_empty() {
        eprint!("{}", outcome.stderr);
    }
    outcome.exit_code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_numbers_and_paths() {
        for (text, want) in [
            ("7", Some(7)),
            (" +1_000 ", Some(1000)),
            ("-3", Some(-3)),
            ("1.5", None),
            ("1__0", None),
            ("_1", None),
            ("1_", None),
            ("- 1", None),
            ("", None),
            ("99999999999999999999999999999999999999999", Some(i128::MAX)),
        ] {
            assert_eq!(py_int(text), want, "{text:?}");
        }
        assert_eq!(py_float("1_0.5"), Some(10.5));
        assert_eq!(py_float("1_.5"), None);
        for (text, want) in [
            ("", "."),
            ("a//b/./c/", "a/b/c"),
            ("//x", "//x"),
            ("///x", "/x"),
        ] {
            assert_eq!(py_path(text).to_str(), Some(want));
        }
    }

    #[test]
    fn dash_led_values() {
        assert!(["-1", "-1.5", "-.5"].into_iter().all(is_negative_number));
        assert!(!["-", "-1e5", "-1.", "-x"]
            .into_iter()
            .any(is_negative_number));
    }
}
