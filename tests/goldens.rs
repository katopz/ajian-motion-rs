//! The byte contract, pinned: every row of `tests/goldens/` was written by the
//! original engine at `UPSTREAM` on macOS arm64. Where a row asks for a
//! full-body controller, the refusal is the port's own: see `scripts/sweep.py`.
//!
//! * `sweep_pins_match`: `sweep.json`, one row per thing the command line does,
//!   one per port bug ever found and a few hundred random ones, as length +
//!   FNV-1a of the output, or the refusal. `scripts/sweep.py --pin` writes it;
//!   the same script runs far wider sweeps against the live engine.
//! * `vrm_captures_match`: `--vrm` on two synthetic models, array by array.
//! * `fit_dense_matches`: the one artifact that is not byte-comparable.
//!
//! A refusal that upstream leaves uncaught (exit 1) pins its last stderr line;
//! above it is a Python traceback.

use ajian_motion::assets::example_bytes;
use ajian_motion::cli::run_cli;
use ajian_motion::format::{fit_dense, legacy_gait};
use ajian_motion::jsonw::dumps;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/goldens")
        .join(name)
}

fn fixture(name: &str) -> Vec<u8> {
    fs::read(fixture_path(name)).unwrap_or_else(|e| panic!("fixture {name}: {e}"))
}

fn fixture_json(name: &str) -> Value {
    serde_json::from_slice(&fixture(name)).unwrap_or_else(|e| panic!("fixture {name}: {e}"))
}

/// Collects every divergence, so one red case never hides the ones after it.
struct Gate {
    scratch: PathBuf,
    cases: usize,
    failures: Vec<String>,
}

impl Gate {
    fn new(name: &str) -> Self {
        let scratch = std::env::temp_dir().join(format!("ajian_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        fs::create_dir_all(&scratch).expect("scratch dir");
        Gate {
            scratch,
            cases: 0,
            failures: Vec::new(),
        }
    }

    fn case(&mut self, tag: &str, verdict: Result<(), String>) {
        self.cases += 1;
        if let Err(why) = verdict {
            self.failures.push(format!("{tag}: {why}"));
        }
    }

    /// Run the CLI with a fresh `--out`; the written bytes, or the refusal.
    fn run(&self, argv: &[&str], suffix: &str) -> Result<Vec<u8>, (i32, String)> {
        let out = self.scratch.join(format!("{}{suffix}", self.cases));
        let mut argv: Vec<String> = argv.iter().map(|a| a.to_string()).collect();
        argv.extend(["--out".into(), out.to_string_lossy().into_owned()]);
        let done = run_cli(&argv);
        if done.exit_code != 0 {
            return Err((done.exit_code, done.stderr));
        }
        fs::read(&out).map_err(|e| (0, format!("no output: {e}")))
    }

    fn write(&self, name: &str, bytes: &[u8]) -> String {
        let path = self.scratch.join(name);
        fs::write(&path, bytes).expect("scratch write");
        path.to_string_lossy().into_owned()
    }

    fn finish(self, floor: usize) {
        let _ = fs::remove_dir_all(&self.scratch);
        assert!(
            self.failures.is_empty(),
            "{} of {} cases diverge:\n{}",
            self.failures.len(),
            self.cases,
            self.failures.join("\n")
        );
        assert!(
            self.cases >= floor,
            "only {} cases ran, expected {floor}",
            self.cases
        );
    }
}

fn same_bytes(got: &[u8], want: &[u8]) -> Result<(), String> {
    if got == want {
        return Ok(());
    }
    let at = got
        .iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .unwrap_or(got.len().min(want.len()));
    let near = |b: &[u8]| {
        String::from_utf8_lossy(&b[at.saturating_sub(50)..(at + 50).min(b.len())]).into_owned()
    };
    Err(format!(
        "first difference at byte {at} of {} (want {})\n  got : …{}…\n  want: …{}…",
        got.len(),
        want.len(),
        near(got),
        near(want)
    ))
}

fn refused(got: Result<Vec<u8>, (i32, String)>) -> (i32, String) {
    got.err().unwrap_or((0, "wrote a file".into()))
}

fn last_line(text: &str) -> &str {
    text.trim().lines().last().unwrap_or("")
}

fn fnv1a(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}")
}

/// `-0.0` spelled `0.0`: LAPACK's rounding noise decides that sign when a
/// scene both walks and waves, so such rows are pinned without it.
fn unsigned_zeros(json: &[u8]) -> Vec<u8> {
    let text = std::str::from_utf8(json).expect("utf8");
    let text = text.replace("-0.0,", "0.0,").replace("-0.0]", "0.0]");
    text.into_bytes()
}

/// What one sweep pin left behind: exit code, stdout, the `UserWarning` texts,
/// the rest of stderr and every file written, joined in name order.
struct Outcome {
    code: i64,
    stdout: String,
    warned: Vec<String>,
    error: String,
    files: Vec<u8>,
}

/// Replay a pin through the binary, in its own directory: the pinned messages
/// hold relative paths.
fn replay(dir: &Path, row: &Value) -> Outcome {
    fs::create_dir_all(dir).expect("case dir");
    let mut argv: Vec<&str> = Vec::new();
    if let Some(flag) = row["flag"].as_str() {
        argv.extend([flag, "in.json"]);
    }
    let rest = row["argv"].as_array().expect("argv");
    argv.extend(rest.iter().map(|a| a.as_str().expect("arg")));
    if row["legacy"] == true {
        let number = |s: &str| (s != "-").then(|| s.parse().expect("a number"));
        return match legacy_gait(argv[0], number(argv[1]), number(argv[2])) {
            Ok(track) => Outcome {
                code: 0,
                stdout: String::new(),
                warned: Vec::new(),
                error: String::new(),
                files: dumps(&track).into_bytes(),
            },
            Err(e) => Outcome {
                code: 1,
                stdout: String::new(),
                warned: Vec::new(),
                error: e.uncaught_line(),
                files: Vec::new(),
            },
        };
    }
    match (row["clip"].as_str(), row.get("input")) {
        (Some(clip), _) => fs::write(dir.join("in.json"), example_bytes(clip)),
        _ if row["fixture"].is_string() => {
            let name = row["fixture"].as_str().expect("fixture");
            fs::write(dir.join("in.json"), fixture(name))
        }
        (_, Some(input)) => fs::write(dir.join("in.json"), dumps(input)),
        _ => Ok(()),
    }
    .expect("in.json");
    let out = format!("out{}", row["suffix"].as_str().expect("suffix"));
    if row["bare"] != true {
        argv.extend(["--out", &out]);
    }
    let done = Command::new(env!("CARGO_BIN_EXE_ajian-motion"))
        .args(&argv)
        .current_dir(dir)
        .output()
        .expect("the binary runs");
    let stderr = String::from_utf8(done.stderr).expect("utf8");
    let (warned, error): (Vec<&str>, Vec<&str>) = stderr
        .split_inclusive('\n')
        .partition(|line| line.starts_with("UserWarning: "));
    let mut written: Vec<PathBuf> = fs::read_dir(dir)
        .expect("case dir")
        .map(|entry| entry.expect("entry").path())
        .filter(|path| !path.ends_with("in.json"))
        .collect();
    written.sort();
    Outcome {
        code: done.status.code().expect("an exit code").into(),
        stdout: String::from_utf8(done.stdout).expect("utf8"),
        warned: warned
            .iter()
            .map(|line| line["UserWarning: ".len()..].trim_end().to_string())
            .collect(),
        error: error.concat(),
        files: written
            .iter()
            .flat_map(|path| fs::read(path).expect("output"))
            .collect(),
    }
}

#[test]
fn sweep_pins_match() {
    let mut g = Gate::new("sweep");
    let rows = fixture_json("sweep.json");
    // Default builds still refuse this controller. The feature build must
    // reproduce the live upstream example, including its CLI report.
    #[cfg(feature = "skills-traversal")]
    let rows = {
        let mut rows = rows;
        let vault = rows
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|row| row["argv"] == serde_json::json!(["--example", "vault-dash"]))
            .expect("vault-dash pin");
        vault["code"] = 0.into();
        vault["stdout"] = "skills-6.5 243 frames, 0 key poses\n".into();
        vault["unsigned_pose_zeros"] = true.into();
        vault["len"] = 468076.into();
        vault["fnv1a"] = "b2a2c8df30b8d641".into();
        rows
    };
    let rows = rows.as_array().expect("rows");
    let slots: Vec<OnceLock<Outcome>> = rows.iter().map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get().min(8)) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(row) = rows.get(i) else { break };
                let dir = g.scratch.join(format!("case{i}"));
                let _ = slots[i].set(replay(&dir, row));
            });
        }
    });
    for (row, got) in rows.iter().zip(slots) {
        let got = got.into_inner().expect("every row ran");
        let warned: Vec<&str> = match row["warned"].as_array() {
            Some(texts) => texts.iter().map(|w| w.as_str().expect("text")).collect(),
            None => Vec::new(),
        };
        let verdict = if row["code"] != got.code {
            Err(format!("exit {}: {}", got.code, got.error))
        } else if got.warned != warned {
            Err(format!("warned {:?}, want {warned:?}", got.warned))
        } else if got.code == 0 {
            let text = row["stdout"].as_str().unwrap_or(&got.stdout);
            let files = if row["unsigned_pose_zeros"] == true {
                // Preserve the exact signs in settings, event times and props.
                let text = std::str::from_utf8(&got.files).expect("UTF-8 clip");
                let start = text.find(r#""poses":["#).expect("poses");
                let end = text.find(r#"],"controller":"#).expect("controller");
                let poses = unsigned_zeros(&got.files[start..=end]);
                [&got.files[..start], &poses, &got.files[end + 1..]].concat()
            } else if row["unsigned_zeros"] == true {
                unsigned_zeros(&got.files)
            } else {
                got.files
            };
            let same = row["len"] == files.len() && row["fnv1a"] == fnv1a(&files);
            same.then_some(())
                .ok_or_else(|| "different bytes".into())
                .and_then(|()| same_bytes(got.stdout.as_bytes(), text.as_bytes()))
        } else {
            // A usage error is pinned in full, an uncaught one by its last line.
            let want = row["error"].as_str().expect("error");
            let said = match got.code {
                2 => &got.error,
                _ => last_line(&got.error),
            };
            // Wrong JSON types: both sides refuse, the wording is ours.
            let typed = said.starts_with("TypeError") && want.starts_with("TypeError");
            (said == want || typed)
                .then_some(())
                .ok_or_else(|| format!("{said:?}, want {want:?}"))
        };
        g.case(&format!("sweep {}", row["case"]), verdict);
    }
    g.finish(260);
}

/// The dense card ends in LAPACK's SVD, whose rounding noise decides the sign
/// of the exact zeros and may negate a drive together with its vector. Every
/// number must still be equal (`0.0 == -0.0`), key order included.
#[test]
fn fit_dense_matches() {
    let mut got = fit_dense(&fixture_json("input_signal.json")).expect("fit_dense");
    let want = fixture_json("fitdense_signal.json");
    for (name, set) in got["sets"].as_object_mut().expect("sets") {
        for drive in 0..set["vectors"].as_array().expect("vectors").len() {
            let floats = |v: &Value| -> Vec<f64> {
                v.as_array()
                    .expect("row")
                    .iter()
                    .map(|x| x.as_f64().expect("number"))
                    .collect()
            };
            let ours = floats(&set["vectors"][drive]);
            let theirs = floats(&want["sets"][name]["vectors"][drive]);
            if ours.iter().zip(&theirs).map(|(a, b)| a * b).sum::<f64>() < 0.0 {
                for part in ["vectors", "gain"] {
                    let row = floats(&set[part][drive]);
                    set[part][drive] = row.iter().map(|x| -x).collect();
                }
            }
        }
    }
    let keys = |v: &Value| {
        v.as_object()
            .expect("card")
            .keys()
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(keys(&got), keys(&want));
    assert!(got == want, "the dense card differs in value");
}

/// One `.npy` member: dtype, shape text and data bytes.
type Member = (String, String, Vec<u8>);

/// Every member of an uncompressed `.npz`, found through its directory.
fn read_npz(zip: &[u8]) -> BTreeMap<String, Member> {
    let int = |at: usize, n: usize| {
        let bytes = zip[at..at + n].iter().rev();
        bytes.fold(0usize, |v, b| v << 8 | usize::from(*b))
    };
    let end = zip.len() - 22;
    assert_eq!(&zip[end..end + 4], b"PK\x05\x06");
    let mut at = int(end + 16, 4);
    let mut out = BTreeMap::new();
    for _ in 0..int(end + 10, 2) {
        assert_eq!(&zip[at..at + 4], b"PK\x01\x02");
        assert_eq!(int(at + 10, 2), 0, "stored members only");
        let (size, name, local) = (int(at + 24, 4), int(at + 28, 2), int(at + 42, 4));
        let key = String::from_utf8_lossy(&zip[at + 46..at + 46 + name]);
        let start = local + 30 + int(local + 26, 2) + int(local + 28, 2);
        let npy = &zip[start..start + size];
        assert_eq!(&npy[..8], b"\x93NUMPY\x01\x00");
        let body = 10 + usize::from(u16::from_le_bytes([npy[8], npy[9]]));
        assert_eq!(body % 64, 0);
        let head = String::from_utf8_lossy(&npy[10..body]);
        let after = |tag: &str, close: char| {
            let rest = head.split(tag).nth(1).expect("npy header");
            rest.split(close).next().expect("npy header").to_string()
        };
        out.insert(
            key.trim_end_matches(".npy").to_string(),
            (
                after("'descr': '", '\''),
                after("'shape': (", ')'),
                npy[body..].to_vec(),
            ),
        );
        at += 46 + name + int(at + 30, 2) + int(at + 32, 2);
    }
    out
}

/// Frames agree to float32 rounding: LAPACK's and SuperLU's last bits are not
/// ours. Everything else is identical, dtype and shape included. The captures
/// keep every sixth frame.
#[test]
fn vrm_captures_match() {
    let mut g = Gate::new("vrm");
    let want = read_npz(&fixture("vrm_frames.npz"));
    let clips: [(&str, &[&str]); 4] = [
        ("walk", &["--example", "walk", "--seconds", "2"]),
        ("run", &["--example", "run", "--seconds", "1.5"]),
        ("sit", &["--example", "sit"]),
        ("wave", &["--example", "06-wave"]),
    ];
    for version in [0, 1] {
        let model = fixture_path(&format!("synthetic_vrm{version}.vrm"));
        let model = model.to_string_lossy();
        for (tag, clip) in clips {
            let takes: Vec<Vec<u8>> = ["0", "0.5", "1"]
                .iter()
                .map(|gain| {
                    let argv = [clip, &["--vrm", &model, "--avoidance", gain]].concat();
                    let got = g.run(&argv, ".npz");
                    let scratch = g.scratch.join(format!("{}.npz", g.cases));
                    fs::remove_file(scratch).expect("the take was written");
                    got.expect("retarget")
                })
                .collect();
            assert!(takes.iter().all(|t| *t == takes[0]), "avoidance is inert");
            let got = read_npz(&takes[0]);
            assert_eq!(got.len(), 5);
            for (key, (descr, shape, data)) in &got {
                let name = format!("vrm{version}-{tag}-{key}");
                let (want_descr, want_shape, want_data) = &want[&name];
                let verdict = if descr != want_descr {
                    Err(format!("dtype {descr}, want {want_descr}"))
                } else if key != "frames" {
                    (shape == want_shape && data == want_data)
                        .then_some(())
                        .ok_or_else(|| "different".into())
                } else {
                    let floats = |b: &[u8]| -> Vec<f32> {
                        let words = b.as_chunks::<4>().0.iter();
                        words.map(|w| f32::from_le_bytes(*w)).collect()
                    };
                    let width: usize = shape.split(", ").nth(1).expect("2-d").parse().unwrap();
                    let ours = floats(data);
                    let ours: Vec<f32> = ours.chunks(width).step_by(6).flatten().copied().collect();
                    let theirs = floats(want_data);
                    assert_eq!(ours.len(), theirs.len(), "{name}");
                    let gaps = ours.iter().zip(&theirs).map(|(a, b)| (a - b).abs());
                    let worst = gaps.fold(0.0, f32::max);
                    (worst <= 1e-6)
                        .then_some(())
                        .ok_or_else(|| format!("off by {worst}"))
                };
                g.case(&name, verdict);
            }
        }
    }

    // Refusals: a file that is not a GLB, and one cut short.
    let model = fixture("synthetic_vrm1.vrm");
    for (name, bytes) in [
        ("text.vrm", &b"not a model"[..]),
        ("cut.vrm", &model[..model.len() - 4]),
    ] {
        let path = g.write(name, bytes);
        let got = refused(g.run(&["--example", "sit", "--vrm", &path], ".npz"));
        let want = (1, "ValueError: not glTF 2 binary\n".to_string());
        let verdict = (got == want)
            .then_some(())
            .ok_or_else(|| format!("{got:?}"));
        g.case(name, verdict);
    }
    g.finish(42);
}
