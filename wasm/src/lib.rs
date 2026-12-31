//! The engines behind `--example walk|run|sprint`, `--route` and `--scene`,
//! callable from a web page without a binding generator.
//!
//! The page writes a JSON request into [`request`], calls [`make`], and reads
//! [`answer`] / [`answer_len`]: the clip as `motion.py` writes it, or the
//! engine's refusal in words.
//!
//! ```json
//! {"gait": "run", "speed": 3.4, "seconds": 4, "turn": 60, "seed": 244}
//! {"route": {"levels": [], "turns": []}}
//! {"scene": {"label": "Hello", "seconds": 5, "events": []}}
//! ```

use ajian_motion::{format, jsonw, render_scene, stride};
use serde_json::Value;
use std::cell::RefCell;

/// Bytes a page may ask for: a recipe, not a clip.
const LIMIT: usize = 1 << 20;

thread_local! {
    static REQUEST: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static ANSWER: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Room for `len` bytes of request, or null if that is too many.
#[no_mangle]
pub extern "C" fn request(len: usize) -> *mut u8 {
    if len > LIMIT {
        return std::ptr::null_mut();
    }
    REQUEST.with_borrow_mut(|r| {
        r.clear();
        r.resize(len, 0);
        r.as_mut_ptr()
    })
}

/// Runs the request. 1: the answer is a clip. 0: it is why there is none.
#[no_mangle]
pub extern "C" fn make() -> u32 {
    let made = REQUEST.with_borrow(|r| clip(r));
    let good = made.is_ok();
    let text = made.unwrap_or_else(|refusal| refusal);
    ANSWER.with_borrow_mut(|a| *a = text.into_bytes());
    good.into()
}

#[no_mangle]
pub extern "C" fn answer() -> *const u8 {
    ANSWER.with_borrow(|a| a.as_ptr())
}

#[no_mangle]
pub extern "C" fn answer_len() -> usize {
    ANSWER.with_borrow(Vec::len)
}

fn clip(request: &[u8]) -> Result<String, String> {
    let ask: Value = serde_json::from_slice(request).map_err(|e| e.to_string())?;
    let number = |key: &str| match ask.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or(format!("{key} is not a number")),
    };
    let seed = match ask.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_i64().ok_or("seed is not a whole number")?.into()),
    };
    let made = if let Some(kind) = ask.get("gait") {
        let kind = kind.as_str().ok_or("gait is not a name")?;
        format::gait(
            kind,
            number("speed")?,
            number("seconds")?,
            number("turn")?,
            seed,
        )
    } else if let Some(recipe) = ask.get("route") {
        stride::route(recipe, seed)
    } else if let Some(scene) = ask.get("scene") {
        render_scene(scene, format::DEFAULT_KEYS, &mut Vec::new())
    } else {
        return Err("ask for a gait, a route or a scene".into());
    };
    made.map(|v| jsonw::dumps(&v)).map_err(|e| e.to_string())
}
