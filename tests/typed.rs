//! The typed API against the byte-proven one, and the seam of `cycle`.

use ajian_motion::motion::Motion;
use ajian_motion::stride::{cycle, generate, motion, route, route_motion, Detail};
use serde_json::json;

/// Largest difference over the joints `keep` accepts, and the root.
fn gap(a: &Motion, b: &Motion, keep: impl Fn(usize) -> bool) -> f64 {
    assert_eq!(a.frames(), b.frames());
    assert_eq!(a.duration, b.duration);
    let root = a.root.iter().flatten().zip(b.root.iter().flatten());
    let mut worst = root.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    for (a, b) in a.local.iter().zip(&b.local) {
        for (j, (p, q)) in a.iter().zip(b).enumerate().filter(|(j, _)| keep(*j)) {
            let sign = p.iter().zip(q).map(|(p, q)| p * q).sum::<f64>().signum();
            let far = p.iter().zip(q).map(|(p, q)| (p - sign * q).abs());
            let far = far.fold(0.0, f64::max);
            assert!(far.is_finite(), "joint {j}");
            worst = worst.max(far);
        }
    }
    worst
}

fn digit(column: usize) -> bool {
    let id = ajian_motion::assets::rig().ids[column];
    (10..=24).contains(&id) || (36..=50).contains(&id)
}

#[test]
fn typed_motion_is_the_written_clip() {
    let route_recipe = json!({ "levels": [[0, 0.5], [1.2, 1.5], [3.4, 1.5], [0, 0.5]], "turns": [[0, 0], [1, 60]] });
    let cases = [("walk", 0.0, 1), ("run", 45.0, 2), ("sprint", -30.0, 3)];
    for (kind, turn, seed) in cases {
        let clip = Motion::from_clip(&generate(kind, None, None, turn, seed).unwrap()).unwrap();
        let full = motion(kind, None, None, turn, seed, Detail::Full).unwrap();
        let body = motion(kind, None, None, turn, seed, Detail::Body).unwrap();
        // Half a unit in the sixth decimal.
        assert!(gap(&clip, &full, |_| true) <= 5.001e-7, "{kind}");
        // Fingers weigh in on where a sprint's flight puts the hips.
        let near = if kind == "sprint" { 5e-5 } else { 0.0 };
        assert!(gap(&full, &body, |j| !digit(j)) <= near, "{kind}");
        assert!(gap(&full, &body, |_| true) > 0.1, "{kind}: digits do move");
    }
    let clip = Motion::from_clip(&route(&route_recipe, None).unwrap()).unwrap();
    let body = route_motion(&route_recipe, None, Detail::Body).unwrap();
    assert!(gap(&clip, &body, |j| !digit(j)) <= 5.001e-7);
}

/// The last frame is the first one, `speed * duration` further on.
#[test]
fn a_cycle_closes() {
    for (kind, speeds) in [
        ("walk", [0.85, 1.18, 1.48]),
        ("run", [1.92, 3.42, 4.05]),
        ("sprint", [4.1, 5.48, 6.2]),
    ] {
        for speed in speeds {
            let m = cycle(kind, Some(speed), Detail::Full).unwrap();
            let n = m.frames() - 1;
            assert_eq!(n % 2, 0, "{kind} {speed}: {n} frames");
            let travel = [0.0, 0.0, speed * m.duration];
            let end = Motion {
                duration: m.duration,
                root: vec![m.root[n]; 2],
                local: vec![m.local[n]; 2],
            };
            let start = Motion {
                duration: m.duration,
                root: vec![std::array::from_fn(|c| m.root[0][c] + travel[c]); 2],
                local: vec![m.local[0]; 2],
            };
            let seam = gap(&end, &start, |_| true);
            println!("{kind} {speed}: {n} frames, seam {seam:.1e}");
            assert!(seam < 3e-5, "{kind} {speed}: the seam jumps by {seam}");
        }
    }
}
