//! Score alternative entry phases using the actual four contact markers on
//! each foot, plus knee clearance, acceleration and forward progress.
use super::*;

fn energy(p: &[f64], phase: f64) -> f64 {
    let h = phase.rem_euclid(1.) * 12.;
    let w = h.fract();
    let [a, b, c, d] = [11, 12, 13, 14].map(|offset| p[(h as usize + offset) % 12]);
    (b + 0.5 * w * (c - a + w * (2. * a - 5. * b + 4. * c - d + w * (3. * b - 3. * c + d - a))))
        .max(0.002)
        .ln()
}
pub(in crate::stride) fn risk(
    a: &State,
    q: &Bend,
    prior: &Prior,
    feet: &[Foot; 2],
    rows: &[Col],
    shift: f64,
) -> f64 {
    let window = a.window.clone();
    let hz = a.p.hz;
    let (t, h, v) = (
        &a.t[window.clone()],
        &a.h[window.clone()],
        &a.v[window.clone()],
    );
    let active = t.partition_point(|&x| x - q.centre <= -(0.5 * q.width + 0.193))
        ..t.partition_point(|&x| x - q.centre < 0.5 * q.width + 0.193);
    let n = active.len() as f64;
    let (p, r) = fk(rows);
    let column = |f: &dyn Fn(usize) -> f64| (0..t.len()).map(f).collect::<Col>();
    let stride = column(&|i| mv(&ry(-h[i]), sub(p[i][85], p[i][71]))[2] * q.turn.signum());
    let rate = gradient(&stride, t);
    let weight = column(&|i| (-0.5 * ((t[i] - q.centre) / 0.088).powi(2)).exp());
    let dot = |s: &[f64]| s.iter().zip(&weight).map(|(x, w)| x * w).sum::<f64>();
    let being = dot(&stride).atan2(dot(&rate) / (PI2 * 1.2)) / PI2;
    let pref = -energy(&prior.weights, being) * prior.confidence;
    let (mut skim, mut drift, mut locked, mut shock) = (0., 0., 0usize, 0f64);
    for (foot, j) in feet.iter().zip([71usize, 85]) {
        let ground: Vec<_> = p.iter().zip(&r).map(|(p, r)| markers(p, r, j)).collect();
        let mut speed = vec![[0.; 4]; t.len()];
        for k in 0..4 {
            let track: Vec<_> = ground.iter().map(|g| g[k]).collect();
            for (s, v) in speed
                .iter_mut()
                .zip(derivative(&smooth3(&track, hz * 0.017), t))
            {
                s[k] = length(v);
            }
        }
        for i in active.clone() {
            let altitude = ground[i].iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
            let lock = foot.lock[window.start + i];
            if lock < 0.24 && altitude < 0.025 {
                let slow = speed[i].into_iter().fold(f64::INFINITY, f64::min);
                skim += (smoother(0.02 - altitude, 0., 0.015) * smoother(slow, 1.05, 2.42)).powi(2);
            } else if lock > 0.94 && altitude < 0.012 {
                let slow = (0..4)
                    .filter(|&k| ground[i][k][1] < 0.017)
                    .map(|k| speed[i][k])
                    .fold(1.4, f64::min);
                drift += slow * slow;
                locked += 1;
            }
        }
        let knee = column(&|i| angle(sub(p[i][j - 1], p[i][j - 2]), sub(p[i][j], p[i][j - 1])));
        let mut vel = gradient(&knee, t);
        for x in &mut vel {
            *x /= RAD;
        }
        let acc = gradient(&vel, t);
        for i in active.clone() {
            shock = shock.max(acc[i].abs());
        }
    }
    let drift = if locked == 0 {
        0.20
    } else {
        drift / locked as f64
    };
    let root: Vec<Vec3> = rows.iter().map(|x| [x[0], x[1], x[2]]).collect();
    let velocity = derivative(&smooth3(&root, hz * 0.055), t);
    let mut acc = gradient(&gradient(&column(&|i| root[i][1]), t), t);
    let (mut knee, mut ankle, mut paths, mut slow) = (0f64, 0f64, 0., 0.);
    for i in active.clone() {
        knee = knee.max(0.088 - length(sub(p[i][70], p[i][84])));
        ankle = ankle.max(0.093 - length(sub(p[i][71], p[i][85])));
        let [x, _, z] = velocity[i];
        paths += (x.hypot(z) - v[i]).powi(2);
        if mv(&ry(-h[i]), velocity[i])[2] < 0.38 * v[i] {
            slow += 1.;
        }
        acc[i] = acc[i].abs();
    }
    let acc = &mut acc[active];
    acc.sort_unstable_by(f64::total_cmp);
    let rank = 0.97 * (n - 1.);
    let accel = mix(
        acc[rank.floor() as usize],
        acc[rank.ceil() as usize],
        rank.fract(),
    );
    2.7 * skim / hz
        + 0.97 * drift
        + 0.61 * paths / n
        + 0.0048 * accel
        + 0.019 * ((shock - 16660.).max(0.) / 10900.).powi(2)
        + 27. * knee
        + 35. * ankle
        + 1.587 * slow / n
        + 0.693 * pref
        + ring(shift).abs() * (0.09 + 0.296 * (1. - prior.confidence))
}
