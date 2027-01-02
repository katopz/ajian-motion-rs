//! scipy.spatial.transform.Rotation replica (scipy 1.17.1
//! `_rotation_cy.pyx`): quaternion conventions are scalar-last [x, y, z, w],
//! and every formula below is the pinned Cython scalar sequence — not a
//! textbook equivalent.

use crate::fma::Fused;
use crate::linalg::{eigh4, Mat3, NumpyTrig, Vec3};

pub type Quat = [f64; 4]; // [x, y, z, w]

// scipy's Cython is compiled with clang's default contraction on this arch:
// within one statement `a*b + c` fuses. Every `fused` below marks such a site.
fn norm3(v: Vec3) -> f64 {
    v[2].fused(v[2], v[0].fused(v[0], v[1] * v[1])).sqrt()
}

fn normalize4(q: &mut Quat) -> bool {
    let n = q[3]
        .fused(q[3], q[2].fused(q[2], q[0].fused(q[0], q[1] * q[1])))
        .sqrt();
    if n == 0.0 {
        return false;
    }
    for c in q.iter_mut() {
        *c /= n;
    }
    true
}

/// `Rotation.from_quat` — normalize only; no sign canonicalization.
pub fn from_quat(q: Quat) -> Quat {
    let mut q = q;
    assert!(normalize4(&mut q), "Found zero norm quaternions in `quat`.");
    q
}

/// `_quat_canonical_single`: unique cover with w>0 (ties broken on x, then y, then z).
pub fn canonical(q: &mut Quat) {
    if q[3] < 0.0
        || (q[3] == 0.0 && q[0] < 0.0)
        || (q[3] == 0.0 && q[0] == 0.0 && q[1] < 0.0)
        || (q[3] == 0.0 && q[0] == 0.0 && q[1] == 0.0 && q[2] < 0.0)
    {
        for c in q.iter_mut() {
            *c = -*c;
        }
    }
}

/// `as_matrix` — the exact Cython product/sum layout.
pub fn as_matrix(q: Quat) -> Mat3 {
    let [x, y, z, w] = q;
    let (x2, y2, z2, w2) = (x * x, y * y, z * z, w * w);
    let (xy, zw, xz, yw, yz, xw) = (x * y, z * w, x * z, y * w, y * z, x * w);
    [
        [x2 - y2 - z2 + w2, 2.0 * (xy - zw), 2.0 * (xz + yw)],
        [2.0 * (xy + zw), -x2 + y2 - z2 + w2, 2.0 * (yz - xw)],
        [2.0 * (xz - yw), 2.0 * (yz + xw), -x2 - y2 + z2 + w2],
    ]
}

/// `_from_matrix_orthogonal` (Markley): argmax over the decision vector,
/// branch, normalize. The Gramian/SVD orthogonalization front half of
/// `from_matrix` is `from_matrix_checked` below.
pub fn from_matrix_orthogonal(m: Mat3) -> Quat {
    let decision = [m[0][0], m[1][1], m[2][2], m[0][0] + m[1][1] + m[2][2]];
    let mut choice = 0usize;
    let mut vmax = decision[0];
    for i in 1..4 {
        if decision[i] > vmax {
            choice = i;
            vmax = decision[i];
        }
    }
    let mut q = [0.0; 4];
    if choice != 3 {
        let i = choice;
        let j = (i + 1) % 3;
        let k = (j + 1) % 3;
        q[i] = 1.0 - decision[3] + 2.0 * m[i][i];
        q[j] = m[j][i] + m[i][j];
        q[k] = m[k][i] + m[i][k];
        q[3] = m[k][j] - m[j][k];
    } else {
        q[0] = m[2][1] - m[1][2];
        q[1] = m[0][2] - m[2][0];
        q[2] = m[1][0] - m[0][1];
        q[3] = 1.0 + decision[3];
    }
    assert!(normalize4(&mut q), "degenerate rotation matrix");
    q
}

/// `Rotation.from_matrix` with the validity checks (determinant positive,
/// Gramian within np.isclose atol 1e-12 + rtol 1e-5 of identity); the SVD
/// orthogonalization path is honored for completeness.
pub fn from_matrix(m: Mat3) -> Quat {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    assert!(
        det > 0.0,
        "Non-positive determinant (left-handed or null coordinate frame) in rotation matrix"
    );
    let mut gram_ok = true;
    'gram: for i in 0..3 {
        for j in 0..3 {
            let mut g = 0.0;
            for k in 0..3 {
                g += m[i][k] * m[j][k];
            }
            let tol = 1e-12 + 1e-5 * ((i == j) as i32 as f64);
            if (g - (i == j) as i32 as f64).abs() > tol {
                gram_ok = false;
                break 'gram;
            }
        }
    }
    let mut m = m;
    if !gram_ok {
        // One exact orthogonal Procrustes step via our 3x3 SVD: m = U Vt.
        let rows = vec![m[0].to_vec(), m[1].to_vec(), m[2].to_vec()];
        let (u, _, vt) = crate::linalg::svd_jacobi(&rows);
        let mut uv = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                uv[i][j] = (0..3).map(|k| u[i][k] * vt[k][j]).sum();
            }
        }
        m = uv;
    }
    from_matrix_orthogonal(m)
}

/// `from_rotvec` — small-angle Taylor below 1e-3, sin above.
pub fn from_rotvec(v: Vec3) -> Quat {
    let angle = norm3(v);
    let scale = if angle <= 1e-3 {
        let angle2 = angle * angle;
        0.5 - angle2 / 48.0 + angle2 * angle2 / 3840.0
    } else {
        (angle / 2.0).np_sin() / angle
    };
    [
        scale * v[0],
        scale * v[1],
        scale * v[2],
        (angle / 2.0).np_cos(),
    ]
}

/// `as_rotvec` — canonicalize first, then 2*atan2(norm(v), w) with the
/// small-angle Taylor series below 1e-3.
pub fn as_rotvec(q: Quat) -> Vec3 {
    let mut q = q;
    canonical(&mut q);
    let nv = norm3([q[0], q[1], q[2]]);
    let angle = 2.0 * nv.atan2(q[3]);
    let scale = if angle <= 1e-3 {
        let angle2 = angle * angle;
        2.0 + angle2 / 12.0 + 7.0 * angle2 * angle2 / 2880.0
    } else {
        angle / (angle / 2.0).np_sin()
    };
    [scale * q[0], scale * q[1], scale * q[2]]
}

fn elementary_quat(axis: usize, angle: f64) -> Quat {
    let mut q = [0.0; 4];
    // Two opaque calls: fused into Apple's `__sincos_stret` they round
    // differently from the separate libm calls the reference makes.
    q[3] = (angle / 2.0).np_cos();
    q[axis] = (angle / 2.0).np_sin();
    q
}

/// `_compose_quat_single(p, q)` -> p * q into r.
pub fn qmul(p: Quat, q: Quat) -> Quat {
    let cross = [
        p[1].fused(q[2], -(p[2] * q[1])),
        p[2].fused(q[0], -(p[0] * q[2])),
        p[0].fused(q[1], -(p[1] * q[0])),
    ];
    let w = p[3].fused(q[3], -(p[0] * q[0]));
    let w = (-p[1]).fused(q[1], w);
    [
        p[3].fused(q[0], q[3] * p[0]) + cross[0],
        p[3].fused(q[1], q[3] * p[1]) + cross[1],
        p[3].fused(q[2], q[3] * p[2]) + cross[2],
        (-p[2]).fused(q[2], w),
    ]
}

fn elementary_quat_compose(seq: &[u8], angles: &[f64], intrinsic: bool) -> Quat {
    let axis_ind = |a: u8| match a {
        b'x' => 0usize,
        b'y' => 1usize,
        _ => 2usize,
    };
    let mut result = elementary_quat(axis_ind(seq[0]), angles[0]);
    for (idx, &axis) in seq.iter().enumerate().skip(1) {
        let e = elementary_quat(axis_ind(axis), angles[idx]);
        result = if intrinsic {
            qmul(result, e)
        } else {
            qmul(e, result)
        };
    }
    result
}

/// `from_euler('xyz', ..)`, radians, extrinsic.
#[cfg(any(feature = "skills-daily", feature = "skills-solo"))]
pub fn from_euler_xyz(x: f64, y: f64, z: f64) -> Mat3 {
    as_matrix(elementary_quat_compose(b"xyz", &[x, y, z], false))
}

/// `from_euler('YZX', degrees=True)` — intrinsic (uppercase seq).
pub fn from_euler_yzx_deg(x: f64, y: f64, z: f64) -> Mat3 {
    let deg2rad = std::f64::consts::PI / 180.0;
    let seq = b"yzx";
    let angles = [y * deg2rad, z * deg2rad, x * deg2rad];
    // intrinsic for uppercase 'YZX'
    let q = elementary_quat_compose(&seq[..], &angles, true);
    as_matrix(q)
}

/// `_get_angles` from the pinned Cython (intrinsic/extrinsic aware).
#[allow(clippy::too_many_arguments)]
pub fn get_angles_public(
    extrinsic: bool,
    symmetric: bool,
    sign: i32,
    lamb: f64,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    let (angle_first, angle_third) = if extrinsic {
        (0usize, 2usize)
    } else {
        (2usize, 0usize)
    };
    let mut angles = [0.0f64; 3];

    angles[1] = 2.0 * (c.hypot(d)).atan2(a.hypot(b));
    let case = if angles[1].abs() <= 1e-7 {
        1
    } else if (angles[1] - pi).abs() <= 1e-7 {
        2
    } else {
        0
    };

    let half_sum = b.atan2(a);
    let half_diff = d.atan2(c);

    if case == 0 {
        angles[angle_first] = half_sum - half_diff;
        angles[angle_third] = half_sum + half_diff;
    } else {
        angles[2] = 0.0;
        if case == 1 {
            angles[0] = 2.0 * half_sum;
        } else {
            angles[0] = 2.0 * half_diff * if extrinsic { -1.0 } else { 1.0 };
        }
    }

    if !symmetric {
        angles[angle_third] *= sign as f64;
        angles[1] -= lamb;
    }

    for ang in angles.iter_mut() {
        if *ang < -pi {
            *ang += 2.0 * pi;
        } else if *ang > pi {
            *ang -= 2.0 * pi;
        }
    }
    angles
}

/// `Rotation.mean()` — chordal L2 mean: K = dot(w*q.T, q); eigenvector of
/// the largest eigenvalue (eigh4 returns ascending, so slot 3). The
/// eigenvector sign is whatever the solver produced; rotations are q/-q
/// invariant downstream.
pub fn mean_quats(quats: &[Quat]) -> Quat {
    assert!(
        !quats.is_empty(),
        "Mean of an empty rotation set is undefined."
    );
    let _weights = 1.0 / quats.len() as f64; // np.ones normalized via dot below
    let mut k = [[0.0f64; 4]; 4];
    // K = np.dot(weights * quat.T, quat) with weights = ones -> sum q q^T.
    for q in quats {
        for r in 0..4 {
            for c in 0..4 {
                k[r][c] += q[r] * q[c];
            }
        }
    }
    let (_, vecs) = eigh4(&k);
    [vecs[0][3], vecs[1][3], vecs[2][3], vecs[3][3]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_roundtrip() {
        let q = from_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        assert_eq!(q, [0.0, 0.0, 0.0, 1.0]);
        let m = as_matrix(q);
        assert_eq!(m, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }

    #[test]
    fn mean_of_identical_is_itself() {
        let q = from_rotvec([0.02, -0.03, 0.01]);
        let m = mean_quats(&[q, q, q]);
        let rm = as_matrix(m);
        let rq = as_matrix(q);
        for i in 0..3 {
            for j in 0..3 {
                assert!((rm[i][j] - rq[i][j]).abs() < 1e-9);
            }
        }
    }
}
