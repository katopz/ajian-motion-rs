//! Values over time, with the arithmetic that the scene scripts are written in.
//! A track of one sample is a constant: it stretches to the length of whatever
//! it meets, and so do plain numbers, `[f64; 3]` and `Mat3`.
use crate::{
    linalg::{mul_mat, mv, Mat3, Vec3},
    scipy_interp::Pchip,
    scipy_rot,
    stride::vectors::{self, RAD},
};
use std::borrow::Borrow;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Anything with one value per frame, or one for all of them.
pub trait Track {
    type Item: Copy;
    fn count(&self) -> usize;
    fn at(&self, i: usize) -> Self::Item;
}

/// Numbers over time.
#[derive(Clone, Debug)]
pub struct Curve(pub Vec<f64>);
/// Positions or directions over time.
#[derive(Clone, Debug)]
pub struct Points(pub Vec<Vec3>);
/// Rotations over time.
#[derive(Clone, Debug)]
pub struct Turns(pub Vec<Mat3>);

macro_rules! constant {
    ($($t:ty),*) => {$(
        impl Track for $t {
            type Item = $t;
            fn count(&self) -> usize {
                1
            }
            fn at(&self, _: usize) -> $t {
                *self
            }
        }
    )*};
}
constant!(f64, Vec3, Mat3);

macro_rules! sampled {
    ($($t:ident $item:ty),*) => {$(
        impl Track for $t {
            type Item = $item;
            fn count(&self) -> usize {
                self.0.len()
            }
            fn at(&self, i: usize) -> $item {
                if self.0.len() == 1 { self.0[0] } else { self.0[i] }
            }
        }
        impl FromIterator<$item> for $t {
            fn from_iter<I: IntoIterator<Item = $item>>(samples: I) -> Self {
                $t(samples.into_iter().collect())
            }
        }
    )*};
}
sampled!(Curve f64, Points Vec3, Turns Mat3);

impl<T: Track> Track for &T {
    type Item = T::Item;
    fn count(&self) -> usize {
        (**self).count()
    }
    fn at(&self, i: usize) -> T::Item {
        (**self).at(i)
    }
}

/// The common length of tracks that are combined.
fn span(counts: &[usize]) -> usize {
    let n = counts.iter().copied().max().unwrap_or(1);
    assert!(
        counts.iter().all(|&c| c == n || c == 1),
        "tracks of different lengths"
    );
    n
}

/// `f` of two tracks, frame by frame.
pub fn zip<A: Track, B: Track, T, C: FromIterator<T>>(
    a: A,
    b: B,
    f: impl Fn(A::Item, B::Item) -> T,
) -> C {
    (0..span(&[a.count(), b.count()]))
        .map(|i| f(a.at(i), b.at(i)))
        .collect()
}

macro_rules! op {
    ($op:ident $fn:ident: $($a:ty, $b:ty => $out:ty),+; $f:expr) => {$(
        impl $op<$b> for $a {
            type Output = $out;
            fn $fn(self, b: $b) -> $out {
                zip(self, b, $f)
            }
        }
    )+};
}
/// Every pair of owned and borrowed tracks.
macro_rules! pairs {
    ($op:ident $fn:ident $a:ty, $b:ty => $out:ty; $f:expr) => {
        op!($op $fn: $a, $b => $out, &$a, $b => $out, $a, &$b => $out, &$a, &$b => $out; $f);
    };
}
/// A track on either side of a constant.
macro_rules! sides {
    ($op:ident $fn:ident $a:ty, $c:ty => $out:ty; $f:expr) => {
        op!($op $fn: $a, $c => $out, &$a, $c => $out, $c, $a => $out, $c, &$a => $out; $f);
    };
}
pairs!(Add add Curve, Curve => Curve; |a, b| a + b);
pairs!(Sub sub Curve, Curve => Curve; |a, b| a - b);
pairs!(Mul mul Curve, Curve => Curve; |a, b| a * b);
pairs!(Div div Curve, Curve => Curve; |a, b| a / b);
sides!(Add add Curve, f64 => Curve; |a, b| a + b);
sides!(Sub sub Curve, f64 => Curve; |a, b| a - b);
sides!(Mul mul Curve, f64 => Curve; |a, b| a * b);
sides!(Div div Curve, f64 => Curve; |a, b| a / b);
pairs!(Add add Points, Points => Points; vectors::add);
pairs!(Sub sub Points, Points => Points; vectors::sub);
sides!(Add add Points, Vec3 => Points; vectors::add);
sides!(Sub sub Points, Vec3 => Points; vectors::sub);
pairs!(Mul mul Points, Curve => Points; vectors::scale);
op!(Mul mul: Points, f64 => Points, &Points, f64 => Points; vectors::scale);
op!(Mul mul: Vec3, Curve => Points, Vec3, &Curve => Points; vectors::scale);
op!(Mul mul: f64, Points => Points, f64, &Points => Points; |k, p| vectors::scale(p, k));
pairs!(Mul mul Turns, Turns => Turns; |a: Mat3, b: Mat3| mul_mat(&a, &b));
sides!(Mul mul Turns, Mat3 => Turns; |a: Mat3, b: Mat3| mul_mat(&a, &b));
pairs!(Mul mul Turns, Points => Points; |r: Mat3, p| mv(&r, p));
op!(Mul mul: Turns, Vec3 => Points, &Turns, Vec3 => Points; |r: Mat3, p| mv(&r, p));
op!(Mul mul: Mat3, Points => Points, Mat3, &Points => Points; |r: Mat3, p| mv(&r, p));

macro_rules! negative {
    ($($t:ty => $out:ty: $f:expr),+) => {$(
        impl Neg for $t {
            type Output = $out;
            fn neg(self) -> $out {
                self.0.iter().copied().map($f).collect()
            }
        }
    )+};
}
negative!(
    Curve => Curve: |x: f64| -x, &Curve => Curve: |x: f64| -x,
    Points => Points: |p: Vec3| p.map(|x| -x), &Points => Points: |p: Vec3| p.map(|x| -x)
);

macro_rules! from {
    ($($t:ident $item:ty),*) => {$(
        impl From<$item> for $t {
            fn from(x: $item) -> Self {
                $t(vec![x])
            }
        }
        impl From<&$t> for $t {
            fn from(x: &$t) -> Self {
                x.clone()
            }
        }
    )*};
}
from!(Curve f64, Points Vec3, Turns Mat3);

impl Curve {
    pub fn map(&self, f: impl Fn(f64) -> f64) -> Curve {
        self.0.iter().copied().map(f).collect()
    }
    pub fn sin(&self) -> Curve {
        self.map(f64::sin)
    }
    pub fn cos(&self) -> Curve {
        self.map(f64::cos)
    }
    /// `np.maximum` with a number.
    pub fn max(&self, lo: f64) -> Curve {
        self.map(|x| x.max(lo))
    }
    /// `np.minimum` with a number.
    pub fn min(&self, hi: f64) -> Curve {
        self.map(|x| x.min(hi))
    }
    pub fn last(&self) -> f64 {
        self.0[self.0.len() - 1]
    }
}

impl Points {
    /// One coordinate: 0 is the actor's right, 1 up, 2 ahead.
    pub fn axis(&self, k: usize) -> Curve {
        self.0.iter().map(|p| p[k]).collect()
    }
    pub fn length(&self) -> Curve {
        self.0.iter().copied().map(vectors::length).collect()
    }
    pub fn unit(&self) -> Points {
        self.0.iter().copied().map(vectors::unit).collect()
    }
    pub fn mean(&self) -> Vec3 {
        let n = self.0.len() as f64;
        // Down the first axis numpy adds row after row.
        let sum = self.0.iter().copied().fold([0.; 3], vectors::add);
        sum.map(|x| x / n)
    }
    /// The same constant or track, over `n` frames.
    pub fn over(self, n: usize) -> Points {
        match self.0.as_slice() {
            [p] if n != 1 => Points(vec![*p; n]),
            _ => self,
        }
    }
}

/// `V(x, y, z)`: a point from numbers and curves.
pub fn vec3<X, Y, Z>(x: X, y: Y, z: Z) -> Points
where
    X: Track<Item = f64>,
    Y: Track<Item = f64>,
    Z: Track<Item = f64>,
{
    (0..span(&[x.count(), y.count(), z.count()]))
        .map(|i| [x.at(i), y.at(i), z.at(i)])
        .collect()
}

/// `degrees(x, y, z)`: about the fixed X, then Y, then Z axis.
pub fn degrees<X, Y, Z>(x: X, y: Y, z: Z) -> Turns
where
    X: Track<Item = f64>,
    Y: Track<Item = f64>,
    Z: Track<Item = f64>,
{
    (0..span(&[x.count(), y.count(), z.count()]))
        .map(|i| euler(x.at(i) * RAD, y.at(i) * RAD, z.at(i) * RAD))
        .collect()
}

/// `degrees(x, y, z)` of plain numbers.
pub fn fixed(x: f64, y: f64, z: f64) -> Mat3 {
    euler(x * RAD, y * RAD, z * RAD)
}

/// `xyz(x, y, z)`, radians. The rounding of its zeros shows in prop geometry, so
/// this goes through the quaternion, unlike `vectors::xyz`.
pub fn euler(x: f64, y: f64, z: f64) -> Mat3 {
    scipy_rot::from_euler_xyz(x, y, z)
}

/// `ry(angle)`, radians.
pub fn yawed(angle: impl Track<Item = f64>) -> Turns {
    (0..angle.count())
        .map(|i| vectors::ry(angle.at(i)))
        .collect()
}

/// `aim(direction, hint)`: +Z along an instrument.
pub fn aim(z: Vec3, hint: Vec3) -> Mat3 {
    vectors::frame(z, hint)
}

/// `along(direction, hint)`: +Y along an implement, the front side kept.
pub fn along(y: Vec3, hint: Vec3) -> Mat3 {
    use crate::linalg::{cross, tr};
    let y = vectors::unit(y);
    let x = vectors::unit(cross(y, hint));
    tr(&[x, y, cross(x, y)])
}

/// A soft 0 to 1 between two times.
pub fn wave(t: impl Borrow<Curve>, start: f64, stop: f64) -> Curve {
    t.borrow().map(|t| vectors::smoother(t, start, stop))
}

pub fn pulse(t: impl Borrow<Curve>, at: f64, width: f64) -> Curve {
    t.borrow().map(|t| {
        let x = (t - at) / width;
        (-(x * x)).exp()
    })
}

/// Rise over `a..b`, fall over `c..d`.
pub fn hold(t: impl Borrow<Curve>, a: f64, b: f64, c: f64, d: f64) -> Curve {
    t.borrow()
        .map(|t| vectors::smoother(t, a, b) * (1. - vectors::smoother(t, c, d)))
}

/// `band(u, a, b)` with its usual soft edge of 0.14.
pub fn band(u: impl Borrow<Curve>, a: f64, b: f64) -> Curve {
    band_edge(u, a, b, 0.14)
}

pub fn band_edge(u: impl Borrow<Curve>, a: f64, b: f64, edge: f64) -> Curve {
    hold(u, (a - edge).max(0.), a, b, (b + edge).min(1.))
}

pub fn smooth(v: impl Borrow<Curve>, sigma: f64) -> Curve {
    Curve(vectors::smooth(&v.borrow().0, sigma))
}

/// `follow(v, seconds)` of a curve.
pub fn follow(v: impl Borrow<Curve>, seconds: f64) -> Curve {
    smooth(v, seconds * super::HZ)
}

/// `follow(v, seconds)` of a position.
pub fn trail(v: impl Borrow<Points>, seconds: f64) -> Points {
    Points(vectors::smooth3(&v.borrow().0, seconds * super::HZ))
}

/// A shape-preserving curve through `(time, value)`, held at both ends.
pub fn draw_curve(t: &Curve, keys: &[(f64, f64)]) -> Curve {
    let (x, y): (Vec<f64>, Vec<f64>) = keys.iter().copied().unzip();
    assert!(
        x.len() > 1 && x.windows(2).all(|w| w[0] < w[1]),
        "ordered keys"
    );
    let curve = Pchip::new(&x, &y);
    t.map(|t| curve.eval(t.clamp(x[0], x[x.len() - 1])))
}

/// The same through `(time, point)`.
pub fn draw_path(t: &Curve, keys: &[(f64, Vec3)]) -> Points {
    let column = |k: usize| {
        let keys: Vec<_> = keys.iter().map(|(t, p)| (*t, p[k])).collect();
        draw_curve(t, &keys)
    };
    vec3(column(0), column(1), column(2))
}

/// `a + (b - a) * w`
pub fn mix<A, B>(a: A, b: B, w: impl Borrow<Curve>) -> Points
where
    A: Track<Item = Vec3>,
    B: Track<Item = Vec3>,
{
    let w = w.borrow();
    (0..span(&[a.count(), b.count(), w.count()]))
        .map(|i| {
            let (a, b) = (a.at(i), b.at(i));
            vectors::add(a, vectors::scale(vectors::sub(b, a), w.at(i)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_stretch_over_tracks() {
        let u = Curve(vec![0., 0.5, 1.]);
        let p = vec3(&u, 1., 2. * &u) + [1., 0., 0.];
        assert_eq!(p.0, [[1., 1., 0.], [1.5, 1., 1.], [2., 1., 2.]]);
        assert_eq!((1. - &u * 2.).0, [1., 0., -1.]);
        assert_eq!(vec3(0., 1., 0.).over(2).0.len(), 2);
    }

    #[test]
    #[should_panic(expected = "different lengths")]
    fn tracks_of_different_lengths_do_not_mix() {
        let _ = Curve(vec![0.; 2]) + Curve(vec![0.; 3]);
    }
}
