//! `movement/vrm_rig.py` — a VRM0 / VRM1 file as a humanoid rest pose and
//! skinned vertices, in metres, +x subject's right, +y up, +z forward.
//!
//! Normals, texture coordinates, materials and blink morphs never reach the
//! retarget, so they are not read; upstream refuses a file that lacks them.

use crate::format::AjianError;
use crate::glb::Glb;
use crate::input::{field, float};
use crate::linalg::{cross, dot3, mat_vec, mul_mat, norm, svd_jacobi, tr, unit, Mat3, Vec3};
use crate::rig::IDENTITY;
use crate::scipy_rot;
use serde_json::Value;
use std::collections::BTreeMap;

const REQUIRED: [&str; 27] = [
    "chest",
    "head",
    "hips",
    "leftFoot",
    "leftHand",
    "leftIndexProximal",
    "leftLittleProximal",
    "leftLowerArm",
    "leftLowerLeg",
    "leftMiddleProximal",
    "leftShoulder",
    "leftToes",
    "leftUpperArm",
    "leftUpperLeg",
    "neck",
    "rightFoot",
    "rightHand",
    "rightIndexProximal",
    "rightLittleProximal",
    "rightLowerArm",
    "rightLowerLeg",
    "rightMiddleProximal",
    "rightShoulder",
    "rightToes",
    "rightUpperArm",
    "rightUpperLeg",
    "spine",
];

/// Joint runs that must descend from each other.
const LIMBS: [&[&str]; 2] = [
    &["UpperLeg", "LowerLeg", "Foot", "Toes"],
    &["Shoulder", "UpperArm", "LowerArm", "Hand", "MiddleProximal"],
];

/// An affine transform: columns act on vectors, then the offset.
#[derive(Clone, Copy)]
struct Affine {
    m: Mat3,
    t: Vec3,
}

impl Affine {
    fn after(&self, b: &Affine) -> Affine {
        Affine {
            m: mul_mat(&self.m, &b.m),
            t: self.point(b.t),
        }
    }

    fn point(&self, v: Vec3) -> Vec3 {
        add(mat_vec(&self.m, v), self.t)
    }

    /// Inverse of a rotation with an offset.
    fn rigid_inverse(&self) -> Affine {
        let m = tr(&self.m);
        Affine {
            m,
            t: mat_vec(&m, self.t.map(|c| -c)),
        }
    }

    /// The same map in coordinates changed by `c` on both sides.
    fn rebased(&self, c: &Mat3) -> Affine {
        Affine {
            m: mul_mat(&mul_mat(c, &self.m), &tr(c)),
            t: mat_vec(c, self.t),
        }
    }

    fn column_major(v: &[f64]) -> Affine {
        Affine {
            m: std::array::from_fn(|r| std::array::from_fn(|c| v[4 * c + r])),
            t: [v[12], v[13], v[14]],
        }
    }
}

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// A vertex in the rest pose with its four influences.
pub struct Vertex {
    pub at: Vec3,
    pub joints: [usize; 4],
    pub weights: [f32; 4],
}

pub struct Avatar {
    /// Humanoid bone name (VRM1 spelling) to node.
    pub bones: BTreeMap<String, usize>,
    pub names: Vec<String>,
    /// Parent node, -1 for a root.
    pub par: Vec<i32>,
    /// Parents and constraint sources before the nodes that need them.
    pub order: Vec<usize>,
    /// Node to (source node, weight) of a rotation constraint.
    pub copy: BTreeMap<usize, (usize, f64)>,
    /// Rest rotation from the parent. (Its offset is not kept: only the hips
    /// translate in the output.)
    pub local: Vec<Mat3>,
    /// Rest rotation and position in the model.
    pub rest: Vec<Mat3>,
    pub pos: Vec<Vec3>,
    pub vertices: Vec<Vertex>,
}

fn refuse(why: impl Into<String>) -> AjianError {
    AjianError::Message(why.into())
}

fn list(v: &Value) -> Result<&[Value], AjianError> {
    let items = v.as_array().map(Vec::as_slice);
    items.ok_or(AjianError::WrongType("a list"))
}

/// An index into a table of `len` rows.
fn index(v: &Value, len: usize) -> Result<usize, AjianError> {
    let i = v.as_u64().ok_or(AjianError::WrongType("an index"))? as usize;
    (i < len)
        .then_some(i)
        .ok_or_else(|| refuse(format!("index {i} is out of bounds for {len} rows")))
}

/// `node[key]` as numbers, or the default when absent.
fn numbers<const N: usize>(
    node: &Value,
    key: &str,
    default: [f64; N],
) -> Result<[f64; N], AjianError> {
    let Some(v) = node.get(key) else {
        return Ok(default);
    };
    let values = list(v)?.iter().map(float).collect::<Result<Vec<_>, _>>()?;
    values
        .try_into()
        .map_err(|_| refuse(format!("{key} needs {N} numbers")))
}

fn node_transform(node: &Value) -> Result<Affine, AjianError> {
    if node.get("matrix").is_some() {
        return Ok(Affine::column_major(&numbers(node, "matrix", [0.0; 16])?));
    }
    let q = numbers(node, "rotation", [0.0, 0.0, 0.0, 1.0])?;
    if q == [0.0; 4] {
        return Err(AjianError::ZeroQuaternion);
    }
    let scale = numbers(node, "scale", [1.0; 3])?;
    let r = scipy_rot::as_matrix(scipy_rot::from_quat(q));
    Ok(Affine {
        m: r.map(|row| std::array::from_fn(|c| row[c] * scale[c])),
        t: numbers(node, "translation", [0.0; 3])?,
    })
}

pub fn det(m: &Mat3) -> f64 {
    dot3(m[0], cross(m[1], m[2]))
}

/// The rotation of `m`'s polar decomposition: `u @ vt`.
fn rigid(m: &Mat3) -> Mat3 {
    let (u, _, vt) = svd_jacobi(&m.map(|r| r.to_vec()));
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| u[i][k] * vt[k][j]).sum()))
}

fn humanoid(doc: &Value, nodes: usize) -> Result<BTreeMap<String, usize>, AjianError> {
    let ext = field(doc, "extensions")?;
    let mut bones = BTreeMap::new();
    if let Some(vrm) = ext.get("VRMC_vrm") {
        let rows = field(field(vrm, "humanoid")?, "humanBones")?;
        for (bone, row) in rows.as_object().ok_or(AjianError::WrongType("an object"))? {
            bones.insert(bone.clone(), index(field(row, "node")?, nodes)?);
        }
        return Ok(bones);
    }
    for row in list(field(field(field(ext, "VRM")?, "humanoid")?, "humanBones")?)? {
        let bone = field(row, "bone")?.as_str();
        let bone = bone.ok_or(AjianError::WrongType("a bone name"))?;
        bones.insert(bone.into(), index(field(row, "node")?, nodes)?);
    }
    // VRM0 calls the metacarpal "proximal" and the proximal "intermediate".
    for side in ["left", "right"] {
        let [first, second] =
            ["ThumbProximal", "ThumbIntermediate"].map(|part| format!("{side}{part}"));
        if bones.contains_key(&first) {
            if let Some(middle) = bones.remove(&second) {
                let base = bones.insert(first, middle).expect("checked above");
                bones.insert(format!("{side}ThumbMetacarpal"), base);
            }
        }
    }
    Ok(bones)
}

/// Depth-first over parents and constraint sources.
fn visit(
    i: usize,
    par: &[i32],
    copy: &BTreeMap<usize, (usize, f64)>,
    state: &mut [u8],
    order: &mut Vec<usize>,
) -> Result<(), AjianError> {
    // An explicit stack: a file may chain more nodes than the thread's stack holds.
    let mut stack = vec![i];
    while let Some(&i) = stack.last() {
        let parent = usize::try_from(par[i]).ok();
        let source = copy.get(&i).map(|c| c.0);
        let next = [parent, source]
            .into_iter()
            .flatten()
            .find(|&k| state[k] != 2);
        match next {
            _ if state[i] == 2 => {
                stack.pop();
            }
            Some(k) if state[k] == 1 || k == i => return Err(refuse("rig cycle")),
            Some(k) => {
                state[i] = 1;
                stack.push(k);
            }
            None => {
                state[i] = 2;
                order.push(i);
                stack.pop();
            }
        }
    }
    Ok(())
}

impl Avatar {
    pub fn bone(&self, name: &str) -> usize {
        self.bones[name]
    }

    /// Whether each node is `top` or below it.
    pub fn branch(&self, top: usize) -> Vec<bool> {
        let mut inside = vec![false; self.par.len()];
        inside[top] = true;
        for &i in &self.order {
            if self.par[i] >= 0 {
                inside[i] |= inside[self.par[i] as usize];
            }
        }
        inside
    }

    pub fn read(bytes: &[u8]) -> Result<Avatar, AjianError> {
        let glb = Glb::parse(bytes).ok_or_else(|| refuse("not glTF 2 binary"))?;
        if bytes[8..12] != (bytes.len() as u32).to_le_bytes() {
            return Err(refuse("not glTF 2 binary"));
        }
        let doc = &glb.json;
        let nodes = list(field(doc, "nodes")?)?;
        let n = nodes.len();
        let bones = humanoid(doc, n)?;
        let missing: Vec<String> = REQUIRED
            .iter()
            .filter(|b| !bones.contains_key(**b))
            .map(|b| format!("'{b}'"))
            .collect();
        if !missing.is_empty() {
            return Err(refuse(format!("missing mapping [{}]", missing.join(", "))));
        }
        let mut used = vec![false; n];
        if bones
            .values()
            .any(|&i| std::mem::replace(&mut used[i], true))
        {
            return Err(refuse("duplicated humanoid joints"));
        }

        let mut par = vec![-1i32; n];
        let mut copy = BTreeMap::new();
        let mut local = Vec::with_capacity(n);
        for (i, node) in nodes.iter().enumerate() {
            for child in node.get("children").map_or(Ok(&[][..]), list)? {
                let j = index(child, n)?;
                if par[j] >= 0 {
                    return Err(refuse("multiple parents"));
                }
                par[j] = i as i32;
            }
            local.push(node_transform(node)?);
            let rule = &node["extensions"]["VRMC_node_constraint"]["constraint"];
            if let Some(turn) = rule.get("rotation") {
                let weight = turn.get("weight").map_or(Ok(1.0), float)?;
                copy.insert(i, (index(field(turn, "source")?, n)?, weight));
            } else if rule.as_object().is_some_and(|r| !r.is_empty()) {
                return Err(refuse("unsupported node constraint"));
            }
        }
        let (mut state, mut order) = (vec![0; n], Vec::with_capacity(n));
        for i in 0..n {
            visit(i, &par, &copy, &mut state, &mut order)?;
        }
        let mut world = local.clone();
        for &i in &order {
            if par[i] >= 0 {
                world[i] = world[par[i] as usize].after(&local[i]);
            }
        }
        let scaled = |a: &Affine| {
            let rigid = tr(&a.m).iter().all(|c| (norm(*c) - 1.0).abs() <= 0.002);
            !(rigid && det(&a.m) > 0.0)
        };
        if local.iter().any(scaled) {
            return Err(refuse("apply scale / mirror before import"));
        }
        // Small accessory scales stay in the offsets and binds; joint frames are rigid.
        for a in &mut world {
            a.m = rigid(&a.m);
        }
        for i in 0..n {
            local[i] = match usize::try_from(par[i]) {
                Ok(j) => world[j].rigid_inverse().after(&world[i]),
                Err(_) => world[i],
            };
        }
        for side in ["left", "right"] {
            for limb in LIMBS {
                for pair in limb.windows(2) {
                    let [top, mut j] = [pair[0], pair[1]].map(|k| bones[&format!("{side}{k}")]);
                    while j != top {
                        j = usize::try_from(par[j]).map_err(|_| {
                            refuse(format!("disconnected {side} {}", limb.join(" ")))
                        })?;
                    }
                }
            }
        }

        // Rows of the change of basis: subject's right, up, forward.
        let at = |bone: &str| world[bones[bone]].t;
        let up = [0.0, 1.0, 0.0];
        let across = unit(sub(at("rightUpperArm"), at("leftUpperArm")));
        let mut front = unit(cross(across, up));
        let toes = |side: &str| {
            let foot = at(&format!("{side}Foot"));
            dot3(front, sub(at(&format!("{side}Toes")), foot))
        };
        if toes("left") + toes("right") < 0.0 {
            front = front.map(|c| -c);
        }
        let right = cross(up, front);
        let sign = dot3(right, across);
        let sign = if sign == 0.0 { 0.0 } else { sign.signum() };
        let basis = [unit(right).map(|c| c * sign), up, front];

        let mut bind = vec![None; n];
        let skins = list(field(doc, "skins")?)?;
        let mut palettes = Vec::with_capacity(skins.len());
        for skin in skins {
            let joints = list(field(skin, "joints")?)?;
            let joints: Vec<usize> = joints
                .iter()
                .map(|j| index(j, n))
                .collect::<Result<_, _>>()?;
            let accessor = field(skin, "inverseBindMatrices")?.as_u64();
            let binds = glb.samples(accessor.ok_or(AjianError::WrongType("an index"))? as usize)?;
            if binds.components != 16 {
                return Err(refuse("inverse binds are not 4x4 matrices"));
            }
            for (k, &j) in joints.iter().enumerate().take(binds.count()) {
                let new = Affine::column_major(binds.row(k)).rebased(&basis);
                let differs = |old: &Affine| {
                    let cells = |a: &Affine| a.m.into_iter().flatten().chain(a.t);
                    cells(old)
                        .zip(cells(&new))
                        .any(|(a, b)| (a - b).abs() > 1e-4)
                };
                if bind[j].as_ref().is_some_and(differs) {
                    return Err(refuse("multiple inverse binds per joint"));
                }
                bind[j] = Some(new);
            }
            palettes.push(joints);
        }
        if REQUIRED.iter().any(|b| bind[bones[*b]].is_none()) {
            return Err(refuse("required joint missing in skin"));
        }

        let world: Vec<Affine> = world.iter().map(|a| a.rebased(&basis)).collect();
        let local: Vec<Affine> = local.iter().map(|a| a.rebased(&basis)).collect();
        let identity = Affine {
            m: IDENTITY,
            t: [0.0; 3],
        };
        let skin: Vec<Affine> = world
            .iter()
            .zip(&bind)
            .map(|(w, b)| w.after(b.as_ref().unwrap_or(&identity)))
            .collect();
        let vertices = vertices(&glb, nodes, &palettes, &basis, &skin)?;
        let name = |node: &Value| node["name"].as_str().unwrap_or("").to_string();
        Ok(Avatar {
            names: nodes.iter().map(name).collect(),
            bones,
            par,
            order,
            copy,
            local: local.iter().map(|a| a.m).collect(),
            rest: world.iter().map(|a| a.m).collect(),
            pos: world.iter().map(|a| a.t).collect(),
            vertices,
        })
    }
}

/// `Avatar.loaded` + `Avatar.skin`: the vertices each primitive uses, deformed
/// to the rest pose.
fn vertices(
    glb: &Glb,
    nodes: &[Value],
    palettes: &[Vec<usize>],
    basis: &Mat3,
    skin: &[Affine],
) -> Result<Vec<Vertex>, AjianError> {
    let mut out = Vec::new();
    for node in nodes {
        let Some(mesh) = node.get("mesh") else {
            continue;
        };
        let Some(palette) = node.get("skin") else {
            return Err(refuse(
                "non-skinned attachments not supported in this reader",
            ));
        };
        let palette = &palettes[index(palette, palettes.len())?];
        let meshes = list(field(&glb.json, "meshes")?)?;
        let mesh = &meshes[index(mesh, meshes.len())?];
        for part in list(field(mesh, "primitives")?)? {
            let attributes = field(part, "attributes")?;
            let triangles = part.get("mode").is_none_or(|m| m == 4);
            if !triangles || attributes.get("JOINTS_1").is_some() {
                return Err(AjianError::Assertion);
            }
            let read = |v: &Value, width: usize| {
                let i = v.as_u64().ok_or(AjianError::WrongType("an index"))?;
                let samples = glb.samples(i as usize)?;
                (samples.components == width)
                    .then_some(samples)
                    .ok_or_else(|| refuse(format!("accessor {i} does not have {width} components")))
            };
            let mut ids: Vec<usize> = read(field(part, "indices")?, 1)?
                .values
                .iter()
                .map(|i| *i as usize)
                .collect();
            ids.sort_unstable();
            ids.dedup();
            let position = read(field(attributes, "POSITION")?, 3)?;
            let joints = read(field(attributes, "JOINTS_0")?, 4)?;
            let weights = read(field(attributes, "WEIGHTS_0")?, 4)?;
            let count = position.count().min(joints.count()).min(weights.count());
            if let Some(last) = ids.last().filter(|i| **i >= count) {
                return Err(refuse(format!("vertex {last} is out of bounds")));
            }
            for i in ids {
                let mut slots = [0; 4];
                for (slot, j) in slots.iter_mut().zip(joints.row(i)) {
                    let j = *j as usize;
                    *slot = *palette
                        .get(j)
                        .ok_or_else(|| refuse(format!("joint {j} is out of bounds")))?;
                }
                let w: [f32; 4] = std::array::from_fn(|k| weights.row(i)[k] as f32);
                let total = w.iter().sum::<f32>().max(1e-7);
                let w = w.map(|c| c / total);
                if w.iter().sum::<f32>() <= 0.99 {
                    return Err(AjianError::Assertion);
                }
                let p = position.row(i);
                // The vertex table is f32.
                let p = mat_vec(basis, [p[0], p[1], p[2]]).map(|c| f64::from(c as f32));
                let mut at = [0.0; 3];
                for (j, w) in slots.iter().zip(w) {
                    at = add(at, skin[*j].point(p).map(|c| c * f64::from(w)));
                }
                out.push(Vertex {
                    at,
                    joints: slots,
                    weights: w,
                });
            }
        }
    }
    Ok(out)
}
