//! Cut in panel coordinates, before placement, picking and door motion.
use boolmesh::{Vec3, prelude::*};
use dowel::{
    design::Part,
    geom::Frame,
    mesh::{self, Mesh, Vertex},
    panel::{Groove, Hole, Panel, Tri},
};

struct Prism {
    points: Vec<Vec3>,
    indices: Vec<usize>,
}

impl Prism {
    // Convex base, counterclockwise when viewed from the far end.
    fn new(mut points: Vec<Vec3>, delta: Vec3) -> Self {
        let n = points.len();
        for i in 0..n {
            points.push(points[i] + delta);
        }
        let mut indices = Vec::new();
        for i in 0..n {
            let j = (i + 1) % n;
            indices.extend([i, j, j + n, i, j + n, i + n]);
            if i > 0 && j != 0 {
                indices.extend([0, j, i, n, i + n, j + n]);
            }
        }
        Self { points, indices }
    }

    fn cylinder(start: Vec3, axis: Vec3, radius: f64, length: f64, sides: usize) -> Self {
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        let ring = (0..sides)
            .map(|i| {
                let (s, c) = (std::f64::consts::TAU * i as f64 / sides as f64).sin_cos();
                start + radius * (c * u + s * v)
            })
            .collect();
        Self::new(ring, axis * length)
    }

    fn hole(h: &Hole) -> Self {
        let d = Vec3::from(h.dir).normalize();
        Self::cylinder(h.pos.into(), d, h.diameter / 2., h.depth, 24)
    }

    fn groove(g: &Groove) -> Self {
        let [a, b] = g.path.map(|[x, y]| Vec3::new(x, y, g.z[0]));
        let across = Vec3::Z.cross(b - a).normalize();
        let [l, r] = g.across.map(|x| across * x);
        Self::new(vec![a + l, b + l, b + r, a + r], Vec3::Z * (g.z[1] - g.z[0]))
    }
}

pub(crate) fn rail(lo: [f64; 3], hi: [f64; 3]) -> Vec<Tri> {
    let size = Vec3::from(hi) - Vec3::from(lo);
    let k = size.max_position();
    let mut start = Vec3::from(lo) + size * 0.5;
    start[k] = lo[k];
    let rod = Prism::cylinder(start, Vec3::AXES[k], size.min_element() * 0.5, size[k], 48);
    rod.indices
        .chunks_exact(3)
        .map(|t| std::array::from_fn(|i| rod.points[t[i]].as_vec3().to_array()))
        .collect()
}

fn cut(base: &Mesh, panel: &Panel) -> Result<Mesh, String> {
    let pos = base.vertices.iter().flat_map(|v| v.pos.map(f64::from)).collect::<Vec<_>>();
    let idx = base.indices.iter().map(|&i| i as usize).collect::<Vec<_>>();
    let uv = idx
        .iter()
        .map(|&i| {
            let [u, v] = base.vertices[i].uv;
            Vec3::new(u as f64, v as f64, 0.)
        })
        .collect::<Vec<_>>();
    let mut solid = Manifold::new_with_values(&pos, &idx, &uv)?;
    // Disjoint tools form a single manifold. Subtract overlapping cutters separately.
    let mut batches: Vec<Vec<(Vec3, Vec3, Prism)>> = Vec::new();
    for tool in panel.grooves.iter().map(Prism::groove).chain(panel.holes.iter().map(Prism::hole)) {
        let lo = tool.points.iter().copied().reduce(Vec3::min).unwrap();
        let hi = tool.points.iter().copied().reduce(Vec3::max).unwrap();
        let separate = |(a, b, _): &(Vec3, Vec3, Prism)| hi.cmplt(*a).any() || lo.cmpgt(*b).any();
        if let Some(batch) = batches.iter_mut().find(|batch| batch.iter().all(separate)) {
            batch.push((lo, hi, tool));
        } else {
            batches.push(vec![(lo, hi, tool)]);
        }
    }
    for batch in batches {
        let mut pos = Vec::new();
        let mut indices = Vec::new();
        let mut uv = Vec::new();
        for (_, _, tool) in batch {
            let offset = pos.len() / 3;
            indices.extend(tool.indices.iter().map(|&i| i + offset));
            pos.extend(tool.points.iter().flat_map(|p| p.to_array()));
            // The third component tags newly exposed surfaces for shading.
            uv.extend(tool.indices.iter().map(|&i| tool.points[i].truncate().extend(1.)));
        }
        let cutter = Manifold::new_with_values(&pos, &indices, &uv)?;
        solid = compute_boolean(&solid, &cutter, OpType::Subtract)?;
        if solid.nf == 0 {
            break;
        }
    }
    let mut m = Mesh::default();
    for (i, h) in solid.hs.iter().enumerate() {
        let normal = solid.fns[i / 3];
        let pos = solid.ps[h.tail].as_vec3().to_array();
        // boolmesh already expands shared properties into one value per half-edge.
        // h.prop identifies shared data, not an index into the expanded array.
        let attr = solid.vals[i];
        m.vertices.push(Vertex {
            pos,
            normal: normal.as_vec3().to_array(),
            uv: attr.truncate().as_vec2().to_array(),
            machined: attr.z > 0.5,
            part: 0,
        });
        m.indices.push(i as u32);
        // Keep rims and corners, suppress triangulation and cylinder facets.
        if i < h.pair && normal.dot(solid.fns[h.pair / 3]) < 0.94 {
            m.lines.push((pos, solid.ps[h.head].as_vec3().to_array(), 0));
        }
    }
    Ok(m)
}

pub(super) fn build(parts: &[Part], skip: impl Fn(&Part) -> bool) -> Mesh {
    let machined = |p: &Part| !p.panel.holes.is_empty() || !p.panel.grooves.is_empty();
    let mut out = mesh::build(parts, |p| machined(p) || skip(p));
    for (i, p) in parts.iter().enumerate().filter(|(_, p)| machined(p) && !skip(p)) {
        let Some(frame) = p.panel.frame else { continue };
        let mut local = p.clone();
        local.panel.frame = Some(Frame::IDENTITY);
        let base = mesh::build(&[local], |_| false);
        if let Some((_, err)) = base.errors.first() {
            out.errors.push((i, err.clone()));
            continue;
        }
        // A malformed imported solid must not take down the window or hide the entire panel.
        let m = match std::panic::catch_unwind(|| cut(&base, &p.panel)).unwrap_or_else(|_| Err("invalid solid".into())) {
            Ok(m) => m,
            Err(err) => {
                out.errors.push((i, format!("machining: {err}")));
                base
            }
        };
        let world = |v: [f32; 3]| frame.apply(v.map(f64::from)).map(|x| x as f32);
        let offset = out.vertices.len() as u32;
        out.indices.extend(m.indices.iter().map(|j| j + offset));
        out.vertices.extend(m.vertices.into_iter().map(|v| Vertex {
            pos: world(v.pos),
            normal: frame.dir(v.normal.map(f64::from)).map(|x| x as f32),
            part: i as u32,
            ..v
        }));
        out.lines.extend(m.lines.into_iter().map(|(a, b, _)| (world(a), world(b), i as u32)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use dowel::design::{self, Project, Session};
    use serde_json::json;

    #[test]
    #[ignore = "set DOWEL_BENCH_PROJECT to a .dcraft file and run in release mode"]
    fn profile_machining() {
        let path = std::env::var_os("DOWEL_BENCH_PROJECT").unwrap();
        let project = Project::load(&std::fs::read_to_string(path).unwrap()).unwrap();
        let parts = design::build(&project).unwrap();
        let holes: usize = parts.iter().map(|p| p.panel.holes.len()).sum();
        let grooves: usize = parts.iter().map(|p| p.panel.grooves.len()).sum();
        eprintln!("{} parts, {holes} holes, {grooves} grooves", parts.len());
        for machining in [false, true] {
            let make = || if machining { build(&parts, |_| false) } else { mesh::build(&parts, |_| false) };
            let m = make();
            let mut times = [std::time::Duration::ZERO; 21];
            for time in &mut times {
                let start = std::time::Instant::now();
                let _mesh = make();
                *time = start.elapsed();
            }
            times.sort();
            let mixed = m.indices.chunks_exact(3).filter(|t| {
                t.iter().any(|&i| m.vertices[i as usize].machined != m.vertices[t[0] as usize].machined)
            }).count();
            eprintln!("machining={machining}: {} triangles, {} vertices, {} lines, {mixed} mixed triangles, median {:?}, min {:?}, max {:?}, errors {:?}",
                m.indices.len() / 3, m.vertices.len(), m.lines.len(), times[10], times[0], times[20], m.errors);
            assert!(m.errors.is_empty());
            assert_eq!(mixed, 0);
        }
    }

    #[test]
    fn cut_depths_and_through_hole() {
        let mut s = Session::new(Project::new("test"));
        s.execute("material.add", &json!({"name":"board","thickness":16})).unwrap();
        s.execute(
            "panel.add",
            &json!({"material":"board","plane":"front","size":[400,600],"position":[0,0,0]}),
        )
        .unwrap();
        let mut parts = design::build(&s.project).unwrap();
        let p = &mut parts[0].panel;
        p.frame = Some(Frame::IDENTITY);
        p.grooves.push(Groove {
            name: "LED".into(),
            path: [[-10., 50.], [410., 50.]],
            across: [-6., 6.],
            z: [8., 16.],
        });
        p.holes = vec![
            Hole {
                pos: [50., 100., 16.],
                dir: [0., 0., -1.],
                diameter: 8.,
                depth: 16.,
            },
            Hole {
                pos: [70., 100., 16.],
                dir: [0., 0., -1.],
                diameter: 5.,
                depth: 10.,
            },
            Hole {
                pos: [0., 200., 8.],
                dir: [1., 0., 0.],
                diameter: 5.,
                depth: 30.,
            },
        ];
        let m = build(&parts, |_| false);
        assert!(m.errors.is_empty(), "{:?}", m.errors);
        assert!(m.vertices.iter().any(|v| v.machined));
        for tri in m.indices.chunks_exact(3) {
            let a = &m.vertices[tri[0] as usize];
            for &i in tri {
                let v = &m.vertices[i as usize];
                assert_eq!(v.machined, a.machined, "mixed shading on {tri:?}");
                let [x, y, z] = v.pos;
                if v.normal[2].abs() > 0.999 && (z == 0. || z == 16.) {
                    assert!(!v.machined);
                    assert!((v.uv[0] - x).abs() < 0.001 && (v.uv[1] - y).abs() < 0.001);
                }
            }
        }
        let distance = |o, d| {
            m.indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(|t| super::super::hit(o, d, &t.map(|i| m.vertices[i as usize].pos)))
                .min_by(f32::total_cmp)
                .unwrap_or(f32::INFINITY)
        };
        let down = |x, y| distance([x, y, 20.], [0., 0., -1.]);
        assert!(down(50.1, 100.).is_infinite());
        assert!((down(70.1, 100.) - 14.).abs() < 0.001);
        assert!((down(50., 50.) - 12.).abs() < 0.001);
        assert!((down(50., 57.) - 4.).abs() < 0.001);
        assert!((distance([-1., 200., 8.], [1., 0., 0.]) - 31.).abs() < 0.001);
    }

    #[test]
    fn kitchen_fasteners() {
        let project = Project::load(include_str!("../../../../examples/kitchen/kitchen.dcraft")).unwrap();
        let parts = design::build(&project).unwrap();
        assert!(parts.iter().any(|p| !p.panel.holes.is_empty()));
        let m = build(&parts, |_| false);
        assert!(m.errors.is_empty(), "{:?}", m.errors);
    }

    #[test]
    fn rail_names_and_holders() {
        let mut f: design::Furniture = serde_json::from_value(json!({
            "id":1, "name":format!("{} Ø25", dowel::i18n::bazis("library.rail_words").split_whitespace().next().unwrap().to_uppercase()), "lo":[0,0,0], "hi":[700,25,25]
        }))
        .unwrap();
        assert!(super::super::is_rail(&f));
        f.name = "Bracket".into();
        assert!(!super::super::is_rail(&f));
        f.kind = "wardrobe_rail".into();
        assert!(super::super::is_rail(&f));
    }

    #[test]
    fn rail_follows_local_bounds() {
        let tris = rail([5., -10., 20.], [25., 10., 620.]);
        for &[x, y, z] in tris.iter().flatten() {
            assert!(((x - 15.).hypot(y) - 10.).abs() < 0.001);
            assert!(z == 20. || z == 620.);
        }
        assert!(!tris.is_empty());
    }
}
