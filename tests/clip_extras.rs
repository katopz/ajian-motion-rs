use ajian_motion::motion::{ClipEvent, ClipExtras, PropGeometry};
use serde_json::json;

#[test]
fn optional_channels_and_event_order() {
    for clip in [json!({}), json!({"events": {}, "props": {}})] {
        let decoded = ClipExtras::from_clip(&clip).unwrap();
        assert!(decoded.events.is_empty() && decoded.props.is_empty());
    }
    let clip = json!({"events":[["开门",1.25],0.5,["开门",1.25]]});
    let decoded = ClipExtras::from_clip(&clip).unwrap();
    assert!(matches!(&decoded.events[0], ClipEvent::Named(name, _) if name == "开门"));
    assert_eq!(
        decoded
            .events
            .iter()
            .map(ClipEvent::seconds)
            .collect::<Vec<_>>(),
        [1.25, 0.5, 1.25]
    );
    for clip in [
        json!(null),
        json!({"events":{"bad":1}}),
        json!({"events":[["x"]]}),
        json!({"props":[]}),
    ] {
        assert!(ClipExtras::from_clip(&clip).is_err());
    }
}

#[test]
fn independent_tracks_and_checked_geometry() {
    let pose = [1, 2, 3, 0, 0, 0, 1];
    let clip = json!({"props":{
        "wall":{"xyz_xyzw":[pose,pose],"shape":"assembly","parts":[{"c":[0,0,0],"size":[2,3,4],"rgb":[1,0,0],"profile":[[0,1],[0,1,[1,0,0]]]}]},
        "floor":{"xyz_xyzw":[pose],"scale":[[1,2,3]],"shape":"relief","grid":{"name":"tile","x0":0,"z0":0,"dx":1,"dz":1,"nx":1,"nz":1,"heights":[0,1,2,3]}}
    }});
    let decoded = ClipExtras::from_clip(&clip).unwrap();
    let [wall, floor] = decoded.props.as_slice() else {
        panic!()
    };
    assert_eq!(wall.name, "wall");
    assert_eq!(wall.xyz_xyzw.len(), 2);
    assert!(matches!(&wall.geometry,PropGeometry::Assembly{parts} if parts[0].size == [2.,3.,4.]));
    assert_eq!(floor.scale.as_deref().unwrap(), [[1., 2., 3.]]);
    for (path, value) in [
        ("/wall/xyz_xyzw", json!([])),
        ("/wall/xyz_xyzw/0", json!([1])),
        ("/floor/scale", json!([])),
        ("/floor/grid/nx", json!(usize::MAX)),
        ("/floor/grid/nz", json!(usize::MAX / 2)),
        ("/floor/grid/heights", json!([0])),
    ] {
        let mut bad = clip.clone();
        *bad["props"].pointer_mut(path).unwrap() = value;
        assert!(ClipExtras::from_clip(&bad).is_err(), "{path}");
    }
    let mut bad = clip.clone();
    bad["props"]["wall"]["parts"][0]["profile"] = json!([[1]]);
    assert!(ClipExtras::from_clip(&bad).is_err());
    let mut bad = clip;
    bad["props"]["wall"]["parts"][0]["rot"] = json!([0]);
    assert!(ClipExtras::from_clip(&bad).is_err());
}

#[test]
#[ignore = "requires the pinned upstream checkout in .raw/ajian-motion"]
fn upstream_clip_channels() {
    let mut counts = [0usize; 5];
    for family in std::fs::read_dir(".raw/ajian-motion/Motions/JSON").unwrap() {
        let dir = family.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if !path.extension().is_some_and(|e| e == "json") {
                continue;
            }
            let clip = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let extras =
                ClipExtras::from_clip(&clip).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            counts[0] += 1;
            counts[1] += extras.props.len();
            counts[2] += extras.props.iter().filter(|p| p.scale.is_some()).count();
            for event in extras.events {
                match event {
                    ClipEvent::Named(..) => counts[3] += 1,
                    ClipEvent::Time(_) => counts[4] += 1,
                }
            }
        }
    }
    assert_eq!(counts, [200, 229, 91, 1078, 23]);
}
