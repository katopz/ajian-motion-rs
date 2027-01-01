"""Scope of the signed-zero comparison for moving pickups."""
import json
import sys
import unittest

from sweep import pickup_bytes, pose_bytes


def clip(channel=None, value=-0.0, name="茶杯1", scale=1.0, event=0.0, radius=0.0, frames=3):
    row = [0.0] * 7
    if channel is not None:
        row[channel] = value
    prop = dict(shape="assembly", parameter=1, xyz_xyzw=[row] * frames,
                parts=[dict(radius=radius)], scale=[[scale] * 3] * frames)
    doc = dict(poses=[[0.0]], controller="skills-6.5", events=[event], props={name: prop})
    return json.dumps(doc, separators=(",", ":")).encode()


class PickupComparison(unittest.TestCase):
    def test_dynamic_rotation_signs_only(self):
        for channel in range(7):
            changed = clip(channel)
            self.assertNotEqual(pose_bytes(changed), pose_bytes(clip()))
            data, signs = pickup_bytes(changed)
            self.assertEqual(data == clip(), channel >= 3)
            self.assertEqual(sum(signs), 3 if channel >= 3 else 0)

    def test_nonzero_and_metadata_differences_survive(self):
        for changed in (clip(4, 1e-15), clip(5, -0.001), clip(scale=-0.0),
                        clip(event=-0.0), clip(radius=-0.0), clip(3, 0)):
            self.assertNotEqual(pickup_bytes(changed)[0], clip())

    def test_static_geometry_stays_exact(self):
        for opts in (dict(name="environment"), dict(name="terrain"), dict(frames=2)):
            data = clip(4, **opts)
            self.assertEqual(pickup_bytes(data), (data, []))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    unittest.main()
