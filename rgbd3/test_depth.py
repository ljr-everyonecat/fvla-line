import unittest
import tempfile
from pathlib import Path
import cv2
import numpy as np
from rgbd import encode_depth, decode_depth, align, KEY, SCHEMA, RGB, CAMERA_TOPICS, LIVE_TOPICS
from depth_policy import Dataset


def png(a):
    return b"\0" * 12 + cv2.imencode(".png", a)[1].tobytes()


FMT = "16UC1; compressedDepth"


class DepthTests(unittest.TestCase):
    def test_fixed_distance(self):
        a = np.full((480, 848), 800, np.uint16)
        x, ratio = decode_depth(FMT, png(a))
        self.assertEqual(ratio, 1)
        self.assertEqual(x[112, 112], 800)
        self.assertEqual(x[0, 112], 0)
        self.assertTupleEqual(tuple(encode_depth(x)[112, 112]), (100, 140, 255))
        y = x.copy()
        y[55:100] = 1300
        self.assertTrue(np.array_equal(encode_depth(y)[112, 112], encode_depth(x)[112, 112]))

    def test_mask(self):
        a = np.full((224, 224), 450, np.uint16)
        a[:20] = 65535
        a[-20:] = 0
        x, r = decode_depth(FMT, png(a))
        self.assertTrue(0.80 < r < 0.85)
        self.assertTrue((encode_depth(x)[[0, -1]] == 0).all())

    def test_bad_frame(self):
        for fmt, b in [
            (FMT, b"bad"),
            (FMT, png(np.ones((15, 15), np.uint8))),
            (FMT, png(np.zeros((12, 12), np.uint16))),
            ("32FC1; compressedDepth", png(np.ones((12, 12), np.uint16))),
        ]:
            with self.assertRaises(ValueError):
                decode_depth(fmt, b)

    def test_depth_required(self):
        for value in (None, np.zeros((224, 224), np.uint16), np.ones((224, 224), np.uint8)):
            with self.assertRaises(ValueError):
                encode_depth(value)

    def test_causal(self):
        idx, age = align([1, 12, 20], [2, 17, 22], [14, 19, 25], [15, 21, 26], 1)
        np.testing.assert_array_equal(idx, [0, 1, 2])
        np.testing.assert_array_equal(age, [13, 7, 5])

    def test_timestamp_reject(self):
        for s, l in [([1], [2]), ([1, 1], [2, 3]), ([1, 2], [3, 2]), ([201000000], [210000000]), ([], [])]:
            with self.assertRaises(ValueError):
                align(s, l, [200000000], [200000001], 120)

    def test_topics(self):
        import json

        streams = json.loads(Path(__file__).with_name("scan3.json").read_text())["streams"]
        self.assertEqual(
            {s["topic"] for s in streams.values() if s["kind"] in ("hevc", "rgb", "depth")},
            set(CAMERA_TOPICS.values()),
        )
        self.assertEqual(len(LIVE_TOPICS), 3)
        for topic in (*LIVE_TOPICS.values(), *CAMERA_TOPICS.values()):
            self.assertNotIn("left", topic)

    def test_split_and_windows(self):
        with tempfile.TemporaryDirectory() as d:

            def write(name, split, v):
                z = dict(
                    schema=SCHEMA,
                    split=split,
                    source_sha256=str(v) * 64,
                    prompt="test",
                    actions=np.full((15, 7), v, np.float32),
                    depth_valid_ratio=np.ones(15),
                )
                z.update(
                    {
                        "observation.state": np.zeros((15, 7), np.float32),
                        "observation.force": np.zeros((15, 6), np.float32),
                        "observation.force_valid": np.ones((15, 1), bool),
                    }
                )
                stamps = np.arange(1, 16, dtype=np.int64) * 100000000
                for k in (*RGB, KEY):
                    z[k] = (
                        np.ones((15, 224, 224), np.uint16)
                        if k == KEY
                        else np.zeros((15, 224, 224, 3), np.uint8)
                    )
                    z[k + "_stamp_ns"] = z[k + "_log_ns"] = stamps
                z["arm_stamp_ns"] = z["arm_log_ns"] = z["target_log_ns"] = z["force_stamp_ns"] = stamps
                np.savez(Path(d) / name, **z)
                return z

            write("a", "train", 1)
            write("b", "val", 2)
            z = write("c", "train", 3)
            data = Dataset(d, "train")
            self.assertEqual(len(data), 12)
            self.assertTrue((data[5]["actions"] == 1).all() and (data[6]["actions"] == 3).all())
            self.assertEqual(len(Dataset(d, "val")), 6)
            from inspect_packs import validate

            for bad in (
                {"schema": "realbot01-depth16-v1"},
                {"left_wrist_image": np.zeros(3)},
                {KEY + "_log_ns": z["arm_log_ns"] + 1},
                {KEY: np.zeros_like(z[KEY])},
            ):
                with self.assertRaises(ValueError):
                    validate({**z, **bad}, "bad")
            write("d", "test", 1)
            with self.assertRaises(ValueError):
                Dataset(d, "train")

    def test_synthetic_bag(self):
        from synthetic import make_bag
        from pack import pack

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "demo.mcap"
            make_bag(source)
            import check_mcap as qc

            profile = qc.read_profile("scan", Path(__file__).with_name("scan3.json"))
            streams = {
                name: qc.Series(name, spec["kind"], spec["topic"], spec)
                for name, spec in profile["streams"].items()
            }
            review = qc.Review(root, "test")
            qc.read_messages([source], streams, root, review)
            self.assertEqual(len(streams["右腕 RGB"].logs), 80)
            report = pack(source, root / "out", "人工合成", "val")
            data = Dataset(root / "out", "val")
            self.assertEqual(len(data), report["frames"] - 9)
            self.assertEqual(data[0][KEY][100, 100], 800)
            self.assertNotIn("left_wrist_image", data[0])
            np.testing.assert_allclose(data[0]["observation.force"][2], -5)
            with self.assertRaises(ValueError):
                pack(source, root / "out", "test", "val")
            make_bag(source, with_depth=False)
            with self.assertRaisesRegex(ValueError, "missing /chest_depth_cam/depth"):
                pack(source, root / "bad", "test", "val")

    def test_snapshot_and_pair(self):
        from types import SimpleNamespace
        from readonly_rgbd import pair, single_observation
        from predict_snapshot import read_snapshot

        arm = SimpleNamespace(
            source_ns=200000000,
            arrival_ns=200100000,
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            state_rad=np.zeros(7),
            wrench_si=np.zeros(6),
            tcp_mm=np.ones(3),
            tool_axis=[0.0, 0.0, 1.0],
            force_n=[0.0, 0.0, 0.0],
        )
        frames = {
            k: [(150000000, 190000000, FMT, png(np.full((224, 224), 650, np.uint16)))] for k in (*RGB, KEY)
        }
        prev = dict.fromkeys(frames, 0)
        self.assertIsNone(pair([arm], frames, prev, 300000000))
        frames[KEY].append((180000000, 210000000, FMT, b"future"))
        item = pair([arm], frames, prev, 201000000)
        self.assertEqual(item[1][KEY][0], 150000000)
        row = single_observation([item], "pilot", lambda _: np.zeros((224, 224, 3), np.uint8))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "read.npz"
            np.savez(path, **row)
            obs = read_snapshot(path)
            self.assertTrue((obs[KEY] == 650).all())
            self.assertNotIn("actions", obs)
        prev[KEY] = 150000000
        self.assertIsNone(pair([arm], frames, prev, 201000000))


if __name__ == "__main__":
    unittest.main()
