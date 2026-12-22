import base64

from export_web import (ANCHOR_SHIFT, ANCHORS, CONF_SCALE, FLAG_AIRBORNE, FLAG_HIDDEN, FLAG_OCCLUDED, FLAG_PARTIAL, FLAG_POSE,
                        FLAG_STABLE, HEADING_SCALE, PIXEL_SCALE, POS_SCALE, POSE_SCALE, TrackEncoder)

JOINTS = 17


class TrackDecoder:
    def __init__(self, data: str) -> None:
        self.raw = base64.b64decode(data)
        self.at = 0
        self.state: dict[str, list[int]] = {}

    def varint(self) -> int:
        value = shift = 0
        while True:
            byte = self.raw[self.at]
            self.at += 1
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return (value >> 1) ^ -(value & 1)
            shift += 7

    def delta(self, key: str, count: int, scale: int) -> list[float]:
        state = self.state.setdefault(key, [0] * count)
        for i in range(count):
            state[i] += self.varint()
        return [v / scale for v in state]

    def dancer(self) -> dict:
        flags = self.varint()
        x, y, z = self.delta("pos", 3, POS_SCALE)
        dancer = {"x": x, "y": y, "z": z, "occluded": bool(flags & FLAG_OCCLUDED), "partial": bool(flags & FLAG_PARTIAL),
                  "pose_stable": bool(flags & FLAG_STABLE), "is_airborne": bool(flags & FLAG_AIRBORNE),
                  "visible": not flags & FLAG_HIDDEN, "anchor": ANCHORS[(flags >> ANCHOR_SHIFT) - 1] if flags >> ANCHOR_SHIFT else None}
        if flags & FLAG_HIDDEN:
            return dancer
        dancer["heading"] = self.delta("hd", 1, HEADING_SCALE)[0]
        dancer["bbox"] = self.delta("bb", 4, PIXEL_SCALE)
        dancer["foot_uv"] = self.delta("ft", 2, PIXEL_SCALE)
        points = self.delta("kp", 2 * JOINTS, PIXEL_SCALE)
        trust = self.delta("kc", JOINTS, CONF_SCALE)
        dancer["keypoints"] = [[points[2 * i], points[2 * i + 1], trust[i]] for i in range(JOINTS)]
        if flags & FLAG_POSE:
            pose = self.delta("p3", 3 * JOINTS, POSE_SCALE)
            dancer["pose_3d"] = [pose[3 * i:3 * i + 3] for i in range(JOINTS)]
        return dancer


def decode_track(track: dict, frame_count: int) -> list[dict | None]:
    decoder = TrackDecoder(track["data"])
    absent = set(track.get("absent", []))
    return [None if f in absent else decoder.dancer() for f in range(frame_count)]


def encode_track(frames: list[dict | None]) -> str:
    encoder = TrackEncoder()
    for dancer in frames:
        if dancer is not None:
            encoder.dancer(dancer)
    return base64.b64encode(bytes(encoder.out)).decode("ascii")
