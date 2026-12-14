import json
import os
import sys

sys.path.insert(0, os.environ["BEAT_THIS_INFER_SRC"])

from beat_this_infer import File2Beats

wav, out = sys.argv[1], sys.argv[2]
result = {}
for name, dbn in (("dbn", True), ("peaks", False)):
    beats, downbeats = File2Beats(checkpoint_path="final0", device="cpu", dbn=dbn)(wav)
    result[name] = {"beats": [float(b) for b in beats], "downbeats": [float(d) for d in downbeats]}
with open(out, "w") as f:
    json.dump(result, f)
