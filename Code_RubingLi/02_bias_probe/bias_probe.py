"""Option-order and content-free probe of Qwen3-VL-8B."""
import json, os, sys
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.environ["WORK"])
from label_sets import classes
from prompts import DESCRIPTIONS
from vlm import VLM

FR = sys.argv[1]; OUT = sys.argv[2]
CLS = classes("rel4")  # (class_id, name, phases)
ORDERS = {"orig": [0, 1, 2, 3], "rot1": [1, 2, 3, 0], "rot2": [2, 3, 0, 1],
          "rot3": [3, 0, 1, 2], "rev": [3, 2, 1, 0]}

def prompt(order, with_image=True):
    opts = "\n".join(f"{i + 1}. {CLS[c][1]}: {DESCRIPTIONS['rel4'][CLS[c][0]]}"
                     for i, c in enumerate(order))
    body = ("Which surgical phase is shown in this clip? Choose exactly one of the following "
            f"phases:\n\n{opts}\n\nAnswer with the phase number only.")
    head = ("You are given 1 frame from a short clip of a cataract surgery video.\n" if with_image
            else "This is a short clip of a cataract surgery video.\n")
    return head + body

m = VLM("Qwen/Qwen3-VL-8B-Instruct", revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
ids = m.option_token_ids(4)
rng = np.random.default_rng(0)
blank = {"black": Image.new("RGB", (448, 336), (0, 0, 0)),
         "grey": Image.new("RGB", (448, 336), (128, 128, 128)),
         "white": Image.new("RGB", (448, 336), (255, 255, 255))}
for k in range(5):
    blank[f"noise{k}"] = Image.fromarray(rng.integers(0, 256, (336, 448, 3), dtype=np.uint8))
idx = pd.read_csv(os.path.join(FR, "index.csv"))
real = [(r.file, r.class_id, Image.open(os.path.join(FR, r.file)).convert("RGB"))
        for r in idx.itertuples()]

with open(OUT, "w") as f:
    def run(kind, items, order, with_image=True):
        p = prompt(order, with_image)
        batch = [([im] if with_image else [], p) for _, _, im in items]
        probs, _ = m.option_probs(batch, ids, batch_size=16)
        for (name, y, _), pr in zip(items, probs):
            by_class = [0.0] * 4
            for pos, c in enumerate(order):
                by_class[c] = pr[pos]
            f.write(json.dumps({"kind": kind, "item": name, "label": int(y), "order": oname,
                                "probs_by_position": pr, "probs_by_class": by_class}) + "\n")
        f.flush()
    for oname, order in ORDERS.items():
        run("noimage", [("noimage", 0, None)], order, with_image=False)
        run("blank", [(n, 0, im) for n, im in blank.items()], order)
        run("real", real, order)
        print("done", oname, flush=True)
