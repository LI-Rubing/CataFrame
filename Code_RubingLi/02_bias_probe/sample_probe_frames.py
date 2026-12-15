"""Extract the 600 test frames used by bias_probe.py."""
import os
import sys

import cv2
import pandas as pd

from extract_frames import resize_longest

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
tl = pd.read_csv("meta/timeline_test.csv")
tl = tl[tl.class_id > 0]
s = pd.concat([g.sample(150, random_state=0) for _, g in tl.groupby("class_id")])
vids = pd.read_csv("meta/videos.csv").set_index("video_id")
rows = []
for v, g in s.groupby("video_id"):
    cap = cv2.VideoCapture(os.path.join("data/cataract-101/videos", vids.loc[v, "video_file"]))
    for r in g.sort_values("frame").itertuples():
        cap.set(cv2.CAP_PROP_POS_FRAMES, r.frame)
        assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == r.frame
        ok, img = cap.read()
        assert ok
        name = f"v{v}_s{r.sec}.jpg"
        cv2.imwrite(os.path.join(out, name), resize_longest(img, 448),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        rows.append((name, v, r.sec, r.frame, r.class_id))
    cap.release()
pd.DataFrame(rows, columns=["file", "video_id", "sec", "frame", "class_id"]).to_csv(
    os.path.join(out, "index.csv"), index=False)
print(len(rows), s.video_id.nunique(), "videos")
