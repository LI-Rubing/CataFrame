"""Fixed prompt shared by ALL experiments.

Change it only based on val results, never test results. Bump PROMPT_VERSION on
every change; it is stored in every result record.

Phase descriptions (v1) follow the official phase definitions of the dataset paper
(Schoeffmann et al., "Cataract-101", MMSys'18, Sec. 2.2), rephrased around what is
visible in the video (instruments, state of the lens). They are a draft for the team
to review; when changed, bump PROMPT_VERSION.
History: v0-draft = first ad-hoc descriptions (all10 val acc ~0.10, mostly answered "5").
         v1-draft = official definitions (all10 val acc 0.19; rel4 val acc 0.38-0.45, but
                    Irrigation/aspiration and Rhexis were almost never predicted: mostly
                    answered "Phacoemulsification").
         v2-draft = rel4 descriptions rewritten around the visible differences
                    (lens nucleus present vs. gone, which instrument is inside the eye);
                    all10 descriptions unchanged.
"""
import re

from label_sets import classes

PROMPT_VERSION = "v2-draft"

# (dataset phase_id, name, one-sentence description). Prompt option number = position + 1.
PHASES = [
    (1, "Incision",
     "a sharp blade cuts small entry incisions through the edge of the cornea "
     "(a side port, then a main clear-cornea incision)."),
    (2, "Viscous agent injection",
     "a cannula injects viscous gel into the front chamber of the eye to widen it and protect "
     "the cornea (this happens twice: once before the capsule is opened and once before the "
     "artificial lens is inserted)."),
    (3, "Rhexis",
     "the front capsule of the lens is opened: a flap is grasped with a needle or forceps and "
     "torn around in a circle."),
    (4, "Hydrodissection",
     "a cannula injects fluid under the edge of the circular capsule opening to separate the "
     "lens from its capsule."),
    (5, "Phacoemulsification",
     "an ultrasonic phaco tip grooves, cracks and chops the cloudy lens nucleus into pieces and "
     "emulsifies them, usually with a second instrument."),
    (6, "Irrigation and aspiration",
     "an irrigation/aspiration handpiece sucks out the remaining soft lens cortex."),
    (7, "Capsule polishing",
     "the empty, clear posterior capsule is polished with a fine instrument to keep it from "
     "becoming cloudy."),
    (8, "Lens implant setting-up",
     "the folded artificial lens is inserted with an injector, slowly unfolds and is pushed "
     "into the capsular bag."),
    (9, "Viscous agent removal",
     "the irrigation/aspiration handpiece removes the viscous gel from the front chamber and "
     "the capsular bag, with the artificial lens already in place."),
    (10, "Tonifying and antibiotics",
     "fluid is injected into the edges of the corneal incisions so that they swell and close, "
     "and antibiotics are injected into the eye."),
]

# Descriptions per class for each label set (class_id -> description).
# all10 uses the phase descriptions above; rel4 reuses them, with one merged class.
_DESC_BY_PHASE = {pid: desc for pid, _, desc in PHASES}
DESCRIPTIONS = {
    "all10": dict(_DESC_BY_PHASE),
    "rel4": {
        1: ("the front capsule of the lens is being opened: a thin bent needle or fine forceps "
            "tears a small flap of the thin, transparent capsule around in a circle. The cloudy "
            "lens underneath is still whole, and no handpiece is inside the lens."),
        2: ("a thick ultrasonic phaco handpiece with a metal tip, usually together with a second "
            "instrument, is inside the cloudy (yellowish or grey) lens nucleus and breaks it "
            "into fragments that are sucked away; a groove, cracks or lens pieces are visible."),
        3: ("the lens nucleus is already gone: an irrigation/aspiration handpiece with a small "
            "round opening at its tip sucks thin, whitish leftover material from the edges of "
            "the empty, clear capsular bag, or sucks out the clear gel after the artificial lens "
            "is in place. Nothing is being broken up."),
        4: ("a folded, transparent artificial lens is pushed into the eye with an injector, or "
            "the unfolding artificial lens with its thin curved side arms is being positioned "
            "in the capsular bag."),
    },
}


# What the clip is and what is asked, per kind of clip list (the `question` column of a clip
# list; lists without it are "single"). "single": the clip lies inside one phase. "majority":
# a phase segment with some of its neighbours around it (make_clips.py --context); the answer
# is the phase that takes up most of it. "single" keeps the exact wording of all earlier runs.
QUESTIONS = {
    "single": ("a short clip", "Which surgical phase is shown in this clip?"),
    "majority": ("a segment", "Which surgical phase takes up most of this segment?"),
}


def prompt_version(question: str = "single", position: bool = False) -> str:
    """PROMPT_VERSION, plus the question when it is not the default one and "+pos" with the
    position hint (stored in results)."""
    v = PROMPT_VERSION if question == "single" else f"{PROMPT_VERSION}+{question}"
    return v + "+pos" if position else v


def position_sentence(position) -> str:
    """Where the clip lies in the whole surgery (experiment plan, H5: temporal context).

    position = (start, end) as fractions of the video's length. Rounded to whole percent.
    """
    a, b = (int(round(100 * x)) for x in position)
    return f"This part covers {a}% to {b}% of the whole surgery, from its start to its end.\n"


def _body(label_set: str, question: str = "single") -> str:
    opts = "\n".join(f"{i + 1}. {name}: {DESCRIPTIONS[label_set][cid]}"
                     for i, (cid, name, _) in enumerate(classes(label_set)))
    return (f"{QUESTIONS[question][1]} Choose exactly one of the following "
            f"phases:\n\n{opts}\n\nAnswer with the phase number only.")


def build_prompt(k: int, label_set: str = "all10", question: str = "single",
                 position=None) -> str:
    where = position_sentence(position) if position is not None else ""
    return (f"You are given {k} frames, in temporal order, from {QUESTIONS[question][0]} of a "
            f"cataract surgery video.\n{where}{_body(label_set, question)}")


def build_text_only_prompt(label_set: str = "all10", question: str = "single",
                           position=None) -> str:
    where = position_sentence(position) if position is not None else ""
    return (f"This is {QUESTIONS[question][0]} of a cataract surgery video.\n"
            f"{where}{_body(label_set, question)}")


def build_query(label_set: str = "all10") -> list[str]:
    """Descriptions of all classes, in prompt order: the `query` passed to frame selectors."""
    return [DESCRIPTIONS[label_set][cid] for cid, _, _ in classes(label_set)]


def n_scored_options(label_set: str):
    """Number of options to score by their first token; None if that is impossible.

    "10" starts with the same token as "1", so all10 is judged by the generated text only.
    """
    n = len(classes(label_set))
    return n if n <= 9 else None


def parse_output(text: str, label_set: str = "all10"):
    """First integer in 1..n_options in the output -> class_id; None if invalid."""
    cls = classes(label_set)
    for m in re.findall(r"\d+", text or ""):
        n = int(m)
        if 1 <= n <= len(cls):
            return cls[n - 1][0]
    return None


if __name__ == "__main__":
    import sys
    ls = sys.argv[1] if len(sys.argv) > 1 else "rel4"
    print(build_prompt(4, ls))
    print("-" * 60)
    print(build_text_only_prompt(ls))
