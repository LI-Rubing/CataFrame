"""Which classes the model has to choose from, and which dataset phases each class covers.

all10: the 10 original Cataract-101 phases (class_id == dataset phase_id).
rel4:  the 4 medically relevant phases defined with medical experts by the dataset's
       authors (Ghamsarian, Taschwer, Putzgruber-Adamitsch, Sarny, Schoeffmann:
       "Relevance Detection in Cataract Surgery Videos by Spatio-Temporal Action
       Localization", ICPR 2020; released as CatRelDet). Irrigation-aspiration and
       viscoelastic suction (phases 6 + 9) form one class there, as they use the same
       instrument. Clips of the other phases are not used.
"""

# label_set -> list of (class_id, class_name, [dataset phase_ids])
LABEL_SETS = {
    "all10": [
        (1, "Incision", [1]),
        (2, "Viscous agent injection", [2]),
        (3, "Rhexis", [3]),
        (4, "Hydrodissection", [4]),
        (5, "Phacoemulsification", [5]),
        (6, "Irrigation and aspiration", [6]),
        (7, "Capsule polishing", [7]),
        (8, "Lens implant setting-up", [8]),
        (9, "Viscous agent removal", [9]),
        (10, "Tonifying and antibiotics", [10]),
    ],
    "rel4": [
        (1, "Rhexis", [3]),
        (2, "Phacoemulsification", [5]),
        (3, "Irrigation and aspiration", [6, 9]),
        (4, "Lens implantation", [8]),
    ],
}


def classes(label_set: str):
    if label_set not in LABEL_SETS:
        raise KeyError(f"unknown label_set {label_set!r}; available: {sorted(LABEL_SETS)}")
    return LABEL_SETS[label_set]


def class_ids(label_set: str):
    return [cid for cid, _, _ in classes(label_set)]


def class_names(label_set: str) -> dict:
    return {cid: name for cid, name, _ in classes(label_set)}


def phase_to_class(label_set: str) -> dict:
    """dataset phase_id -> class_id (phases not in the label set are absent)."""
    return {pid: cid for cid, _, pids in classes(label_set) for pid in pids}


def suffix(label_set: str) -> str:
    """File-name suffix; empty for all10 so the original files keep their names."""
    return "" if label_set == "all10" else f"_{label_set}"
