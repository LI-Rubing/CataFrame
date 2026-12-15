"""Label sets all10 and rel4 (rel4 from Ghamsarian et al. 2020, phases 6 and 9 merged)."""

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
