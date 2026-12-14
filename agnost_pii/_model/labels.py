"""BIOES label scheme over the 8 policy categories."""
CATS = ["NAME", "EMAIL", "PHONE", "ADDRESS", "ID_NUMBER", "SECRET", "ONLINE_ID", "DOB"]

LABELS = ["O"]
for c in CATS:
    for p in ("B", "I", "E", "S"):
        LABELS.append(f"{p}-{c}")
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
NUM_LABELS = len(LABELS)
