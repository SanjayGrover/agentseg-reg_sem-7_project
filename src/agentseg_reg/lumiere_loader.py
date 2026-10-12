"""
Loads data/lumiere_index.json (built by data/scripts/build_lumiere_index.py)
into PatientContext objects the orchestrator's run_patient() consumes.

Deliberately thin: build_lumiere_index.py already sorted visits by week and
already warned about incomplete/unmatched files — this loader trusts that and
just reshapes JSON into dataclasses. It does apply one more filter: patients
with fewer than 2 visits can't have "growth" tracked at all (nothing to
compare against), so they're dropped here with a count reported, rather than
silently entering a growth-tracking run that can only ever produce a
baseline-only result.
"""
from __future__ import annotations

import json
from pathlib import Path

from .agents.base import PatientContext, Visit


def _normalize_path(p: str | None) -> str | None:
    """See the matching comment in data/scripts/convert_lumiere_to_nnunet.py —
    lumiere_index.json may have been built on a different OS than whatever is
    reading it now (native Windows vs. WSL being the common case here).
    Forward slashes resolve correctly as path separators on both."""
    return p.replace("\\", "/") if p is not None else None


def load_patients(index_path: str | Path, min_visits: int = 2) -> list[PatientContext]:
    with open(index_path) as f:
        index = json.load(f)

    patients = []
    n_dropped_too_few_visits = 0

    for patient_id, record in index.items():
        visits = [
            Visit(
                visit_id=Path(_normalize_path(v["visit_dir"])).name,
                visit_dir=_normalize_path(v["visit_dir"]),
                week=v.get("week"),
                t1=_normalize_path(v.get("t1")),
                t1c=_normalize_path(v.get("t1c")),
                t2=_normalize_path(v.get("t2")),
                flair=_normalize_path(v.get("flair")),
                seg=_normalize_path(v.get("seg")),
            )
            for v in record["visits"]
        ]
        # build_lumiere_index.py already sorts by week, but don't trust that
        # blindly here — re-sort defensively (None weeks sort last, matching
        # the indexer's own convention) in case this index came from
        # somewhere else.
        visits.sort(key=lambda v: (v.week is None, v.week))

        if len(visits) < min_visits:
            n_dropped_too_few_visits += 1
            continue

        patients.append(PatientContext(patient_id=patient_id, visits=visits))

    if n_dropped_too_few_visits:
        print(f"[lumiere_loader] dropped {n_dropped_too_few_visits} patient(s) with fewer than "
              f"{min_visits} visits — nothing to track growth against.")

    return patients


def load_patient(index_path: str | Path, patient_id: str) -> PatientContext:
    """Load just one patient by ID — for debugging a single case without
    running the whole cohort."""
    with open(index_path) as f:
        index = json.load(f)

    if patient_id not in index:
        raise KeyError(f"{patient_id} not found in {index_path}. "
                        f"Available: {sorted(index.keys())[:10]}{'...' if len(index) > 10 else ''}")

    record = index[patient_id]
    visits = [
        Visit(
            visit_id=Path(_normalize_path(v["visit_dir"])).name,
            visit_dir=_normalize_path(v["visit_dir"]),
            week=v.get("week"),
            t1=_normalize_path(v.get("t1")),
            t1c=_normalize_path(v.get("t1c")),
            t2=_normalize_path(v.get("t2")),
            flair=_normalize_path(v.get("flair")),
            seg=_normalize_path(v.get("seg")),
        )
        for v in record["visits"]
    ]
    visits.sort(key=lambda v: (v.week is None, v.week))
    return PatientContext(patient_id=patient_id, visits=visits)
