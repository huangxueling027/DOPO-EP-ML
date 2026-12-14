"""Shared paths, restricted input receipts and reproducible output utilities."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
FROZEN = RESULTS / "V6_Final_Frozen_Modeling_Data"
FINAL = RESULTS / "V6_Final_Research_Model_Reliability_and_Interpretation"
M09 = RESULTS / "V6_Final_Research_Model_Consolidation_and_M09_Design_Screening"
M10 = RESULTS / "V6_M10_Synthesis_Feasibility_and_Final_Scientific_Release"
M05 = RESULTS / "V6_M04_M08_Final_Scientific_Validation" / "M05_Model_Reliability"
TASKS = ("LOI", "PHRR", "THR", "Tg", "TS_MPa")
SCREEN = "TPD_E51_DDM_4_1_3wt_Additive_NoMeasuredBase"
ROUTES = dict(LOI="Direct", PHRR="Full_Fallback", THR="Full_Fallback", Tg="Direct", TS_MPa="Full_Fallback")
UNITS = dict(LOI="vol %", PHRR="kW/m²", THR="MJ/m²", Tg="°C", TS_MPa="MPa")
RECEIPTS = {}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def read(path, **kwargs):
    return pd.read_csv(path, encoding="utf-8-sig", **kwargs)


def index(path):
    data = read(path, dtype=str)
    assert data.Path.is_unique, path
    return dict(zip(data.Path, data.SHA256))


def use(path, expected=None):
    path = Path(path)
    assert path.absolute().is_relative_to(ROOT) and path.resolve().is_relative_to(ROOT), path
    assert path.is_file(), path
    digest = sha(path)
    if expected:
        assert digest == expected, path
    RECEIPTS[rel(path)] = dict(Path=rel(path), Bytes=path.stat().st_size, SHA256=digest)
    return path


def table(path, **kwargs):
    return read(use(path), **kwargs)


def dump(name, data):
    path = HERE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def save(name, data):
    path = HERE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(data).to_csv(tmp,index=False,encoding="utf-8-sig")
    tmp.replace(path)
    return path


def checkpoint(stage, names, **notes):
    files = {str(name): sha(HERE / name) for name in names}
    dump(f"M11{stage}_Checkpoint.json", dict(Stage=f"M11-{stage}", Files_SHA256=files, **notes))


def receipt(stage):
    return save(f"M11{stage}_Consumed_Inputs_SHA256.csv", sorted(RECEIPTS.values(), key=lambda row: row["Path"]))


def identity_hash(keys):
    return hashlib.sha256("\n".join(sorted(set(map(str, keys)))).encode()).hexdigest()


def metric(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    err = p - y
    variance = ((y-y.mean())**2).sum()
    return dict(R2=1-(err**2).sum()/variance if len(y)>1 and variance>0 else np.nan,
                MAE=np.abs(err).mean(), RMSE=np.sqrt((err**2).mean()), Bias=err.mean())
