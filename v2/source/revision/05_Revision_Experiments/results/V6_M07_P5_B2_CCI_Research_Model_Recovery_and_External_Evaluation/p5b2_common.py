"""P5-B2 paths, receipt I/O and stage-local model accounting limits."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
B1 = RESULTS / 'V6_M07_P5_B1_Research_Model_Recovery_and_External_Evaluation'
CCI = RESULTS / 'V6_Champion_Component_Integration'
sys.path.insert(0,str(B1))
from p5b1_common import P5A, P1, P4, FROZEN, HC04, MI, checked, dump, load, read, sha, store

FOCUSED = RESULTS / 'V6_PHRR_THR_TS_Focused_Optimization'
CAPS = {'PHRR':(13,58),'THR':(33,133),'TS_MPa':(33,132)}
SIZES = {'PHRR':(406,108),'THR':(397,106),'TS_MPa':(256,60)}
FREEZE = HERE / 'P530_CCI_Training_Freeze.json'
MANIFEST = HERE / 'P534_CCI_Deployment_Manifest.json'
RUN = HERE / 'CCI_Runs'


def rel(path):
    return path.relative_to(ROOT).as_posix()


def csv(name, rows, columns=None):
    import pandas as pd
    path = HERE / name
    stage = path.with_suffix(path.suffix+'.tmp')
    pd.DataFrame(rows,columns=columns).to_csv(stage,index=False,encoding='utf-8-sig')
    stage.replace(path)


def check_all(pins):
    for path,digest in pins.items():
        checked(ROOT/path,digest)
