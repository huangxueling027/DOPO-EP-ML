"""Read-only adapters for accepted V6 experiment archives."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest, sha256
import csv
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
BASE = OUT.parent
ROOT = OUT.parents[3]
FROZEN = BASE / "V6_Final_Frozen_Modeling_Data"
TASK_N = dict(zip(("LOI","PHRR","THR","UL94_V0","Tg","TS_MPa","Char_yield","FS_MPa",
                   "Delta_LOI","Delta_PHRR","Delta_THR","Delta_CY"),
                  (599,406,397,580,336,256,196,228,468,289,283,148),strict=True))
FOLDS = tuple(str(i) for i in range(1,6))
CLASS = "UL94_V0"
SPECS = {
    "M02": (FROZEN/"M02_Formal_Run","V6_Final_M02",FROZEN/"V6_Train_Search_Freeze.json"),
    "Targeted": (BASE/"V6_Targeted_Model_Optimization","V6_Targeted","Targeted_Search_Freeze.json"),
    "Historical": (BASE/"V6_Historical_Config_Nested_Optimization","Historical","Search_Freeze.json"),
    "J": (BASE/"V6_Final_Targeted_Refinement","Refinement","Refinement_Freeze.json"),
    "Integrated": (BASE/"V6_Integrated_Model_Optimization","Integrated","Integrated_Search_Freeze.json"),
    "Stability": (BASE/"V6_Numerical_Stability_Correction","Stability","Stability_Search_Freeze.json"),
}
RECEIPT_KEYS = dict(M02="Final_Search_SHA256",Targeted="Freeze_SHA256",Historical="Freeze_SHA256",
                    J="Freeze_SHA256",Integrated="Freeze_SHA256",Stability="Freeze_SHA256")
KNOWN = {"Strict_Preknown","Historical_Conditional"}
PRIMARY = "Primary_Group_B_Final"
SHAPE = re.compile(r"^(Main|Co|Curing)_RDKit_(Kappa[123]|Phi)$")
SOURCE_READ = {}


def rel(p):
    return p.resolve().relative_to(ROOT).as_posix()


@lru_cache(maxsize=None)
def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read_csv(path, **kw):
    return pd.read_csv(path,encoding="utf-8-sig",keep_default_na=False,**kw)


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=24)
def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_cell(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))


def parse(value, default):
    return json.loads(value) if isinstance(value,str) and value else default if value is None or value=="" else value


def clean(frame):
    return frame.rename(columns={c: "Pooled_"+c[4:] if c.startswith("OOF_") and c != "OOF_Rows" else
                                 "Fold_"+c.rsplit("_",1)[-1]+"_"+c[5:].rsplit("_",1)[0]
                                 if c.startswith("Fold_") and c.endswith(("_Mean","_SD")) else c
                                 for c in frame})


def default_id(frame, stage):
    frame = frame.copy()
    for name, default in (("Arm","B0"),("Cohort","Core"),("Protocol","Original"),("Scope","All_Frozen")):
        if name not in frame:
            frame[name] = default
    frame["Stage"] = stage
    return frame


@dataclass
class Stage:
    name: str
    path: Path
    prefix: str
    freeze: Path
    manifest: dict
    selected: pd.DataFrame
    performance: pd.DataFrame
    oof: pd.DataFrame

    def file(self,suffix):
        return self.path/f"{self.prefix}_{suffix}"

    def outer(self,task,fold,cohort="Core"):
        if self.name=="M02":
            return next(p for p in self.path.glob(f"*_{task}/outer_{fold}") if p.parent.name.split("_",1)[1]==task)
        return self.path/"Runs"/(Path(cohort)/task if self.name=="Targeted" else Path(task))/f"outer_{fold}"


def bind(path,expected=None):
    actual = digest(path)
    if expected and actual!=expected:
        raise ValueError(f"Hash differs: {rel(path)}")
    SOURCE_READ[rel(path)] = (path.stat().st_size,actual,"Accepted_Hash_Matched" if expected else "Read_SHA256")
    return actual


def open_stages():
    result = {}
    for name,(path,prefix,freeze) in SPECS.items():
        freeze=path/freeze
        archive=path/f"{prefix}_Artifacts_SHA256.csv"
        bind(archive)
        manifest={r.get("Path",r.get("File")):r["SHA256"] for r in records(archive)}
        receipt=path/f"{prefix}_Run_Receipt.json"
        bind(receipt,manifest[receipt.name])
        info=read_json(receipt)
        assert info["Status"].endswith("READY_FOR_REVIEW")
        bind(freeze,info[RECEIPT_KEYS[name]])
        select="Selections" if name=="Targeted" else "Outer_Selections"
        tables={}
        for kind in (select,"Performance","OOF"):
            file=path/f"{prefix}_{kind}.csv"
            bind(file,manifest[file.name])
            table=read_csv(file,dtype={"Outer_Fold":str})
            if name in {"J","Integrated"} and kind==select:
                table=table.rename(columns={"Protocol":"Selection_Protocol"})
            tables[kind]=default_id(table,name)
        result[name]=Stage(name,path,prefix,freeze,manifest,tables[select],clean(tables["Performance"]),tables["OOF"])
    return result


def identity(row):
    return tuple(row[k] for k in ("Stage","Task","Cohort","Protocol","Arm"))


def arm_id(key):
    return "|".join(key)


def first(row,*names):
    return next((row[name] for name in names if name in row and row[name]!=""),"")


def registered_rosters():
    membership=FROZEN/"V6_Final_Fold_Membership.csv"
    database=FROZEN/"data_v6_final_frozen.csv"
    frozen_manifest=FROZEN/"V6_Final_Artifacts_SHA256.csv"
    known={Path(row["Path"]).name:row["SHA256"] for row in records(frozen_manifest)
           if Path(row["Path"]).parent==FROZEN}
    bind(membership,known[membership.name])
    bind(database,"6277d1ea9883aef8b1c6e9de57878a8cbead1cdbc7480f17052404e3614fc89e")
    db=read_csv(database)
    assert db.shape==(599,66) and db["Record_ID"].is_unique and db["Reference"].nunique()==130
    eligibility=FROZEN/"V6_Final_Task_Eligibility.csv"
    bind(eligibility,known[eligibility.name])
    approved=read_csv(eligibility)
    approved=approved[approved.Formal_Admission=="Yes"]
    assert approved.groupby("Task").size().to_dict()==TASK_N
    labels={(r.Task,r.Record_ID):float(r.Target_Usable) for r in approved.itertuples(index=False)}
    table=read_csv(membership,dtype=str)
    table=table[table.Analysis_Set==PRIMARY]
    splits={(t,o,i,role):g[["Record_ID","Group_B_ID"]].set_index("Record_ID")["Group_B_ID"].to_dict()
            for (t,o,i,role),g in table.groupby(["Task","Outer_Fold","Inner_Fold","Split_Role"],sort=False)}
    outer={}
    for t in TASK_N:
        for o in FOLDS:
            tr,te=(splits[t,o,"",role] for role in ("outer_train","outer_test"))
            assert not set(tr)&set(te) and not set(tr.values())&set(te.values())
            for rid,g in te.items():
                assert (t,rid) not in outer
                outer[t,rid]=(o,g,labels[t,rid])
            seen=set()
            for i in FOLDS:
                a,b=(splits[t,o,i,role] for role in ("inner_train","inner_validation"))
                assert set(a)|set(b)==set(tr) and not set(a)&set(b) and not set(a.values())&set(b.values())
                assert seen.isdisjoint(b)
                seen.update(b)
            assert seen==set(tr)
    assert len(outer)==4186 and len({x[1] for x in outer.values()})==121
    return outer,splits,labels


def all_arm_oof(stages, outer):
    data={}
    for name,s in stages.items():
        for key,frame in s.oof.groupby(["Stage","Task","Cohort","Protocol","Arm"],sort=False):
            task=key[1]
            assert frame.Record_ID.is_unique, key
            f=frame.copy()
            f["Target"]=pd.to_numeric(f.Target)
            f["Prediction"]=pd.to_numeric(f.Prediction)
            actual=list(zip(f.Outer_Fold,f.Group_B_ID,f.Target,strict=True))
            want=[outer.get((task,r)) for r in f.Record_ID]
            matches=all(w is not None and a[:2]==w[:2] and np.isclose(a[2],w[2],atol=1e-9,rtol=1e-11)
                        for a,w in zip(actual,want,strict=True))
            if len(f)==TASK_N[task] and key[2]=="Core" and key[4]!="BaselineReference":
                assert matches and np.isfinite(f.Prediction).all(),key
            data[key]=(f.set_index("Record_ID",drop=False).sort_index(),matches)
    return data


def model_path(source, value):
    if not value:
        return None
    p=Path(value)
    if not p.is_absolute():
        p=(ROOT if p.parts[0]=="revision" else source.path)/p
    resolved=p.resolve()
    if not resolved.is_relative_to(BASE.resolve()):
        raise ValueError("Referenced model outside approved local experiments")
    return resolved


def fold_config(stage, task, cohort, arm, fold, row):
    path=stage.outer(task,fold,cohort)/"checkpoint.json"
    if stage.name=="Stability" and row.get("Action","").startswith("Reus"):
        path=SPECS["Integrated"][0]/"Runs"/task/f"outer_{fold}"/"checkpoint.json"
    return path


def scopes(stage,key,row,frame):
    scope=row["Scope"]
    if key[2]!="Core":
        return key[2]
    if scope=="All_Frozen" and key[4]=="BaselineReference":
        return "Baseline_Only"
    return scope


def predecessor(name):
    return SPECS[name][0]


def components(record):
    value=parse(record.get("Components",""),[])
    if value:
        return value
    return [{"Role":"Primary","Selection":record}]


def feature_list(selection):
    return parse(first(selection,"Features","Selected_Features_JSON"),[])


def classify_inputs(stage,key,rows):
    task,cohort,arm=key[1],key[2],key[4]
    cond=set()
    availability=evidence=residual=fusion=False
    transforms=set()
    for row in rows:
        cols=feature_list(row)
        for c in components(row):
            s=c["Selection"]
            cols=cols+feature_list(s)
            path=s.get("Path","")
            if path in {"C","D","R2"}: cond.add("Measured")
            if path in {"R1","R2","R3","RelativeDelta"}:
                cond.add("Measured")
                residual|=path!="RelativeDelta"
            if s.get("Transform"):
                transforms.add(s["Transform"])
        cond.update(["Measured"] if any(c.startswith(("Historical_Matched_Baseline","J2_Matched_Baseline",
                                  "Verified_Preknown_Baseline","Matched_Baseline","J2_Baseline_Square")) for c in cols) else [])
        availability|=any(("Baseline" in c and "Available" in c) for c in cols)
        evidence|=any(c.startswith("Historical_Baseline_Strict") or c.startswith("Historical_Baseline_Conditional") for c in cols)
        recipe=first(row,"Path")
        fusion|=recipe=="Blend"
        if recipe in {"Reference","Correction","Shrink"}:
            cond.add("Measured")
        if row.get("Fallback_Model_Path"):
            residual|=arm=="J3_Residual" or key[0]=="J"
    if task==CLASS:
        scene="Classification_No_Measured_Baseline"
    else:
        if (stage=="Targeted" and arm=="B") or arm in {"H2","H3","J1_With","J2_Value","J2_Derived",
                                                      "J3_Residual","BaselineReference","Baseline_Reference"}:
            cond.add("Measured")
        if arm=="J3_Residual":
            residual=True
        if arm in {"H2","H3","J1_With"}:
            availability=evidence=True
        if arm=="J2_Availability":
            availability=True
        scene=("Delta_" if task.startswith("Delta_") else "Absolute_")+(
            "StrictPaired_Measured" if cond and cohort=="Paired_Approved_Preknown" else
            "HistoricalPaired_Measured" if cond and cohort!="Core" else
            "MatchedBaseline_With_Unavailable_Fallback" if cond and (residual or fusion or any(first(x,"Path") in
                {"Route","Reference","Correction","Blend","Shrink"} for x in rows)) else
            "Measured_When_Available" if cond else "Availability_Only" if availability else "No_Measured_Baseline")
    return dict(Scenario=scene,Measured_Baseline=bool(cond),Availability_Marker=availability,
                Evidence_Tier_Input=evidence,Residual=residual,Fusion=fusion,
                Target_Transform="|".join(sorted(transforms)) or "native",
                Delta_Baseline_Coupling=bool(cond) and task.startswith("Delta_"))


def archive_json(stage,path):
    path_key=path.relative_to(stage.path).as_posix()
    bind(path,stage.manifest.get(path_key))
    return read_json(path)


def member_digest(data):
    return sha256(json_cell(list(data)).encode()).hexdigest()


def inner_parts(stages,key,fold,select):
    """Return checkpoint profiles by composite role without adapting existing scores."""
    name,task,cohort,protocol,arm=key
    stage=stages[name]
    path=stage.outer(task,fold,cohort)
    if name=="Stability":
        if protocol=="S0_Integrated" or select.get("Action","").startswith("Reus"):
            return inner_parts(stages,("Integrated",task,"Core","Original",arm),fold,select)
    if name=="Targeted" and arm=="B0":
        return inner_parts(stages,("M02",task,"Core","Original","B0"),fold,select)
    if name=="M02":
        ck=archive_json(stage,path/"checkpoint.json")
        return [(stage,path/"checkpoint.json",None,str(ck["Winner"]["Position"]),"Summary_only","Primary")]
    if name=="Targeted":
        cid=str(select["Candidate_ID"])
        if task==CLASS and cid.startswith("B"):
            return [(stages["M02"],stages["M02"].outer(task,fold)/"checkpoint.json",None,
                     str(int(cid[1:])),"Summary_only","Primary")]
        return [(stage,path if cohort=="Core" else path/arm,None,cid,"Targeted","Primary")]
    if name=="Historical" or (name=="J" and arm in {"H1","H3"}):
        if name=="J":
            stage=stages["Historical"]
            path=stage.outer(task,fold)
        bank="With" if arm in {"H2","H3"} else "Without"
        return [(stage,path/bank,None,str(select["Candidate_ID"]),"Results","Primary")]
    ck=archive_json(stage,path/"checkpoint.json")
    if name=="J":
        if arm=="BaselineReference":
            return []
        decision=ck["Decisions"]["J1_Without" if arm=="J4_AP" else arm]
        bank=decision["Bank"]
        candidate=decision["Candidate_ID"]
        if bank in {"J1_Without","J1_With"}:
            registered=next(c for c in read_json(stage.freeze)["Cases"] if c["Task"]==task)
            if candidate in registered["Old_Search"]:
                before=stages["Historical"]
                old_bank=bank.removeprefix("J1_")
                old_path=before.outer(task,fold)/old_bank
                for i in FOLDS:
                    child=archive_json(stage,path/bank/f"inner_{i}.json")
                    parent=old_path/f"inner_{i}.json"
                    bind(parent,child["Previous_SHA256"])
                return [(before,old_path,None,candidate,"Results","Primary")]
            return [(stage,path/bank,None,candidate,"Results","Primary")]
        parts=[(stage,path/"J2",bank,candidate,"Banks","Primary")]
        if bank=="J3_Residual":
            parts[0]=(stage,path/"J2",bank,candidate,"Banks","Residual")
            parts.append((stage,path/"J2","J2_Direct",candidate,"Banks","Fallback"))
        return parts
    control=ck["Protocols"][protocol] if name=="Stability" else ck
    d=control["Decisions"][arm]
    return [(stage,path,protocol if name=="Stability" else None,d[field], "Protocols" if name=="Stability" else "Results",role)
            for field,role in (("Candidate_ID","Primary"),("Residual_ID","Residual"),("Fallback_ID","Fallback"))
            if d.get(field)]


def inner_evidence(stages,key,fold,select,splits,labels,base,legality):
    task=key[1]
    out=[]
    for stage,path,bank,candidate,kind,branch in inner_parts(stages,key,fold,select):
        for i in FOLDS:
            expected_train=splits[task,fold,i,"inner_train"]
            expected_held=splits[task,fold,i,"inner_validation"]
            row=dict(Historical_Arm_ID=arm_id(key),Task=task,Outer_Fold=fold,Inner_Fold=i,Component=branch,
                     Candidate_ID=candidate,Source_Stage=stage.name,Bank=bank or "",Source_Freeze_SHA256=digest(stage.freeze),
                     Stability_Version=key[3],Deployment_Eligibility=legality,Feature_View=select.get("View",""),
                     Configured_K=select.get("Configured_K",""),Component_Configuration_Source=rel(stage.freeze))
            if kind=="Summary_only":
                row.update(Source_Artifact=rel(path),Fit_and_validation="Frozen membership anchored by final M02 receipt",
                           Status="Missing_Vector_Summary_Only",Train_IDs=json_cell(list(expected_train)),
                           Validation_IDs=json_cell(list(expected_held)),Available_Validation_Rows=0)
                out.append(row)
                continue
            file=path/f"inner_{i}.json"
            if not file.is_file():
                row.update(Source_Artifact=rel(file),Status="Missing_Artifact",Available_Validation_Rows=0)
                out.append(row)
                continue
            c=archive_json(stage,file)
            tr,va=c["Training_IDs"],c["Validation_IDs"]
            exact=set(tr)==set(expected_train) and set(va)==set(expected_held)
            assert exact or key[2]!="Core",(key,fold,i)
            entries=c[kind][bank] if bank else c["Results"]
            if candidate not in entries:
                row.update(Source_Artifact=rel(file),Source_Pointer=f"{kind}/{bank or ''}/{candidate}",
                           Status="Missing_Candidate_Vector",Available_Validation_Rows=0,
                           Train_IDs=json_cell(tr),Validation_IDs=json_cell(va))
                out.append(row)
                continue
            e=entries[candidate]
            if e.get("Prediction_Ref"):
                e=entries[e["Prediction_Ref"]]
            ids=e.get("Prediction_IDs",va)
            fit=e.get("Training_Used_IDs",tr)
            values=e.get("Prediction",[])
            if bank=="J3_Residual" and len(values)==len(va):
                mapping=dict(zip(va,values,strict=True))
                fit=e["Train_Known_IDs"]
                ids=e["Test_Known_IDs"]
                values=[mapping[r] for r in ids]
            passed=e.get("Status")=="Success" and len(ids)==len(values) and all(np.isfinite(values))
            if passed:
                assert len(ids)==len(set(ids)) and set(ids)<=set(va) and set(fit)<=set(tr)
                known=set(expected_train)|set(expected_held)
                assert set(ids)|set(fit)<=known or key[2]!="Core"
                if not exact:
                    assert {base[task,r]["Group_B_ID"] for r in tr}.isdisjoint(
                        {base[task,r]["Group_B_ID"] for r in va})
            summary=task==CLASS and kind=="Targeted" and "V6_Loss" in e and not values
            row.update(Source_Artifact=rel(file),Source_Pointer=f"{kind}/{bank or ''}/{candidate}",
                       Fit_and_validation="Exact frozen" if exact else "Paired cohort archive",
                       Status=("Available_Same_Contract" if exact else "Available_Paired_Contract") if passed
                              else "Missing_Vector_Summary_Only" if summary else "Missing_Actual_Inner_Vector",
                       Train_IDs=json_cell(fit),Validation_IDs=json_cell(ids),
                       Available_Validation_Rows=len(values) if passed else 0,
                       Archived_Inner_Features=json_cell(e.get("Features",[])),
                       Archived_Feature_Contract_SHA256=first(e,"Central_Array_SHA256","Array_SHA256","Column_Contract_SHA256",
                                                                                            "Planned_Input_SHA256"),
                       Archived_Inner_Effective_K=e.get("Effective_K",""),
                       Target_State=json_cell(e.get("Target_State",{})),
                       Score_Kind=e.get("Score_Kind",""),
                       Preprocessing_Contract=e.get("Stability_Mode",key[3]),
                       Baseline_Contract=base.get((task,ids[0]),{}).get("Source_Contract","") if ids else "",
                       Validation_Vector=json_cell({rid:[base[task,rid]["Group_B_ID"],labels[task,rid],pred]
                                                    for rid,pred in zip(ids,values,strict=True)}) if passed else "")
            out.append(row)
    return out
