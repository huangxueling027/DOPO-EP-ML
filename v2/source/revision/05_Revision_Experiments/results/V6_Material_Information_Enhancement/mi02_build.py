"""Build prospective MI02 inputs and coverage from existing local structured evidence."""
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
import json
import math
import re

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
V6 = HERE.parent
FROZEN = V6 / "V6_Final_Frozen_Modeling_Data"
PRE = ROOT / "revision/03_Revision_Tracker/V6_Prelaunch_Approval_Draft"
RECIPES = V6 / "AP13_M03_EF/Formulation_Evidence_Registry.csv"
DOMAINS = V6 / "V6_Final_User_Approved_Data/Domain_Material_Feature_Contract.csv"
SCHEDULES = PRE / "M03_Shared_Baseline_Validated.csv"
UNIFIED = PRE / "M03_Unified_Literature_Evidence.csv"
BASELINES = V6 / "V6_Historical_Config_Nested_Optimization/Historical_Baseline_Eligibility.csv"
TASKS = {"LOI":599, "PHRR":406, "THR":397, "UL94_V0":580, "Tg":336, "TS_MPa":256,
         "FS_MPa":228, "Char_yield":196, "Delta_LOI":468, "Delta_PHRR":289,
         "Delta_THR":283, "Delta_CY":148}
MECH = ("Tg", "TS_MPa", "FS_MPa")
CONE = ("PHRR", "THR", "Delta_PHRR", "Delta_THR")
THERMAL = ("Char_yield", "Delta_CY")
SEVEN = CONE + MECH
ELEMENTS = tuple(f"FR_Theoretical_{x}_wtPct" for x in ("P", "N", "S", "B", "Si"))
READ = {}
MISSING = {"", "unknown", "not reported", "none", "n/a", "not applicable"}
PROSPECTIVE = "Candidate design if same preparation or test settings are specified."
CODEBOOK = {"DGEBA":"DGEBA", "DGEBA E-44":"DGEBA", "DGEBA E-51":"DGEBA",
            "TGDDM":"TGDDM", "TEBA":"DOPO_Derived_Epoxy"}


def sha(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read(path, **kw):
    READ[relative(path)] = sha(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", **kw)


def write(name, rows):
    output = HERE / f"{name}.csv"
    data = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    data.to_csv(output, index=False, encoding="utf-8-sig", lineterminator="\n")
    assert len(pd.read_csv(output, dtype=str, keep_default_na=False, encoding="utf-8-sig")) == len(data)


def value(raw):
    if raw is None or str(raw).strip().lower() in MISSING:
        return None
    if isinstance(raw,(list,dict)):
        return json.dumps(raw,ensure_ascii=False)
    return str(raw).strip()


def number(raw):
    try:
        numeric = float(raw)
    except (TypeError,ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def norm_doi(doi):
    clean=doi.strip().lower()
    observed=re.search(r"10\.\d{4,9}/[^?#\s]+",clean)
    return observed.group() if observed else clean


def observed_recipe(components):
    if not components or any(c.get("Role") not in {"Resin","Curing","FR","Accelerator"} for c in components):
        return None
    units = {c.get("Unit") for c in components}
    masses = [number(c.get("Mass")) for c in components]
    if len(units) != 1 or not units <= {"g","wt%"} or any(x is None or x < 0 for x in masses):
        return None
    if units == {"wt%"} and abs(sum(masses)-100.) > .5:
        return None
    parts = defaultdict(float)
    for c,x in zip(components,masses,strict=True):
        parts[c["Role"]] += x
    if min(parts["Resin"],parts["Curing"]) <= 0:
        return None
    return parts


def stage_program(text):
    program = []
    for stage in text.split(";"):
        matches = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*C\s*/\s*(\d+(?:\.\d+)?)\s*h\s*",stage)
        if not matches:
            return None
        temp,hours=(float(x) for x in matches.groups())
        if min(temp,hours) <= 0:
            return None
        program.append((temp,hours))
    return program or None


def main():
    database = read(FROZEN/"data_v6_final_frozen.csv")
    assert database.shape==(599,66) and database.Record_ID.is_unique and database.Reference.nunique()==130
    assert READ[relative(FROZEN/"data_v6_final_frozen.csv")]=="6277d1ea9883aef8b1c6e9de57878a8cbead1cdbc7480f17052404e3614fc89e"
    identity={r.Record_ID:norm_doi(r.Reference) for r in database.itertuples(index=False)}
    membership=read(FROZEN/"Group_B_Final_Membership.csv")
    group=membership.set_index("Record_ID").Group_B_ID.to_dict()
    assert set(group)==set(identity) and len(set(group.values()))==121
    eligibility=read(FROZEN/"V6_Final_Task_Eligibility.csv",usecols=[
        "Task","Record_ID","Formal_Admission","Group_B_ID","Conditions_JSON","Method_Label","Role","DOI","Evidence",
        "Pred_B_Eligible","Pred_B_Baseline_Record_ID"])
    eligible=eligibility[eligibility.Formal_Admission=="Yes"].copy()
    assert len(eligible)==4186 and eligible.groupby("Task").size().to_dict()==TASKS
    assert eligible.Record_ID.map(group).equals(eligible.Group_B_ID)
    admitted=eligible.set_index(["Task","Record_ID"],verify_integrity=True)
    formal_paths={r:tuple(dict.fromkeys(g.Task)) for r,g in eligible.groupby("Record_ID")}

    features=read(FROZEN/"V6_Final_Task_Feature_Values.csv")
    features=features[features.Formal_Admission=="Yes"].set_index(["Task","Record_ID"],verify_integrity=True)
    assert set(features.index)==set(admitted.index)
    archive=read(BASELINES,usecols=["Task","Record_ID","Group_B_ID","Baseline_Value","Evidence_Stratum","Role",
                                    "Baseline_Eligibility_Reason","Baseline_Record_ID",
                                    "Prior_Frozen_Pred_B","Prior_Protocol_Differences","Unresolved_Protocol_Fields"])
    alt=archive.set_index(["Task","Record_ID"],verify_integrity=True)
    assert set(alt.index)==set(admitted.index)
    assert not len(archive[(archive.Role=="Neat")&archive.Baseline_Value.ne("")])

    recipes=read(RECIPES)
    domains=read(DOMAINS)
    schedules=read(SCHEDULES)
    literature=read(UNIFIED)
    material=defaultdict(list)
    candidates=defaultdict(list)

    def note(rid,field,raw,unit,status,origin,evidence="",locator="",certainty="",limit="",asset="",asset_sha=""):
        if rid not in identity:
            raise ValueError(f"Unrecognized evidence record {rid}")
        raw=value(raw)
        material[rid,field].append(dict(Record_ID=rid,Group_B_ID=group[rid],DOI=identity[rid],
            Task_Coverage="|".join(formal_paths.get(rid,())),Field=field,Value=raw,Unit=unit,Status=status,
            Source_File=relative(origin),Source_Evidence_ID=evidence,Source_Locator=locator,
            Structure_Confidence=certainty,Deployment_Limit=limit,Source_Asset=asset,Source_Asset_SHA256=asset_sha))

    for r in recipes.itertuples(index=False):
        rid=r.Record_ID
        if norm_doi(r.DOI)!=identity[rid]:
            raise ValueError(f"Recipe DOI mismatch for {rid}")
        c=json.loads(r.Components_JSON or "[]")
        suitable=(r.State in {"Usable","Existing_Verified"} and r.Grade=="E1")
        src=(RECIPES,r.Evidence_ID,r.Locator)
        limits=("Reported label only; no inferred identity, grade structure or source-dependent model encoding.")
        for comp in c:
            role=comp.get("Role","")
            if role=="Resin":
                name=comp["Name"]
                note(rid,"Resin_Name",name,"","A_Evidence" if suitable else "B_Partial_Evidence",*src,
                     "Named role, no molecular representation",limits,r.Asset_Path,r.Asset_SHA256)
                grade=re.search(r"\bE-\d+\b",name)
                if grade:
                    note(rid,"Resin_Grade",grade.group(),"","B_Audit_Only",*src,"Reported named grade",limits,
                         r.Asset_Path,r.Asset_SHA256)
                if suitable and name in CODEBOOK:
                    candidates[rid,"MI_Matrix_Resin_Class"].append((CODEBOOK[name],r.Evidence_ID))
                    note(rid,"Resin_Chemical_Class",CODEBOOK[name],"","A_Evidence",*src,
                         "Explicit role and a controlled class code, not a structure",limits,r.Asset_Path,r.Asset_SHA256)
            elif role in {"Curing","Accelerator"}:
                field="Curing_Agent_Identity" if role=="Curing" else "Cure_Accelerator_Identity"
                note(rid,field,comp.get("Name"),"","A_Evidence" if suitable else "B_Partial_Evidence",
                     *src,"Reported actual role; no new descriptor or mixing identity",limits,r.Asset_Path,r.Asset_SHA256)
        if c:
            note(rid,"Recipe_Composition",json.dumps(c,ensure_ascii=False),"as reported","A_Evidence" if suitable else
                 "B_Partial_Evidence",*src,"Role attribution retained",f"{r.Route}|{r.Denominator}|{r.Full_Recipe}; recipe evidence only",
                 r.Asset_Path,r.Asset_SHA256)
        parts=observed_recipe(c) if suitable and r.Full_Recipe=="Yes" and r.Denominator=="Full_Nonvolatile" else None
        if parts:
            ratio=100*parts["Curing"]/parts["Resin"]
            candidates[rid,"MI_Curing_Mass_Per_100_Resin"].append((ratio,r.Evidence_ID))
            note(rid,"Curing_Mass_Per_100_Resin",ratio,"mass parts/100 mass parts","A_Evidence",*src,
                 "", "A physical mix ratio; never interpret as the epoxy/active-H equivalent ratio.",
                 r.Asset_Path,r.Asset_SHA256)

    for r in domains.itertuples(index=False):
        rid=r.Record_ID
        locator=r.Evidence
        name=r.Matrix_Precursor
        note(rid,"Resin_Name",name,"","A_Evidence",DOMAINS,"Domain_Material_Feature_Contract",locator,
             "Actual matrix name in approved material-domain identity")
        if name in CODEBOOK:
            candidates[rid,"MI_Matrix_Resin_Class"].append((CODEBOOK[name],"Domain_Material_Feature_Contract"))
            note(rid,"Resin_Chemical_Class",CODEBOOK[name],"","A_Evidence",DOMAINS,
                 "Domain_Material_Feature_Contract",locator,"Actual matrix class with explicit provenance")
        if r.Material_Domain=="Reactive_DOPO_Derived_Whole_Resin_Replacement":
            note(rid,"Resin_SMILES",r.Active_Material_SMILES,"","B_Single_Identity_Evidence",DOMAINS,
                 "Domain_Material_Feature_Contract",locator,"Actual whole-replacement monomer already represented by active role",
                 "No extrapolation to other records, polymer repeats, or resin grades.")

    for r in literature.itertuples(index=False):
        if r.Evidence_ID=="M03-LIT-A001":
            for fld,raw,u in [("Resin_EEW","297–307","g/eq"),("Curing_Active_H_Equivalent_Weight","~49.567","g/eq"),
                              ("Epoxy_to_Active_H_Equivalent_Ratio","1:1","equivalent ratio")]:
                note(r.Record_ID,fld,raw,u,"B_Single_Identity_Evidence",UNIFIED,r.Evidence_ID,r.Evidence_Locator,
                     "Explicit archive passage",r.Evidence_or_Calculation)
        if r.Evidence_ID=="M03-LIT-B052":
            for rid in r.Record_ID.split(";"):
                assert identity[rid]==norm_doi(r.DOI)
                candidates[rid,"MI_Matrix_Resin_Class"].append(("TGDDM",r.Evidence_ID))
                for fld in ("Resin_Name","Resin_Chemical_Class"):
                    note(rid,fld,"TGDDM","","A_Evidence",UNIFIED,r.Evidence_ID,r.Evidence_Locator,
                         "Source names actual resin for control and all three formulations; structure not inferred.")

    # Interpret only exact per-record programs explicitly confirmed for the named arm, or scoped to the
    # source's own control. Shared-series membership says nothing about another row's exact schedule.
    common_verified={"LIT_BASE_0524"}  # M03-LIT-B008 explicitly assigns method to control and exactly three fillers.
    for r in schedules.itertuples(index=False):
        rid=r.Record_ID
        if norm_doi(r.DOI)!=identity[rid]:
            raise ValueError(f"Process schedule DOI mismatch for {rid}")
        full=stage_program(r.Reported_Curing_Program)
        same_control=(r.Role=="Neat_EP" and r.Record_ID==r.Baseline_Record_ID)
        verified=(r.Identity_DOI_Role_Check=="Match" and
                  (same_control or r.Evidence_Series_ID in common_verified or
                   (r.Evidence_Series_ID=="LIT_BASE_0204" and rid=="DOPO_EP_0203")))
        mx={number(features.loc[(t,rid),"Cure_Temp_C"]) for t in formal_paths[rid]}-{None}
        accepted=verified and full is not None and mx=={max(temp for temp,_ in full)}
        src=(SCHEDULES,r.Related_Evidence_ID,r.Evidence_Locator)
        note(rid,"Cure_Program",r.Reported_Curing_Program,"reported","A_Evidence" if accepted else "B_Partial_Evidence",
             *src,"", "Same source sample and consistent maximum required; no inferred transfer to other members. "+r.Limitations)
        if accepted:
            for fld,raw,u in [("Cure_Stage_Count",len(full),"stages"),("Cure_Isothermal_Dwell_h",sum(h for _,h in full),"h")]:
                candidates[rid,"MI_"+fld].append((raw,r.Related_Evidence_ID))
                note(rid,fld,raw,u,"A_Evidence",*src,"", "Only explicitly listed isothermal stages; excludes unstated ramps.")

    epoxy_fields=("Resin_Name","Resin_Grade","Resin_Chemical_Class","Resin_SMILES","Resin_EEW",
        "Resin_Epoxy_Functionality","Resin_Mixture_Composition","Recipe_Composition",
        "Curing_Agent_Identity","Cure_Accelerator_Identity","Curing_Mass_Per_100_Resin",
        "Curing_Active_H_Equivalent_Weight","Epoxy_to_Active_H_Equivalent_Ratio","Cure_Program",
        "Cure_Stage_Count","Cure_Isothermal_Dwell_h","Cure_Max_Temperature_Approved_C")
    for rid in identity:
        # Keep official maximum separate from the new complete schedule attestation.
        mx={number(features.loc[(t,rid),"Cure_Temp_C"]) for t in formal_paths[rid]}-{None}
        if len(mx)==1:
            note(rid,"Cure_Max_Temperature_Approved_C",next(iter(mx)),"°C","A_Already_Used_Input",
                 FROZEN/"V6_Final_Task_Feature_Values.csv","Cure_Temp_C","Record_ID + matching admitted task")
        for fld in epoxy_fields:
            if not material[rid,fld]:
                note(rid,fld,None,"","C_Not_Recovered",RECIPES,limit="No qualifying sample-specific structured evidence located in MI02 scope.")
    write("MI02_Epoxy_Matrix_Information_Registry",[r for group_rows in material.values() for r in group_rows])

    def one(rid,field):
        options=candidates.get((rid,field),[])
        values={raw for raw,_ in options}
        return next(iter(values)) if len(values)==1 else None

    coverage_raw=defaultdict(set)
    traces=[]
    feature_rows=[]
    detailed=[]
    for (t,rid), qualifiers in admitted.iterrows():
        raw=features.loc[(t,rid)]
        cond=json.loads(qualifiers.Conditions_JSON or "{}")
        row=dict(Task=t,Record_ID=rid,Group_B_ID=group[rid])
        details={}

        def field(name,x,unit,source,stage,detail="",role=""):
            details[name] = (x,unit,source,stage,detail,role)

        def new(name,x,deps,is_raw):
            row[name]=x
            coverage_raw[t,name].update([rid] if is_raw else [])
            if x is not None:
                traces.append(dict(Task=t,Record_ID=rid,Group_B_ID=group[rid],Feature=name,Value=x,
                                   Evidence_IDs="|".join(sorted({e for _,e in candidates.get((rid,name),[])})),
                                   Source_Operands=json.dumps(deps,ensure_ascii=False)))

        # Keep model-ready inputs and metadata/unsupported source readings unmistakably separate.
        field("Cure_Max_Temperature",number(raw.Cure_Temp_C),"°C","Frozen Task Feature Values","Already_Formal_Input",
              "Maximum only. No time or multistep program inference.")
        field("Actual_Additive_Loading",number(raw.Loading_wtPct),"wt%","Frozen Task Feature Values",
              "Not_Applicable" if raw.Additive_Loading_Not_Applicable=="1" else "Already_Formal_Input",
              "Resin replacement mass fraction remains separate.")
        field("Reactive_Resin_Replacement_Mass_Fraction",number(raw.Reactive_Resin_Mass_Fraction_wtPct),"wt%",
              "Frozen Task Feature Values","Already_Formal_Input")
        field("Dual_FR_Present",None if raw.Dual_FR_Presence_Unknown=="1" else number(raw.Dual_FR_Present),"boolean",
              "Frozen Task Feature Values","Already_Formal_Input","State requires two actual positive ingredient roles.")
        if t in CONE+THERMAL+MECH:
            mods=[m for m in ("additive","reactive","co_curing","secondary_crosslink") if raw["Preparation_"+m]=="1"]
            field("Preparation_Role", "|".join(mods) if mods else None,"class","Frozen Task Feature Values",
                  "Not_Applicable" if raw.Preparation_Not_Applicable=="1" else "Already_Formal_Input",
                  "Neat rows keep preparation masked.")
            for col in ELEMENTS:
                field(col,number(raw[col]),"wt%","Frozen Task Feature Values","Already_Formal_Input","Theoretical FR contribution, never posterior measured elemental value.")
            for elem in ("N","S","B","Si"):
                for basis in ("Mass","Atomic"):
                    col=f"FR_Theoretical_{elem}_over_P_{basis}"
                    field(col,number(raw[col]),"dimensionless","Frozen Task Feature Values","Already_Formal_Input","Only qualified denominator; true zero remains zero.")
            numeric=[number(raw[x]) for x in ELEMENTS]
            known=raw.FR_Element_Profile_Unknown=="0" and all(x is not None and x>=0 for x in numeric)
            if t in CONE+THERMAL:
                new("MI_Theory_FR_P_N_S_B_Si_Total",sum(numeric) if known else None,
                    dict(zip(ELEMENTS,numeric,strict=True)),any(x is not None for x in numeric))
        if t in CONE:
            flux,thick=number(raw.Heat_Flux_kW_m2),number(raw.Thickness_mm)
            field("Cone_Heat_Flux",flux,"kW/m²","Frozen Task Feature Values","Already_Formal_Input")
            field("Cone_Specimen_Thickness",thick,"mm","Frozen Task Feature Values","Already_Formal_Input")
            if flux is None:
                field("Cone_Historical_Heat_Flux",number(cond.get("flux_kW_m2")),"kW/m²",
                      "Frozen Eligibility Conditions_JSON","B_Partial_Evidence","History only where frozen input is unavailable; no backfill.")
            if thick is None:
                field("Cone_Historical_Thickness",number(cond.get("historical_unconfirmed_thickness_mm",cond.get("thickness_mm"))),"mm",
                      "Frozen Eligibility Conditions_JSON","B_Partial_Evidence","Unconfirmed historical scale or specimen assignment; no backfill.")
            new("MI_Cone_Flux_Per_Thickness",flux/thick if flux and thick and flux>0 and thick>0 else None,
                dict(Heat_Flux_kW_m2=flux,Thickness_mm=thick),
                (flux is not None or number(cond.get("flux_kW_m2")) is not None) and
                (thick is not None or number(cond.get("historical_unconfirmed_thickness_mm",cond.get("thickness_mm"))) is not None))
            if t in {"THR","Delta_THR"}:
                field("THR_Integration_End",number(cond.get("THR_end_s")),"s","Frozen Eligibility Conditions_JSON",
                      "B_Partial_Evidence","Explicit endpoint duration only. Generic interval is not assumed to be integration window.")
        if t in MECH:
            for new_name in MATRIX_FEATURES:
                x=one(rid,new_name)
                new(new_name,x,{"source":"MI02_Epoxy_Matrix_Information_Registry.csv"},bool(candidates.get((rid,new_name))))
            field("Test_Standard",cond.get("standard"),"standard","Frozen Eligibility Conditions_JSON","B_Identity_Proxy_Control",
                  "Exact code audit-only; independent coverage and prospective availability before model use.",t)
            field("Specimen_Dimensions_or_Description",cond.get("specimen_dimensions_mm",cond.get("specimen")),"as recorded",
                  "Frozen Eligibility Conditions_JSON","B_Partial_Evidence",
                  "Axes and geometry are not inferred from free text; never copy tensile to bending.",t)
            field("Test_Temperature",cond.get("test_temperature"),"as recorded","Frozen Eligibility Conditions_JSON",
                  "B_Partial_Evidence","Do not numerically convert 'room temperature'.",t)
            if t=="Tg":
                for k,col,unit in [("DMA_Test_Frequency","DMA_Frequency_Hz","Hz"),("DMA_Heating_Ramp","DMA_Heating_C_min","°C/min")]:
                    field(k,number(raw[col]),unit,"Frozen Task Feature Values","Already_Formal_Input","DMA only.",t)
                field("DMA_Fixture_Mode",cond.get("mode"),"class","Frozen Eligibility Conditions_JSON","Already_Formal_Input","DMA only.",t)
                field("DMA_Tg_Criterion",cond.get("criterion"),"as reported","Frozen Eligibility Conditions_JSON","B_Partial_Evidence","Keep method comparability visible; no target-derived values.",t)
            else:
                col="TS_Loading_Rate_mm_min" if t=="TS_MPa" else "FS_Loading_Rate_mm_min"
                field(col,number(raw[col]),"mm/min","Frozen Task Feature Values","Already_Formal_Input",
                      "Keep tensile and flexural velocities physically distinct.",t)
                code=value(cond.get("standard"))
                family=None
                for prefix in ("ASTM","ISO","GB/T"):
                    if code and re.match(re.escape(prefix)+r"\s",code):
                        family=prefix
                        break
                new("MI_Mechanical_Standard_Family",family,dict(standard=code,task=t),code is not None)
        if t in THERMAL:
            field("TGA_Atmosphere",cond.get("atmosphere"),"class","Frozen Eligibility Conditions_JSON",
                  "Already_Formal_Input","Unknown remains unknown; common group and TGA setup also matter.",t)
            field("TGA_Heating_Ramp",number(raw.TGA_Heating_C_min),"°C/min","Frozen Task Feature Values","Already_Formal_Input",
                  "Never infer from reported endpoint temperature.",t)
            field("TGA_End_Temperature",number(cond.get("temperature_C")),"°C","Frozen Eligibility Conditions_JSON",
                  "Endpoint_Definition_Only","700 °C is task framing, not an independently varying predictor.",t)
            field("TGA_Program_Start_Temperature",number(cond.get("start_temperature_C")),"°C",
                  "Frozen Eligibility Conditions_JSON","B_Partial_Evidence","No ambient assumption.",t)
        if t in CONE+THERMAL+MECH+("LOI","Delta_LOI"):
            base=alt.loc[(t,rid)]
            b=number(base.Baseline_Value)
            assert b is None or (base.Evidence_Stratum in {"Strict_Preknown","Historical_Conditional"} and base.Role!="Neat")
            field("Matched_Measured_Baseline",b,"task units","Historical_Baseline_Eligibility.csv",
                  "Conditional_Contract_Reuse_Only",
                  f"{base.Evidence_Stratum}|{base.Baseline_Eligibility_Reason}|comparison Record_ID {base.Baseline_Record_ID}|"
                  f"controlled differences {base.Prior_Protocol_Differences}|unresolved {base.Unresolved_Protocol_Fields};"
                  " no target/Delta inference or cross-endpoint substitution.",t)
        for key,(x,u,src,status,msg,role) in details.items():
            x=value(x)
            if x is not None:
                coverage_raw[t,key].add(rid)
            detailed.append(dict(Task=t,Record_ID=rid,Group_B_ID=group[rid],DOI=identity[rid],Role=qualifiers.Role,
                Field=key,Value=x,Unit=u,Status=status if x is not None or status=="Not_Applicable" else "Missing_Evidence",
                Source=src,Source_Location=f"Task={t}; Record_ID={rid}",Endpoint_Role=role,Interpretation=msg))
        feature_rows.append(row)
    layer=pd.DataFrame(feature_rows).sort_values(["Task","Record_ID"])
    assert len(layer)==4186 and not layer.duplicated(["Task","Record_ID"]).any()
    assert set(layer.columns)-{"Task","Record_ID","Group_B_ID"}==set(A_FEATURES)
    write("MI02_Derived_Material_Features",layer)
    write("MI02_Derived_Feature_Lineage",traces)
    write("MI02_Formulation_Test_Condition_Registry",detailed)
    coverage(layer,group,coverage_raw,material,detailed)
    provenance()
    write("MI02_Feature_Source_Integrity",[dict(Path=k,SHA256=v) for k,v in sorted(READ.items())])


MATRIX_FEATURES=("MI_Matrix_Resin_Class","MI_Curing_Mass_Per_100_Resin","MI_Cure_Stage_Count","MI_Cure_Isothermal_Dwell_h")
MATRIX_RAW_FIELDS={
    "MI_Matrix_Resin_Class":"Resin_Name",
    "MI_Curing_Mass_Per_100_Resin":"Recipe_Composition",
    "MI_Cure_Stage_Count":"Cure_Program",
    "MI_Cure_Isothermal_Dwell_h":"Cure_Program",
}
A_FEATURES={
    "MI_Matrix_Resin_Class":(MECH,"class","Exact controlled coarsening of the actual named Resin role to DGEBA, TGDDM or DOPO-derived epoxy",
                           "AP13 Formulation_Evidence_Registry; Domain_Material_Feature_Contract; M03-LIT-B052, source locator and hashes in registry",
                           "Train-only categorical vocabulary; held unseen maps to unknown. Restrict source-proxy use via Group-B and leave-source sensitivity."),
    "MI_Curing_Mass_Per_100_Resin":(MECH,"mass parts/100 mass parts",
                           "100 × actual role-qualified curing mass / actual resin mass; E1 complete documented recipe, one consistent unit",
                           "AP13 Formulation_Evidence_Registry, explicit component roles, masses and source identity",
                           "Preserve missing and positive denominator. Ratio is not equivalent stoichiometry; train-support guard."),
    "MI_Cure_Stage_Count":(MECH,"stages","Count valid explicit isothermal holds in the qualified sample's documented program",
                           "M03_Shared_Baseline_Validated; explicit source rows and maximum consistency, see linked registry",
                           "No transfer by DOI or shared control alone. Exclude uncertain/prose-only schedules."),
    "MI_Cure_Isothermal_Dwell_h":(MECH,"h","Sum reported isothermal hold times, excluding any unstated ramps",
                           "M03_Shared_Baseline_Validated; explicit source rows and maximum consistency, see linked registry",
                           "Positive finite durations only. Train-support guard; avoid separate fits for unsupported process regimes."),
    "MI_Cone_Flux_Per_Thickness":(CONE,"kW/(m²·mm)",
                           "Observed incident nominal heat flux / observed positive specimen thickness for same target experiment",
                           "V6_Final_Task_Feature_Values, endpoint-scoped Heat_Flux_kW_m2 and Thickness_mm",
                           "Nominal geometric condition proxy, not internal heat transport or absorbed power density. Missing if either operand absent; train-support guard."),
    "MI_Theory_FR_P_N_S_B_Si_Total":(CONE+THERMAL,"wt%",
                           "Sum theoretical P, N, S, B, Si contributions from actual frozen FR component roles, complete profile only",
                           "V6_Final_Task_Feature_Values theoretical wtPct fields, FR_Element_Profile_Unknown",
                           "Distinct from post-experiment bulk measurements. True zero on known Neat preserved; separate elemental interactions from J2 powers. Train-support guard."),
    "MI_Mechanical_Standard_Family":(("TS_MPa","FS_MPa"),"class",
                           "Collapse explicitly documented endpoint-specific test code to one of ASTM, ISO, GB/T",
                           "V6_Final_Task_Eligibility Conditions_JSON.standard, within task only",
                           "Full standard is audit metadata. Train-fold categorical encoding, leave-source sensitivity and support checks. No inference of specimen axes."),
}


HELD=[
        ("Resin_Grade", "B", MECH, "Exact grade labels are audit-only; independent chemical class evidence and group support required."),
        ("Resin_SMILES", "B", MECH, "TEBA single actual resin structure archived. Grade, generic EP, commercial mixture, and approximate polymer identity never imply a unique full graph."),
        ("Resin_EEW", "B", MECH, "Only source-specific apparent EEW range for TEBA recovered; require independent certificates or source ranges and mass-weighted mixture logic."),
        ("Curing_Active_H_Equivalent_Weight", "B", MECH, "TEBA/DDM single evidence path; cannot infer from a commercial curing agent name."),
        ("Epoxy_to_Active_H_Equivalent_Ratio", "B", MECH, "Only source-specific TEBA ratio; complete reactive roles and equivalent weights required, not the mass ratio."),
        ("Resin_Epoxy_Functionality", "C", MECH, "No usable exact functionality coverage found in reviewed structured sources. No conversion from assumed commercial grade."),
        ("Resin_Mixture_Composition", "C", MECH, "No reliable broad resin blend coverage; keep control recipe distinct from architecture and ingredient source labels."),
        ("Cure_Program_Unresolved", "B", MECH, "Shared-control source data retained without automatic assignment to other members or to named process exceptions."),
        ("THR_Integration_End","B",("THR","Delta_THR"),"Do not infer from a generic exposure interval. Insufficient explicit rows/groups."),
        ("Mechanical_Test_Geometry_and_Temperature","B",MECH,"Dimensions and room temperature may have partial textual evidence. Preserve frozen method, avoid assigning unconfirmed axes or numeric temperatures."),
        ("TGA_Linear_Program_Duration","B",THERMAL,"Only when explicitly linear ramp, start and end are all known. Preserve endpoint 700 C; no assumed starting ambient value."),
        ("Independent_Baseline_Behavior","B",CONE+THERMAL+MECH,"Inherited conditional only, provenance strata not upgraded. No Neat own-target, Delta backsolve or cross-endpoint input."),
        ("Cross_Endpoint_Measured_Performance","C",MECH,"Post-experiment use is blocked to prevent deployment-time target proxies."),
        ("Database_Source_or_Record_Identifier","C",tuple(TASKS),"Blocked as predictors, provenance and membership only."),
]


def provenance():
    rows=[]
    for name,(tasks,unit,formula,source,rules) in A_FEATURES.items():
        rows.append(dict(Feature=name,Class="A",Scope="|".join(tasks),Unit=unit,Definition=formula,
                         Source=source,Available_At_Prediction=PROSPECTIVE,Risk_And_Numerical_Guard=rules,
                         Layer="MI02_Derived_Material_Features.csv",Admission="Candidate only; no formal cohort or model change"))
    for name,klass,scope,rule in HELD:
        rows.append(dict(Feature=name,Class=klass,Scope="|".join(scope),Definition=rule,
                         Source="MI02_Epoxy_Matrix_Information_Registry.csv or MI02_Formulation_Test_Condition_Registry.csv",
                         Available_At_Prediction="Unknown, evidence-gated, or prohibited",
                         Risk_And_Numerical_Guard=rule,Admission="No new numeric feature emitted"))
    write("MI02_New_Feature_Provenance",rows)
    use=[]
    for item in rows:
        if item["Class"]=="A":
            use.append({**item,"Permitted_Use":"Prospective diagnostic candidate only",
                        "Missing_Handling":"Preserve blank in storage. Fit encoding, numeric imputation/scaling and support exclusively within applicable training fold. Preserve unknown vs. physical zero.",
                        "Identity_Protection":"Never enter DOI, Record_ID, group, grade label, or evidence locator. No relabeling."})
        else:
            use.append({**item,"Permitted_Use":"Evidence audit, no predictor admission.",
                        "Missing_Handling":"No imputation of unsupported source facts.",
                        "Identity_Protection":"No recovering structures from grade, alias or measurement target."})
    use.extend([
        dict(Feature="Existing_Molecular_Graphs_and_Ratios",Class="Inherited",Scope="|".join(TASKS),
             Definition="Continue S1 shape masks for disconnected actually present Main, Co and Curing graphs and S2 fit-support protection for sensitive inputs.",
             Permitted_Use="Preserve frozen task roles; no new inferred resin graph.",
             Missing_Handling="Correctly mask absent/unknown roles and unidentified multi-fragment shape descriptors."),
        dict(Feature="Existing_Measured_Baselines",Class="Inherited",Scope="|".join(TASKS),
             Definition="Keep previously accepted Strict_Preknown / Historical_Conditional distinct and preserve independent unavailable fallback.",
             Permitted_Use="Conditional analysis only for legitimately available independent matched baseline.",
             Missing_Handling="Mask unapproved baseline, keep all records. No use as no-measurement branch covariate.",
             Identity_Protection="No own target in Neat, cross-endpoint target use or algebraic backsolve; report Delta mathematical coupling."),
    ])
    write("MI02_Feature_Eligibility_Contract",use)


def coverage(layer,group,coverage_raw,material,detailed):
    folds=read(FROZEN/"V6_Final_Fold_Membership.csv",usecols=["Analysis_Set","Task","Record_ID","Outer_Fold","Inner_Fold","Split_Role","Group_B_ID"])
    folds=folds[folds.Analysis_Set.eq("Primary_Group_B_Final") & folds.Inner_Fold.eq("") &
               folds.Split_Role.isin(["outer_train","outer_test"])]
    assert folds.Group_B_ID.equals(folds.Record_ID.map(group))
    outputs=[]
    meta=defaultdict(dict)
    for key,records in material.items():
        rid,field=key
        found=[r for r in records if r["Value"] is not None]
        meta[field][rid]=(bool(found),any(r["Status"].startswith("A_") or r["Status"]=="B_Single_Identity_Evidence" for r in found))
    partial_schedules={rid for (rid,field),records in material.items() if field=="Cure_Program" and
                       any(row["Status"]=="B_Partial_Evidence" and row["Value"] is not None for row in records)}
    for t,task_frame in layer.groupby("Task"):
        total=set(task_frame.Record_ID)
        partitions=[("All","",total)]
        for (fold,role),part in folds[folds.Task.eq(t)].groupby(["Outer_Fold","Split_Role"]):
            partitions.append(("Train" if role=="outer_train" else "Test",fold,set(part.Record_ID)))
        assert len(partitions)==11 and len(task_frame)==TASKS[t]
        for feature in A_FEATURES:
            kind="Applicable" if t in A_FEATURES[feature][0] else "Out_of_scope"
            valid=set(task_frame[task_frame[feature].notna()].Record_ID)
            raw=coverage_raw[t,feature]
            if feature in MATRIX_RAW_FIELDS and kind=="Applicable":
                raw={rid for rid,(observed,_) in meta[MATRIX_RAW_FIELDS[feature]].items() if observed}
            for scope,fold,ids in partitions:
                record=dict(Task=t,Feature=feature,Feature_Class="A",Applicability=kind,Scope=scope,Outer_Fold=fold,
                    Supported_Rows=len(ids&valid),Supported_Groups=len({group[r] for r in ids&valid}),
                    Total_Rows=len(ids),Total_Groups=len({group[r] for r in ids}),Missing_Rows=len(ids-valid),
                    Raw_Observed_Rows=len(ids&raw),Coverage_Pct=round(100*len(ids&valid)/len(ids),6),
                    Missing_Pattern="Physical gating or source coverage; no sample exclusion")
                outputs.append(record)
        for feature,klass,tasks,_ in HELD:
            kind="Evidence_Only" if t in tasks else "Out_of_scope"
            raw={rid for rid,(observed,_) in meta.get(feature,{}).items() if observed}
            if feature=="Cure_Program_Unresolved":
                raw=partial_schedules
            if feature=="THR_Integration_End":
                raw=coverage_raw[t,feature]
            if feature=="TGA_Linear_Program_Duration":
                raw=coverage_raw[t,"TGA_Program_Start_Temperature"] & coverage_raw[t,"TGA_Heating_Ramp"]
            if feature=="Mechanical_Test_Geometry_and_Temperature":
                raw=coverage_raw[t,"Specimen_Dimensions_or_Description"] | coverage_raw[t,"Test_Temperature"]
            if feature=="Independent_Baseline_Behavior":
                raw=coverage_raw[t,"Matched_Measured_Baseline"]
            if feature=="Database_Source_or_Record_Identifier":
                raw=total
            if kind=="Out_of_scope":
                raw=set()
            for scope,fold,ids in partitions:
                outputs.append(dict(Task=t,Feature=feature,Feature_Class=klass,Applicability=kind,
                    Scope=scope,Outer_Fold=fold,Supported_Rows=0,Supported_Groups=0,
                    Total_Rows=len(ids),Total_Groups=len({group[r] for r in ids}),
                    Missing_Rows=len(ids),Raw_Observed_Rows=len(ids&raw),Coverage_Pct=0.,
                    Missing_Pattern="No MI02 predictor admitted. Raw observations may be partial, inherited, audit-only or prohibited."))
        for field,observed in meta.items():
            for scope,fold,ids in partitions[:1]:
                src={r for r in ids if observed.get(r,(False,False))[0]}
                verified={r for r in ids if observed.get(r,(False,False))[1]}
                outputs.append(dict(Task=t,Feature=field,Feature_Class="Source_Field_Registry",Applicability="Audit",
                    Scope=scope,Outer_Fold=fold,Supported_Rows=len(verified),Supported_Groups=len({group[r] for r in verified}),
                    Total_Rows=len(ids),Total_Groups=len({group[r] for r in ids}),Missing_Rows=len(ids-verified),
                    Raw_Observed_Rows=len(src),Coverage_Pct=round(100*len(verified)/len(ids),6),
                    Missing_Pattern="Record-specific evidence reported. Numeric predictor approval independent."))
    for (t,field),frame in pd.DataFrame(detailed).groupby(["Task","Field"]):
        known=frame[frame.Value.notna() & frame.Status.ne("Not_Applicable")]
        outputs.append(dict(Task=t,Feature=field,Feature_Class="Frozen_Input_or_Condition_Metadata",Applicability="Audit",
            Scope="All",Outer_Fold="",Supported_Rows=len(known),Supported_Groups=known.Group_B_ID.nunique(),
            Total_Rows=len(frame),Total_Groups=frame.Group_B_ID.nunique(),Missing_Rows=len(frame)-len(known),
            Raw_Observed_Rows=frame.Value.notna().sum(),Coverage_Pct=round(100*len(known)/len(frame),6),
            Missing_Pattern="Existing endpoint-specific values or audit metadata. See registry for permission."))
    write("MI02_Feature_Coverage_Statistics",outputs)


if __name__=="__main__":
    main()
