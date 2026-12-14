"""Evidence-scoped V6 admissions. No database copy, model fit or external outcome input."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[3]
RESULTS=RUN.parent
AP13=RESULTS/"AP13_M03_EF"
B2=RESULTS/"M03_CD_P1_Batch02"
AB=RESULTS/"M03_AB_20261126T215355941366_UTC8"/"M03-B"
P0=RESULTS/"M03_CD_20261126T222630305606_UTC8"/"M03-CD"
DATA=AP13/"data_v6_ap13_derived.csv"
AUDIT=ROOT/"revision/02_M01_Audit"
UNIFIED=ROOT/"revision/03_Revision_Tracker/V6_Prelaunch_Approval_Draft/M03_Unified_Literature_Evidence.csv"
QUEUE=RESULTS/"M03_CD_R/M03_CD_R_Evidence_Recovery_Queue.csv"
TASK_FIELDS={"LOI":"LOI","PHRR":"PHRR_kw_㎡","THR":"THR_MJ_㎡","UL94_V0":"UL94","Tg":"Tg_℃","TS_MPa":"TS_MPa",
             "Char_yield":"Char_yield_％_700C","FS_MPa":"FS_MPa","Delta_LOI":"Delta_LOI","Delta_PHRR":"Delta_PHRR",
             "Delta_THR":"Delta_THR","Delta_CY":"Delta_CY"}
DELTA={"Delta_LOI":"LOI","Delta_PHRR":"PHRR","Delta_THR":"THR","Delta_CY":"Char_yield"}
UL={"V-0":"1","V-1":"0","V-2":"0","NR":"0"}
MODEL_SCOPE={**{t:"Primary" for t in ("LOI","PHRR","THR","UL94_V0")},**{t:"Auxiliary_Predictive" for t in ("Tg","TS_MPa")},
             **{t:"Exploratory" for t in ("Char_yield","FS_MPa",*DELTA)}}

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def write(name,rows):
    assert rows,name
    with (RUN/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert read(RUN/name)==[{k:"" if v is None else str(v) for k,v in r.items()} for r in rows],name

def group(rows,*keys):
    result=defaultdict(list)
    for r in rows:
        key=tuple(r[k] for k in keys)
        result[key[0] if len(key)==1 else key].append(r)
    return result

def idx(rows,*keys):
    items=group(rows,*keys)
    if any(len(x)!=1 for x in items.values()):
        raise ValueError(f"Non-unique keys: {keys}")
    return {k:v[0] for k,v in items.items()}

def num(x):
    try:
        v=Decimal(str(x))
        return v if v.is_finite() else None
    except (ValueError,InvalidOperation):
        return None

def pos(x):
    v=num(x)
    return v is not None and v>0

def js(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))

def yes(x):
    return "Yes" if x else "No"

def physical(t,value):
    if t=="UL94_V0":
        return value in UL
    n=num(value)
    if n is None:
        return False
    if t in DELTA:
        return True
    if t in {"LOI","Char_yield"}:
        return 0<=n<=100
    return n>0 if t!="Tg" else n>Decimal("-273.15")

def difference(a,b):
    assert list(a)==list(b)
    return {(r,f) for r,x in a.items() for f,v in x.items() if b[r][f]!=v}

def verify_input():
    x=load(RUN/"V6_Input_Lock.json")
    for p,(digest,size) in x["Inputs"].items():
        f=ROOT/p
        if f.stat().st_size!=size or sha(f)!=digest:
            raise ValueError(f"Upstream asset changed: {p}")
    def git(*args):
        return subprocess.check_output(["git","--no-optional-locks",*args],cwd=ROOT,encoding="utf-8",text=True).splitlines()
    assert git("rev-parse","HEAD")==["e550e4a247d01c837041afd1aa6702f62a8f2ccf"]
    assert git("symbolic-ref","--short","HEAD")==["revision/acs-major-2026"]
    assert git("status","--porcelain=v1")==x["Git"] and not git("diff","--cached","--name-only")
    return x

def verify_database(frozen,ab,b2,ap13):
    assert len(ap13)==599 and all(len(x)==66 for x in ap13.values())
    assert list(frozen)==list(ab)==list(b2)==list(ap13)
    assert all(x.keys()==frozen[r].keys() for r,x in ap13.items())
    expected=[]
    blocks=[(frozen,ab,AB/"field_change_log.csv","Target_Field","Actual_Derived_Cell",73),
            (ab,b2,B2/"AP12_Transaction_Log.csv","Field","New",16),
            (b2,ap13,AP13/"AP13_NPDI_Incremental_Revision.csv","Field","AP13_Value",5)]
    for old,new,p,field,value,n in blocks:
        journal=idx(read(p),"Record_ID",field)
        change=difference(old,new)
        assert len(change)==n and set(journal)==change
        assert all(new[r][f]==row[value] for (r,f),row in journal.items())
        expected.append(change)
    # Preserve final contents where earlier and later amendments might otherwise overlap.
    for i,changes in enumerate(expected):
        immediate=blocks[i][1]
        for r,f in changes-set().union(*expected[i+1:]):
            assert ap13[r][f]==immediate[r][f]
    return [73,16,5]

def strength_extract(t,src,c,policy,unified):
    # P1's Method column alone was assigned by endpoint type. Check independent source facts.
    if c.get("standard") or c.get("instrument"):
        return str(src["Method_Locator"])
    for entry in policy["reviewed_test_type"]:
        if entry["task"]==t and entry["doi"]==src["DOI"] and src["Record_ID"] not in entry["exclude"]:
            return entry["locator"]
    if t=="FS_MPa":
        entry=unified.get(src["Method_Locator"])
        if entry and entry["Field"]=="FS_MPa" and src["Record_ID"] in entry["Record_ID"].split(";") and "mpa" in entry["Evidence_or_Calculation"].lower():
            return entry["Evidence_Locator"]
    return ""

def conditions_bucket(t,c,doi):
    if t=="Tg" and c.get("criterion") and pos(c.get("frequency_Hz")) and pos(c.get("ramp_C_min")):
        def normalize(v):
            return format(num(v).normalize(),"f")
        key={"criterion":c["criterion"],"frequency_Hz":normalize(c["frequency_Hz"]),
             "ramp_C_min":normalize(c["ramp_C_min"]),"mode":c.get("mode","Fixture_Unconfirmed")}
        if not c.get("mode"):
            key["source_only"]=doi
        return js(key)
    if t=="Char_yield" and num(c.get("temperature_C"))==700 and c.get("atmosphere") and pos(c.get("ramp_C_min")):
        return js({"temperature_C":700,"atmosphere":c["atmosphere"],"ramp_C_min":format(num(c["ramp_C_min"]).normalize(),"f")})
    return ""

def method_proof(t,src,c,policy,unified):
    if not (src["Asset_Path"] and src["Sample"] and src["Locator"] and src["Method_Locator"]):
        return ""
    standard=str(c.get("standard",""))
    if t=="LOI":
        return src["Method_Locator"] if re.search(r"D\s*2863|ISO\s*4589|GB.*2406",standard,re.I) else ""
    if t=="UL94_V0":
        return src["Method_Locator"] if re.search(r"D\s*3801|UL.?94|GB.*2408|IEC.*60695",standard,re.I) else ""
    if t in {"TS_MPa","FS_MPa"}:
        return strength_extract(t,src,c,policy,unified)
    if t in {"Tg","Char_yield"}:
        return src["Method_Locator"] if conditions_bucket(t,c,src["DOI"]) else ""
    # Actual Cone heat flux, thickness and endpoint provenance are never restored from raw history.
    return src["Method_Locator"] if t in ("PHRR","THR") and standard and pos(c.get("thickness_mm")) and pos(c.get("flux_kW_m2")) else ""

def target_route(r,t,recent,older,items,policy,unified):
    raw=recent["AP13_Raw_Target"]
    grade=recent["P1_Verified_Target"]
    old_issues=set(older["Reasons"].split("|"))&set(policy["hard_prior_reason"])
    hold=policy["target_holds"].get(t,{}).get(r,"")
    if hold:
        return "",{},"Confirmed_Conflict_Or_Hold",hold,"",""
    if "Deferred_By_User" in old_issues or "Historical_UL94_Individual_Mapping_Ambiguous" in old_issues:
        return "",{},"Confirmed_Conflict_Or_Hold","|".join(sorted(old_issues)),"",""
    if grade and physical(t,grade):
        c=json.loads(recent["Test_Conditions_JSON"] or "{}")
        if t in ("PHRR","THR"):
            assert pos(c.get("thickness_mm")) and pos(c.get("flux_kW_m2"))
        return grade,c,"Direct_Verified","",recent["Target_Evidence_IDs"],"AP13 accepted endpoint and conditions"
    if old_issues or recent["Target_Evidence_State"].startswith(("Source_Conflict","Conflicting")):
        reason="|".join(sorted(old_issues)) or recent["Target_Evidence_State"]
        return "",{},"Confirmed_Conflict_Or_Hold",reason,"",""
    if t in DELTA:
        state="Missing_Matched_Baseline" if raw else "Missing_Recorded_Target"
        return "",{},state,"","", ""
    if not raw:
        # Newly observed values registered candidate-only remain not applied.
        return "",{},"Candidate_Observation_Not_Applied" if items else "Missing_Recorded_Target","","",""
    partial=[]
    for row in items:
        if row["State"] not in {"Usable","Existing_Verified"} or row["Grade"] not in {"E1","E2"}:
            continue
        v=row["Value"]
        if not physical(t,v):
            continue
        target_raw=num(raw)
        equal=(v==raw) if t=="UL94_V0" else (target_raw is not None and
                abs(num(v)-target_raw)<=Decimal("0.5").scaleb(max(num(v).as_tuple().exponent,target_raw.as_tuple().exponent)))
        if equal:
            c=json.loads(row["Conditions_JSON"] or "{}")
            partial.append((v,c,row,method_proof(t,row,c,policy,unified)))
    valid=[x for x in partial if x[3]]
    if valid:
        normal=lambda raw: raw if t=="UL94_V0" else num(raw)
        if len({normal(v) for v,_,_,_ in valid})>1 or len({js(c) for _,c,_,_ in valid})>1:
            return "",{},"Confirmed_Conflict_Or_Hold","Competing historical extract evidence","",""
        v,c,row,reference=valid[0]
        return v,c,"Governed_Historical_Extract","",row["Evidence_ID"],reference
    if partial:
        _,c,row,_=partial[0]
        return "",c,"Missing_Key_Test_Conditions" if t in {"PHRR","THR","Tg","Char_yield"} else "Named_Observation_Method_Unresolved",               "",row["Evidence_ID"],row["Method_Locator"]
    if items and any(x["State"]=="Candidate_Only" for x in items):
        return "",{},"Candidate_Observation_Not_Applied","","",""
    if not physical(t,raw):
        return "",{},"Unsupported_Historical_Value","","",""
    return "",{},"No_Traceable_Endpoint_Extraction","","",""

def corroborated_roles(policy,unified,edge_receipts,identities,groups):
    result={}
    for d in policy["reviewed_material_roles"]:
        control=d["control"]
        if d["source"]=="AP12_Approved_Edges":
            rows=[(x["Record_ID"],x["Decision_ID"]) for x in edge_receipts if
                  x["DOI"]==d["doi"] and x["Baseline_Record_ID"]==control and x["Decision"]=="Approved"
                  and "absence/presence of TD-DOPO" in x["Reason"]]
        else:
            x=unified[d["evidence_id"]]
            assert x["DOI"]==d["doi"] and x["Sample"]=="Trif-D series"
            rows=[(r,x["Evidence_ID"]) for r in x["Record_ID"].split(";") if r!=control]
        assert rows
        for r,k in rows:
            ident=identities[r]
            assert ident["DOI"]==d["doi"] and ident["Actual_Main_Name"]==d["modifier"]
            assert groups[r]["Group_B_ID"] and groups[r]["Group_B_ID"]==groups[control]["Group_B_ID"]
            result[r]=(d["role"],k)
    return result

def build_ledger(db,prior,history,identities,groups,registry,contract,unified,policy,reviewed_roles):
    rows=[]
    for r,raw in db.items():
        ident=identities[r]; g=groups[r]["Group_B_ID"]
        for t in TASK_FIELDS:
            p=prior[r,t]; old=history[r,t]
            assert g==p["Group_B_ID"]
            value,c,state,issue,eid,method_loc=target_route(r,t,p,old,registry.get((r,t),[]),policy,unified)
            if value and t=="UL94_V0":
                y=UL[value]
            else:
                y=value
            group_proven=bool(g)
            role,p_role_evidence=reviewed_roles.get(r,(p["Actual_Role"],""))
            role_valid=((p["Verified_Actual_Material"]=="Yes" or p_role_evidence) and
                        (role=="Neat" or (role=="Modified" and bool(ident["Actual_Main_Structure_ID"]))))
            held_domain=any(q in ident["Material_Domain"].lower() for q in ("intrinsic","non_dopo","non-dopo"))
            if held_domain:
                role_valid=False
            is_delta=t in DELTA
            pairing=bool(p["Matched_Baseline_Record_ID"] and p["Pair_Evidence_IDs"] and p["Matched_Baseline_Value"] and
                         p["Pair_Group_Compatibility"]=="Same_Group" and groups[p["Matched_Baseline_Record_ID"]]["Group_B_ID"]==g)
            loading=contract[r,"Loading_total_FR wt%"]
            prep=[contract.get((r,f),{}) for f in ("Preparation_Role_Classification","Preparation_Method")]
            prep_value=next((x["Effective_Value"] for x in prep if x.get("Value_State")=="Evidence_Valid" and x.get("Effective_Value")),"")
            basis_valid=loading["Value_State"] in {"True_Zero","Verified_FR_Total_Mass_Fraction"} and num(loading["Effective_Value"]) is not None
            if is_delta and (not pairing or role!="Modified" or not basis_valid or not pos(loading["Effective_Value"])):
                y=""
                state="Missing_Matched_Baseline" if not pairing and value else state
            condition_stratum=conditions_bucket(t,c,p["DOI"])
            candidate=bool(y!="")
            formal=candidate and role_valid and group_proven and (t not in {"Tg","Char_yield"} or bool(condition_stratum))
            thickness=c.get("thickness_mm","") if (candidate and t in ("LOI","UL94_V0","PHRR","THR","Delta_LOI","Delta_PHRR","Delta_THR")) else ""
            flux=c.get("flux_kW_m2","") if candidate and t in {"PHRR","THR","Delta_PHRR","Delta_THR"} else ""
            assert not (formal and t in ("PHRR","THR") and (not pos(thickness) or not pos(flux)))
            scopes=[]
            if formal:
                scopes.extend(["Conditions-only","Combined"])
                if role=="Neat" or ident["Actual_Main_SMILES"]:
                    scopes.append("Molecular-only")
            if not y:
                reasons=[state] + ([issue] if issue else [])
            else:
                reasons=[]
            if not role_valid and (candidate or p["AP13_Raw_Target"]):
                reasons.append("Material_Domain_Outside_DOPO" if held_domain else "Actual_Material_Identity_Not_Verified")
            if not group_proven and (candidate or p["AP13_Raw_Target"]):
                reasons.append("Group_B_Unassigned")
            if y and t in {"Tg","Char_yield"} and not condition_stratum:
                reasons.append("Test_Stratum_Not_Established")
            rprep=prep_value if prep_value else ""
            rows.append({"Record_ID":r,"Task":t,"Task_Scope":MODEL_SCOPE[t],"DOI":p["DOI"],"Original_Reference":raw["Reference"],
                         "Historical_Target":p["Historical_Target"],"AP13_Raw_Target":p["AP13_Raw_Target"],
                         "AP13_Strict_Grouped":p["P1_Strict_Grouped"],"Target_Observation_Candidate":yes(candidate),
                         "Target_Evidence_State":state,"Target_Usable":y,"Unit":p["Target_Unit"],"Evidence_IDs":eid,"Method_Evidence":method_loc,
                         "Conditions_JSON":js(c),"Condition_Stratum":condition_stratum,"Thickness_mm":thickness,"Heat_Flux_kW_m2":flux,
                         "Thickness_State":"Source_Verified" if pos(thickness) else "Unknown_Unresolved_Axis" if c.get("thickness_dimension_unresolved") else "Unknown_Or_Not_Applicable",
                         "Protocol_Scope":"Source_Specific_Missing_Fixture" if "Fixture_Unconfirmed" in condition_stratum else
                           "Heterogeneous_Reported_Strength_Protocol_Optional" if t in ("TS_MPa","FS_MPa") and state=="Governed_Historical_Extract"
                           else "Verified" if candidate else "Pending",
                         "Known_Thickness_Sensitivity":yes(formal and t in ("LOI","UL94_V0") and pos(thickness)),
                         "Group_B_ID":g,"Group_Status":"Locked_Group_B_v3" if group_proven else "Unassigned_No_Trusted_Group",
                         "Material_Domain":ident["Material_Domain"],"Role":role,"Actual_Role_Confirmed":yes(role_valid),
                         "Actual_Main_Structure_ID":ident["Actual_Main_Structure_ID"],"Actual_Co_State":ident["Actual_Co_State"],
                         "Curing_Structure_State":ident["Curing_Structure_State"],"Loading_Value":loading["Effective_Value"] if basis_valid else "",
                         "Loading_State":"True_Zero" if basis_valid and num(loading["Effective_Value"])==0 else "Evidence_Valid" if basis_valid else "Unknown",
                         "Full_Quantitative_Recipe":p["Full_Quantitative_Recipe"],
                         "Material_Evidence_IDs":"|".join(filter(None,(p["Material_Evidence_IDs"],p_role_evidence))),
                         "Preparation_Value":rprep,"Preparation_State":"Evidence_Valid" if rprep else "Unknown",
                         "Baseline_Record_ID":p["Matched_Baseline_Record_ID"] if pairing else "","Baseline_Value":p["Matched_Baseline_Value"] if pairing else "",
                         "Baseline_Evidence_IDs":p["Pair_Evidence_IDs"] if pairing else "",
                         "Pred_A":yes(formal and not is_delta),"Pred_B_Conditional":yes(formal and not is_delta and pairing),
                         "Pred_C":yes(formal and is_delta),"Formal_Admission":yes(formal),"View_Eligibility":"|".join(scopes),
                         "Disposition":"Proposed_Formal" if formal else "Measured_But_Not_Grouped_Or_Material_Insufficient" if candidate else state,
                         "Exclusion_Or_Review_Reason":"|".join(dict.fromkeys(reasons))})
    assert len(idx(rows,"Record_ID","Task"))==7188
    return rows

def compare(rows):
    old=idx(read(AUDIT/"M01_D_Task_Group_Statistics.csv"),"Task")
    old13=idx(read(AP13/"AP13_Task_Statistics.csv"),"Task")
    result=[]
    for t,task in group(rows,"Task").items():
        actual=[x for x in task if x["Formal_Admission"]=="Yes"]
        usable=[x for x in task if x["Target_Observation_Candidate"]=="Yes"]
        reason_counts=Counter(reason for x in task if x["AP13_Raw_Target"] or x["Historical_Target"] or x["Target_Observation_Candidate"]=="Yes"
                              for reason in x["Exclusion_Or_Review_Reason"].split("|") if reason)
        o,ap=old[t],old13[t]
        parts=Counter(x["Group_B_ID"] for x in actual)
        result.append({"Task":t,"Scope_Retained":MODEL_SCOPE[t],
          "V5_Formal_Samples":o["Eligible_Rows"],"V5_Formal_Legacy_Group_Count":o["Formal_Group_Count"],
          "AP13_Strict_Samples":ap["Grouped_Candidates"],"AP13_Strict_Groups":ap["Independent_Groups"],
          "V6_Candidate_Targets":len(usable),"V6_Proposed_Formal_Samples":len(actual),"V6_Group_B_Groups":len(parts),
          "V6_Unique_Source_Keys":len({x["DOI"] for x in actual if x["DOI"]}),
          "Vs_V5_Sample_Change":len(actual)-int(o["Eligible_Rows"]),
          "Vs_AP13_Sample_Change":len(actual)-int(ap["Grouped_Candidates"]),"Vs_AP13_Group_Change":len(parts)-int(ap["Independent_Groups"]),
          "Formal_Historical_Extraction_Rows":sum(x["Target_Evidence_State"]=="Governed_Historical_Extract" for x in actual),
          "Formal_Neat":sum(x["Role"]=="Neat" for x in actual),"Formal_Modified":sum(x["Role"]=="Modified" for x in actual),
          "Actual_Known_Dose":sum(bool(x["Loading_Value"]) for x in actual),
          "Actual_Known_Thickness":sum(pos(x["Thickness_mm"]) for x in actual),
          "Actual_Known_Heat_Flux":sum(pos(x["Heat_Flux_kW_m2"]) for x in actual),
          "Full_Recipe_Within_Formal":sum(x["Full_Quantitative_Recipe"]=="Yes" for x in actual),
          "Approved_Preparation_Within_Formal":sum(bool(x["Preparation_Value"]) for x in actual),
          "Matched_Same_Group_Baselines":sum(bool(x["Baseline_Record_ID"]) for x in actual),
          "Max_Group_Size":max(parts.values(),default=0),"Max_Group_Fraction":f"{max(parts.values())/len(actual):.6f}" if actual else "",
          "UL94_Positive":sum(x["Target_Usable"]=="1" for x in actual) if t=="UL94_V0" else "",
          "UL94_Negative":sum(x["Target_Usable"]=="0" for x in actual) if t=="UL94_V0" else "",
          "Scope_Limit_Codes_JSON":js(reason_counts),
          "Added_From_AP13_Records":"|".join(x["Record_ID"] for x in actual if x["AP13_Strict_Grouped"]!="Yes")})
    return result

def critical_gaps(rows,queue):
    by_key=group([x for x in queue if x["Evidence_Kind"] in ("Target_Observation","Historical_Pair")],"Record_ID","Task_Or_Field")
    whys={
      "No_Traceable_Endpoint_Extraction":"Endpoint-specific worksheet or original named-sample table/figure and method/units. DOI or an inventory PDF alone is contextual provenance.",
      "Missing_Key_Test_Conditions":"Check actual heat flux and specimen thickness for Cone; for thermal tasks confirm DMA criterion and test settings or CY700 program. Record actual conditions.",
      "Named_Observation_Method_Unresolved":"Identify actual test method and named reported end point. For UL94 confirm vertical test and grade, for strengths identify true strength and any material method limitation.",
      "Confirmed_Conflict_Or_Hold":"Use the retained discrepancy/defer record. No backfill except separately approved scientific adjudication.",
      "Missing_Matched_Baseline":"Named compatible same-series control and direct endpoint proof. A numeric match or formula arithmetic is insufficient.",
      "Group_B_Unassigned":"Confirm actual material/experiment/reference and documented series relationship before joining an existing Group-B component.",
      "Actual_Material_Identity_Not_Verified":"Verify actual resin/FR/role and positive loading or genuine Neat control via source. Full recipe needed only for a view using complete composition.",
      "Candidate_Observation_Not_Applied":"Keep versioned candidate values; no unapproved replacement or backfill.",
    }
    out=[]
    for t,task in group(rows,"Task").items():
        for issue,action in whys.items():
            selected=[x for x in task if (x["AP13_Raw_Target"] or x["Historical_Target"] or x["Evidence_IDs"] or
                        x["Target_Evidence_State"]=="Confirmed_Conflict_Or_Hold") and issue in x["Exclusion_Or_Review_Reason"].split("|")]
            if not selected:
                continue
            available={x["Record_ID"] for x in selected if any(q["Local_Main_PDFs"] for q in by_key.get((x["Record_ID"],t),[]))}
            si={x["Record_ID"] for x in selected if any(q["Local_SI_Metadata"] for q in by_key.get((x["Record_ID"],t),[]))}
            out.append({"Task":t,"Gap":issue,"Records":len(selected),"Record_IDs":"|".join(x["Record_ID"] for x in selected),
                        "Source_Keys":"|".join(sorted({x["DOI"] for x in selected if x["DOI"]})),
                        "Earlier_PDF_Index_Coverage":len(available),"Earlier_SI_Index_Coverage":len(si),
                        "Original_PDF_SI_Status":"Earlier CD-R local inventory; no new search; blank coverage does not prove absence",
                        "Existing_Review":"P0/AP13/Batch02 proof or conflict status retained by individual ledger key",
                        "Evidence_Needed":action,
                        "User_File_Need":"Only for a selected future closure when existing extract/local original is unavailable" if len(available)<len(selected) else "Use the located assets first",
                        "This_Run":"Preserved_Not_Promoted"})
    return out

def build():
    verify_input()
    whole=idx(read(DATA),"Record_ID")
    origin=idx(read(ROOT/"data/DOPO_EP_new.csv"),"Record_ID")
    ab=idx(read(AB/"data_v6_derived.csv"),"Record_ID")
    b2=idx(read(B2/"data_v6_ap12_derived.csv"),"Record_ID")
    chain=verify_database(origin,ab,b2,whole)
    refs=len({x["Reference"] for x in whole.values()})
    ids=idx(read(P0/"canonical_identity.csv"),"Record_ID")
    prior=idx(read(AP13/"P1_Task_Eligibility.csv"),"Record_ID","Task")
    history=idx(read(P0/"task_eligibility.csv"),"Record_ID","Task")
    groups=idx(read(AP13/"Group_B_v3_Membership.csv"),"Record_ID")
    graph=read(AP13/"Group_B_v3_Full_Graph.csv")
    contract=idx(read(AP13/"P1_Effective_Value_Contract.csv"),"Record_ID","Field_or_Concept")
    assert len(graph)==428 and len(groups)==599 and len(contract)==69484
    assert len({g["Group_B_ID"] for g in groups.values() if g["Group_B_ID"]})==124
    assert all(groups[e["Record_ID"]]["Group_B_ID"] and groups[e["Record_ID"]]["Group_B_ID"]==groups[e["Linked_Record_ID"]]["Group_B_ID"] for e in graph)
    locked=group([i for i in ids.values() if i["Actual_Main_Structure_ID"]],"Actual_Main_Structure_ID")
    assert all(len({groups[x["Record_ID"]]["Group_B_ID"] for x in xs})==1 for xs in locked.values())
    policy=load(RUN/"V6_Evidence_Policy.json")
    registry=group(read(B2/"Target_Evidence_Registry.csv"),"Record_ID","Task")
    unified=idx(read(UNIFIED),"Evidence_ID")
    reviews=corroborated_roles(policy,unified,read(B2/"AP12_Group_Edge_Decisions.csv"),ids,groups)
    rows=build_ledger(whole,prior,history,ids,groups,registry,contract,unified,policy,reviews)
    comparison=compare(rows)
    gaps=critical_gaps(rows,read(QUEUE))
    write("V6_Task_Admission_And_Exclusion.csv",rows)
    write("V6_Task_Sample_Comparison.csv",comparison)
    write("V6_Critical_Evidence_Gaps.csv",gaps)
    ref={"Training_Data":DATA.relative_to(ROOT).as_posix(),"SHA256":sha(DATA),"Rows":len(whole),"Historical_Fields":66,
         "Historical_Reference_Keys":refs,"Historical_Approved_Changed_Cells_By_Release":chain,
         "Group_Membership":(AP13/"Group_B_v3_Membership.csv").relative_to(ROOT).as_posix(),
         "Group_Graph":(AP13/"Group_B_v3_Full_Graph.csv").relative_to(ROOT).as_posix(),
         "Group_Edges":len(graph),"Data_Mode":"Reuse AP13 directly, no duplicate raw data",
         "Baseline_Policy":"Named endpoint and same protected Group-B only","Effective_Value_Mode":"Evidence and quality states, not universal nullification"}
    with (RUN/"V6_Modeling_Data_Reference.json").open("w",encoding="utf-8") as f:
        json.dump(ref,f,ensure_ascii=False,indent=2)
    print(js({"verified_chain":chain,"data_ref":ref["Training_Data"],"refs":refs,"gaps":len(gaps),
        "rows":{x["Task"]:[x["V6_Candidate_Targets"],x["V6_Proposed_Formal_Samples"],x["V6_Group_B_Groups"],x["Formal_Historical_Extraction_Rows"]] for x in comparison}}))

if __name__=="__main__":
    build()


