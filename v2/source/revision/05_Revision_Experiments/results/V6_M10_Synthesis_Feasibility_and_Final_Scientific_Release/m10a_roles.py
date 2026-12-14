"""Audit frozen structures and plausible epoxy co-reactivity without changing any role."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import Chem, rdBase

HERE=Path(__file__).resolve().parent
RESULTS=HERE.parent
ROOT=HERE.parents[3]
M09=RESULTS/'V6_Final_Research_Model_Consolidation_and_M09_Design_Screening'
LB=RESULTS/'V6_M07_M09_Literature_Benchmark_And_Final_Screening_Preparation'
sys.path.insert(0,str(M09))
from m09a_design import describe

FOCUS={'V6M09A-0024','V6M09A-0026','V6M09A-0010'}
SMARTS={
    'Free_Primary_Amine':'[NX3;H2;!$(N-[C,S,P]=[O,S,N]);!$(N-N);!$(N-O)]-[C,c]',
    'Free_Secondary_Amine':'[NX3;H1;!$(N-[C,S,P]=[O,S,N]);!$(N-N);!$(N-O)](-[C,c])-[C,c]',
    'Tertiary_Amine':'[NX3;H0;+0;!$(N-[C,S,P]=[O,S,N])]',
    'Phosphoramidate_NH':'[P](=[O])-[NX3;!H0]',
    'Phenolic_OH':'[c]-[OX2H]',
    'Aliphatic_OH':'[C;!$(C=[O])]-[OX2H]',
    'Oxirane':'[OX2r3]1[CX4r3][CX4r3]1',
    'Carboxylic_Acid':'[CX3](=[OX1])[OX2H]',
    'Thiol':'[SX2H]-[C,c]',
    'Cyclic_Carboxylic_Anhydride':'[CX3;R](=[O])-[OX2;R]-[CX3;R](=[O])',
    'Nonaromatic_Alkene':'[C;!a]=[C;!a]',
    'Nitrile':'[CX2]#[NX1]',
}
PATTERNS={k:Chem.MolFromSmarts(v) for k,v in SMARTS.items()}
ACTIVE=('Free_Primary_Amine','Free_Secondary_Amine','Phenolic_OH','Aliphatic_OH','Oxirane','Carboxylic_Acid',
        'Thiol','Cyclic_Carboxylic_Anhydride')
ADVISORY=('Tertiary_Amine','Phosphoramidate_NH')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return pd.read_csv(path,encoding='utf-8-sig',dtype=str,keep_default_na=False)


def write(name,rows):
    path=HERE/name
    temp=path.with_suffix(path.suffix+'.tmp')
    pd.DataFrame(rows).to_csv(temp,index=False,encoding='utf-8-sig')
    temp.replace(path)


def js(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'))


def sites(mol):
    assert all(PATTERNS.values())
    return {name:mol.GetSubstructMatches(query,uniquify=True) for name,query in PATTERNS.items()}


def classify(historical_role,literature_role,features,fragments,charges):
    alert=[k for k in ACTIVE if features[k]]
    if historical_role=='Additive':
        if fragments!=1 or any(charges) or (literature_role and literature_role!='Additive'):
            return 'Explicit_Additive_Contract_Conflict',alert
    if literature_role:
        return 'Direct_Literature_Role_Evidence',alert
    if historical_role!='Additive':
        return 'Role_Requires_Confirmation',alert
    if alert:
        return 'Potential_Epoxy_Reactivity',alert
    if any(features[k] for k in ADVISORY):
        return 'Role_Requires_Confirmation',alert
    return 'Structure_Compatible_Additive_Hypothesis',alert


def main():
    consumed=set()
    def get(path):
        consumed.add(path)
        return read(path)
    signed=get(M09/'Artifacts_SHA256.csv').set_index('Path')
    lb_signed=get(LB/'Artifacts_SHA256.csv').set_index('Path')
    library=get(M09/'M09A_Combined_Candidate_Library.csv')
    priority=get(M09/'M09B_Priority_Candidate_Registry.csv')
    literature=get(LB/'LB06_Experimental_Candidate_Registry.csv')
    published=literature.set_index('Canonical_Isomeric_SMILES',verify_integrity=True)
    keyed=library.set_index('Canonical_SMILES',verify_integrity=True)
    assert set(published.index)<=set(keyed.index)
    selection=defaultdict(set)
    for row in priority.itertuples():
        selection[row.Structure_ID].add('Primary3_Top20_Union')
        if row.Top10_At_Both_Fluxes=='True':
            selection[row.Structure_ID].add('Primary3_Common_Top10')
    for n,word in ((4,'Four'),(6,'Six')):
        ranks=get(M09/f'M09B_Pareto_{word}_Objectives.csv')
        for row in ranks[ranks.Competition_Rank.eq('1')].itertuples():
            selection[row.Structure_ID].add(f'Objective{n}_Rank1_{float(row.Flux_kW_m2):g}kW')
    for r in library.itertuples():
        if r.Candidate_ID in FOCUS:
            selection[r.Structure_ID].add('Requested_New_Structure')
        if r.Canonical_SMILES in published.index:
            selection[r.Structure_ID].add('Published_Literature_Structure')
    assert len(library)==463 and library.Structure_ID.is_unique
    assert len(priority.Structure_ID.unique())==23
    assert sum('Primary3_Common_Top10' in k for k in selection.values())==6
    assert sum('Requested_New_Structure' in k for k in selection.values())==3
    assert sum('Published_Literature_Structure' in k for k in selection.values())==11
    ranks=[]
    for r in library.itertuples():
        if r.Material_Role!='Additive' and r.Structure_ID not in selection:
            continue
        exp=published.loc[r.Canonical_SMILES].to_dict() if r.Canonical_SMILES in published.index else {}
        identity=describe(r.Canonical_SMILES)
        assert identity['Canonical_SMILES']==r.Canonical_SMILES and identity['Structure_ID']==r.Structure_ID
        assert (identity['Formula'], identity['DOPO_Count'])==(r.Formula,int(r.DOPO_Count))
        assert abs(identity['Molecular_Weight']-float(r.Molecular_Weight))<0.000002
        assert identity['Stereo_Unspecified_Count']==int(r.Stereo_Unspecified_Count)
        mol=Chem.MolFromSmiles(r.Canonical_SMILES)
        found=sites(mol)
        counts={k:len(v) for k,v in found.items()}
        review,alert=classify(r.Material_Role,exp.get('Material_Role'),counts,identity['Fragment_Count'],identity['Fragment_Charges'])
        stereo=[dict(type=str(x.type), center=x.centeredOn, status=str(x.specified)) for x in Chem.FindPotentialStereo(mol)]
        ranks.append(dict(Structure_ID=r.Structure_ID,Candidate_ID=r.Candidate_ID,Candidate_Name=r.Candidate_Name,
          Priority_Reasons='|'.join(sorted(selection.get(r.Structure_ID,()))),Canonical_SMILES=r.Canonical_SMILES,
          Raw_SMILES=r.Raw_SMILES,Source_Class=r.Source_Class,Source_Identifier=r.Source_Identifier,
          Parent_IDs=r.Parent_IDs,Edit_IDs=r.Edit_IDs,Rule_IDs=r.Rule_IDs,Formula=r.Formula,
          Molecular_Weight=identity['Molecular_Weight'],DOPO_Count=identity['DOPO_Count'],External_PX_Bonds=js(identity['External_PX_Bonds']),
          Element_Counts=js(identity['Element_Counts']),Fragment_Count=identity['Fragment_Count'],Fragment_Charges=js(identity['Fragment_Charges']),
          Stereo_Specified=identity['Stereo_Specified_Count'],Stereo_Unspecified=identity['Stereo_Unspecified_Count'],
          Potential_Stereo_Elements_JSON=js(stereo),Functional_Sites_JSON=js(counts),Functional_Atom_Matches_JSON=js(found),
          Free_Secondary_Amine_Count=counts['Free_Secondary_Amine'],Phenolic_OH_Count=counts['Phenolic_OH'],
          Epoxide_Count=counts['Oxirane'],Potential_Epoxy_Reactivity_Sites='|'.join(alert),
          May_Modulate_Cure='|'.join(k for k in ADVISORY if counts[k]),Frozen_Material_Role=r.Material_Role,
          Original_Role_Evidence=r.Role_Evidence,Chemical_Role_Review=review,Published_Role=exp.get('Material_Role',''),
          Experimental_Source=exp.get('Published_PDF',''),Experimental_Source_ID=exp.get('Source_Identifier',''),
          Experimental_Identity_Status=exp.get('Structure_Status','No_Direct_Experimental_Identity'),
          Structure_Review='RDKit sanitization and exact full-graph identity; stereochemistry retained as recorded',
          Role_Recommendation=('Use actual reported role and limitations' if exp else
            'Require cure-compatibility and role evidence before any reconsideration of additive eligibility' if alert or review!='Structure_Compatible_Additive_Hypothesis'
            else 'Historical additive role remains a structural hypothesis'),
          Evidence_Limitation='Local structural alerts do not establish rate, conversion, cure participation or experimental performance.'))
    review=pd.DataFrame(ranks)
    selected=review[review.Priority_Reasons.ne('')].copy()
    assert selected.Structure_ID.is_unique and review.Structure_ID.is_unique
    assert review.Frozen_Material_Role.eq('Additive').sum()==248
    pbd=selected[selected.Candidate_ID.eq('CAND_R2_067')].iloc[0]
    assert (pbd.Free_Secondary_Amine_Count,pbd.Stereo_Unspecified,pbd.Chemical_Role_Review)==(1,4,'Potential_Epoxy_Reactivity')
    write('M10A_Priority_Structure_Identity_Registry.csv',selected)
    write('M10A_Material_Role_Chemical_Review.csv',review)
    receipts=[]
    for p in sorted(consumed):
        rel=p.relative_to(ROOT).as_posix()
        actual=sha(p)
        for manifest in (signed,lb_signed):
            if rel in manifest.index:
                row=manifest.loc[rel]
                assert row.SHA256==actual and int(row.Bytes)==p.stat().st_size
        receipts.append(dict(Path=rel,SHA256=actual,Bytes=p.stat().st_size))
    write('M10A_Consumed_Inputs_SHA256.csv',receipts)
    names=('M10A_Priority_Structure_Identity_Registry.csv','M10A_Material_Role_Chemical_Review.csv','M10A_Consumed_Inputs_SHA256.csv')
    checkpoint=dict(Stage='M10-A',Priority_Structures=len(selected),Screened_Additives=248,
        Total_Reviewed=len(review),Reviewed_By_Disposition=dict(Counter(review.Chemical_Role_Review)),
        Additives_By_Disposition=dict(Counter(review.loc[review.Frozen_Material_Role.eq('Additive'),'Chemical_Role_Review'])),
        Frozen_Ranks_Changed=0,New_Model_Fits=0,New_Prediction_Inference=0,RDKit=rdBase.rdkitVersion,
        Files_SHA256={n:sha(HERE/n) for n in names})
    (HERE/'M10A_Checkpoint.json').write_text(json.dumps(checkpoint,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(js(checkpoint))


if __name__=='__main__':
    main()
