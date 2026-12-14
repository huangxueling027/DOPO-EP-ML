"""Build and freeze the M09-A full-graph registration, without model inference."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[3]
RESULTS = STAGE.parent
LB = RESULTS / "V6_M07_M09_Literature_Benchmark_And_Final_Screening_Preparation"
FINAL = RESULTS / "V6_Final_Research_Model_Reliability_and_Interpretation"
TRAINING = RESULTS / "V6_Final_Frozen_Modeling_Data"
HISTORY = ROOT / "results/06_ReverseDesign/FINAL_fixed"
PATHS = {
    "training": TRAINING / "data_v6_final_frozen.csv",
    "groups": TRAINING / "Group_B_Final_Membership.csv",
    "training_freeze": TRAINING / "V6_Train_Search_Freeze.json",
    "master": HISTORY / "combined/candidate_molecule_master_combined.csv",
    "export": ROOT / "export/DOPO_EP_ML_Research_Data_V1/04_Virtual_Screening/candidate_molecule_master_combined.csv",
    "flux35": HISTORY / "combined_flux35/candidate_formulation_grid.csv",
    "flux50": HISTORY / "combined_flux50/candidate_formulation_grid.csv",
    "literature": LB / "LB06_Experimental_Candidate_Registry.csv",
    "literature_dedup": LB / "LB06_Deduplication_Receipt.json",
    "literature_contract": LB / "LB07_Final_M09A_Design_Contract.md",
    "explanation": FINAL / "F04_Final_Interpretation_Method_Registry.csv",
    "explanation_values": FINAL / "F04_Final_Model_SHAP_And_Contribution_Evidence.csv",
    "f05_rules": FINAL / "F05_Design_Rule_Evidence_Registry.csv",
    "f05_edits": FINAL / "F05_Final_Structure_Edit_Response.csv",
    "r04_contract": STAGE / "R04_Final_Screening_Contract.md",
    "design_menu": STAGE / "M09A_Fixed_Edit_Menu.json",
    "generator": Path(__file__),
    "tests": STAGE / "test_m09a_design.py",
}
MAX_NEW = 600
DOPO = Chem.MolFromSmarts("[P;R](=O)1Oc2ccccc2-c2ccccc21")
DOPO_REAGENT = "[*]P1(=O)Oc2ccccc2-c2ccccc21"
PERMITTED_ELEMENTS = frozenset(("C", "H", "N", "O", "P", "S", "B", "Si", "F", "Cl", "Br"))
FUNCTIONAL_SITES = {
    "Epoxide_Count": "[O;r3]1[C;r3][C;r3]1",
    "Phenolic_OH_Count": "[O;H1]-[c]",
    "Primary_Amine_Count": "[N;X3;H2;+0;!$(N-[C,S,P]=[O,S,N])]",
    "Secondary_Amine_Count": "[N;X3;H1;+0;!$(N-[C,S,P]=[O,S,N])]",
    "Carboxyl_Count": "[C](=[O])-[O;H1]",
    "Nonaromatic_Alkene_Count": "[C]=[C]",
}


def inside(path):
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"Input outside authorized project: {path}")
    return resolved


def relative(path):
    return inside(path).relative_to(ROOT).as_posix()


def sha(path):
    return hashlib.sha256(inside(path).read_bytes()).hexdigest()


def read_csv(path):
    with inside(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(inside(path).read_text(encoding="utf-8-sig"))


def json_cell(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def safe_output(name):
    target = STAGE / name
    if target.parent != STAGE or target.is_symlink():
        raise ValueError(f"Output must be a local file in {STAGE}: {name}")
    return target


def write_text(name, text):
    target = safe_output(name)
    partial = safe_output(name + ".part")
    partial.write_text(text, encoding="utf-8", newline="\n")
    partial.replace(target)


def write_json(name, data):
    write_text(name, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def write_csv(name, rows, fields=None):
    target = safe_output(name)
    partial = safe_output(name + ".part")
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    if not fields:
        raise ValueError(f"No explicit schema for empty CSV {name}")
    with partial.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(target)


def full_graph(smiles):
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.SanitizeMol(mol)
    return mol


def graph_keys(mol):
    exact = Chem.MolToSmiles(mol, isomericSmiles=True)
    no_stereo = Chem.Mol(mol)
    Chem.RemoveStereochemistry(no_stereo)
    # isomericSmiles=True retains isotope labels after removing only stereo.
    return exact, Chem.MolToSmiles(no_stereo, isomericSmiles=True)


def structural_id(canonical):
    return "DOPO-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def describe(smiles):
    mol = full_graph(smiles)
    if mol is None:
        raise ValueError("SMILES did not pass RDKit parsing and sanitization")
    exact, no_stereo = graph_keys(mol)
    if graph_keys(full_graph(exact))[0] != exact:
        raise ValueError("Isomeric canonical SMILES did not round trip")
    phosphorus = {match[0]: match for match in mol.GetSubstructMatches(DOPO)}
    external = []
    for index, match in sorted(phosphorus.items()):
        atom = mol.GetAtomWithIdx(index)
        external += [
            f"P-{neighbor.GetSymbol()}"
            for neighbor in atom.GetNeighbors()
            if neighbor.GetIdx() not in match
        ]
        if atom.GetTotalNumHs():
            external.append("P-H")
    fragments = Chem.GetMolFrags(mol, asMols=True)
    stereo = Chem.FindPotentialStereo(mol)
    mass = Descriptors.MolWt(mol)
    periodic = Chem.GetPeriodicTable()
    composition = Counter(atom.GetSymbol() for atom in Chem.AddHs(mol).GetAtoms())
    return {
        "Canonical_SMILES": exact,
        "No_Stereo_SMILES": no_stereo,
        "Structure_ID": structural_id(exact),
        "Formula": rdMolDescriptors.CalcMolFormula(mol),
        "Molecular_Weight": round(mass, 6),
        "Element_Counts": dict(sorted(composition.items())),
        "Element_Mass_Pct": {
            element: round(100 * count * periodic.GetAtomicWeight(element) / mass, 6)
            for element, count in sorted(composition.items())
        },
        "Isotopic_Atom_Count": sum(atom.GetIsotope() != 0 for atom in mol.GetAtoms()),
        "DOPO_Count": len(phosphorus),
        "External_PX_Bonds": sorted(external),
        "Fragment_Count": len(fragments),
        "Formal_Charge": Chem.GetFormalCharge(mol),
        "Fragment_Charges": sorted(Chem.GetFormalCharge(fragment) for fragment in fragments),
        "Fragment_SMILES": sorted(Chem.MolToSmiles(fragment) for fragment in fragments),
        "Stereo_Specified_Count": sum(item.specified == Chem.StereoSpecified.Specified for item in stereo),
        "Stereo_Unspecified_Count": sum(item.specified != Chem.StereoSpecified.Specified for item in stereo),
        "Murcko_Scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
        **{
            name: len(mol.GetSubstructMatches(Chem.MolFromSmarts(smarts)))
            for name, smarts in FUNCTIONAL_SITES.items()
        },
    }


class StructureIndex:
    def __init__(self):
        self.by_no_stereo = defaultdict(list)

    def add(self, source, identifier, field, structure):
        self.by_no_stereo[structure["No_Stereo_SMILES"]].append({
            "Reference_Class": source,
            "Reference_ID": identifier,
            "Reference_Field": field,
            "Reference_Canonical_SMILES": structure["Canonical_SMILES"],
        })

    def matches(self, structure):
        return [
            dict(entry, Match=(
                "EXACT" if entry["Reference_Canonical_SMILES"] == structure["Canonical_SMILES"]
                else "STEREO_ONLY"
            ))
            for entry in self.by_no_stereo[structure["No_Stereo_SMILES"]]
        ]


def add_index(index, reference_class, rows, id_column, fields):
    parsed = Counter()
    for row in rows:
        for field in fields:
            smiles = row[field]
            if not smiles:
                continue
            mol = full_graph(smiles)
            if mol is None:
                raise ValueError(f"Reference graph not parseable: {reference_class}/{row[id_column]}/{field}")
            exact, no_stereo = graph_keys(mol)
            index.add(reference_class, row[id_column], field, {
                "Canonical_SMILES": exact, "No_Stereo_SMILES": no_stereo,
            })
            parsed[field] += 1
    return dict(parsed)


def new_rejection(structure, expected_dopo):
    reasons = []
    if structure["DOPO_Count"] != expected_dopo:
        reasons.append("unexpected_DOPO_core_count")
    if structure["Fragment_Count"] != 1 or structure["Formal_Charge"] != 0:
        reasons.append("charged_or_multifragment")
    if set(structure["Element_Counts"]) - PERMITTED_ELEMENTS:
        reasons.append("element_outside_fixed_menu")
    if structure["Isotopic_Atom_Count"]:
        reasons.append("unexpected_isotope")
    return reasons


def connect_fragment(mol, anchor, fragment_smiles):
    fragment = full_graph(fragment_smiles)
    offset = mol.GetNumAtoms()
    product = Chem.RWMol(Chem.CombineMols(mol, fragment))
    product.AddBond(anchor, offset, Chem.BondType.SINGLE)
    return product


def edit(parent, operation, atoms, variant):
    product = Chem.RWMol(parent)
    if operation == "add_dopo":
        distal, proximal = atoms
        old_bond = product.GetBondBetweenAtoms(distal, proximal)
        old_bond.SetBondType(Chem.BondType.SINGLE)
        old_bond.SetStereo(Chem.BondStereo.STEREONONE)
        for endpoint in atoms:
            for bond in product.GetAtomWithIdx(endpoint).GetBonds():
                if bond.GetBondDir() in (Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT):
                    bond.SetBondDir(Chem.BondDir.NONE)
        offset = product.GetNumAtoms()
        product = connect_fragment(product, distal, DOPO_REAGENT)
        # Replace the fragment's dummy attachment with the parent distal carbon.
        product.RemoveBond(distal, offset)
        product.AddBond(distal, offset + 1, Chem.BondType.SINGLE)
        product.RemoveAtom(offset)
    elif operation == "bridge":
        left, *removed, right = atoms
        new_fragment = full_graph(variant)
        offset = product.GetNumAtoms()
        product = Chem.RWMol(Chem.CombineMols(product, new_fragment))
        dummies = [atom.GetIdx() for atom in new_fragment.GetAtoms() if atom.GetAtomicNum() == 0]
        if len(dummies) != 2:
            raise ValueError("Bridge template must have exactly two explicit anchors")
        for anchor, dummy in zip((left, right), dummies):
            neighbor = new_fragment.GetAtomWithIdx(dummy).GetNeighbors()[0].GetIdx()
            product.AddBond(anchor, offset + neighbor, Chem.BondType.SINGLE)
        for index in sorted(removed + [offset + idx for idx in dummies], reverse=True):
            product.RemoveAtom(index)
    elif operation == "atom":
        (target,) = atoms
        edited = product.GetAtomWithIdx(target)
        edited.SetAtomicNum(Chem.GetPeriodicTable().GetAtomicNumber(variant))
        edited.SetNumExplicitHs(0)
        edited.SetNoImplicit(False)
    elif operation == "append":
        (anchor,) = atoms
        product = connect_fragment(product, anchor, variant)
    elif operation == "remove_glycidyl":
        _, *removed = atoms
        for index in sorted(removed, reverse=True):
            product.RemoveAtom(index)
    else:
        raise ValueError(f"Unknown operation: {operation}")
    Chem.SanitizeMol(product)
    Chem.AssignStereochemistry(product, cleanIt=True, force=True)
    return Chem.MolToSmiles(product, canonical=False, isomericSmiles=True)


def load_sources():
    lb06 = read_json(PATHS["literature_dedup"])
    for name in ("training", "groups", "training_freeze", "master", "export", "flux35", "flux50"):
        path = PATHS[name]
        if sha(path) != lb06["Input_SHA256"][relative(path)]:
            raise ValueError(f"Frozen identity does not match signed LB06 receipt: {relative(path)}")
    training = read_csv(PATHS["training"])
    groups = read_csv(PATHS["groups"])
    master = read_csv(PATHS["master"])
    literature = read_csv(PATHS["literature"])
    eligible = [row for row in master if row["Screening_Eligible"] == "True"]
    eligible_ids = {row["Candidate_ID"] for row in eligible}
    if (len(training), len(groups), len(master), len(eligible), len(literature)) != (599, 599, 612, 409, 11):
        raise ValueError("Source row counts do not match freeze")
    if len(eligible_ids) != 409 or Counter(row["Source_Type"] for row in eligible) != {"designed": 355, "pubchem": 54}:
        raise ValueError("Historical eligible cohort identity changed")
    if Counter(row["Source_Type"] for row in master) != {"training_seed": 138, "designed": 420, "pubchem": 54}:
        raise ValueError("Historical source classes do not match the LB06 receipt")
    if {row["Record_ID"] for row in training} != {row["Record_ID"] for row in groups}:
        raise ValueError("Group-B membership and frozen training record lists differ")
    if len(set(row["Reference"] for row in training)) != 130:
        raise ValueError("Frozen training source count changed")
    for grid_name in ("flux35", "flux50"):
        if {row["Candidate_ID"] for row in read_csv(PATHS[grid_name])} != eligible_ids:
            raise ValueError(f"The eligible list differs from {grid_name}")

    index = StructureIndex()
    parsed = {
        "Frozen_Training": add_index(index, "Frozen_Training", training, "Record_ID",
                                    ("SMILES_main", "SMILES_co", "SMILES_Curing_Agent")),
        "Frozen_Training_Actual_Material": add_index(index, "Frozen_Training_Actual_Material", groups, "Record_ID",
                                                    ("Actual_Material_SMILES",)),
        "Historical_612": add_index(index, "Historical_612", master, "Candidate_ID",
                                    ("Canonical_SMILES", "Model_Identity_SMILES")),
        "Historical_409": add_index(index, "Historical_409", eligible, "Candidate_ID", ("Canonical_SMILES",)),
        "Experimental_11": add_index(index, "Experimental_11", literature, "Source_Molecule_ID",
                                    ("Canonical_Isomeric_SMILES",)),
    }
    if (parsed["Historical_612"]["Canonical_SMILES"],
        parsed["Historical_409"]["Canonical_SMILES"],
        parsed["Experimental_11"]["Canonical_Isomeric_SMILES"]) != (612, 409, 11):
        raise ValueError("Incomplete exact graph references")
    if parsed["Frozen_Training"] != lb06["Training_Parsed_Slots"]:
        raise ValueError("Frozen component coverage differs from the LB06 receipt")

    dataset = {"Rows": {"Frozen_Training": 599, "Historical_612": 612, "Historical_409": 409, "Experimental_11": 11},
               "Graph_Field_Parsed_Slots": parsed,
               "Training_Literature_Sources": 130,
               "Historical_Eligible_Verified_In_Both_Flux_Grids": True}
    return training, eligible, literature, index, dataset


def role_for_historical(row, structure):
    text = row["Preparation_Method"].strip().lower()
    if structure["Fragment_Count"] > 1 or structure["Formal_Charge"]:
        return "Ionic_or_Multicomponent"
    if "co-curing" in text:
        return "Reactive_Co_Curing"
    if "secondary crosslinking" in text:
        return "Reactive_Secondary_Crosslinking"
    if "reactive" in text:
        return "Reactive"
    if "additive" in text:
        if any(structure[key] for key in ("Epoxide_Count", "Primary_Amine_Count", "Carboxyl_Count")):
            return "Role_Needs_Confirmation"
        return "Additive"
    return "Role_Needs_Confirmation"


def heritage_registration(eligible, literature, index):
    unique = {}
    for source_key, items in (("master", eligible), ("literature", literature)):
        for item in items:
            published = source_key == "literature"
            raw = item["Source_Recorded_SMILES"] if published else (item["SMILES_raw"] or item["Canonical_SMILES"])
            expected = item["Canonical_Isomeric_SMILES"] if published else item["Canonical_SMILES"]
            structure = describe(expected)
            if published and (structure["Structure_ID"] != item["Structure_ID"] or describe(raw)["Canonical_SMILES"] != expected):
                raise ValueError(f"Published raw/canonical or ID discrepancy: {item['Candidate_Name']}")
            role = item["Material_Role"] if published else role_for_historical(item, structure)
            source = item["Candidate_Category"] if published else (
                "Historical_Designed" if item["Source_Type"] == "designed" else "PubChem"
            )
            candidate_id = item["Source_Molecule_ID"] if published else item["Candidate_ID"]
            source_record = (item["Structure_Record"] + " | " + item["Publication_Locator"]) if published else (
                relative(PATHS[source_key]) + f":Candidate_ID={candidate_id}"
            )
            role_evidence = item["Role_And_Identity_Notes"] if published else (
                f"Inherited V5 preparation proposal {item['Preparation_Method']}; "
                f"historical reactive-group label {item['Reactive_Group'] or 'unspecified'}. "
                "No experimental role inferred from V5 screening eligibility."
            )
            entry = {
                **structure,
                "Candidate_ID": candidate_id,
                "Candidate_Name": item["Candidate_Name"],
                "Raw_SMILES": raw,
                "Material_Role": role,
                "Role_Evidence": role_evidence,
                "Source_Class": source,
                "Source_Identifier": item["Source_Identifier"] if published else item["Reference_ID"],
                "Source_Record": source_record,
                "Publication_Record_IDs": item["Existing_Positive_External_Record_IDs"] if published else "",
                "Experimental_Evidence": "Published_Parent_Own_Conditions" if published else "Missing_Evidence",
                "Admission_Identity_Status": "Confirmed_Compliant" if structure["DOPO_Count"] else "Confirmed_Issue",
            }
            key = structure["Canonical_SMILES"]
            source_record = {field: entry[field] for field in ("Candidate_ID", "Candidate_Name", "Source_Class",
                             "Source_Identifier", "Source_Record", "Material_Role", "Role_Evidence", "Raw_SMILES")}
            if key in unique:
                previous = unique[key]
                if previous["Material_Role"] != role:
                    entry["Material_Role"] = "Role_Needs_Confirmation"
                entry["Source_Aliases"] = previous["Source_Aliases"] + [source_record]
            else:
                entry["Source_Aliases"] = [source_record]
            entry["Graph_Reference_Matches"] = index.matches(structure)
            conflicts = [match for match in entry["Graph_Reference_Matches"]
                         if match["Match"] == "STEREO_ONLY" and
                         match["Reference_Class"] in {"Historical_409", "Experimental_11"}]
            entry["Identity_Review_Flag"] = "Potential_Risk" if conflicts else "Not_Applicable"
            unique[key] = entry
    return list(unique.values())


def all_parents(training, eligible, literature):
    parents = {}
    for row in training:
        identifier = row["Record_ID"]
        if row["SMILES_main"]:
            parents[identifier] = {
                "Source_Class": "Training_Reference", "Parent_Name": row["FR_main"],
                "Parent_Raw_SMILES": row["SMILES_main"], "Parent_Source_Identifier": row["Reference"],
                "Parent_Source_Record": relative(PATHS["training"]) + f":Record_ID={identifier}; SMILES_main",
                "Parent_Material_Role": row["Preparation_Method"],
            }
    for row in eligible:
        identifier = row["Candidate_ID"]
        parents[identifier] = {
            "Source_Class": "Historical_Designed" if row["Source_Type"] == "designed" else "PubChem",
            "Parent_Name": row["Candidate_Name"], "Parent_Raw_SMILES": row["Canonical_SMILES"],
            "Parent_Source_Identifier": row["Reference_ID"],
            "Parent_Source_Record": relative(PATHS["master"]) + f":Candidate_ID={identifier}; Canonical_SMILES",
            "Parent_Material_Role": row["Preparation_Method"],
        }
    for row in literature:
        identifier = row["Source_Molecule_ID"]
        parents[identifier] = {
            "Source_Class": row["Candidate_Category"], "Parent_Name": row["Candidate_Name"],
            "Parent_Raw_SMILES": row["Source_Recorded_SMILES"], "Parent_Source_Identifier": row["Source_Identifier"],
            "Parent_Source_Record": row["Structure_Record"] + " | " + row["Publication_Locator"],
            "Parent_Material_Role": row["Material_Role"],
        }
    return parents


def potential_sites(parent, item):
    query = Chem.MolFromSmarts(item["SMARTS"])
    if query is None:
        raise ValueError(f"Invalid edit SMARTS {item['SMARTS']}")
    core_atoms = {atom for match in parent.GetSubstructMatches(DOPO) for atom in match}
    sites = set()
    for match in parent.GetSubstructMatches(query, uniquify=False):
        all_positions = [item["Atom_Positions"]]
        all_positions.extend([index] for index in item.get("Additional_Single_Site_Positions", []))
        for positions in all_positions:
            site = tuple(match[index] for index in positions)
            if item.get("Non_DOPO_Only") and any(atom in core_atoms for atom in site):
                continue
            if item["Operation"] == "bridge" and site[0] > site[-1]:
                continue
            if item["Operation"] == "bridge":
                site = site[:1] + tuple(sorted(site[1:-1])) + site[-1:]
            sites.add(site)
    return sorted(sites)


def plan_edits(menu, parents):
    planned = []
    for family in menu["Families"]:
        for parent_id in sorted({pid for item in family["Items"] for pid in item["Parents"]}):
            parent_record = parents[parent_id]
            structure = describe(parent_record["Parent_Raw_SMILES"])
            parent = full_graph(structure["Canonical_SMILES"])
            if parent_record["Source_Class"] == "Published_Experimental_Literature" and structure["Fragment_Count"] > 1:
                raise ValueError(f"Multifragment parent outside authorized edit menu: {parent_id}")
            for item in family["Items"]:
                if parent_id not in item["Parents"]:
                    continue
                sites = potential_sites(parent, item)
                if not sites:
                    raise ValueError(f"No site resolved for pinned parent {parent_id} with {family['Rule_ID']}")
                for site in sites:
                    for variant in item["Variants"]:
                        planned.append({
                            "Batch_ID": menu["Batch"],
                            "Rule_ID": family["Rule_ID"],
                            "F05_Rule_ID": family["F05_Rule_ID"],
                            "F05_Pair_IDs": "|".join(family["F05_Pair_IDs"]),
                            "Parent_ID": parent_id,
                            **parent_record,
                            "Parent_Structure_ID": structure["Structure_ID"],
                            "Parent_Canonical_SMILES": structure["Canonical_SMILES"],
                            "Parent_Murcko_Scaffold": structure["Murcko_Scaffold"],
                            "Parent_Formula": structure["Formula"],
                            "Parent_Molecular_Weight": structure["Molecular_Weight"],
                            "Parent_Element_Counts": structure["Element_Counts"],
                            "Parent_Functionality": {name: structure[name] for name in FUNCTIONAL_SITES},
                            "Parent_DOPO_Count": structure["DOPO_Count"],
                            "Parent_External_PX_Bonds": structure["External_PX_Bonds"],
                            "Edit_Site_SMARTS": item["SMARTS"],
                            "Canonical_Parent_Atom_Indices_0_Based": list(site),
                            "Edit_Operation": item["Operation"],
                            "Edit_Variant": variant,
                            "Expected_DOPO_Count": structure["DOPO_Count"] + item["DOPO_Change"],
                            "Proposed_Material_Role": item["Role"],
                            "Synthesis_Rationale": item["Rationale"],
                            "Evidence_Limit": item["Limit"],
                        })
    for order, entry in enumerate(planned, start=1):
        entry["Edit_ID"] = f"V6M09A-E{order:04d}"
        entry["Generation_Order"] = order
    return planned


def evidence_rows(menu):
    f04 = read_csv(PATHS["explanation"])
    f05_rules = read_csv(PATHS["f05_rules"])
    f05_edits = read_csv(PATHS["f05_edits"])
    f04_by_task = {row["Task"]: row for row in f04}
    source_rows = []
    for family in menu["Families"]:
        rule = family["F05_Rule_ID"]
        for row in f05_edits:
            if row["Pair_ID"] not in family["F05_Pair_IDs"]:
                continue
            f04_row = f04_by_task[row["Task"]]
            evidence = next(e for e in f05_rules if e["Task"] == row["Task"] and e["Rule_ID"] == rule)
            if row["Model_ID"] != f04_row["Model_ID"] or row["Model_SHA256"] != f04_row["Model_SHA256"]:
                raise ValueError(f"F04/F05 model evidence identity differs for {row['Task']}")
            source_rows.append({
                "Design_Rule_ID": family["Rule_ID"],
                "Design_Dimension": family["Dimension"],
                "LB07_Contract": relative(PATHS["literature_contract"]),
                "F04_Source": relative(PATHS["explanation"]),
                "F04_Detailed_Source": relative(PATHS["explanation_values"]),
                "F04_Method": f04_row["Method"],
                "F04_Limit": f04_row["Limit"],
                "F05_Source": relative(PATHS["f05_edits"]),
                "F05_Rule_Source": relative(PATHS["f05_rules"]),
                "F05_Rule_ID": rule,
                "F05_Pair_ID": row["Pair_ID"],
                "Task": row["Task"],
                "Model_ID": row["Model_ID"],
                "Model_SHA256": row["Model_SHA256"],
                "F05_Original_Edit": row["Edit"],
                "Observed_Direction": row["Response_Direction"],
                "Observed_Prediction_Delta_B_Minus_A": row["Delta_B_Minus_A"],
                "Observed_Unit": row["Unit_A"],
                "Reference_Recipe_ID": row["Recipe_Record_ID"],
                "Route_A": row["Route_A"],
                "Route_B": row["Route_B"],
                "AD_Status_A": row["AD_Status_A"],
                "AD_Status_B": row["AD_Status_B"],
                "F05_Response_Status": row["Response_Status"],
                "F05_Failure_A": row["Failure_A"],
                "F05_Failure_B": row["Failure_B"],
                "Reason": row["Chemistry_Rationale"],
                "Limit": evidence["Limit"],
                "Use_In_Generation": "Local edit hypothesis across predeclared sites; direction and magnitude do not score candidates.",
                "Status": "Potential_Risk" if row["Delta_B_Minus_A"] else "Missing_Evidence",
            })
    if {row["Design_Rule_ID"] for row in source_rows} != {entry["Rule_ID"] for entry in menu["Families"]}:
        raise ValueError("One or more menu families lack traceable F05 evidence")
    return source_rows


def lock_inputs(menu, planned, source_receipt):
    path = safe_output("M09A_Pre_Generation_Lock.json")
    lock = {
        "Required_Preceding_Stage": "R04",
        "RDKit": rdBase.rdkitVersion,
        "Rules": menu,
        "References": source_receipt,
        "Input_SHA256": {relative(path): sha(path) for path in PATHS.values()},
        "Fixed_Edit_Sequence": planned,
        "Unique_New_Limit": MAX_NEW,
        "Inference_Calls_Before_Generation": 0,
    }
    if path.exists():
        if read_json(path) != lock:
            raise ValueError("Existing M09-A input lock and current inputs differ")
    else:
        write_json(path.name, lock)
    return lock


def product_event(entry):
    try:
        parent = full_graph(entry["Parent_Canonical_SMILES"])
        raw = edit(parent, entry["Edit_Operation"], entry["Canonical_Parent_Atom_Indices_0_Based"], entry["Edit_Variant"])
        product = describe(raw)
    except (RuntimeError, ValueError) as error:
        return {
            "Edit_ID": entry["Edit_ID"], "Rule_ID": entry["Rule_ID"], "Parent_ID": entry["Parent_ID"],
            "Raw_SMILES": locals().get("raw", ""), "Status": "Confirmed_Issue",
            "Decision": "REJECTED_CHEMICAL_VALIDITY", "Reason": str(error),
        }
    reasons = new_rejection(product, entry["Expected_DOPO_Count"])
    role = entry["Proposed_Material_Role"]
    if role == "Reactive_Epoxy_Phenolic" and (product["Epoxide_Count"], product["Phenolic_OH_Count"]) != (1, 1):
        reasons.append("unexpected_glycidyl_phenol_identity")
    if entry["Edit_Operation"] == "add_dopo" and (product["Nonaromatic_Alkene_Count"] !=
                                               entry["Parent_Functionality"]["Nonaromatic_Alkene_Count"] - 1):
        reasons.append("selected_alkene_not_consumed")
    return {
        "Edit_ID": entry["Edit_ID"], "Rule_ID": entry["Rule_ID"], "Parent_ID": entry["Parent_ID"],
        "Raw_SMILES": raw, **product, "Status": "Confirmed_Issue" if reasons else "Confirmed_Compliant",
        "Decision": "REJECTED_CHEMICAL_VALIDITY" if reasons else "VALID_GRAPH",
        "Reason": "|".join(reasons),
    }


def batch_events(planned, lock):
    lock_stamp = sha(safe_output("M09A_Pre_Generation_Lock.json"))
    results = []
    batch_log = []
    for rule in dict.fromkeys(entry["Rule_ID"] for entry in planned):
        program = [entry for entry in planned if entry["Rule_ID"] == rule]
        path = safe_output(f"M09A_B01_{rule}_Checkpoint.json")
        plan_ids = [entry["Edit_ID"] for entry in program]
        signature = {
            "Schema": 1, "Rule_ID": rule, "Batch_ID": lock["Rules"]["Batch"],
            "Pre_Generation_Lock_SHA256": lock_stamp, "Ordered_Edit_IDs": plan_ids,
        }
        if path.exists():
            body = read_json(path)
            if any(body[key] != value for key, value in signature.items()):
                raise ValueError(f"Existing batch checkpoint has a different signature: {path.name}")
        else:
            body = dict(signature, Events=[product_event(entry) for entry in program])
            write_json(path.name, body)
        expected_ids = [entry["Edit_ID"] for entry in body["Events"]]
        if expected_ids != plan_ids:
            raise ValueError(f"Existing batch checkpoint has an incomplete event list: {path.name}")
        results.extend(body["Events"])
        batch_log.append({
            "Rule_ID": rule, "Batch_ID": lock["Rules"]["Batch"], "Attempts": len(program),
            "Checkpoint": path.name, "SHA256": sha(path),
            "Chemical_Valid_Proposals": sum(event["Decision"] == "VALID_GRAPH" for event in body["Events"]),
            "Chemical_Rejects": sum(event["Decision"] != "VALID_GRAPH" for event in body["Events"]),
            "Model_Inference_Calls": 0,
        })
    return results, batch_log


def confirm_candidates(events, planned, index):
    plan = {entry["Edit_ID"]: entry for entry in planned}
    proposals = [event for event in events if event["Decision"] == "VALID_GRAPH"]
    for event in proposals:
        index.add("M09A_Design_Batch", event["Edit_ID"], "Canonical_SMILES", event)
    new = {}
    for event in events:
        if event["Decision"] != "VALID_GRAPH":
            continue
        entry = plan[event["Edit_ID"]]
        matches = [match for match in index.matches(event) if match["Reference_ID"] != event["Edit_ID"]]
        event["Graph_Reference_Matches"] = matches
        exact_known = [match for match in matches if match["Match"] == "EXACT" and
                       match["Reference_Class"] != "M09A_Design_Batch"]
        stereo_only = [match for match in matches if match["Match"] == "STEREO_ONLY"]
        canonical = event["Canonical_SMILES"]
        if exact_known:
            event.update(Decision="EXACT_REFERENCE_DUPLICATE",
                         Reason="Existing full isomeric graph; edit retained as provenance only")
        elif stereo_only:
            event.update(Decision="STEREO_IDENTITY_WITHHELD", Status="Pending_Authorization",
                         Reason="Only stereo differs from a reference or another proposal; defer until stereo evidence")
        elif canonical in new:
            event.update(Decision="EXACT_BATCH_DUPLICATE", Reason="Equivalent graph on another locked edit path")
            new[canonical]["Edit_IDs"].append(event["Edit_ID"])
            new[canonical]["Parent_IDs"].append(event["Parent_ID"])
            new[canonical]["Rule_IDs"].append(event["Rule_ID"])
        elif len(new) == MAX_NEW:
            event.update(Decision="BUDGET_CAP", Status="Not_Applicable", Reason="Authorized uniqueness cap reached")
        else:
            event.update(Decision="NEW_UNIQUE", Reason="Passed RDKit and independent whole-graph reference comparisons")
            candidate_id = f"V6M09A-{len(new) + 1:04d}"
            chemistry = {field: event[field] for field in ("Canonical_SMILES", "Structure_ID", "Formula", "No_Stereo_SMILES",
                         "Molecular_Weight", "Element_Counts", "Element_Mass_Pct", "DOPO_Count", "External_PX_Bonds",
                         "Fragment_Count", "Formal_Charge", "Fragment_Charges", "Fragment_SMILES", "Isotopic_Atom_Count",
                         "Stereo_Specified_Count", "Stereo_Unspecified_Count", "Murcko_Scaffold", *FUNCTIONAL_SITES)}
            new[canonical] = {
                **chemistry, "Candidate_ID": candidate_id,
                "Candidate_Name": f"{entry['Parent_Name']} derivative {candidate_id}",
                "Raw_SMILES": event["Raw_SMILES"],
                "Source_Class": "V6_New_Designed",
                "Material_Role": entry["Proposed_Material_Role"],
                "Source_Identifier": entry["Parent_Source_Identifier"],
                "Source_Record": entry["Parent_Source_Record"],
                "Role_Evidence": entry["Evidence_Limit"],
                "Experimental_Evidence": "Missing_Evidence",
                "Publication_Record_IDs": "",
                "Admission_Identity_Status": "Confirmed_Compliant",
                "Identity_Review_Flag": "Not_Applicable",
                "Edit_IDs": [event["Edit_ID"]],
                "Parent_IDs": [event["Parent_ID"]],
                "Rule_IDs": [event["Rule_ID"]],
                "Synthesis_Rationale": entry["Synthesis_Rationale"],
                "Synthesis_Status": "Potential_Risk",
                "Synthesis_Evidence_Limit": entry["Evidence_Limit"],
                "Purity_Stereo_Evidence": "Missing_Evidence",
                "BDE_Compound_Match": "Missing_Evidence",
            }
    return list(new.values())


def tabular(rows):
    return [{key: json_cell(value) if isinstance(value, (dict, list)) else value for key, value in row.items()}
            for row in rows]


def registration_audit(rows):
    return [
        {
            **{field: row[field] for field in ("Structure_ID", "Candidate_ID", "Source_Class", "Raw_SMILES", "Canonical_SMILES",
               "No_Stereo_SMILES", "DOPO_Count", "External_PX_Bonds", "Formula", "Element_Counts", "Element_Mass_Pct",
               "Fragment_Count", "Formal_Charge", "Fragment_Charges", "Isotopic_Atom_Count", "Stereo_Specified_Count",
               "Stereo_Unspecified_Count")},
            "Decision": "INHERITED_REGISTRATION",
            "Graph_Reference_Matches": row["Graph_Reference_Matches"],
            "Status": row["Admission_Identity_Status"],
            "Reason": "Source registration preserved; reference overlap is not a new design claim",
        }
        for row in rows
    ]


def equivalent_weight(row, count):
    return round(row["Molecular_Weight"] / count, 6) if count else ""


def role_rows(candidates):
    rows = []
    for row in candidates:
        role = row["Material_Role"]
        pathway = "Eligible_For_Formulation_Review" if role == "Additive" else "Separate_Role_Contract_Required"
        if row["Admission_Identity_Status"] != "Confirmed_Compliant" or row["Identity_Review_Flag"] == "Potential_Risk":
            pathway = "Structure_Identity_Review_Required"
        rows.append({
            "Structure_ID": row["Structure_ID"],
            "Candidate_ID": row["Candidate_ID"],
            "Source_Class": row["Source_Class"],
            "Material_Role": role,
            "Role_Evidence": row["Role_Evidence"],
            "Ordinary_Additive_Pathway": pathway,
            "Formal_Screening_Admission": "Pending_M09B_Input_Contract",
            "Experimental_Evidence": row["Experimental_Evidence"],
            "Epoxide_Count": row["Epoxide_Count"],
            "Phenolic_OH_Count": row["Phenolic_OH_Count"],
            "Primary_Amine_Count": row["Primary_Amine_Count"],
            "Secondary_Amine_Count": row["Secondary_Amine_Count"],
            "Carboxyl_Count": row["Carboxyl_Count"],
            "Nominal_Epoxy_Equivalent_g_per_mol_site": equivalent_weight(row, row["Epoxide_Count"]),
            "Nominal_Phenolic_Equivalent_g_per_mol_site": equivalent_weight(row, row["Phenolic_OH_Count"]),
            "Nominal_Amine_H_Equivalent_g_per_mol_site": equivalent_weight(
                row, 2 * row["Primary_Amine_Count"] + row["Secondary_Amine_Count"]),
            "Equivalents_Limit": "Structure-derived site count and formula mass. Availability and curing activity require chemical or formulation evidence.",
            "Measured_Equivalents": "Missing_Evidence",
            "Role_Dependent_Input_Condition": "R04 and M09-B ordinary additive recipe with legal endpoint inputs" if role == "Additive"
            else "Independent material-role and recipe contract, including relevant reactive equivalents and matrix compatibility",
            "Status": "Potential_Risk" if pathway != "Eligible_For_Formulation_Review" else "Pending_Authorization",
        })
    return rows


def verify_freeze(freeze):
    for relative_path, expected in freeze["Input_SHA256"].items():
        if sha(ROOT / relative_path) != expected:
            raise ValueError(f"Frozen M09-A input differs: {relative_path}")
    for file_name, expected in freeze["Artifact_SHA256"].items():
        if sha(safe_output(file_name)) != expected:
            raise ValueError(f"Frozen M09-A artifact differs: {file_name}")
    combined = read_csv(safe_output("M09A_Combined_Candidate_Library.csv"))
    new = read_csv(safe_output("M09A_New_Candidate_Library.csv"))
    if len(combined) != freeze["Combined_Exact_Registration_Count"] or len(new) != freeze["New_Unique_Count"]:
        raise ValueError("Frozen registration count mismatch")
    if len(new) > MAX_NEW or len({row["Structure_ID"] for row in combined}) != len(combined):
        raise ValueError("Frozen registration identity/cap mismatch")
    for row in combined:
        description = describe(row["Canonical_SMILES"])
        if (description["Canonical_SMILES"] != row["Canonical_SMILES"]
                or description["Structure_ID"] != row["Structure_ID"]):
            raise ValueError(f"Frozen full graph identity differs: {row['Candidate_ID']}")
    salt = next(row for row in combined if row["Candidate_Name"] == "[DAmim]Ps")
    if json.loads(salt["Fragment_Charges"]) != [-1, 1] or salt["Material_Role"] != "Ionic_Reactive":
        raise ValueError("The published full ionic identity changed")


def make_report(lock, inherited, new, combined, events, roles):
    by_rule = Counter((event["Rule_ID"], event["Decision"]) for event in events)
    rule_counts = "\n".join(
        f"- **{rule}** 生成记录 {sum(n for (r, _), n in by_rule.items() if r == rule)} 条"
        f"。新增唯一 {by_rule[(rule, 'NEW_UNIQUE')]} 个"
        f"。参照重复 {by_rule[(rule, 'EXACT_REFERENCE_DUPLICATE')]} 条"
        f"。批内重复 {by_rule[(rule, 'EXACT_BATCH_DUPLICATE')]} 条"
        f"。立体证据待核 {by_rule[(rule, 'STEREO_IDENTITY_WITHHELD')]} 条"
        f"。化学合法性拒绝 {by_rule[(rule, 'REJECTED_CHEMICAL_VALIDITY')]} 条。"
        for rule in dict.fromkeys(event["Rule_ID"] for event in events)
    )
    ordinary = sum(row["Ordinary_Additive_Pathway"] == "Eligible_For_Formulation_Review" for row in roles)
    new_ordinary = sum(row["Source_Class"] == "V6_New_Designed" and
                       row["Ordinary_Additive_Pathway"] == "Eligible_For_Formulation_Review" for row in roles)
    return f"""# M09-A 候选设计与结构库冻结

在 R04 合同签名后登记 {len(inherited)} 个历史及文献唯一结构。固定菜单生成 {len(events)} 条结构编辑记录，通过完整规范图核验及去重的新增候选为 {len(new)} 个。联合库冻结为 {len(combined)} 个唯一 Structure_ID。父体及有限编辑菜单已穷尽，新增总数低于授权上限 {MAX_NEW}。本阶段的模型预测、排名、性能模型拟合、校准器拟合和统计适用域拟合均为零。 [生成前锁](M09A_Pre_Generation_Lock.json) · [冻结回执](M09A_Candidate_Freeze.json) · [批次日志](M09A_Batch_Log.csv)

## 编辑证据

{rule_counts}

设计依据为冻结的 F04 解释和 F05 七组局部模型对照。台账保留方向、固定计算配方的实际部署路由、证据缺口及硬拒绝。F05 的响应只定义拟检验的结构维度。新候选的合成、稳定性、立体纯度、材料角色和性能须由各自的证据验证。 [设计证据](M09A_Design_Evidence_Registry.csv) · [父体与位点](M09A_Parent_And_Edit_Registry.csv)

## 结构身份

使用 RDKit {lock['RDKit']} 检查价态、芳香性、实际 DOPO 中心、环外 P–X、片段、形式电荷、元素及立体状态。比较 599 条冻结训练记录的主剂、协同剂、固化剂及另有身份记录，并比较历史 612 项主表条目、其在双热流网格共同注册的 409 项子集及 11 个实验结构。保留完整异构体 SMILES，其 SHA-256 生成 Structure_ID。按仅移除立体标识的图另行复核重复。批内等价编辑合并谱系。新颖性范围为这些项目参照集合。 [去重账本](M09A_Chemical_Validity_And_Deduplication.csv) · [联合库](M09A_Combined_Candidate_Library.csv)

## 材料角色与后续准入

有 {ordinary} 个结构可提交 M09-B 普通添加型配方复核，其中新增结构 {new_ordinary} 个。角色基于已登记用法或可核的结构假设。实际准入仍需要合法配方、试验条件和端点路由。反应型、离子型及角色待核候选保留身份并需要各自合同。理论位点当量由公式质量和结构计数得出。文献实验及对应使用条件只属于原结构。[DAmim]Ps 保留完整咪唑鎓–丙磺酸盐与片段电荷。 [材料角色](M09A_Candidate_Role_And_Admission.csv) · [新增库](M09A_New_Candidate_Library.csv)
"""


def run():
    freeze_path = safe_output("M09A_Candidate_Freeze.json")
    if freeze_path.exists():
        freeze = read_json(freeze_path)
        verify_freeze(freeze)
        return freeze
    if not PATHS["r04_contract"].is_file():
        raise RuntimeError("R04 signed screening contract must exist before M09-A generation")
    training, eligible, literature, index, source_receipt = load_sources()
    menu = read_json(PATHS["design_menu"])
    planned = plan_edits(menu, all_parents(training, eligible, literature))
    source_evidence = evidence_rows(menu)
    lock = lock_inputs(menu, planned, source_receipt)
    inherited = heritage_registration(eligible, literature, index)
    events, batch_log = batch_events(planned, lock)
    new = confirm_candidates(events, planned, index)
    combined = inherited + new
    roles = role_rows(combined)
    if len({row["Structure_ID"] for row in combined}) != len(combined):
        raise ValueError("Combined candidate full-graph IDs are not unique")
    ordered_plan = {row["Edit_ID"]: row for row in planned}
    by_graph = {row["Canonical_SMILES"]: row["Candidate_ID"] for row in combined}
    for event in events:
        entry = ordered_plan[event["Edit_ID"]]
        entry["Result_Candidate_ID"] = by_graph.get(event.get("Canonical_SMILES"), "")
        entry["Result_Structure_ID"] = event.get("Structure_ID", "")
        entry["Result_Decision"] = event["Decision"]
        if "Element_Counts" in event:
            names = event["Element_Counts"].keys() | entry["Parent_Element_Counts"].keys()
            entry["Element_Count_Change"] = {
                name: event["Element_Counts"].get(name, 0) - entry["Parent_Element_Counts"].get(name, 0) for name in sorted(names)
                if event["Element_Counts"].get(name, 0) != entry["Parent_Element_Counts"].get(name, 0)
            }
            entry["Molecular_Weight_Change"] = round(event["Molecular_Weight"] - entry["Parent_Molecular_Weight"], 6)
            entry["Result_Murcko_Scaffold"] = event["Murcko_Scaffold"]
            entry["Result_External_PX_Bonds"] = event["External_PX_Bonds"]
    files = {
        "M09A_Design_Evidence_Registry.csv": source_evidence,
        "M09A_Parent_And_Edit_Registry.csv": planned,
        "M09A_New_Candidate_Library.csv": new,
        "M09A_Combined_Candidate_Library.csv": combined,
        "M09A_Chemical_Validity_And_Deduplication.csv": registration_audit(inherited) + events,
        "M09A_Candidate_Role_And_Admission.csv": roles,
        "M09A_Batch_Log.csv": batch_log,
    }
    for name, rows in files.items():
        write_csv(name, tabular(rows), fields=["Structure_ID", "Candidate_ID", "Canonical_SMILES"] if not rows else None)
    report = "M09A_Final_Design_Report.md"
    write_text(report, make_report(lock, inherited, new, combined, events, roles))
    hash_names = [*files, report, "M09A_Pre_Generation_Lock.json", *[item["Checkpoint"] for item in batch_log]]
    freeze = {
        "Status": "Confirmed_Compliant",
        "Checkpoint": "M09A_CANDIDATE_LIBRARY_FROZEN",
        "Allow_M09B_Independent_Role_And_Endpoint_Admission": True,
        "RDKit": rdBase.rdkitVersion,
        "Input_SHA256": lock["Input_SHA256"],
        "Artifact_SHA256": {name: sha(safe_output(name)) for name in hash_names},
        "Source_Comparison": source_receipt,
        "Graph_Equality": "Sanitized full RDKit canonical isomeric SMILES, with second comparison removing stereochemistry only.",
        "Edits_Attempted": len(events),
        "New_Unique_Count": len(new),
        "New_Unique_Cap": MAX_NEW,
        "Inherited_Exact_Registration_Count": len(inherited),
        "Combined_Exact_Registration_Count": len(combined),
        "Combined_By_Source": dict(Counter(row["Source_Class"] for row in combined)),
        "Combined_By_Role": dict(Counter(row["Material_Role"] for row in combined)),
        "New_By_Rule": dict(Counter(row["Rule_IDs"][0] for row in new)),
        "Edit_Decisions": dict(Counter(event["Decision"] for event in events)),
        "Published_Salt_Structure_ID": next(row["Structure_ID"] for row in inherited if row["Candidate_Name"] == "[DAmim]Ps"),
        "New_Performance_Model_Fits": 0,
        "New_Calibrator_Fits": 0,
        "New_Statistical_AD_Fits": 0,
        "Candidate_Performance_Inference_Calls": 0,
    }
    verify_freeze(freeze)
    write_json(freeze_path.name, freeze)
    return freeze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify an existing freeze without generating or rewriting")
    arguments = parser.parse_args()
    if arguments.verify:
        verified = read_json(safe_output("M09A_Candidate_Freeze.json"))
        verify_freeze(verified)
    else:
        verified = run()
    print(json_cell({field: verified[field] for field in ("Checkpoint", "Edit_Decisions", "New_By_Rule", "New_Unique_Count",
                     "Inherited_Exact_Registration_Count", "Combined_Exact_Registration_Count", "Combined_By_Role")}))
