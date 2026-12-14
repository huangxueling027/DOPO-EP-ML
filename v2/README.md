# DOPO-EP-ML v2.0.0

Structure–formulation–property modeling of DOPO-derived flame-retardant epoxies.

The 599 records come from 130 literature sources. The final allocation has 121 Group-B clusters and 4,186 held-out predictions across 12 tasks. Absolute endpoints include neat epoxy where eligible. The four changes are modified minus matched neat epoxy in the same units. The estimates describe development on a repeatedly studied collection. Report pooled scores separately from fold means and SD.

Literature evaluation includes 328 predictions on 202 specimen–endpoint keys from 38 specimens and 11 sources. The primary comparison includes neat and modified EP without measured baseline inputs. Retrospective comparisons use a different information set. Development contact and within-source clustering limit generalization. These data do not constitute a prospective blind test.

Of 463 registered structures, 43 were newly designed and 248 screened at 35 and 50 kW/m². Six top-ten designs recur across both three-objective rankings. None has experimental validation for the exact design. No screened candidate has full joint domain support. The 84 stresses (24/28/32 by objective count) describe deterministic sensitivity. Retention counts are not success probabilities.

## Offline result verification

Use Python 3.12.7 with an isolated environment and the companion Mendeley Data version 2 directory. Run from this directory.

~~~sh
python -m pip install -r requirements.txt
python -B verify.py ../data
python -B render_main.py ../data ../output
~~~

The second command validates fixed predictions and splits on CPU. The third requires installed Arial regular and bold and a fresh output directory. It produces main plots 1–6 from archived values. Chemical reference renderings can differ from author artwork. See REPRODUCIBILITY.md before using source/. That tree documents research implementations and depends on additional archive files for training and deployment. It is not an end-to-end runner.

|Endpoint|n|Groups|Pooled score|
|---|---:|---:|---:|
|LOI|599|121|0.713775|
|PHRR|406|108|0.605174|
|THR|397|106|0.521334|
|UL94_V0|580|120|0.787470|
|Tg|336|82|0.604586|
|TS_MPa|256|60|0.564943|
|FS_MPa|228|51|0.655423|
|Char_yield|196|43|0.206329|
|Delta_LOI|468|121|0.505508|
|Delta_PHRR|289|106|0.210162|
|Delta_THR|283|104|0.312037|
|Delta_CY|148|43|0.169530|

Scores are macro-F1 for UL94 and R² otherwise. Primary literature scores for LOI, PHRR, THR and UL94 were 0.7924, 0.5332, −0.1086 and 0.6445. See MODEL_SCOPE_AND_LIMITATIONS.md.

## Citation and availability

Software author: Xueling Huang. See CITATION.cff for software citation metadata and LICENSE for the MIT terms. The planned GitHub release is v2.0.0. Check the [repository](https://github.com/huangxueling027/DOPO-EP-ML) for availability.

Cite the companion dataset separately. Xueling Huang, Wenrui Zheng, Mengtong Shi. Mendeley Data, Version 2, dataset 6wxr5hsd48. Reserved DOI: https://doi.org/10.17632/6wxr5hsd48.2. CC BY 4.0 applies only to content the contributors are authorized to license. Full training and deployment require additional archive files, fitted components and runtime dependencies outside these packages.
## Chemical graphics update

For Figures S15, S28, S29 and the TOC, use plotting/chemical/rebuild_chemical_figures.py instead of the earlier archival renderers. From the code root, install the root requirements plus the graphics dependencies and native Cairo. Use a fresh output directory.

~~~sh
python -m pip install -r plotting/chemical/requirements.txt
python -B plotting/chemical/rebuild_chemical_figures.py ../chemical-output
~~~

Use an RDKit build with rdMolDraw2D. Set RDKIT_DRAW_FONT to a local Liberation Sans Regular file to match the original labels more closely. Otherwise RDKit uses its default. The script includes six frozen input tables in plotting/chemical/inputs and writes nine graphics, verification MOL files and previews. Figure_Map.csv records the author's reference hashes. Fonts, rasterization, PDF metadata and TIFF compression can change file hashes. The portable writer uses uncompressed RGB TIFF. The published structures and ranking tables remain fixed. Representative reagents and structural edits do not establish synthesis. TOC counts 248 screened structures, not all 463 registrations.
