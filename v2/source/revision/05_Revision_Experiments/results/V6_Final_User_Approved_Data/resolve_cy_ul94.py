"""Extract plotted CY700 endpoints and preserve unresolved UL94 procedure conflicts."""
from collections import defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import pdfplumber
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PAPERS = ROOT / "revision/03_Revision_Tracker/Literature_Repository/01_Training_Database_Papers"
CURRENT = HERE.with_name("V6_Final_Database_Correction") / "data_v6_final_corrected.csv"
CY_FIELD = "Char_yield_％_700C"
HALF = Decimal("0.5")
DECIMAL = Decimal("0.1")


def write(name, rows):
    path = HERE / name
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        assert list(csv.DictReader(handle)) == rows


def source(name, location):
    path = PAPERS / (name + ".pdf")
    with path.open("rb") as handle:
        stamp = file_digest(handle, "sha256").hexdigest()
    return f"{path.relative_to(ROOT).as_posix()} · {location} · SHA256 {stamp}"


def snap(value):
    return ((Decimal(str(value)) / HALF).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * HALF).quantize(DECIMAL)


def bado_curves():
    """Interpolate vector segments at the labelled 700-degree tick."""
    with pdfplumber.open(PAPERS / "BADO.pdf") as pdf:
        p = pdf.pages[4]
        x_tick = [line["x0"] for line in p.lines if 281.9 <= line["x0"] <= 282.2
                  and line["x0"] == line["x1"] and 681 <= line["top"] <= 682]
        assert x_tick == [282.048]
        x = x_tick[0]
        ticks = [line["top"] for line in p.lines if abs(line["x0"]-104.841) < .002
                 and abs(line["x1"]-107.755) < .002]
        y0, y100 = max(ticks), min(ticks)
        assert abs(y0-681.647) < .01 and abs(y100-544.202) < .01
        indexed = defaultdict(list)
        for curve in p.curves:
            for (x1, y1), (x2, y2) in zip(curve["pts"], curve["pts"][1:]):
                if x1 != x2 and min(x1, x2) <= x <= max(x1, x2) and 640 < min(y1, y2) <= max(y1, y2) < 670:
                    indexed[curve["stroking_color"]].append(y1 + (y2-y1) * (x-x1) / (x2-x1))
        colors = ((.31765, .31765, .31765), (.9451, .25098, .25098),
                  (.10196, .43529, .87451), (.21569, .67843, .41961))
        assert set(indexed) == set(colors)
        traces = [median(indexed[color]) for color in colors]
    return [100 * (y0 - y) / (y0 - y100) for y in traces]


def doa_curves():
    """Read the native embedded Fig. 3c raster using visible tick calibration."""
    with pdfplumber.open(PAPERS / "DOA.pdf") as pdf:
        figure, = pdf.pages[5].images
        assert figure["srcsize"] == (1626, 1592)
        image = Image.frombytes("RGB", figure["srcsize"], figure["stream"].get_data())
    def dark_ticks(subset):
        return [a for a, rgb in subset if max(rgb) < 120]
    tx = dark_ticks((x, image.getpixel((x, 1474))) for x in range(690, 702))
    low = dark_ticks((y, image.getpixel((102, y))) for y in range(1409, 1420))
    high = dark_ticks((y, image.getpixel((102, y))) for y in range(863, 877))
    assert (tx, low, high) == ([695, 696], [1414, 1415], [869, 870])
    y0, y100 = median(low), median(high)
    palette = ((246, 55, 55), (7, 96, 227), (44, 169, 110), (182, 104, 225))
    picked = []
    for color in palette:
        ys = []
        for x in tx:
            y, distance = min(((y, sum((a - b)**2 for a, b in zip(image.getpixel((x, y)), color)))
                               for y in range(1396, 1417)), key=lambda pair: pair[1])
            assert distance < 500
            ys.append(y)
        picked.append(median(ys))
    return [100 * (y0 - y) / (y0 - y100) for y in picked]


def propose():
    with CURRENT.open(encoding="utf-8-sig", newline="") as handle:
        database = {r["Record_ID"]: r for r in csv.DictReader(handle)}
    decisions, amendments = [], []

    def decision(r, task, status, value, reason, ev, conditions, state, baseline_id="", baseline_value=""):
        decisions.append(dict(Record_ID=r, Task=task, Decision=status, Value=value, Reason=reason, Evidence=ev,
                              Conditions_JSON=json.dumps(conditions, ensure_ascii=False, sort_keys=True),
                              Alternative_State=state, Baseline_Record_ID=baseline_id, Baseline_Value=baseline_value))

    def amend(r, field, value, reason, ev, transaction):
        old = database[r][field]
        if old == value or (field in {CY_FIELD, "EP_matrix_CY", "Delta_CY"} and Decimal(old) == Decimal(value)):
            return
        amendments.append(dict(Record_ID=r, Field=field, Old_Value=old, New_Value=value, Evidence=ev,
                               Reason=reason, Transaction_ID=transaction))

    bado = source("BADO", "PDF p.3 nitrogen/10 C/min, p.5 Fig. 5a vector, p.5–6 conflicting Table 1 temperature")
    doa = source("DOA", "PDF p.3 §2.4 air to 800 C and nitrogen to 600 C, p.6 Fig. 3c native raster and Table 2")
    for first, expected_names, trace, gas, ev, technique, reason in (
        (502, ("EP", "2.5% BADO/EP", "5.0% BADO/EP", "7.5% BADO/EP"), bado_curves(), "N2", bado,
         "Vector x700=282.048 pt; y0=681.647 pt; y100=544.202 pt; linear segment intersection in published Fig. 5a",
         "Resolve contradictory Table 1 temperature by reading the actual N2 curve at 700 C."),
        (593, ("EP", "EP1", "EP2", "EP3"), doa_curves(), "Air", doa,
         "Native 1626x1592 embedded raster Fig. 3c; x tick pixels 695–696; y0=1414.5; y100=869.5; sample color trace centers",
         "Original value is N2 residue at 600 C. Use the same formulation’s measured air curve at 700 C; atmosphere switches for both members."),
    ):
        baseline_id = f"DOPO_EP_{first:04d}"
        values = [snap(x) for x in trace]
        baseline = str(values[0])
        trans = f"{baseline_id}_CY700_{gas.upper()}_FIGURE_AND_MATCHED_DELTAS"
        for i, (sample, value) in enumerate(zip(expected_names, values, strict=True)):
            record = f"DOPO_EP_{first+i:04d}"
            estimate = str(value)
            delta = str(value - values[0])
            evidence = f"{ev} · {sample} · {technique} · CY coordinates rounded to 0.5 wt% steps"
            config = {"temperature_C": 700, "ramp_C_min": 10, "atmosphere": gas, "method": "TGA",
                      "measurement_state": "Approximate_Digitized_Published_Curve", "digitized_resolution_wt_pct": 0.5,
                      "reading_uncertainty_wt_pct": 0.5, "thermal_program": trans,
                      "sample": sample, "original_atmosphere": "N2"}
            if gas == "Air":
                config["original_temperature_C"] = 600
            else:
                config["original_temperature_state"] = "Table1_700_750_Conflict"
            decision(record, "Char_yield", "Admit", estimate, reason, evidence, config,
                     "Approximate_Published_Curve_Recovery", baseline_id, baseline)
            amend(record, CY_FIELD, estimate, reason, evidence, trans)
            amend(record, "EP_matrix_CY", baseline, "Use the matching neat EP curve at 700 C under the same atmosphere.", evidence, trans)
            amend(record, "Delta_CY", delta, "Recompute target minus matching same-atmosphere baseline.", evidence, trans)
            if i:
                config = {**config, "paired_delta_reading_bound_wt_pct_points": 1.0,
                          "comparison_reference": baseline_id}
                decision(record, "Delta_CY", "Admit", delta,
                         "Same sample series and same documented TGA curve program; resubtract its 700 C neat EP control.",
                         evidence, config, "Approximate_Same_Program_Pair", baseline_id, baseline)

    de = source("DE-1", "PDF p.2 methods; p.6 Table III")
    np = source("NPPh3", "PDF p.2 methods and Table 1; p.3 Table 2")
    for n, grade in ((12, "V-2"), (13, "V-1"), (14, "V-0"), (15, "V-0"),
                     (17, "V-2"), (18, "V-1"), (19, "V-0")):
        assert database[f"DOPO_EP_{n:04d}"]["UL94"] == grade
        detail = " The first reported burning time of IIP1/PN is 53 s." if n == 17 else ""
        decision(f"DOPO_EP_{n:04d}", "UL94_V0", "Hold", "",
                 f"Table III reports {grade}. The series-wide nominal vertical test cites FMVSS 302/ZSO 3975; actual orientation/UL94 procedure lacks independent confirmation.{detail}",
                 de, {"reported_grade": grade, "observed_test": True, "thickness_mm": 1.27,
                      "reported_standard_conflict": "FMVSS 302/ZSO 3975"},
                 "Only_Protocol_Conflict_No_Independent_Alternative")
    decision("DOPO_EP_0016", "UL94_V0", "Hold", "",
             "DGEBA/PN Table III explicitly reports horizontal HB. Raw grade corrected; an equivalent vertical result was not reported.",
             de, {"reported_grade": "HB", "method": "Horizontal_Grade", "vertical_result_state": "Not_Reported"},
             "Horizontal_Result_No_Vertical_Alternative")
    amend("DOPO_EP_0016", "UL94", "HB", "Use explicit Table III horizontal grade in place of NR.", de, "DE1_0016_HB")
    amend("DOPO_EP_0016", "UL94_num", "", "Historical code 0 represents NR; horizontal HB has no valid numeric vertical grade.", de, "DE1_0016_HB")
    for n, grade in ((460, "Unrated"), (461, "Unrated"), (462, "V-1"), (463, "V-1"),
                     (464, "V-0"), (465, "V-1")):
        assert database[f"DOPO_EP_{n:04d}"]["UL94"] == ("NR" if grade == "Unrated" else grade)
        decision(f"DOPO_EP_{n:04d}", "UL94_V0", "Hold", "",
                 f"Named formulation has observed Table 2 grade {grade}. Methods call it vertical but cite horizontal ASTM D635-77; no independent orientation confirmation.",
                 np, {"reported_grade": grade, "observed_test": True, "thickness_mm": 3,
                      "reported_standard_conflict": "ASTM D635-77"},
                 "Only_Protocol_Conflict_No_Independent_Alternative")
    assert len(decisions) == 28 and len({(r["Record_ID"], r["Task"]) for r in decisions}) == 28
    assert len({(r["Record_ID"], r["Field"]) for r in amendments}) == len(amendments)
    return decisions, amendments


if __name__ == "__main__":
    decisions, corrections = propose()
    write("Endpoint_Decisions.csv", decisions)
    write("Endpoint_Corrections.csv", corrections)
    print(f"{len(decisions)} decisions, {len(corrections)} amendments")
