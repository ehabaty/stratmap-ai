"""
StratMap AI | Two-Layer BSC–AHP–FCM–TOPSIS & MINLP Decision Platform
Upgraded with Live Web-Search Grounding & AI-Calibrated Resource Benchmarks
"""

import json
import os
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pydantic import BaseModel, Field
from scipy.optimize import differential_evolution
import streamlit as st

st.set_page_config(
    page_title="StratMap AI | BSC–AHP–FCM–TOPSIS Decision Platform",
    page_icon="📊",
    layout="wide",
)

# -----------------------------------------------------------------------------
# 1. PYDANTIC STRUCTURED OUTPUT SCHEMAS
# -----------------------------------------------------------------------------
class CausalEdge(BaseModel):
    source_id: str = Field(description="Driver KPI ID (e.g., N1)")
    target_id: str = Field(description="Affected KPI ID (e.g., N6)")
    weight: float = Field(description="Direct causal weight in [-0.70, +0.70] rounded to nearest 0.05")
    justification: str = Field(description="One concise engineering or accounting sentence")


class CausalMatrixProposal(BaseModel):
    edges: list[CausalEdge] = Field(description="List of all non-zero directed causal edges")


class KPIResourceBenchmark(BaseModel):
    kpi_id: str = Field(description="KPI ID (e.g., N1, N2, N4, N6, N8, N9)")
    cost_full: float = Field(
        description="Full target-span implementation cost in the requested currency unit (0.0 if outcome-only KPI)"
    )
    effort_full: float = Field(
        description="Full target-span internal engineering & team effort in man-hours (0.0 if outcome-only KPI)"
    )
    duration_mo: float = Field(
        description="Full target-span rollout duration in months (0.0 if outcome-only KPI)"
    )
    rationale: str = Field(
        description="1-sentence justification citing company size, sector, region, and web benchmarks"
    )


class ResourceBenchmarkProposal(BaseModel):
    fx_rate_vs_eur: float = Field(
        description="Approximate exchange rate from 1 EUR to 1 unit of target currency (e.g., 1.0 for EUR, ~4.05 for SAR, ~1.08 for USD, ~53.0 for EGP)"
    )
    benchmarks: list[KPIResourceBenchmark] = Field(
        description="Calibrated Cost, Effort, and Duration benchmarks for every KPI"
    )


# -----------------------------------------------------------------------------
# 2. RECONCILED LEONI WIRING SYSTEMS BASELINE DATA
# -----------------------------------------------------------------------------
DEFAULT_KPIS = [
    {"id": "N1", "name": "5S Achievement Level", "dim": "Quality", "dir": 1, "unit": "%", "base": 68.0, "span": 25.0, "maturity": 0.00, "cost_full": 22.0, "effort_full": 280.0, "duration_mo": 2.5},
    {"id": "N2", "name": "Supplier Delivery Perf.", "dim": "Quality", "dir": 1, "unit": "%", "base": 84.0, "span": 12.0, "maturity": 0.00, "cost_full": 45.0, "effort_full": 350.0, "duration_mo": 4.5},
    {"id": "N3", "name": "Logistics Costs to Sales", "dim": "Cost", "dir": -1, "unit": "%", "base": 6.80, "span": 1.80, "maturity": 0.00, "cost_full": 0.0, "effort_full": 0.0, "duration_mo": 0.0},
    {"id": "N4", "name": "Adherence to Budget", "dim": "Cost", "dir": 1, "unit": "%", "base": 91.0, "span": 7.0, "maturity": 0.00, "cost_full": 10.0, "effort_full": 200.0, "duration_mo": 2.0},
    {"id": "N5", "name": "Days Inventory Outst. (DIO)", "dim": "Efficiency", "dir": -1, "unit": "Days", "base": 42.0, "span": 12.0, "maturity": 0.00, "cost_full": 0.0, "effort_full": 0.0, "duration_mo": 0.0},
    {"id": "N6", "name": "Stock Accuracy", "dim": "Efficiency", "dir": 1, "unit": "%", "base": 92.5, "span": 6.5, "maturity": 0.00, "cost_full": 42.0, "effort_full": 350.0, "duration_mo": 3.5},
    {"id": "N7", "name": "Stock Take Difference", "dim": "Efficiency", "dir": -1, "unit": "%", "base": 2.40, "span": 1.80, "maturity": 0.00, "cost_full": 0.0, "effort_full": 0.0, "duration_mo": 0.0},
    {"id": "N8", "name": "Implemented Ideas", "dim": "Motivation", "dir": 1, "unit": "/Qtr", "base": 35.0, "span": 45.0, "maturity": 0.00, "cost_full": 28.0, "effort_full": 320.0, "duration_mo": 3.0},
    {"id": "N9", "name": "Ideas' Savings", "dim": "Motivation", "dir": 1, "unit": "kEUR", "base": 45.0, "span": 85.0, "maturity": 0.00, "cost_full": 12.0, "effort_full": 150.0, "duration_mo": 2.0},
    {"id": "N10", "name": "Sickness Rate (Indirect)", "dim": "Motivation", "dir": -1, "unit": "%", "base": 4.60, "span": 1.80, "maturity": 0.00, "cost_full": 0.0, "effort_full": 0.0, "duration_mo": 0.0},
]

DEFAULT_W10 = np.array([
    [ 0.00,  0.05, -0.15,  0.10, -0.25,  0.45, -0.45,  0.30,  0.15, -0.15],
    [ 0.00,  0.00, -0.45,  0.25, -0.50,  0.15, -0.10,  0.05,  0.10, -0.10],
    [ 0.00, -0.15,  0.00, -0.55,  0.15, -0.05,  0.05, -0.10, -0.15,  0.05],
    [-0.15,  0.05, -0.25,  0.00, -0.15,  0.05, -0.10, -0.25,  0.15,  0.05],
    [-0.10, -0.10,  0.30, -0.25,  0.00, -0.30,  0.30, -0.05, -0.10,  0.05],
    [ 0.15,  0.20, -0.20,  0.20, -0.30,  0.00, -0.65,  0.10,  0.15, -0.10],
    [-0.10, -0.10,  0.15, -0.35,  0.20, -0.50,  0.00, -0.05, -0.10,  0.10],
    [ 0.30,  0.10, -0.20, -0.15, -0.15,  0.15, -0.15,  0.00,  0.65, -0.20],
    [ 0.10,  0.05, -0.25,  0.45, -0.10,  0.05, -0.10,  0.20,  0.00, -0.05],
    [-0.20, -0.20,  0.15, -0.20,  0.15, -0.30,  0.20, -0.35, -0.15,  0.00],
], dtype=float)

LEONI_JUSTIFICATION_MAP = {
    ("N1", "N2"): "Standardized receiving lanes and visual dock labeling modestly streamline vendor unloading.",
    ("N1", "N3"): "Line-side kanban lanes and clear aisle markings reduce internal material handling and rush transfers.",
    ("N1", "N4"): "Lower scrap, rework, and search waste modestly improve monthly plant budget compliance.",
    ("N1", "N5"): "Visual FIFO racks and min-max bins expose excess buffer stock and reduce raw-cable holding days.",
    ("N1", "N6"): "Shadow boards and color-coded terminal bins eliminate mispicks and book-to-bin inventory errors.",
    ("N1", "N7"): "Organized small-parts bins eliminate unrecorded consumption and cycle-count write-offs.",
    ("N1", "N8"): "Clean, standardized workstations make process abnormalities visible, sparking operator Kaizens.",
    ("N1", "N9"): "Standardized board layouts reduce wire-trim waste and scrap per harness assembly.",
    ("N1", "N10"): "Ergonomic tool placement and clutter-free aisles reduce physical strain and indirect absenteeism.",
    ("N2", "N3"): "Reliable supplier OTIF schedules eliminate costly emergency premium air-freight shipments.",
    ("N2", "N4"): "Avoiding expedited freight premiums and line-stoppage overtime strengthens budget adherence.",
    ("N2", "N5"): "Lower vendor lead-time variance directly shrinks required raw-cable safety-stock days.",
    ("N2", "N6"): "Accurate, pre-labeled vendor shipments reduce receiving-dock counting and ERP posting errors.",
    ("N2", "N7"): "Fewer emergency partial deliveries reduce receiving discrepancies and cycle-count variances.",
    ("N2", "N8"): "Predictable material supply frees line supervisors from expediting firefights to support Kaizens.",
    ("N2", "N9"): "Stable component flow prevents rush-substitution scrap, preserving verified Kaizen savings.",
    ("N2", "N10"): "Reduced material-shortage stress lowers overtime strain among planners and logistics staff.",
    ("N3", "N2"): "Severe freight budget constraints can delay carrier scheduling and inbound dock turnaround.",
    ("N3", "N4"): "Accounting identity: unplanned freight and handling overruns directly erode budget adherence.",
    ("N3", "N5"): "Freight bottlenecks and delayed consolidated shipments lengthen transit and buffer stock days.",
    ("N3", "N6"): "Rushed dock unloading during freight backlogs increases minor ERP goods-receipt errors.",
    ("N3", "N7"): "Expedited split shipments slightly elevate receiving cut-off count discrepancies.",
    ("N3", "N8"): "High logistics firefighting diverts engineering bandwidth away from shop-floor Kaizen reviews.",
    ("N3", "N9"): "Excess internal handling and freight overruns directly offset net financial Kaizen savings.",
    ("N3", "N10"): "Logistics congestion and rush-shipment firefighting slightly increase indirect staff fatigue.",
    ("N4", "N1"): "Rigid short-term budget containment can temporarily freeze spending on 5S visual materials.",
    ("N4", "N2"): "Predictable financial governance supports timely supplier payments and vendor SLA compliance.",
    ("N4", "N3"): "Disciplined variance control curbs unapproved rush freight and excess handling spend.",
    ("N4", "N5"): "Working-capital budget discipline pressures planners to trim slow-moving copper cable stock.",
    ("N4", "N6"): "Consistent budget governance sustains cycle-count staffing and ERP reconciliation routines.",
    ("N4", "N7"): "Financial variance governance enforces timely root-cause closure of inventory write-offs.",
    ("N4", "N8"): "Policy trade-off: strict monthly budget freezes restrict discretionary CAPEX for Kaizen jigs.",
    ("N4", "N9"): "Financial controller tracking ensures verified Kaizen cost reductions enter plant P&L.",
    ("N4", "N10"): "Tight administrative cost controls can limit overtime relief for indirect support staff.",
    ("N5", "N1"): "Warehouse aisle overflow from excess stock degrades visual 5S floor-marking discipline.",
    ("N5", "N2"): "Congested receiving docks from bloated inventory slow down inbound supplier unloading.",
    ("N5", "N3"): "Holding-cost mechanics: excess inventory days require overflow storage and extra pallet handling.",
    ("N5", "N4"): "Bloated working capital and external storage charges create negative monthly budget variances.",
    ("N5", "N6"): "Overcrowded warehouse racks increase part misplacement and ERP-to-bin record mismatches.",
    ("N5", "N7"): "High stock volume increases exposure to obsolescence, damage, and cycle-count write-offs.",
    ("N5", "N8"): "Cluttered storage zones obscure process bottlenecks and dampen continuous improvement.",
    ("N5", "N9"): "Inventory carrying and obsolescence losses erode net verified operational savings.",
    ("N5", "N10"): "Extra warehouse cycle-counting and stock-search workload modestly strain logistics staff.",
    ("N6", "N1"): "Accurate bin locations reinforce standardized supermarket discipline and 5S audit scores.",
    ("N6", "N2"): "Reliable ERP stock records prevent false MRP shortages and erratic vendor call-offs.",
    ("N6", "N3"): "Eliminating phantom stockouts prevents emergency air-freight orders for missing connectors.",
    ("N6", "N4"): "Fewer inventory write-offs and rush re-orders directly strengthen monthly budget adherence.",
    ("N6", "N5"): "High ERP trust allows planners to remove 'just-in-case' safety buffers, cutting DIO.",
    ("N6", "N7"): "Accounting identity: matching ERP records with physical bin counts eliminates count variance.",
    ("N6", "N8"): "Fewer stockout firefights free supervisors and engineers to implement operator Kaizens.",
    ("N6", "N9"): "Reduced scrap and obsolete part write-offs preserve net financial Kaizen savings.",
    ("N6", "N10"): "Smooth material availability lowers planner stress and indirect staff absenteeism.",
    ("N7", "N1"): "Frequent physical count discrepancies disrupt line-side supermarket organization.",
    ("N7", "N2"): "Unrecorded inventory losses trigger sudden emergency call-offs that destabilize vendor OTIF.",
    ("N7", "N3"): "Unexpected stock shortages uncovered during counts trigger urgent premium freight shipments.",
    ("N7", "N4"): "Inventory write-offs hit the plant income statement directly, hurting budget adherence.",
    ("N7", "N5"): "Unreliable physical counts force planners to hold extra buffer inventory (higher DIO).",
    ("N7", "N6"): "Unresolved physical count variances corrupt ERP book balances until reconciled.",
    ("N7", "N8"): "Emergency recounting diverts industrial engineers away from Kaizen implementation.",
    ("N7", "N9"): "Financial inventory write-offs directly offset verified cost savings from Kaizen projects.",
    ("N7", "N10"): "Recurring audit firefights and recount overtime increase indirect staff fatigue and sickness.",
    ("N8", "N1"): "Mutual Lean reinforcement: operator-built jigs and shadow boards elevate 5S scores.",
    ("N8", "N2"): "Packaging and receiving-lane Kaizens improve incoming material handling turnaround.",
    ("N8", "N3"): "Internal material-flow and kitting Kaizens reduce internal handling and transport costs.",
    ("N8", "N4"): "Prototype tooling and small Kaizen material outlays create minor short-term budget draw.",
    ("N8", "N5"): "Line-side kanban and lot-size Kaizens trim excess work-in-process and buffer days.",
    ("N8", "N6"): "Operator-designed poka-yoke fixtures and bin dividers prevent part-mixing and count errors.",
    ("N8", "N7"): "Better point-of-use part control reduces unrecorded wire/terminal scrap and count variances.",
    ("N8", "N9"): "Direct financial conversion: executed shop-floor Kaizen suggestions generate verified savings.",
    ("N8", "N10"): "Improved workstation ergonomics and employee ownership reduce indirect staff absenteeism.",
    ("N9", "N1"): "Reinvested Kaizen savings help fund ongoing 5S visual board maintenance.",
    ("N9", "N2"): "Modest funding support for supplier returnable-packaging and milk-run optimization.",
    ("N9", "N3"): "Logistics and packaging Kaizen savings directly lower the logistics-cost-to-sales ratio.",
    ("N9", "N4"): "Verified cost reductions cushion operational variances and strongly boost budget adherence.",
    ("N9", "N5"): "Scrap and WIP-reduction Kaizens modestly lower average inventory holding days.",
    ("N9", "N6"): "Standardized kitting savings reinforce accurate component consumption tracking.",
    ("N9", "N7"): "Reduced unrecorded wire/terminal scrap lowers physical cycle-count discrepancies.",
    ("N9", "N8"): "Visible financial wins and recognition motivate employees to submit more Kaizen ideas.",
    ("N9", "N10"): "Positive financial performance and recognition awards modestly support staff morale.",
    ("N10", "N1"): "Absenteeism among line-support and audit staff leads to missed 5S checks and visual decay.",
    ("N10", "N2"): "Planner and receiving-clerk absences delay material call-offs and dock processing.",
    ("N10", "N3"): "Understaffed logistics planning increases scheduling errors and emergency rush shipments.",
    ("N10", "N4"): "Overtime coverage and firefighting errors create unfavorable monthly budget variances.",
    ("N10", "N5"): "Planner absenteeism delays MRP order adjustments, inflating safety-stock days.",
    ("N10", "N6"): "Missing cycle-count and warehouse clerks leads to unposted transactions and bin mismatches.",
    ("N10", "N7"): "Delayed reconciliations and temporary replacements increase cycle-count discrepancies.",
    ("N10", "N8"): "Support-staff bottleneck: IE and technician absenteeism stalls installation of Kaizens.",
    ("N10", "N9"): "Fewer implemented ideas directly reduce quarterly verified Kaizen cost savings.",
}


def build_default_justifications_df(w_df: pd.DataFrame, custom_notes: dict | None = None) -> pd.DataFrame:
    notes = custom_notes or {}
    rows = []
    for src in w_df.index:
        for tgt in w_df.columns:
            if src == tgt:
                continue
            val = float(w_df.loc[src, tgt])
            if abs(val) > 1e-6:
                text = notes.get((src, tgt), LEONI_JUSTIFICATION_MAP.get((src, tgt), "User-defined causal edge."))
                rows.append({"From": src, "To": tgt, "Weight (w_ij)": round(val, 2), "Engineering / Accounting Justification": text})
    return pd.DataFrame(rows)


def init_state():
    if "company" not in st.session_state:
        st.session_state.company = {
            "name": "LEONI Wiring Systems (Demo Profile)",
            "sector": "Tier-1 Automotive Wiring Harness Manufacturing",
            "region": "Egypt / MENA",
            "scope": "Cutting (Komax), Crimping, Sub-Assembly Supermarkets & Final Assembly Boards",
            "size": "Large Enterprise (>1,500 Employees)",
            "currency": "kEUR",
            "horizon_months": 3,
            "lambda_slope": 0.40,
            "synergy_cost_discount": 0.25,
            "synergy_effort_discount": 0.30,
        }
    if "dims" not in st.session_state:
        st.session_state.dims = ["Quality", "Cost", "Efficiency", "Motivation"]
    if "ahp_pairs" not in st.session_state:
        st.session_state.ahp_pairs = {(0, 1): 3.0, (0, 2): 5.0, (0, 3): 7.0, (1, 2): 3.0, (1, 3): 5.0, (2, 3): 3.0}
    if "kpis" not in st.session_state:
        st.session_state.kpis = pd.DataFrame(DEFAULT_KPIS)
    if "w_matrix" not in st.session_state:
        st.session_state.w_matrix = pd.DataFrame(DEFAULT_W10, index=[k["id"] for k in DEFAULT_KPIS], columns=[k["id"] for k in DEFAULT_KPIS])
    if "custom_notes" not in st.session_state:
        st.session_state.custom_notes = dict(LEONI_JUSTIFICATION_MAP)
    if "saved_scenarios" not in st.session_state:
        st.session_state.saved_scenarios = {}
    if "topsis_pairs" not in st.session_state:
        st.session_state.topsis_pairs = {(0, 1): 1.67, (0, 2): 2.50, (1, 2): 1.50}
    if "benchmark_audit" not in st.session_state:
        st.session_state.benchmark_audit = None


init_state()


def export_session_to_json() -> str:
    payload = {
        "version": "StratMap_AI_v4_Grounded",
        "company": st.session_state.company,
        "dims": st.session_state.dims,
        "ahp_pairs": {f"{i},{j}": v for (i, j), v in st.session_state.ahp_pairs.items()},
        "kpis": st.session_state.kpis.to_dict(orient="records"),
        "w_matrix": st.session_state.w_matrix.to_dict(orient="split"),
        "custom_notes": {f"{s}->{t}": txt for (s, t), txt in st.session_state.custom_notes.items()},
        "topsis_pairs": {f"{i},{j}": v for (i, j), v in st.session_state.topsis_pairs.items()},
        "benchmark_audit": st.session_state.benchmark_audit,
        "saved_scenarios": {
            sname: {
                "levers_str": sdata["levers_str"],
                "cost": float(sdata["cost"]),
                "effort": float(sdata["effort"]),
                "impact": float(sdata["impact"]),
                "forecast": sdata["forecast"].to_dict(orient="records") if isinstance(sdata["forecast"], pd.DataFrame) else sdata["forecast"],
            }
            for sname, sdata in st.session_state.saved_scenarios.items()
        },
    }
    return json.dumps(payload, indent=2)


def load_session_from_json(raw_json: str):
    data = json.loads(raw_json)
    st.session_state.company = data["company"]
    if "region" not in st.session_state.company:
        st.session_state.company["region"] = "Global / Europe"
    st.session_state.dims = data["dims"]
    st.session_state.ahp_pairs = {tuple(map(int, k.split(","))): float(v) for k, v in data["ahp_pairs"].items()}
    loaded_kpis = pd.DataFrame(data["kpis"])
    if "duration_mo" not in loaded_kpis.columns:
        loaded_kpis["duration_mo"] = 3.0
    st.session_state.kpis = loaded_kpis
    w_split = data["w_matrix"]
    st.session_state.w_matrix = pd.DataFrame(w_split["data"], index=w_split["index"], columns=w_split["columns"])
    st.session_state.custom_notes = {tuple(k.split("->")): v for k, v in data.get("custom_notes", {}).items()}
    st.session_state.topsis_pairs = {tuple(map(int, k.split(","))): float(v) for k, v in data["topsis_pairs"].items()}
    st.session_state.benchmark_audit = data.get("benchmark_audit", None)
    restored_scens = {}
    for sname, sdata in data.get("saved_scenarios", {}).items():
        restored_scens[sname] = {
            "levers_str": sdata["levers_str"],
            "cost": float(sdata["cost"]),
            "effort": float(sdata["effort"]),
            "impact": float(sdata["impact"]),
            "forecast": pd.DataFrame(sdata["forecast"]),
        }
    st.session_state.saved_scenarios = restored_scens
    # -----------------------------------------------------------------------------
# 3. LIVE WEB-SEARCH GROUNDING & AI RESOURCE BENCHMARK ENGINE
# -----------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_live_web_benchmarks(sector: str, region: str, size: str, currency: str) -> list[dict]:
    """Retrieves live web snippets for regional engineering rates, lean rollout costs, and FX."""
    queries = [
        f"industrial engineer hourly labor rate {region} manufacturing",
        f"lean 5S kaizen implementation consulting cost duration {sector} {size}",
        f"warehouse inventory accuracy ERP cycle count implementation cost {region}",
        f"EUR to {currency.lstrip('kK')} exchange rate today",
    ]
    snippets = []
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            for q in queries:
                try:
                    results = list(ddgs.text(q, max_results=2))
                    for r in results:
                        snippets.append({
                            "query": q,
                            "title": r.get("title", "Web Result"),
                            "url": r.get("href", ""),
                            "body": r.get("body", ""),
                        })
                except Exception:
                    continue
    except Exception:
        pass
    return snippets


def parametric_fallback_benchmarks(company_info: dict, kpi_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Deterministic fallback scaled by plant size and currency if offline or no API key."""
    size_str = company_info.get("size", "")
    if "Small" in size_str:
        cost_mult, eff_mult, dur_mult = 0.45, 0.50, 0.70
    elif "Medium" in size_str:
        cost_mult, eff_mult, dur_mult = 0.75, 0.80, 0.85
    else:
        cost_mult, eff_mult, dur_mult = 1.00, 1.00, 1.00

    cur = company_info.get("currency", "kEUR").upper()
    fx_map = {
        "KEUR": 1.0, "EUR": 1000.0,
        "KUSD": 1.08, "USD": 1080.0,
        "KSAR": 4.05, "SAR": 4050.0,
        "KEGP": 53.0, "EGP": 53000.0,
    }
    fx = fx_map.get(cur, 1.0)

    updated = kpi_df.copy()
    rationales = []
    for idx, r in updated.iterrows():
        c_new = round(float(r["cost_full"]) * cost_mult * fx, 2)
        e_new = round(float(r["effort_full"]) * eff_mult, 1)
        d_new = round(float(r["duration_mo"]) * dur_mult, 1)
        updated.loc[idx, "cost_full"] = c_new
        updated.loc[idx, "effort_full"] = e_new
        updated.loc[idx, "duration_mo"] = d_new
        note = "Outcome-only downstream KPI (zero direct intervention capex)." if c_new == 0 else (
            f"Parametric scaling ({cost_mult:.2f}x size, {fx:.2f}x FX vs kEUR) for {size_str}."
        )
        rationales.append({
            "kpi_id": r["id"], "name": r["name"],
            "cost_full": c_new, "effort_full": e_new, "duration_mo": d_new,
            "rationale": note,
        })

    audit = {
        "mode": "Deterministic Parametric Fallback (No API Key / Offline)",
        "fx_rate_vs_eur": fx,
        "sources": [],
        "rationales": rationales,
    }
    return updated, audit


def generate_ai_resource_benchmarks(
    provider: str, api_key: str, model_name: str, company_info: dict, kpi_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Combines live web search snippets with structured LLM estimation for Cost, Effort & Duration."""
    snippets = fetch_live_web_benchmarks(
        company_info["sector"], company_info.get("region", "Global"), company_info["size"], company_info["currency"]
    )
    if not api_key.strip():
        return parametric_fallback_benchmarks(company_info, kpi_df)

    evidence_text = "\n".join(
        [f"- [{s['title']}]({s['url']}): {s['body']}" for s in snippets[:8]]
    ) or "No live snippets returned; use verified industrial engineering & Lean manufacturing benchmarks."

    kpi_lines = []
    for _, r in kpi_df.iterrows():
        role = (
            "Actionable Lever (requires direct intervention cost/effort/duration)"
            if (r["cost_full"] > 0 or r["effort_full"] > 0)
            else "Downstream Outcome KPI (keep cost_full=0, effort_full=0, duration_mo=0 unless directly intervention-driven)"
        )
        kpi_lines.append(
            f"- {r['id']} ({r['name']}): Dimension={r['dim']}, Baseline={r['base']} {r['unit']}, Full Target Span={r['span']} {r['unit']}, Role={role}"
        )

    prompt = f"""You are a Senior Industrial Engineering Cost Estimator and Management Consultant.
Calibrate realistic full-span implementation Cost, Engineering Effort (man-hours), and Rollout Duration (months) for each KPI below.

Organization Profile:
- Name: {company_info['name']}
- Industry Sector: {company_info['sector']}
- Region / Country: {company_info.get('region', 'Global')}
- Facility Size: {company_info['size']}
- Operational Scope: {company_info['scope']}
- Target Cost Unit: {company_info['currency']} (Note: if unit starts with 'k' such as kEUR, kUSD, kSAR, express costs in THOUSANDS of that currency).

Live Web Search Grounding Evidence:
{evidence_text}

KPI Portfolio to Calibrate:
{chr(10).join(kpi_lines)}

Calibration Rules:
1. Scale Costs, Effort hours, and Months realistically to the Facility Size ({company_info['size']}), Sector ({company_info['sector']}), and Regional labor/consulting rates ({company_info.get('region', 'Global')}).
2. Express all `cost_full` figures strictly in `{company_info['currency']}`.
3. Downstream outcome-only KPIs (such as N3 Logistics Costs, N5 DIO, N7 Stock Take Diff, N10 Sickness Rate) must retain `cost_full = 0.0`, `effort_full = 0.0`, `duration_mo = 0.0` so double-counting is avoided in the MINLP optimizer.
4. Provide a concise, engineering-grounded rationale for each KPI."""

    if provider == "Google Gemini":
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ResourceBenchmarkProposal,
                temperature=0.2,
            ),
        )
        parsed = ResourceBenchmarkProposal.model_validate_json(response.text)
    elif provider == "OpenAI":
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        completion = client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": "You output strictly validated structured JSON for industrial engineering resource benchmarks."},
                {"role": "user", "content": prompt},
            ],
            response_format=ResourceBenchmarkProposal,
            temperature=0.2,
        )
        parsed = completion.choices[0].message.parsed
    else:
        raise ValueError("Unsupported LLM provider selected.")

    bench_map = {b.kpi_id: b for b in parsed.benchmarks}
    updated = kpi_df.copy()
    rationales = []
    for idx, r in updated.iterrows():
        kid = r["id"]
        if kid in bench_map:
            b = bench_map[kid]
            c_val = max(0.0, round(float(b.cost_full), 2))
            e_val = max(0.0, round(float(b.effort_full), 1))
            d_val = max(0.0, round(float(b.duration_mo), 1))
            updated.loc[idx, "cost_full"] = c_val
            updated.loc[idx, "effort_full"] = e_val
            updated.loc[idx, "duration_mo"] = d_val
            rationales.append({
                "kpi_id": kid, "name": r["name"],
                "cost_full": c_val, "effort_full": e_val, "duration_mo": d_val,
                "rationale": b.rationale,
            })

    audit = {
        "mode": f"Live Web Search + {provider} ({model_name})",
        "fx_rate_vs_eur": parsed.fx_rate_vs_eur,
        "sources": snippets[:8],
        "rationales": rationales,
    }
    return updated, audit


# -----------------------------------------------------------------------------
# 4. LIVE LLM API CONNECTOR FOR CAUSAL MATRIX (SCREEN 3)
# -----------------------------------------------------------------------------
def build_causal_prompt(company_info: dict, kpi_df: pd.DataFrame) -> str:
    kpi_lines = []
    for _, r in kpi_df.iterrows():
        pol = "Benefit (+1, Higher is Better)" if r["dir"] == 1 else "Cost/Defect (-1, Lower is Better)"
        kpi_lines.append(
            f"- {r['id']}: {r['name']} | Dimension: {r['dim']} | Polarity: {pol} | Baseline: {r['base']} {r['unit']} | Target Span: {r['span']} {r['unit']}"
        )
    kpi_block = "\n".join(kpi_lines)

    return f"""You are a Senior Industrial Engineering and Operations Research expert building a Fuzzy Cognitive Map (FCM).
Company Context:
- Organization: {company_info['name']}
- Industry Sector: {company_info['sector']}
- Region: {company_info.get('region', 'Global')}
- Operational Scope: {company_info['scope']}
- Enterprise Size: {company_info['size']}

Defined Operational KPIs:
{kpi_block}

Task:
Construct the direct causal adjacency matrix W = [w_ij] among these KPIs.
Rules:
1. Entry w_ij represents the direct single-step Normalized Target-Span Elasticity from driver KPI i (source_id) to affected KPI j (target_id), where i != j.
2. Sign convention MUST respect natural KPI polarity: if an increase in KPI i causes KPI j to increase in raw value, w_ij > 0; if an increase in KPI i causes KPI j to decrease in raw value, w_ij < 0.
3. Magnitudes |w_ij| must be bounded in [0.05, 0.65] (rounded to nearest 0.05) representing DIRECT single-step effects only.
4. Return ONLY meaningful direct causal edges (omit zero links and self-loops), along with a crisp 1-sentence operational justification for each edge."""


def call_live_llm_causal_prior(provider: str, api_key: str, model_name: str, company_info: dict, kpi_df: pd.DataFrame):
    prompt = build_causal_prompt(company_info, kpi_df)
    ids = kpi_df["id"].tolist()
    mat = pd.DataFrame(0.0, index=ids, columns=ids)
    new_notes = {}

    if provider == "Google Gemini":
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CausalMatrixProposal,
                temperature=0.2,
            ),
        )
        parsed = CausalMatrixProposal.model_validate_json(response.text)
    elif provider == "OpenAI":
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        completion = client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": "You output strictly validated structured JSON for industrial engineering FCM matrices."},
                {"role": "user", "content": prompt},
            ],
            response_format=CausalMatrixProposal,
            temperature=0.2,
        )
        parsed = completion.choices[0].message.parsed
    else:
        raise ValueError("Unsupported LLM provider selected.")

    for edge in parsed.edges:
        if edge.source_id in ids and edge.target_id in ids and edge.source_id != edge.target_id:
            clipped_w = round(float(np.clip(edge.weight, -0.70, 0.70)) * 20) / 20.0
            mat.loc[edge.source_id, edge.target_id] = clipped_w
            new_notes[(edge.source_id, edge.target_id)] = edge.justification

    return mat, new_notes


# -----------------------------------------------------------------------------
# 5. MATHEMATICAL ENGINE FUNCTIONS & MINLP PORTFOLIO OPTIMIZER
# -----------------------------------------------------------------------------
RI_TABLE = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}


def compute_ahp(matrix: np.ndarray):
    n = matrix.shape[0]
    geom_means = np.prod(matrix, axis=1) ** (1.0 / n)
    weights = geom_means / np.sum(geom_means)
    aw = matrix @ weights
    lambda_max = float(np.mean(aw / weights))
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = RI_TABLE.get(n, 1.45)
    cr = ci / ri if ri > 0 else 0.0
    return weights, lambda_max, ci, cr


def build_ahp_matrix(n: int, pairs: dict):
    mat = np.ones((n, n), dtype=float)
    for (i, j), val in pairs.items():
        mat[i, j] = val
        mat[j, i] = 1.0 / val
    return mat


def compute_kpi_weights(dims, dim_weights, kpi_df, w_mat):
    n = len(kpi_df)
    w_arr = w_mat.values[:n, :n].copy()
    np.fill_diagonal(w_arr, 0.0)
    od = np.sum(np.abs(w_arr), axis=1)
    id_deg = np.sum(np.abs(w_arr), axis=0)

    dim_w_map = dict(zip(dims, dim_weights))
    df = kpi_df.copy()
    df["Out_Degree"] = od
    df["In_Degree"] = id_deg
    df["Headroom"] = 1.0 - df["maturity"].clip(0.0, 1.0)

    cat_sums = df.groupby("dim")["Out_Degree"].transform("sum").replace(0, 1.0)
    df["Local_Weight"] = df["Out_Degree"] / cat_sums
    df["Cat_Weight"] = df["dim"].map(dim_w_map).fillna(0.0)
    df["Global_Weight"] = df["Cat_Weight"] * df["Local_Weight"]
    return df


def simulate_fcm_20_steps(kpi_df, w_mat, clamps: dict, lam: float, syn_cost_disc: float, syn_eff_disc: float):
    n = len(kpi_df)
    w_arr = w_mat.values[:n, :n].copy()
    np.fill_diagonal(w_arr, 0.0)

    headroom = (1.0 - kpi_df["maturity"].values).clip(0.0, 1.0)
    ids = kpi_df["id"].tolist()

    state = np.zeros(n, dtype=float)
    clamped_idx = {}
    for idx, kid in enumerate(ids):
        if kid in clamps and clamps[kid] > 0:
            effective_clamp = min(clamps[kid], headroom[idx])
            state[idx] = effective_clamp
            clamped_idx[idx] = effective_clamp

    history = [state.copy()]
    for _ in range(20):
        net_input = state + (state @ w_arr)
        next_state = headroom * np.tanh(lam * net_input)
        for idx, val in clamped_idx.items():
            next_state[idx] = val
        state = next_state
        history.append(state.copy())

    traj_df = pd.DataFrame(history, columns=ids)

    active_count = len(clamped_idx)
    raw_cost = sum(frac * float(kpi_df.loc[idx, "cost_full"]) for idx, frac in clamped_idx.items())
    raw_effort = sum(frac * float(kpi_df.loc[idx, "effort_full"]) for idx, frac in clamped_idx.items())

    synergy_factor = 1.0 if active_count <= 1 else min(1.0, (active_count - 1) / 2.0)
    adj_cost = raw_cost * (1.0 - syn_cost_disc * synergy_factor)
    adj_effort = raw_effort * (1.0 - syn_eff_disc * synergy_factor)

    durations = [(0.4 + 0.6 * frac) * float(kpi_df.loc[idx, "duration_mo"]) for idx, frac in clamped_idx.items()]
    est_months = max(durations) if durations else 0.0

    weights = kpi_df["Global_Weight"].values
    impact = float(np.sum(weights * state))

    forecast_df = kpi_df[["id", "name", "dim", "unit", "base", "span", "maturity"]].copy()
    forecast_df["Delta_State"] = state
    forecast_df["New_Maturity_%"] = ((forecast_df["maturity"] + state).clip(0.0, 1.0)) * 100.0
    forecast_df["Projected_Value"] = forecast_df["base"] + kpi_df["dir"].values * state * forecast_df["span"]
    return traj_df, forecast_df, adj_cost, adj_effort, est_months, impact


def optimize_portfolio_minlp(
    kpi_df: pd.DataFrame,
    w_mat: pd.DataFrame,
    lam: float,
    syn_cost_disc: float,
    syn_eff_disc: float,
    b_max: float,
    e_max: float,
    t_max: float,
    exec_mode: str,
    eng_capacity_per_mo: float,
    step_size: float = 0.10,
):
    n = len(kpi_df)
    w_arr = w_mat.values[:n, :n].copy()
    np.fill_diagonal(w_arr, 0.0)

    headroom = (1.0 - kpi_df["maturity"].values).clip(0.0, 1.0)
    cost_full = kpi_df["cost_full"].values.astype(float)
    effort_full = kpi_df["effort_full"].values.astype(float)
    dur_full = kpi_df["duration_mo"].values.astype(float)
    weights = kpi_df["Global_Weight"].values.astype(float)

    actionable = [i for i in range(n) if headroom[i] > 1e-6 and (cost_full[i] > 0 or effort_full[i] > 0)]
    if not actionable:
        return {}, 0.0, 0.0, 0.0, 0.0

    bounds = [(0.0, float(headroom[i])) for i in actionable]

    def decode_vector(x):
        delta = np.zeros(n, dtype=float)
        for k, idx in enumerate(actionable):
            snapped = round(x[k] / step_size) * step_size
            snapped = min(max(0.0, snapped), headroom[idx])
            if snapped < step_size / 2.0:
                snapped = 0.0
            delta[idx] = snapped
        return delta

    def objective(x):
        delta = decode_vector(x)
        active = np.where(delta > 0)[0]
        active_count = len(active)
        if active_count == 0:
            return 0.0

        synergy_factor = 1.0 if active_count <= 1 else min(1.0, (active_count - 1) / 2.0)
        adj_cost = float(np.sum(delta * cost_full)) * (1.0 - syn_cost_disc * synergy_factor)
        adj_effort = float(np.sum(delta * effort_full)) * (1.0 - syn_eff_disc * synergy_factor)

        if exec_mode == "Parallel Rollout":
            est_time = float(np.max((0.4 + 0.6 * delta[active]) * dur_full[active]))
        else:
            par_time = float(np.max((0.4 + 0.6 * delta[active]) * dur_full[active]))
            cap_time = adj_effort / max(eng_capacity_per_mo, 1.0)
            est_time = max(par_time, cap_time)

        viol_b = max(0.0, (adj_cost - b_max) / max(b_max, 1.0))
        viol_e = max(0.0, (adj_effort - e_max) / max(e_max, 1.0))
        viol_t = max(0.0, (est_time - t_max) / max(t_max, 0.1))
        total_viol = viol_b + viol_e + viol_t

        if total_viol > 0:
            return 10.0 + 100.0 * total_viol

        state = delta.copy()
        for _ in range(20):
            net_input = state + (state @ w_arr)
            next_state = headroom * np.tanh(lam * net_input)
            next_state[active] = delta[active]
            state = next_state

        impact = float(np.sum(weights * state))
        return -impact + 1e-6 * (adj_cost / max(b_max, 1.0))

    res = differential_evolution(objective, bounds=bounds, seed=42, maxiter=120, popsize=14, tol=1e-5, polish=False)
    best_delta = decode_vector(res.x)
    ids = kpi_df["id"].tolist()
    best_clamps = {ids[i]: round(float(best_delta[i]), 2) for i in range(n) if best_delta[i] > 0}
    _, _, c_opt, e_opt, t_opt, imp_opt = simulate_fcm_20_steps(
        kpi_df, w_mat, best_clamps, lam, syn_cost_disc, syn_eff_disc
    )
    if exec_mode != "Parallel Rollout" and best_clamps:
        t_opt = max(t_opt, e_opt / max(eng_capacity_per_mo, 1.0))
    return best_clamps, c_opt, e_opt, t_opt, imp_opt


def run_topsis(scenarios_dict: dict, crit_weights: np.ndarray):
    rows = []
    for name, data in scenarios_dict.items():
        rows.append({
            "Scenario": name,
            "Active Levers": data["levers_str"],
            "Impact (Max)": data["impact"],
            "Adj. Cost (Min)": data["cost"],
            "Adj. Effort (Min)": data["effort"],
        })
    df = pd.DataFrame(rows)
    X = df[["Impact (Max)", "Adj. Cost (Min)", "Adj. Effort (Min)"]].values.astype(float)

    norms = np.linalg.norm(X, axis=0)
    norms[norms == 0] = 1.0
    R = X / norms
    V = R * crit_weights

    v_plus = np.array([np.max(V[:, 0]), np.min(V[:, 1]), np.min(V[:, 2])])
    v_minus = np.array([np.min(V[:, 0]), np.max(V[:, 1]), np.max(V[:, 2])])

    d_plus = np.linalg.norm(V - v_plus, axis=1)
    d_minus = np.linalg.norm(V - v_minus, axis=1)
    denom = d_plus + d_minus
    cc = np.where(denom > 0, d_minus / denom, 0.0)

    df["D+"] = d_plus
    df["D-"] = d_minus
    df["Closeness (CC)"] = cc
    df["Rank"] = df["Closeness (CC)"].rank(ascending=False, method="min").astype(int)
    return df.sort_values("Rank")
# -----------------------------------------------------------------------------
# 6. SIDEBAR NAVIGATION, SESSION SAVE/LOAD & API SETTINGS
# -----------------------------------------------------------------------------
st.sidebar.title("📊 StratMap AI")
st.sidebar.caption("BSC · AHP · Two-Layer FCM · TOPSIS · MINLP")

steps = [
    "1. Company Profile & Scope",
    "2. BSC Dimensions & AHP",
    "3. KPIs & Live AI Causal Matrix",
    "4. Visual Interactive FCM",
    "5. Scenario & Cost Simulator",
    "6. Criteria AHP & TOPSIS",
    "7. AI Portfolio Optimizer",
]
page = st.sidebar.radio("Navigation Workflow", steps)

st.sidebar.divider()
st.sidebar.subheader("💾 Save / Load Session (JSON)")
safe_name = "".join(c if c.isalnum() else "_" for c in st.session_state.company["name"]).strip("_") or "StratMap_Session"
st.sidebar.download_button(
    label="⬇️ Export Session (.json)",
    data=export_session_to_json(),
    file_name=f"{safe_name}.json",
    mime="application/json",
    use_container_width=True,
)
uploaded_json = st.sidebar.file_uploader("📂 Load Saved Session (.json)", type=["json"], key="session_uploader")
if uploaded_json is not None:
    if st.sidebar.button("Apply Uploaded Session", use_container_width=True):
        try:
            load_session_from_json(uploaded_json.getvalue().decode("utf-8"))
            st.toast("Session loaded successfully!")
            st.rerun()
        except Exception as err:
            st.sidebar.error(f"Invalid session file: {err}")

st.sidebar.divider()
st.sidebar.subheader("🤖 Live AI & Web Grounding")
llm_provider = st.sidebar.selectbox("LLM Provider", ["Google Gemini", "OpenAI"])
if llm_provider == "Google Gemini":
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
    except Exception:
        default_key = os.environ.get("GEMINI_API_KEY", "")
    model_name = st.sidebar.selectbox(
        "Gemini Model",
        ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.5-pro"],
        index=0,
    )
else:
    try:
        default_key = st.secrets.get("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    except Exception:
        default_key = os.environ.get("OPENAI_API_KEY", "")
    model_name = st.sidebar.selectbox("OpenAI Model", ["gpt-4o-mini", "gpt-4o"])

api_key_input = st.sidebar.text_input(
    f"{llm_provider} API Key",
    value=default_key,
    type="password",
    help="Used in-session for Causal Matrix (Screen 3) & Web-Grounded Cost Benchmarks (Screen 5).",
)

st.sidebar.divider()
st.sidebar.subheader("Global Model Parameters")
st.session_state.company["lambda_slope"] = st.sidebar.slider(
    "Tanh Activation Slope (λ)", 0.20, 0.80, float(st.session_state.company["lambda_slope"]), 0.05
)
st.session_state.company["synergy_cost_discount"] = st.sidebar.slider(
    "Joint Rollout Cost Synergy (%)", 0, 50, int(st.session_state.company["synergy_cost_discount"] * 100), 5
) / 100.0
st.session_state.company["synergy_effort_discount"] = st.sidebar.slider(
    "Joint Rollout Effort Synergy (%)", 0, 50, int(st.session_state.company["synergy_effort_discount"] * 100), 5
) / 100.0

if st.sidebar.button("Reset to LEONI Default Demo", use_container_width=True):
    for key in ["company", "dims", "ahp_pairs", "kpis", "w_matrix", "custom_notes", "saved_scenarios", "topsis_pairs", "benchmark_audit"]:
        if key in st.session_state:
            del st.session_state[key]
    init_state()
    st.rerun()

ahp_mat = build_ahp_matrix(4, st.session_state.ahp_pairs)
dim_weights, lmax, ci, cr = compute_ahp(ahp_mat)
enriched_kpis = compute_kpi_weights(st.session_state.dims, dim_weights, st.session_state.kpis, st.session_state.w_matrix)


# -----------------------------------------------------------------------------
# SCREEN 1: COMPANY PROFILE & BASIC DATA
# -----------------------------------------------------------------------------
if page == steps[0]:
    st.header("1. Company Profile & Operational Scope")
    st.write(
        "Enter the organization's profile, region, and currency. This context grounds both the "
        "**AI Causal Matrix (Screen 3)** and **Web-Searched Cost/Effort/Duration Benchmarks (Screen 5)**."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.company["name"] = st.text_input("Organization / Plant Name", st.session_state.company["name"])
        st.session_state.company["sector"] = st.text_input("Industry Sector", st.session_state.company["sector"])
        st.session_state.company["region"] = st.text_input(
            "Country / Economic Region", st.session_state.company.get("region", "Egypt / MENA")
        )
        size_opts = ["Small (<100 Employees)", "Medium (100–500 Employees)", "Large Enterprise (>1,500 Employees)"]
        cur_size_idx = size_opts.index(st.session_state.company["size"]) if st.session_state.company["size"] in size_opts else 2
        st.session_state.company["size"] = st.selectbox("Organization Size", size_opts, index=cur_size_idx)
    with c2:
        st.session_state.company["scope"] = st.text_area(
            "Operational Process Scope", st.session_state.company["scope"], height=118
        )
        col_a, col_b = st.columns(2)
        with col_a:
            cur_opts = ["kEUR", "kUSD", "kSAR", "kEGP", "EUR", "USD", "SAR", "EGP"]
            cur_val = st.session_state.company["currency"]
            if cur_val in cur_opts:
                st.session_state.company["currency"] = st.selectbox(
                    "Budget Currency Unit", cur_opts, index=cur_opts.index(cur_val)
                )
            else:
                st.session_state.company["currency"] = st.text_input("Budget Currency Unit", cur_val)
        with col_b:
            st.session_state.company["horizon_months"] = st.number_input(
                "Forecast Horizon (Months)", 1, 12, int(st.session_state.company["horizon_months"])
            )
    st.success("Profile saved automatically. Proceed to **Step 2** or jump to **Step 5** to run AI Web-Grounded Cost Calibration.")


# -----------------------------------------------------------------------------
# SCREEN 2: BALANCED SCORECARD DIMENSIONS & LEVEL 0 AHP
# -----------------------------------------------------------------------------
elif page == steps[1]:
    st.header("2. Balanced Scorecard (BSC) Dimensions & Level 0 AHP")
    cols = st.columns(4)
    new_dims = [cols[i].text_input(f"Dimension {i+1}", st.session_state.dims[i], key=f"dim_in_{i}") for i in range(4)]
    if new_dims != st.session_state.dims:
        old_to_new = dict(zip(st.session_state.dims, new_dims))
        st.session_state.kpis["dim"] = st.session_state.kpis["dim"].map(old_to_new).fillna(new_dims[0])
        st.session_state.dims = new_dims
        st.rerun()

    st.subheader("Pairwise Comparisons (Saaty 1–9 Scale)")
    saaty_options = [1/9, 1/7, 1/5, 1/3, 1/2, 1.0, 2.0, 3.0, 5.0, 7.0, 9.0]
    saaty_labels = {
        1/9: "1/9 (Extreme Less)", 1/7: "1/7 (Very Strong Less)", 1/5: "1/5 (Strong Less)",
        1/3: "1/3 (Moderate Less)", 1/2: "1/2 (Slight Less)", 1.0: "1 (Equal)",
        2.0: "2 (Slight More)", 3.0: "3 (Moderate More)", 5.0: "5 (Strong More)",
        7.0: "7 (Very Strong More)", 9.0: "9 (Extreme More)"
    }
    for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
        cur_val = st.session_state.ahp_pairs[(i, j)]
        closest = min(saaty_options, key=lambda x: abs(x - cur_val))
        st.session_state.ahp_pairs[(i, j)] = st.select_slider(
            f"**{st.session_state.dims[i]}** vs. **{st.session_state.dims[j]}**",
            options=saaty_options, value=closest, format_func=lambda x: saaty_labels[x], key=f"ahp_slider_{i}_{j}",
        )

    ahp_mat = build_ahp_matrix(4, st.session_state.ahp_pairs)
    dim_weights, lmax, ci, cr = compute_ahp(ahp_mat)
    m1, m2, m3 = st.columns(3)
    m1.metric("Principal Eigenvalue (λ_max)", f"{lmax:.4f}")
    m2.metric(
        "Consistency Ratio (CR)", f"{cr:.4f}",
        delta="Consistent (< 0.10)" if cr < 0.10 else "Inconsistent (> 0.10)",
        delta_color="normal" if cr < 0.10 else "inverse",
    )
    m3.metric(
        "Top Priority Dimension",
        f"{st.session_state.dims[int(np.argmax(dim_weights))]} ({np.max(dim_weights)*100:.1f}%)",
    )
    st.dataframe(
        pd.DataFrame({
            "BSC Dimension": st.session_state.dims,
            "Strategic Weight": np.round(dim_weights, 4),
            "Weight (%)": np.round(dim_weights * 100, 2),
        }),
        use_container_width=True, hide_index=True,
    )


# -----------------------------------------------------------------------------
# SCREEN 3: KPI DEFINITION & LIVE AI-PROPOSED CAUSAL MATRIX
# -----------------------------------------------------------------------------
elif page == steps[2]:
    st.header("3. KPI Definition, Live AI Causal Matrix & Centrality Weights")
    st.subheader("Step 3A: Define KPIs & Current Maturity ($M_j$)")
    with st.expander("ℹ️ How 'base', 'span', 'maturity' & 'Headroom' Work (Worked 5S Example)", expanded=False):
        st.markdown("""
        * **`base` (Current Audit Value):** Where your plant stands today in real units (e.g., **68.0%** on 5S).
        * **`span` (Achievable Project Window):** The maximum realistic improvement allowed by engineering/budget limits (e.g., **+25.0%**, moving 5S from **68% → 93%**).
        * **`maturity` ($M_j \in [0, 1]$):** How much of that **`span` window** is *already completed* before today:
          * **`0.00` (`0%` done → `100%` Headroom):** Starting at **68%**, full **25%** window and full **22 kEUR** budget are open.
          * **`0.70` (`70%` done → `30%` Headroom):** Mid-project re-audit shows 5S already reached **85.5%** (`68% + 0.70 × 25%`); only **30% Headroom** (`7.5%` points) and **30% remaining budget** (`6.6 kEUR`) are left to reach **93%**.
          * **`1.00` (`100%` done → `0%` Headroom):** Target ceiling (**93%**) already reached; locked at **0 cost** and **0 phantom spillover**.
        """)
    edited_kpis = st.data_editor(
        st.session_state.kpis[["id", "name", "dim", "dir", "unit", "base", "span", "maturity"]],
        num_rows="dynamic", use_container_width=True, key="kpi_editor",
    )
    if not edited_kpis.equals(st.session_state.kpis[["id", "name", "dim", "dir", "unit", "base", "span", "maturity"]]):
        merged = edited_kpis.copy()
        old_meta = st.session_state.kpis.set_index("id")[["cost_full", "effort_full", "duration_mo"]].to_dict("index")
        merged["cost_full"] = [old_meta.get(kid, {}).get("cost_full", 20.0) for kid in merged["id"]]
        merged["effort_full"] = [old_meta.get(kid, {}).get("effort_full", 200.0) for kid in merged["id"]]
        merged["duration_mo"] = [old_meta.get(kid, {}).get("duration_mo", 3.0) for kid in merged["id"]]
        st.session_state.kpis = merged
        ids = merged["id"].tolist()
        st.session_state.w_matrix = st.session_state.w_matrix.reindex(index=ids, columns=ids, fill_value=0.0)
        st.rerun()

    st.subheader("Step 3B: Causal Adjacency Matrix ($W_{ij}$) & Engineering Audit Table")
    col_ai1, col_ai2 = st.columns([1.3, 2.7])
    with col_ai1:
        if st.button(f"🤖 Query {llm_provider} ({model_name})", type="primary"):
            if not api_key_input.strip():
                st.error(f"Please enter your **{llm_provider} API Key** in the left sidebar first.")
            else:
                with st.spinner(f"Querying {llm_provider} for domain-calibrated causal matrix..."):
                    try:
                        new_w, new_notes = call_live_llm_causal_prior(
                            llm_provider, api_key_input.strip(), model_name, st.session_state.company, st.session_state.kpis
                        )
                        st.session_state.w_matrix = new_w
                        st.session_state.custom_notes = new_notes
                        st.success(f"Received {len(new_notes)} structured causal edges from {llm_provider}!")
                    except Exception as e:
                        st.error(f"API Error: {e}")
    with col_ai2:
        st.info(
            "Human-in-the-Loop Validation: Edit any matrix cell below—the Engineering & Accounting Justification Audit Table syncs automatically."
        )

    edited_w = st.data_editor(st.session_state.w_matrix, use_container_width=True, key="w_editor")
    st.session_state.w_matrix = edited_w.clip(-1.0, 1.0)

    audit_df = build_default_justifications_df(st.session_state.w_matrix, st.session_state.custom_notes)
    with st.expander(f"📝 Engineering & Accounting Causal Justifications ({len(audit_df)} Active Edges)", expanded=True):
        if audit_df.empty:
            st.warning("All matrix entries are currently 0.00.")
        else:
            edited_audit = st.data_editor(
                audit_df,
                column_config={
                    "From": st.column_config.TextColumn(disabled=True, width="small"),
                    "To": st.column_config.TextColumn(disabled=True, width="small"),
                    "Weight (w_ij)": st.column_config.NumberColumn(disabled=True, format="%+.2f", width="small"),
                    "Engineering / Accounting Justification": st.column_config.TextColumn(width="large"),
                },
                use_container_width=True, hide_index=True, key="audit_editor",
            )
            for _, r in edited_audit.iterrows():
                st.session_state.custom_notes[(r["From"], r["To"])] = r["Engineering / Accounting Justification"]

    st.subheader("Step 3C: Derived Centrality & Global KPI Weights")
    enriched_kpis = compute_kpi_weights(st.session_state.dims, dim_weights, st.session_state.kpis, st.session_state.w_matrix)
    display_cols = ["id", "name", "dim", "Out_Degree", "Local_Weight", "Cat_Weight", "Global_Weight", "Headroom"]
    st.dataframe(
        enriched_kpis[display_cols].style.format({
            "Out_Degree": "{:.2f}", "Local_Weight": "{:.4f}", "Cat_Weight": "{:.4f}",
            "Global_Weight": "{:.4f}", "Headroom": "{:.0%}",
        }),
        use_container_width=True, hide_index=True,
    )


# -----------------------------------------------------------------------------
# SCREEN 4: VISUAL INTERACTIVE FCM
# -----------------------------------------------------------------------------
elif page == steps[3]:
    st.header("4. Interactive Visual Fuzzy Cognitive Map (FCM)")
    thresh = st.slider("Minimum Edge Magnitude Filter ($|w_{ij}|$)", 0.05, 0.50, 0.15, 0.05)

    G = nx.DiGraph()
    for _, row in enriched_kpis.iterrows():
        G.add_node(row["id"], label=f"{row['id']}: {row['name']}", dim=row["dim"], weight=row["Global_Weight"])

    ids = enriched_kpis["id"].tolist()
    w_arr = st.session_state.w_matrix.values
    for i in range(len(ids)):
        for j in range(len(ids)):
            if i != j and abs(w_arr[i, j]) >= thresh:
                G.add_edge(ids[i], ids[j], weight=w_arr[i, j])

    pos = nx.spring_layout(G, seed=42, k=1.6)
    fig = go.Figure()
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        w_val = data["weight"]
        color = "#1f77b4" if w_val > 0 else "#d62728"
        dash = "solid" if w_val > 0 else "dash"
        rationale = st.session_state.custom_notes.get((u, v), "")
        fig.add_trace(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None], mode="lines",
            line=dict(width=1 + abs(w_val) * 4, color=color, dash=dash),
            hoverinfo="text", text=f"{u} → {v}: {w_val:+.2f}<br>{rationale}", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[(x0 + 2 * x1) / 3], y=[(y0 + 2 * y1) / 3], mode="text",
            text=[f"{w_val:+.2f}"], textfont=dict(size=9, color=color), showlegend=False,
        ))

    palette = {"Quality": "#1B365D", "Cost": "#2B6CB0", "Efficiency": "#2C7A7B", "Motivation": "#D69E2E"}
    for idx_d, dim_name in enumerate(st.session_state.dims):
        sub = enriched_kpis[enriched_kpis["dim"] == dim_name]
        if sub.empty:
            continue
        node_x = [pos[nid][0] for nid in sub["id"]]
        node_y = [pos[nid][1] for nid in sub["id"]]
        sizes = [22 + w * 90 for w in sub["Global_Weight"]]
        fallback_colors = ["#1B365D", "#2B6CB0", "#2C7A7B", "#D69E2E"]
        fig.add_trace(go.Scatter(
            x=node_x, y=node_y, mode="markers+text", name=dim_name,
            marker=dict(size=sizes, color=palette.get(dim_name, fallback_colors[idx_d % 4]), line=dict(width=2, color="white")),
            text=sub["id"], textposition="middle center", textfont=dict(color="white", size=11, family="Arial Black"),
            hovertext=[
                f"{r['id']}: {r['name']}<br>Global Wt: {r['Global_Weight']:.4f}<br>Out-Deg: {r['Out_Degree']:.2f}"
                for _, r in sub.iterrows()
            ],
            hoverinfo="text",
        ))

    fig.update_layout(
        height=620, margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


# -----------------------------------------------------------------------------
# SCREEN 5: SCENARIO BUILDER, AI WEB-GROUNDED COSTING & 20-STEP SIMULATION
# -----------------------------------------------------------------------------
elif page == steps[4]:
    st.header("5. Scenario Simulator, AI Cost Grounding & 20-Step Forecast")
    cur = st.session_state.company["currency"]
    horizon = st.session_state.company["horizon_months"]

    with st.expander(f"🌐 Full-Span Cost ({cur}), Effort & Duration Baselines + Live Web Grounding", expanded=True):
        b_col1, b_col2 = st.columns([1.6, 2.4])
        with b_col1:
            if st.button("🌐 Search Web & Calibrate AI Benchmarks", type="primary", use_container_width=True):
                with st.spinner(
                    f"Searching live benchmarks for {st.session_state.company['sector']} "
                    f"({st.session_state.company.get('region', 'Global')}, {cur})..."
                ):
                    try:
                        updated_df, audit_info = generate_ai_resource_benchmarks(
                            llm_provider, api_key_input.strip(), model_name, st.session_state.company, st.session_state.kpis
                        )
                        st.session_state.kpis = updated_df
                        st.session_state.benchmark_audit = audit_info
                        st.success(f"Calibrated via **{audit_info['mode']}**!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Benchmark Calibration Error: {e}")
        with b_col2:
            st.caption(
                f"Active Context: **{st.session_state.company['size']}** | **{st.session_state.company['sector']}** | "
                f"Region: **{st.session_state.company.get('region', 'Global')}** | Unit: **{cur}**. "
                "Edit any cell directly below to override."
            )

        cost_edit = st.data_editor(
            st.session_state.kpis[["id", "name", "cost_full", "effort_full", "duration_mo"]],
            column_config={
                "id": st.column_config.TextColumn("ID", disabled=True, width="small"),
                "name": st.column_config.TextColumn("KPI Name", disabled=True),
                "cost_full": st.column_config.NumberColumn(f"Full Cost ({cur})", min_value=0.0, format="%.2f"),
                "effort_full": st.column_config.NumberColumn("Full Effort (Hrs)", min_value=0.0, format="%.1f"),
                "duration_mo": st.column_config.NumberColumn("Duration (Mo)", min_value=0.0, format="%.1f"),
            },
            use_container_width=True, hide_index=True, key="cost_editor",
        )
        st.session_state.kpis["cost_full"] = cost_edit["cost_full"]
        st.session_state.kpis["effort_full"] = cost_edit["effort_full"]
        st.session_state.kpis["duration_mo"] = cost_edit["duration_mo"]
        enriched_kpis = compute_kpi_weights(st.session_state.dims, dim_weights, st.session_state.kpis, st.session_state.w_matrix)

        if st.session_state.benchmark_audit:
            aud = st.session_state.benchmark_audit
            st.markdown(f"**Calibration Provenance:** `{aud['mode']}` · Implied FX vs. EUR: `{aud['fx_rate_vs_eur']:.2f}`")
            if aud.get("rationales"):
                st.dataframe(pd.DataFrame(aud["rationales"]), use_container_width=True, hide_index=True)
            if aud.get("sources"):
                st.markdown("**Live Web Search Sources Consulted:**")
                for s in aud["sources"]:
                    if s.get("url"):
                        st.markdown(f"- [{s['title']}]({s['url']}) — *{s['body'][:160]}...*")

    st.subheader("Design Trial Scenario (Select KPI Improvement Increments)")
    clamps = {}
    grid_cols = st.columns(2)
    for idx, row in enriched_kpis.iterrows():
        col = grid_cols[idx % 2]
        max_pct = int(round(row["Headroom"] * 100))
        with col:
            if max_pct == 0:
                st.info(f"**{row['id']} ({row['name']})**: Already at 100% maturity (Saturated).")
            else:
                default_val = 100 if row["id"] == "N1" else 0
                pct = st.slider(
                    f"{row['id']}: {row['name']} (Max Headroom: {max_pct}%)",
                    0, max_pct, min(default_val, max_pct), 10, key=f"clamp_{row['id']}",
                )
                if pct > 0:
                    clamps[row["id"]] = pct / 100.0

    traj_df, forecast_df, adj_cost, adj_effort, est_months, impact = simulate_fcm_20_steps(
        enriched_kpis, st.session_state.w_matrix, clamps,
        st.session_state.company["lambda_slope"],
        st.session_state.company["synergy_cost_discount"],
        st.session_state.company["synergy_effort_discount"],
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Synergy-Adjusted Cost ({cur})", f"{adj_cost:.2f}")
    k2.metric("Synergy-Adjusted Effort (Hrs)", f"{adj_effort:.1f}")
    k3.metric("Est. Rollout Span (Months)", f"{est_months:.1f}")
    k4.metric("Net Weighted KPI Impact", f"{impact:.4f}")

    tab_fc, tab_tr = st.tabs([f"📋 {horizon}-Month Projected KPI Values", "📈 20-Step Convergence Trajectory"])
    with tab_fc:
        st.dataframe(
            forecast_df.style.format({
                "base": "{:.2f}", "span": "{:.2f}", "maturity": "{:.0%}",
                "Delta_State": "{:+.3f}", "New_Maturity_%": "{:.1f}%", "Projected_Value": "{:.2f}",
            }),
            use_container_width=True, hide_index=True,
        )
    with tab_tr:
        fig_traj = px.line(traj_df, labels={"index": "Simulation Step (t)", "value": "Incremental State ΔA_j(t)", "variable": "KPI"})
        fig_traj.update_layout(height=380)
        st.plotly_chart(fig_traj, use_container_width=True)

    st.divider()
    sc_col1, sc_col2, sc_col3 = st.columns([2, 1, 1])
    with sc_col1:
        scen_name = st.text_input("Scenario Name to Save", value="S_Custom: 5S Rollout" if clamps == {"N1": 1.0} else "S_Trial")
    with sc_col2:
        st.write("")
        st.write("")
        if st.button("💾 Save Scenario", type="primary"):
            levers_str = ", ".join([f"{k} (+{int(v*100)}%)" for k, v in clamps.items()]) if clamps else "None (Baseline)"
            st.session_state.saved_scenarios[scen_name] = {
                "levers_str": levers_str, "cost": adj_cost, "effort": adj_effort, "impact": impact, "forecast": forecast_df,
            }
            st.success(f"Saved '{scen_name}' ({len(st.session_state.saved_scenarios)} total saved).")
    with sc_col3:
        st.write("")
        st.write("")
        if st.button("⚡ Load LEONI 6 Benchmark Scenarios"):
            presets = {
                "S1: Baseline (Status Quo)": {},
                "S2: 5S Foundation Only": {"N1": 1.0},
                "S3: Supplier Delivery Only": {"N2": 1.0},
                "S4: 5S + Supplier Delivery": {"N1": 1.0, "N2": 1.0},
                "S5: 5S + Stock Accuracy": {"N1": 1.0, "N6": 1.0},
                "S6: Holistic (N1+N2+N6)": {"N1": 1.0, "N2": 1.0, "N6": 1.0},
            }
            for pname, pclamps in presets.items():
                _, fdf, c_val, e_val, _, imp_val = simulate_fcm_20_steps(
                    enriched_kpis, st.session_state.w_matrix, pclamps,
                    st.session_state.company["lambda_slope"],
                    st.session_state.company["synergy_cost_discount"],
                    st.session_state.company["synergy_effort_discount"],
                )
                lstr = ", ".join(pclamps.keys()) if pclamps else "None"
                st.session_state.saved_scenarios[pname] = {
                    "levers_str": lstr, "cost": c_val, "effort": e_val, "impact": imp_val, "forecast": fdf
                }
            st.success("Loaded all 6 LEONI scenarios! Go to **Step 6: TOPSIS**.")


# -----------------------------------------------------------------------------
# SCREEN 6: TOPSIS CRITERIA AHP & MULTI-SCENARIO RANKING
# -----------------------------------------------------------------------------
elif page == steps[5]:
    st.header("6. Decision Criteria AHP & TOPSIS Portfolio Ranking")
    st.subheader("Step 6A: Pairwise Comparison for Evaluation Criteria (Impact, Cost, Effort)")
    c_opts = [1/5, 1/3, 1/2, 1.0, 1.5, 1.67, 2.0, 2.5, 3.0, 5.0]
    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        st.session_state.topsis_pairs[(0, 1)] = st.select_slider(
            "Impact vs. Cost", options=c_opts, value=min(c_opts, key=lambda x: abs(x - st.session_state.topsis_pairs[(0, 1)]))
        )
    with col_t2:
        st.session_state.topsis_pairs[(0, 2)] = st.select_slider(
            "Impact vs. Effort", options=c_opts, value=min(c_opts, key=lambda x: abs(x - st.session_state.topsis_pairs[(0, 2)]))
        )
    with col_t3:
        st.session_state.topsis_pairs[(1, 2)] = st.select_slider(
            "Cost vs. Effort", options=c_opts, value=min(c_opts, key=lambda x: abs(x - st.session_state.topsis_pairs[(1, 2)]))
        )

    t_mat = build_ahp_matrix(3, st.session_state.topsis_pairs)
    t_weights, _, _, t_cr = compute_ahp(t_mat)
    st.caption(
        f"**Derived Criteria Weights:** Impact = **{t_weights[0]:.3f}** | Cost = **{t_weights[1]:.3f}** | "
        f"Effort = **{t_weights[2]:.3f}** (CR = **{t_cr:.4f}**)"
    )

    st.subheader("Step 6B: TOPSIS Scenario Comparison & Pareto Trade-Off")
    if len(st.session_state.saved_scenarios) < 2:
        st.warning("Please save at least **2 scenarios** in **Step 5** (or optimize in **Step 7**) to run TOPSIS.")
    else:
        topsis_df = run_topsis(st.session_state.saved_scenarios, t_weights)
        winner = topsis_df.iloc[0]
        st.success(f"🏆 **Optimal Portfolio (Rank 1):** `{winner['Scenario']}` — Closeness Coefficient **CC = {winner['Closeness (CC)']:.4f}**")
        st.dataframe(
            topsis_df.style.format({
                "Impact (Max)": "{:.4f}", "Adj. Cost (Min)": "{:.2f}", "Adj. Effort (Min)": "{:.1f}",
                "D+": "{:.4f}", "D-": "{:.4f}", "Closeness (CC)": "{:.4f}",
            }),
            use_container_width=True, hide_index=True,
        )
        p1, p2 = st.columns(2)
        with p1:
            fig_bar = px.bar(
                topsis_df.sort_values("Closeness (CC)", ascending=True),
                x="Closeness (CC)", y="Scenario", orientation="h", title="TOPSIS Closeness Coefficient (CC)",
                text_auto=".4f", color="Closeness (CC)", color_continuous_scale="Teal",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        with p2:
            fig_pareto = px.scatter(
                topsis_df, x="Adj. Cost (Min)", y="Impact (Max)",
                size=np.maximum(topsis_df["Adj. Effort (Min)"], 20),
                text="Scenario", title="Cost vs. Impact Trade-Off (Bubble = Effort)",
            )
            fig_pareto.update_traces(textposition="top center")
            st.plotly_chart(fig_pareto, use_container_width=True)

        if st.button("🗑️ Clear Saved Scenarios"):
            st.session_state.saved_scenarios = {}
            st.rerun()


# -----------------------------------------------------------------------------
# SCREEN 7: MINLP AUTOMATED PORTFOLIO OPTIMIZER
# -----------------------------------------------------------------------------
elif page == steps[6]:
    st.header("7. AI Portfolio Optimizer (Budget, Effort & Time-Span Constrained)")
    st.write(
        "Automatically searches across all possible KPI combinations and **10% improvement increments** "
        "to find the globally optimal portfolio maximizing **Net Weighted KPI Impact** under your exact resource ceilings."
    )
    cur = st.session_state.company["currency"]

    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        b_max = st.number_input(f"Max Available Budget B_max ({cur})", min_value=1.0, max_value=1000000.0, value=35.0, step=5.0)
    with col_c2:
        e_max = st.number_input("Max Engineering Effort E_max (Man-Hrs)", min_value=10.0, max_value=50000.0, value=400.0, step=25.0)
    with col_c3:
        t_max = st.number_input("Max Implementation Span T_max (Months)", min_value=0.5, max_value=36.0, value=3.5, step=0.5)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        exec_mode = st.selectbox(
            "Rollout Execution Mode",
            ["Parallel Rollout", "Limited Team Capacity (Serial Bottleneck)"],
        )
    with col_m2:
        eng_cap = st.number_input(
            "Monthly Engineering Team Capacity (Man-Hrs / Month)",
            min_value=20.0, max_value=5000.0, value=160.0, step=20.0,
            disabled=(exec_mode == "Parallel Rollout"),
        )

    if st.button("🚀 Solve Optimal Portfolio (MINLP)", type="primary"):
        with st.spinner("Running Differential Evolution MINLP optimization across 20-step FCM dynamics..."):
            best_clamps, c_opt, e_opt, t_opt, imp_opt = optimize_portfolio_minlp(
                enriched_kpis, st.session_state.w_matrix,
                st.session_state.company["lambda_slope"],
                st.session_state.company["synergy_cost_discount"],
                st.session_state.company["synergy_effort_discount"],
                b_max, e_max, t_max, exec_mode, eng_cap,
            )
            st.session_state["last_opt_result"] = {
                "clamps": best_clamps, "cost": c_opt, "effort": e_opt, "time": t_opt,
                "impact": imp_opt, "b_max": b_max, "e_max": e_max, "t_max": t_max,
            }

    if "last_opt_result" in st.session_state:
        opt = st.session_state["last_opt_result"]
        if not opt["clamps"]:
            st.warning("No feasible non-zero intervention fits inside the given Budget, Effort, and Time-Span limits.")
        else:
            st.success(
                "✅ **Optimal Portfolio Found:** "
                + ", ".join([f"**{k} (+{int(v*100)}%)**" for k, v in opt["clamps"].items()])
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Optimal Net Impact", f"{opt['impact']:.4f}")
            m2.metric(f"Budget Used ({cur})", f"{opt['cost']:.2f} / {opt['b_max']:.1f}", delta=f"{(opt['cost']/opt['b_max'])*100:.0f}% utilized")
            m3.metric("Effort Used (Hrs)", f"{opt['effort']:.1f} / {opt['e_max']:.0f}", delta=f"{(opt['effort']/opt['e_max'])*100:.0f}% utilized")
            m4.metric("Time Span (Months)", f"{opt['time']:.1f} / {opt['t_max']:.1f}", delta="Within Schedule" if opt["time"] <= opt["t_max"] + 1e-6 else "Tight")

            plan_rows = []
            for _, r in enriched_kpis.iterrows():
                inc = opt["clamps"].get(r["id"], 0.0)
                if inc > 0:
                    plan_rows.append({
                        "KPI ID": r["id"],
                        "KPI Name": r["name"],
                        "Dimension": r["dim"],
                        "Optimal Increment": f"+{int(round(inc * 100))}%",
                        f"Standalone Cost ({cur})": round(inc * r["cost_full"], 2),
                        "Standalone Effort (Hrs)": round(inc * r["effort_full"], 1),
                        "Est. Duration (Mo)": round((0.4 + 0.6 * inc) * r["duration_mo"], 1),
                    })
            st.subheader("Optimal Action Plan Breakdown")
            st.dataframe(pd.DataFrame(plan_rows), use_container_width=True, hide_index=True)

            _, opt_fdf, _, _, _, _ = simulate_fcm_20_steps(
                enriched_kpis, st.session_state.w_matrix, opt["clamps"],
                st.session_state.company["lambda_slope"],
                st.session_state.company["synergy_cost_discount"],
                st.session_state.company["synergy_effort_discount"],
            )
            with st.expander("📋 View Full 10-KPI Projected Performance Under Optimal Portfolio", expanded=True):
                st.dataframe(
                    opt_fdf.style.format({
                        "base": "{:.2f}", "span": "{:.2f}", "maturity": "{:.0%}",
                        "Delta_State": "{:+.3f}", "New_Maturity_%": "{:.1f}%", "Projected_Value": "{:.2f}",
                    }),
                    use_container_width=True, hide_index=True,
                )

            opt_name = st.text_input("Name to Save Optimal Portfolio into TOPSIS", value="S_Optimal (MINLP)")
            if st.button("💾 Send Optimal Portfolio to Screen 6 (TOPSIS)", type="primary"):
                lstr = ", ".join([f"{k} (+{int(v*100)}%)" for k, v in opt["clamps"].items()])
                st.session_state.saved_scenarios[opt_name] = {
                    "levers_str": lstr, "cost": opt["cost"], "effort": opt["effort"], "impact": opt["impact"], "forecast": opt_fdf,
                }
                st.success(f"Saved '{opt_name}'! Switch to **6. Criteria AHP & TOPSIS** in the sidebar to compare it against S1–S6.")
