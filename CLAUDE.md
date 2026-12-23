# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Blast Furnace Web Application — an industrial manufacturing dashboard for real-time blast furnace monitoring, AI-powered analysis, and optimization recommendations for BF2 at Evonith Steel. Three deployable parts share one Python service layer (`src/services/`): the **Streamlit app** (`src/app.py`, the original 11-page dashboard, served under `/legacy`), the **twin-api** (FastAPI, `src/api/`) with the **twin-worker** (arq on Redis, `src/worker/`), and the **SvelteKit SPA** (`frontend/`) that is replacing the Streamlit pages (section 12). Data: InfluxDB (online telemetry), Neon PostgreSQL (offline reports, plant master data, identity, the `twin` schema), Qdrant (FurnaceMind memory), Redis (jobs and events). The shared data-access library is the editable package `furnace_data/`; `furnace-data-service/` is a small FastAPI sidecar that publishes the ML dataset. README.md is the orientation for people; this file holds the detail.

## Commands

```bash
uv sync                    # Install dependencies (also installs furnace_data/ editable)
python scripts/dev.py      # SPA (5173) + twin-api (8100) + worker (if Redis answers) + Streamlit under /legacy (8501)
python run_streamlit.py    # Streamlit alone (always use this, not streamlit run directly; Streamlit options pass through)
pytest tests/              # Run tests (BURDEN_ENGINE_FAST=1 skips the slow production cases, as `make test-py` does)
uv add <package>           # Add dependency, then re-lock with uv 0.7.13 (section 12, "Dev")
```

Without `make` (Windows), run the Makefile recipes by hand (`uvx ruff@0.17.2 check ...`, `pnpm --dir frontend ...`).

**Do not invoke `streamlit run` directly** — `run_streamlit.py` imports torch first on Windows (DLL errors), runs `src/app.py` from the repository root from any directory, and passes its arguments to Streamlit (`--server.baseUrlPath legacy` behind Caddy).

**All pages run with `src/` as the working directory** — use `from agents.xxx`, `from utils.xxx`, etc., not `from src.agents.xxx`. The old `FurnaceMind/` package was flattened into top-level dirs under `src/`.

---

## 1. Blast Furnace Basics

### What this monitors

**BF2** at Evonith Steel. A blast furnace converts iron ore + coke + sinter/pellets into hot metal (liquid iron). Key inputs from the top (burden — ore, coke, sinter, pellet, flux) descend while hot blast (preheated air + O₂ + steam) is injected at the bottom through tuyeres. PCI (Pulverised Coal Injection) is co-injected with the blast as a partial coke substitute.

### Key Performance Indicators (KPIs)

| KPI | InfluxDB field | Description |
|---|---|---|
| Fuel Rate | `fuel_rate` | Total fuel consumed per tonne hot metal (kg/tHM) |
| Coke Rate | `coke_rate` | Coke consumed per tonne hot metal (kg/tHM) |
| PCI Rate | `coal_rate_actual_value` | PCI coal injected (kg/tHM) |
| ETA CO | `body_etaco` | Gas utilization efficiency — CO→CO₂ conversion; higher is better |
| Production Rate | `production_per_hour` | Hot metal produced (t/hr) |
| RAFT | `body_raft` | Raceway Adiabatic Flame Temperature — thermal driving force |
| Permeability | `body_perm` | Burden gas permeability index |
| Total ΔP | `body_dp_total` | Top-to-bottom pressure differential across burden |

**Coke-to-PCI substitution ratio: 0.53** — 1 kg PCI replaces 0.53 kg coke.

**Unit Cost formula** = 0.25 × (Coke Rate + 0.53 × PCI Rate) [Lakhs/tHM]

### Furnace Coordinate System

- **Y-axis** = elevation from furnace bottom (metres), range 0–20 m
- **X-axis** = radial distance from centreline (negative = outward), range -4–0 m
- Furnace profile outline (x, y): (-2.8, 4.374) → (-2.8, 6.795) → (-3.15, 8.335) → (-3.15, 11.290) → (-3.65, 14.390) → (-3.65, 15.89) → (-2.898, 20.0)

### Furnace Zones

| Zone | Elevation (m) | Description |
|---|---|---|
| Hearth | 0 – 5.5 | Molten iron and slag accumulate; tapped via taphole |
| Tuyere | 5.5 – 10.5 | Hot blast injection zone; PCI injected here; raceway combustion |
| Bosh | 10.5 – 12.9 | Widest zone; burden softening and melting begins |
| Belly | 12.9 – 15.0 | Transition zone |
| Stack | 15.0 – 20.0 | Solid burden descends; ore reduction with CO gas |

### Shifts

Operations run in fixed **8-hour shifts** (A: 06:00–14:00, B: 14:00–22:00, C: 22:00–06:00 IST). All shift analysis uses these windows.

---

## 2. InfluxDB Data Schema

**Bucket:** `bf2_evonith_raw` | **Org:** Blast Furnace, Evonith | **Host:** AWS eu-central-1

There are **6 measurements** (InfluxDB tables). Config in `src/config/setting_ds_dv.yml` under `data_mapping`.

### Measurement: `temperature_profile`

**110 circumferential temperature sensors** embedded in the furnace wall at 11 elevations.

Field naming: `temp_{elevation_mm}_{letter}` — e.g., `temp_4373_a`, `temp_8335_n`

| Elevation (mm) | Elevation (m) | Sensor Count | Letters | Zone |
|---|---|---|---|---|
| 4373 | 4.373 | 7 | A–G | Hearth |
| 5411 | 5.411 | 13 | A–M | Tuyere |
| 5757 | 5.757 | 13 | A–M | Tuyere |
| 6103 | 6.103 | 13 | A–M | Tuyere |
| 6795 | 6.795 | 12 | A–L | Tuyere |
| 7565 | 7.565 | 14 | A–N | Tuyere |
| 8335 | 8.335 | 14 | A–N | Tuyere/Bosh |
| 9105 | 9.105 | 12 | A–L | Bosh |
| 12975 | 12.975 | 4 | A–D | Belly |
| 15162 | 15.162 | 4 | A–D | Stack |
| 18660 | 18.660 | 4 | A–D | Stack |

The letters (A, B, C, …) represent circumferential positions around the furnace at that elevation. The 18660mm level (4 sensors) is the key indicator for channeling detection — abnormal spread across A–D signals asymmetric gas flow.

### Measurement: `process_params`

~30 primary operational fields:

| Field | Description |
|---|---|
| `hot_blast_vol_nm3h` | Hot blast volume (Nm³/hr) |
| `hot_blast_press` | Hot blast pressure (bar) |
| `hot_blast_temp` | Hot blast temperature (°C) |
| `top_press_avg` | Top pressure average (bar); also `top_press_1/2/3/4` individually |
| `top_temp_avg` | Top gas temperature average (°C); also `top_temp_1/2/3/4` |
| `steam_injection` | Steam injection (kg/hr) |
| `oxygen_enrichment_pct` | O₂ enrichment (%) |
| `tuyere_velocity` | Tuyere blast velocity |
| `co_pct` / `co2_pct` / `h2_pct` | Top gas composition (%) |
| `body_etaco` | ETA CO (gas utilization) |
| `body_raft` | RAFT (°C) |
| `body_perm` | Permeability index |
| `body_dp_bottom` / `body_dp_top` / `body_dp_total` | Differential pressure (bar) |
| `fuel_rate` | Total fuel rate (kg/tHM) |
| `coke_rate` | Coke rate (kg/tHM) |
| `coal_rate_actual_value` | PCI coal rate (kg/tHM) |
| `production_per_hour` | Hot metal production (t/hr) |
| `runner_temp_pci_taphole` / `runner_temp_cr_taphole` | Runner temps near taphole (PCI side / CR side) |
| `runner_temp_pci_skimmer` / `runner_temp_cr_skimmer` | Runner temps near skimmer |

### Measurement: `heatload_delta_t`

Cooling stave heat load arranged in **Rows R6–R10** (5 rows), each row with **32 staves** divided into 4 quadrants:

| Quadrant | Staves |
|---|---|
| Q1 | 1–8 |
| Q2 | 9–16 |
| Q3 | 17–24 |
| Q4 | 25–32 |

Fields: `heat_load_row_{6-10}` (per-row), `heat_load_r{6-10}_q{1-4}` (per quadrant), `heat_load_row6_10_q{1-4}` (cross-row quadrant averages).

### Measurement: `delta_t`

Cooling water temperature differential (ΔT = T_out - T_in) per stave:
- Row averages: `delta_t_avg_row{6-10}`
- Quadrant averages: `delta_t_avg_row6_10_q{1-4}`
- Individual stave pairs: `delta_t_r{row}_stave_{n}` (e.g., `delta_t_r6_stave_1` through `delta_t_r6_stave_32`)

### Measurement: `cooling_water`

Flow (m³/hr), pressure (bar), and temperature (°C) per cooling circuit zone:

| Field | Zone |
|---|---|
| `cw_hearth_flow_m3h` / `cw_hearth_press_bar` | Hearth |
| `cw_bottom_flow_m3h` / `cw_bottom_press_bar` | Bottom |
| `cw_bosh_belly_flow_m3h` / `cw_bosh_belly_press_bar` | Bosh & Belly |
| `cw_lower_stack_flow_m3h` / `cw_lower_stack_press_bar` | Lower Stack |
| `cw_upper_shaft_flow_m3h` / `cw_upper_shaft_press_bar` | Upper Shaft |
| `cw_tuyere_nose_flow_m3h` / `cw_tuyere_nose_press_bar` | Tuyere Nose |
| `cw_mains_temp_c` / `cw_hp_mains_temp_c` | Mains temperatures |

### Measurement: `miscellaneous`

Stock levels, flare stack, coal injection switches, and charging:
- `stock_rod_radar_level`, `stock_rod1_pos`, `stock_rod2_pos` — burden stock level
- `flare_press`, `flare_bypass_press`
- `coal_sw_01` through `coal_sw_18` — PCI coal flow switches (18 lances)
- `skip_car_trips_hour` — charging rate

### Offline (manual-entry) data — now in Neon PostgreSQL

Manual-entry data at lower temporal resolution lives in the Neon schema `offline_feed` (section 10); the former
InfluxDB bucket `bf2_evonith_offline_utc` is no longer read.

| Report | Neon table | Default cadence |
|---|---|---|
| Hot Metal & Slag | `offline_feed.hot_metal_slag_analysis` | Hourly |
| Charge data | `offline_feed.charge_data` | Hourly |
| Raw material chemistry | `offline_feed.{ore,sinter,fuel,flux}_chemistry` | Per lab sample |
| Daily Production Report | `offline_feed.dpr_data` | Daily |

### Parameter Synonyms (3 naming systems)

| Parameter | InfluxDB field | ML dataset column | MCartech tag |
|---|---|---|---|
| Fuel Rate | `fuel_rate` | `Act. Fuel RateKg/Thm.` | `BF2 Fuel rate (Kg/THM)` |
| ETA CO | `body_etaco` | `FurnaceTopGasAnalysisCO2ETACO` | `BF2_BODY_ETACO` |
| Production | `production_per_hour` | `ProductionTonnesPerHr` | `BF2 Production per hr` |
| Coke Rate | `coke_rate` | `Coke Rate Kg/Thm` | `BF2 Coke rate (Kg/THM)` |
| Hot Blast Volume | `hot_blast_vol_nm3h` | `Hot Blast VolumeNm3/Hr.` | `BF2_PROC Hot Blast Volume` |

---

## 3. Qdrant Shift Summaries (Work In Progress)

**Status: WIP.** The shift summary pipeline exists but aggregation and regular scheduling are incomplete.

### Two Qdrant Collections

| Collection | Embeddings | Dim | Purpose |
|---|---|---|---|
| `furnace_shift_summaries` (env: `SHIFT_QDRANT_COLLECTION`) | Local sentence-transformers | 384 | Shift/day/week reports |
| `furnacemind_knowledge` (env: `KNOWLEDGE_QDRANT_COLLECTION`) | Voyage multimodal | 1024 | Uploaded operator docs |

### Shift Summary Schema (`src/agents/memory/schemas.py`)

Each `ShiftSummary` stored in Qdrant has:

```
shift_id:              YYYY-MM-DD_Shift_A|B|C
shift_start/end:       Timestamps
stability_index:       0–100 numeric score
stability_status:      UNKNOWN | NORMAL | STABLE | WARNING | UNSTABLE
anomalous_parameters:  List of parameter names flagged
anomaly_details:       {param → {severity, trend, z_score, delta_vs_prev, reasons}}
stability_penalties:   {param → penalty_contribution}
early_drift:           {param → early warning signals}
operator_context:      {notes, feedback: {rating 1–5, comment}}
```

Optional future fields: `control_actions`, `fuel_efficiency_indicator`, `thermal_balance_indicator`, `material_condition_notes`

### How Shifts Are Built and Analyzed

**`ShiftBuilder`** (deleted — was `core/shift_builder.py`): Partitions a DataFrame into 8-hour windows (A/B/C), handles IST timezone.

**`ShiftAnalyzer`** (deleted — was `core/shift_analyzer.py`): Z-score analysis on each shift:
- z_warn threshold ≈ 2.5, z_critical ≈ 3.5
- 0 anomalies → stable; 1–3 → warning; >3 → unstable
- Calls LLM with `SHIFT_ANALYZER_SYSTEM` + `SHIFT_ANALYSIS_TASK` prompts (7-section structured report)
- Returns `(llm_summary, structured_summary)` where structured_summary feeds the Qdrant payload

### LLM Reporting Prompts (`src/utils/prompts.py`)

All prompts enforce **ACTION / REASON / MAGNITUDE** discipline. KPI priority order is hard-coded:
- **High**: Fuel Rate, ETA CO, Production Rate
- **Medium**: Quadrant heat loads (R6–R10, Q1–Q4)

Report types: `SHIFT_ANALYSIS_TASK`, `CONTEXTUAL_ANALYSIS_TASK` (vs prior shifts), `DAILY_REPORT_TASK`, `WEEKLY_REPORT_TASK`, `BIWEEKLY_REPORT_TASK`

### Persistence (`src/agents/memory/structured_store.py`)

File-based JSON (atomic writes via `.tmp` files):
- `shift_summaries.json`
- `daily_summaries.json`
- `weekly_summaries.json`
- `biweekly_summaries.json`

---

## 4. V-OptimAIse — Recommendations Page

**File:** `src/custom_pages/4_💡_Recommendations.py`

The optimizer answers: *"Given the current raw material quality and burden, what blast parameters should I set to best achieve my target?"*

### Three Optimization Objectives

| Model | Output | Direction | Model file |
|---|---|---|---|
| Eta CO | `FURNACETOPGASANALYSISCO2ETACO` | Maximize | `src/models/etaco_opt_dec.pkl` |
| Production Rate | `PRODUCTIONTONNESPERHR` | Maximize | `src/models/prodrate_opt_dec.pkl` |
| Unit Cost | `UNITCOST LAKHS/THM` | Minimize | `src/models/unitcost_opt_dec.pkl` |

Models are pre-trained XGBoost/sklearn joblib models with paired scalers (`*_scaler_dec.pkl`).

### Control Parameters (7 — what the optimizer can vary)

1. `HOT BLAST PRESSUREBAR`
2. `TOPPRESSUREBAR`
3. `HOT BLAST TEMP.OC`
4. `STEAMKGS/HR.`
5. `HOT BLAST VOLUMENM3/HR.`
6. `O2 ENRICHMENT %`
7. `PCI_KG/THM` (PCI injection rate)

The user can **fix** any control parameter (checkbox override), locking it at a specified value. Only free parameters are passed to the optimizer. Bounds are persisted in `src/data/control_bounds.json` and loaded on page startup.

### Input Parameters (features, read-only — 9 groups)

These describe current raw material quality and burden, fetched from live InfluxDB ML dataset and historical CSV:

| Group | Key fields |
|---|---|
| **Coke** | VM%, Ash%, IM%, FC%, Moisture%, Calc MT |
| **Nut Coke** | VM%, IM%, FC%, Ash%, Moisture%, Calc MT |
| **PCI** | FC%, Ash%, VM%, IM%, Calc MT |
| **Ore** | Fe(T)%, LOI%, TM%, MgO%, SiO₂%, Al₂O₃%, CaO%, K₂O%, Na₂O%, P%, TiO₂%, MnO%, Calc MT |
| **Sinter** | RI, RDI, AI (strength indices), P%, SiO₂%, MgO%, FeO%, Al₂O₃%, CaO%, Fe(T)%, Basicity, Calc MT |
| **Pellet** | SiO₂%, Al₂O₃%, Fe₂O₃%, MgO%, TiO₂%, CaO%, MnO%, K₂O%, Na₂O%, TM%, LOI%, P%, Calc MT |
| **Flux** | TM%, SiO₂%, Fe₂O₃%, Al₂O₃%, LOI%, MgO%, CaO%, Calc MT |
| **Burden distribution** | Coke discharge time, weighted coke angle, total coke portions, non-coke discharge time, weighted non-coke angle, total non-coke portions |
| **Other** | Charges/hr, Stock rod level, H₂% in top gas |

### Optimization Algorithm (`src/utils/recommendations/optimiser.py`)

**Algorithm:** `scipy.optimize.differential_evolution` (strategy: `best1bin`, polish: True, population: 15, max_iter: 30, tol: 0.01)

**Objective function** (minimized by scipy):
```
f(x) = maxmin * y_pred_scaled(x) + lambda_reg * ||x_scaled - x_prev_scaled||²
```
- `maxmin = -1.0` for maximize objectives, `+1.0` for minimize
- `lambda_reg` = regularization parameter (default 0.05, user-adjustable 0.0–0.5 via slider)
- The penalty term penalizes large jumps from current operating point — prevents impractical recommendations
- Prediction and penalty both computed in scaled space (scaler loaded per model)

**Returns:** Dict with optimal control param values, `{param}_previous` vs `{param}_current` for all three model outputs, and optionally dependent variables from `build_bf_dependency_graph()`.

### Data Flow (`src/utils/recommendations/data.py`)

1. `df_hist` — Historical ML dataset CSV (`config['DATA']`, currently `V13_df_filtered.csv`)
2. `df_live_row` — Latest values from InfluxDB ML bucket (last 1 month, averaged to single row)
3. `df_full` — Concat of both; used for scaler fitting and feature engineering
4. Lag features created if the model expects them (configured by `TIMESTEPS: 3` in vsense config)
5. `UNITCOST LAKHS/THM` computed as derived column: `0.25 × (COKE_RATE + 0.53 × PCI_RATE)`

### LLM Review

After optimization, results are sent to OpenAI Responses API with `code_interpreter` tool for a concise, numeric, actionable recommendation. System prompt: "senior blast furnace advisor — be concise, numeric, and actionable."

---

## 5. AI Copilot Page

**File:** `src/custom_pages/5_🤖_AI_Copilot.py`

Uses **OpenAI Responses API** (not LangChain) with `code_interpreter` tool enabled. `OPENAI_MODEL` env var (default: `gpt-5-mini`).

### Tab 1 & 2: Unit Cost & Burden Distribution Analysis

Static LLM analysis against best historical period (Apr–Jun 2024). Tabs differ in scope:
- **Tab 1**: Fuel cost drivers — wind parameters, flux, ash%, alkalis, PCI sensitivity. Sections: high-confidence drivers, counter-moving levers, action checklist.
- **Tab 2**: Burden distribution impact on unit cost. Key empirical findings (R²≈0.43 OLS on ~5,900 rows):
  - More NON-COKE portions → lower cost (strongest effect)
  - More COKE portions → higher cost
  - NON-COKE angle outward → lower cost
  - Common best pattern: ~10–11 coke portions, ~8 non-coke portions, NON-COKE weighted angle ~28° with ≥25% outer share

### Tab 3: Channeling Analysis (Demo Model — UAT model pending merge)

**Channeling** = asymmetric/preferential gas flow through part of the burden, causing uneven thermal/chemical profiles. Detected from temperature spread at the 18660mm (Stack) sensors.

**`compute_propensity_suite()`** (`src/utils/anomaly_propensity.py`) — fetches last 8 hours of online data (15-min average) and computes 4 propensity scores:

| Metric | Signal used | Description |
|---|---|---|
| **Channeling** | 18660mm sensor spread | Std dev across `temp_18660_a/b/c/d`; high spread = asymmetric gas flow |
| **ΔP instability** | `body_dp_total` | Pressure differential anomaly |
| **Permeability instability** | `body_perm` | Permeability index anomaly |
| **Top pressure instability** | `top_press_avg` | Top pressure variability |

**Score formula** (each metric, 0–100):
```
score = 100 × (0.6 × mag + 0.4 × var)

mag = min(1.0, |z_max| / z_threshold)     # magnitude component
var = min(1.0, z_std / zstd_threshold)     # variability component
```
- z-scores computed on rolling window vs historical baseline
- **Alarm condition:** z_abs_max ≥ 2.5 AND z_std ≥ 1.0
- Each metric returns: `score_0_100`, `alarm` (bool), `alarm_reason`, `z_abs_max_last_hour`, `z_std_last_hour`

The full channeling model (UAT) will replace or extend this demo when merged. The demo is intentionally simple — production model will incorporate more features and higher predictive accuracy.

**Anomaly LLM analysis** (`build_anomaly_prompt()`): sends the 8-hour sensor snapshot to LLM which checks for temperature spikes, heatload excursions, gas/pressure instability, blowdowns/startups, and maps findings to actionable controllables (HB temp/vol/pressure, O₂, steam, PCI, burden quality).

### Operator Feedback Section

Thumbs up/down voting with optional text feedback on AI responses. Currently stored in session state; persistence to vector DB is a future TODO.

---

## 6. FurnaceMind — AI Co-Operate Chatbot

**Files:**
- Page: `src/custom_pages/7_🧠_FurnaceMind.py`
- Agent loop: `src/agents/furnacemind/agent.py`
- Tools: `src/agents/furnace_tools.py`
- Skills: `src/agents/furnacemind/skills.py`
- System prompt: `src/agents/furnacemind/context.py`
- UI components: `src/ui/furnacemind_sections.py`
- LLM client: `src/agents/llm/llm_client.py`
- Prompts: `src/utils/prompts.py`

### Agent Architecture

**Custom tool-calling loop** (`agents/furnacemind/agent.py`) with **OpenRouter** (OpenAI-compatible API), max 8 iterations per turn. Supports reasoning models (DeepSeek-R1, MiniMax M2.5) — `<think>` blocks are stripped before display. **Not** LangChain AgentExecutor.

**Session state keys:**
- `fm_df` — Current DataFrame (set by fetch tools)
- `fm_df_meta` — Metadata about the fetched dataset
- `fm_fig` — Current Plotly figure (set by `execute_python_plot`)
- `fm_datasets` — Dict of all fetched datasets keyed by dataset_id
- `chat_history` — List of `{"role", "content", "type"}` dicts; type is "text" or "plotly"
- `shift_store` — QdrantVectorStore (shift summaries, 384-dim local embeddings)
- `knowledge_store` — KnowledgeVectorStore (uploaded docs, 1024-dim cloud embeddings)

### UI Layout

- **Left 60%**: Current dataframe (from CSV) + download button + Plotly chart
- **Right 40%**: Full chat history (text + embedded Plotly charts)
- **Bottom**: `st.chat_input()` full-width

### Tools (9 functions dispatched by `execute_openai_tool_call`)

| # | Tool | Description |
|---|------|-------------|
| 1 | `fetch_online_data` | InfluxDB live telemetry (up to 90 days, auto-windowed) |
| 2 | `fetch_offline_data` | Manual/shift report data (HM_SLAG, CHARGE, RAW_MATERIAL, DPR) |
| 3 | `merge_furnace_data` | Align + merge online + offline datasets on timestamps |
| 4 | `fetch_ml_data` | Load date-range slice from pre-merged ML dataset (hourly, IST) |
| 5 | `concat_datasets` | Concatenate datasets vertically (temporal union) |
| 6 | `load_static_shift_data` | Load 8-hour shift data from static ML dataset |
| 7 | `search_shift_history` | Semantic search on Qdrant shift summaries (384-dim) |
| 8 | `search_knowledge_docs` | Semantic search on uploaded operator docs (1024-dim) |
| 9 | `execute_python_plot` | Execute sandboxed Plotly code (the current frame as `df`, also `fm_df`); result in `fm_fig` |

Since then also `render_heatload_plot`, the live-twin tools (`agents/twin_tools.py`, section 12), `show_skill_chart`
(shows the chart a quick skill prepared, `fm_skill_charts` of the tools' state) and `lookup_plant_facts` (the plant
fact register as FurnaceMind may show it, `agents/furnacemind/plant_facts.py`).

### Quick skills (user decision 13 Nov 2026)

Seven plant skills replace Unit Cost, Shift to Best and Heatloads (`skill_registry._BUILTIN_SKILLS`, handlers on
`SkillEngine`, analysis in `agents/furnacemind/plant_skills.py`, settings `config/furnacemind_skills.yml`):
**Shift Pulse** (the page's shift against the 21 shifts before it; a running shift up to now), **Thermal Watch** (HMT
per tap and Si, 24 h, against `shift_report.yml` limits, drivers 12 h against 3 d), **Gas Flow Lens** (wall
temperatures A-D at 18.660 / 15.162 / 12.975 m, uptakes, top gas, ΔP and pressure swings, stock rods; 8 h against
7 d), **Wall Heat Map** (heat load R6-R10 × Q1-Q4, stave ΔT, cooling water; 8 h against 14 d), **Slag & Burden
Check** (slag against `utils.slag_bands` and practice, blend shares from the raw charge record, latest sinter; 24 h
against 7 d), **Fuel Drivers** (highest against lowest fuel days of 30, coke effects from the COKE facts) and **Trial
Board** (open facts grouped by `next_test`, why each is open, the levers' day-to-day range). Each computes its numbers
in Python (median and 1.4826 × MAD as the usual spread; `valid` ranges drop stuck tags such as PCI outside 80-320
kg/tHM; `floor_pct` keeps tiny changes of steady flows usual) and returns a filled report form; the model writes
the note and calls `show_skill_chart`. **No IP in a skill turn** (`skill_guard.py`): the turn is offered
`SKILL_TOOLS` only (no live-twin or optimiser tool) and `skill_system_prompt` (persona without the twin routing, no
`TOOLS*.md`), in the agent service and on page 7; the fact register is shown without MOD / VAL, basis, note, params
or se, and a fact whose text names a method or model is left out (`METHOD_WORDS` = the SPA's `method-words.ts`, kept
equal by `tests/test_furnacemind_skill_guard.py`, plus STRATA / FORGE / TRACE). The code's skills show whether or not
the `furnace_mind.skills` table has rows; a row with the same slug renames or hides one, rows of the retired skills
are ignored; `scripts/furnacemind_skills_sync.py` (dry run; `--apply` after the release is deployed) tidies the
table. That is page 7's source only: the SPA's buttons are the published quick skills of the twin store's skill store
(section 12, *FurnaceMind skills and scheduled jobs*), where each analysis' note layout is the skill's editable body
(`agents/furnacemind/skill_forms.py`, the same prompts as before by default; the numbers stay in Python). Trial Board and `lookup_plant_facts` read the register's trial list (`plant_facts.trials` / `shown_trial`:
plant wording, benefit as a Rs/tHM range, no model or validation fact); titles of the codes not on the list (Q1-Q12,
T4, T9) go in `skills.trial_board.trial_titles`. Tests
`tests/test_furnacemind_plant_skills.py` (synthetic data `tests/plant_skill_fakes.py`), `test_skill_registry.py`.

### LLM Client (`src/agents/llm/llm_client.py`)

Two clients:
- **`OpenRouterClient`** — used by FurnaceMind agent. Wraps OpenRouter API (OpenAI-compatible). Methods: `generate(system, user)`, `chat_completions(messages, tools, tool_choice)`. Sends HTTP-Referer and X-Title headers for OpenRouter tracking.
- **`OpenAIClient`** — used by AI Copilot and Recommendations. Wraps OpenAI Responses API + Chat Completions fallback. Methods: `generate(system, user)`, `generate_with_tools(messages, tools, tool_choice)`.

`get_llm_client(prefer)` returns `OpenRouterClient` by default.

---

## 7. Material Balance Visualiser

**File:** `src/custom_pages/6_⚖️_Material_Balance.py`

Single-date element balance showing how many tonnes of each element (Fe, C, Si, Ca, Mg, Al, Mn, S, P, O, N, H) entered the furnace via raw materials + blast + steam and how many tonnes left via hot metal + slag + top gas. Surfaces accuracy gaps in raw-material reporting and provides an empirical baseline before finer streams (dust catcher, sludge, granulation losses) are added.

### Files

| Path | Role |
|---|---|
| `src/custom_pages/6_⚖️_Material_Balance.py` | Streamlit page — UI orchestration only |
| `src/utils/material_balance/__init__.py` | Package init |
| `src/utils/material_balance/constants.py` | Atomic weights, oxide→element table, `MaterialSpec` registry |
| `src/utils/material_balance/data_sources.py` | Day-window fetchers for RM, HM/Slag, DPR, online `process_params` |
| `src/utils/material_balance/compute.py` | Pure element-balance math + `run_full_balance(day)` entry point |
| `src/utils/material_balance/dpr_mapping.py` | DPR field discovery + yml load/save |
| `src/plotters/material_balance_plots.py` | Sankey, per-element bars, furnace diagram, closure styler |
| `src/config/material_balance.yml` | Constants, ash assumptions, DPR field mapping, future-stream hooks |

### Data Flow

```
date_picker (default = yesterday IST, max = yesterday)
        │
get_day_window_utc(date) → (start_utc, end_utc)
        │
        ├── fetch_rm_for_day          → clean_rm_data → 1-row composition DF (3-shift avg)
        ├── fetch_hm_slag_for_day     → 1-row chemistry DF (24-hour avg)
        ├── fetch_dpr_for_day         → raw DPR row(s); apply_dpr_mapping → mass dict
        └── fetch_online_aggregates   → dict {hot_blast_vol, o2_enr, steam, co_pct, …}
                │
                ▼
        compute.run_full_balance(day)
                │
        ┌───────┼─────────────────┐
        ▼       ▼                 ▼
    inputs   outputs        closure_table
                │
        ┌───────┼────────────────┬──────────────────┐
        ▼       ▼                ▼                  ▼
   build_sankey  build_per_     style_closure_     build_furnace_
                 element_bars   table              diagram
```

### Element Conversion Algorithm

For each raw material, `material_to_elements(mass_t, row, spec, ash_assumptions)` walks the `MaterialSpec.composition` dict. Each column maps to a `(token, kind)`:

- **`"direct"`**: column reports the element wt% directly → `out[token] += mass_t × pct/100`
- **`"oxide"`**: column reports an oxide wt% → split into element + O via `OXIDE_TO_ELEMENT_MASS_FRAC`
- **`"H2O"`**: moisture → split into H + O by molecular weight
- **`"ASH"`**: ash% → distributed among oxides using a constant assumption from `material_balance.yml` (`coke_ash_assumption_pct` or `pci_ash_assumption_pct`)
- **`"LOI"`**: loss-on-ignition → dropped in v1 (TODO: split into CO₂ + H₂O)

### Gas-Phase Math

**Blast (O + N from air + O₂ enrichment):**
```
o2_flow = (wind × (20.8 + enr)/100 − 0.208 × wind) / 0.792
air_only = wind − o2_flow
O_air_t  = air_only × 24 × 1.293 × 0.232 / 1000
N_air_t  = air_only × 24 × 1.293 × 0.755 / 1000
O_enrich = o2_flow × 24 × (32 / 22.414) / 1000
```

**Steam (H + O):**
```
H_steam_t = steam_kgh × 24 × (2.016 / 18.015) / 1000
O_steam_t = steam_kgh × 24 × (16.0 / 18.015) / 1000
```

**Top gas (C + O + H + N):** uses `bosh_vol_from_formula` from `utils/recommendations/dependencies.py` to estimate total top-gas volume, then applies CO/CO₂/H₂/N₂ percentages from online `process_params`. Runtime sanity check caps volume at 10× daily wind.

### MaterialSpec Registry (`constants.py`)

7 input materials registered with their InfluxDB field names:

| Material | Mass field | Key composition columns | Ash assumption |
|---|---|---|---|
| Coke | `coke_mt` | `coke_fc_pct` (C), `coke_ash_pct`, `coke_moist_pct` | `coke` |
| Nut Coke | `nutcoke_prime_mt` | `nutcoke_fc_pct` (C), `nutcoke_ash_pct`, `nutcoke_moist_pct` | `coke` |
| PCI | `pci2_mt` | `pci2_fc_pct` (C), `pci2_ash_pct` | `pci` |
| Ore | `ore_mt` | `ore_fe_total_pct` (Fe), `ore_sio2_pct`, `ore_cao_pct`, … | — |
| Sinter | `sinter_mt` | `sinter_fe_total_pct`, `sinter_sio2_pct`, `sinter_feo_pct`, … | — |
| Pellet | `lloyds_pellet_mt` | `lloyds_pellet_pct_fe2o3`, `lloyds_pellet_pct_sio2`, … | — |
| Flux | `flux_mt` | `flux_sio2_pct`, `flux_fe2o3_pct`, `flux_cao_pct`, … | — |

### Output Streams

- **Hot Metal**: `chem_pct_fe`, `chem_pct_c`, `chem_pct_si`, `chem_pct_mn`, `chem_pct_p`, `chem_pct_s`, `chem_pct_ti` — all direct element wt%
- **Slag**: `slag_pct_sio2`, `slag_pct_cao`, `slag_pct_mgo`, `slag_pct_al2o3`, `slag_pct_feo`, `slag_pct_mno`, `slag_pct_k2o`, `slag_pct_na2o`, `slag_pct_tio2` (oxides) + `slag_pct_s` (direct)
- **Top Gas**: C, O, H, N from CO/CO₂/H₂/N₂ gas composition
- **Unaccounted**: placeholder at 0 t in v1 (future: dust catcher, sludge, granulation)

### DPR Field Mapping

DPR column names are not documented. The page exposes a one-time mapping UI that lists every column found on a sample DPR row and persists choices to `material_balance.yml`. Nine canonical fields: `hm_mass_t`, `slag_mass_t`, `coke_mass_t`, `nut_coke_mass_t`, `pci_mass_t`, `ore_mass_t`, `sinter_mass_t`, `pellet_mass_t`, `flux_mass_t`.

When the mapping is incomplete, masses fall back to RM `*_mt` columns; HM falls back to `production_per_hour × 24`; slag falls back to `0.30 × HM`.

### UI Layout

- **Top row**: Date picker (default yesterday IST) | Refresh button | Overall closure KPI tile
- **Left 70%**: 3 tabs — Sankey | Per-element bars | Closure table
- **Right 30%**: Lightweight furnace cross-section diagram with labelled inflow/outflow arrows
- **Bottom**: Sankey-mode radio (Total mass / Element-focused), DPR mapping expander, Assumptions expander

### Closure Table

Per-element In_t / Out_t / Closure% / Delta_t with traffic-light row colours: green (95–105 %), yellow (85–115 %), red (outside). Thresholds configurable in `material_balance.yml`.

### Caching

| Function | TTL | Notes |
|---|---|---|
| `fetch_rm_for_day` | 1 h | RM is 8-hourly |
| `fetch_dpr_for_day` | 1 h | DPR is daily |
| `fetch_hm_slag_for_day` | 10 min | Hourly source |
| `fetch_online_aggregates_for_day` | 10 min | 1 h-windowed `process_params` |

Refresh button calls `clear_day_caches(day)` to invalidate all four.

### Future-Extension Hooks

Each is a no-op function or null yml field today:

1. **Dust catcher / top-gas solid losses** — `compute_unaccounted_solids()` returns `{}` in v1; Sankey "Unaccounted" node already wired at 0 t
2. **Sludge** — `material_balance.yml → future_streams.sludge_t` placeholder
3. **Slag granulation loss** — separate output stream slot reserved
4. **LOI breakdown** — per-material `loi_split_pct = {CO2: x, H2O: y}` in yml
5. **Per-element historical trend** — future tab: loop `run_full_balance` over 30 days
6. **Hot blast humidity** — additional H + O input if a humidity field appears
7. **Lab ash chemistry** — replace constant ash assumption with monthly lab updates

---

## 8. Architecture Summary

### Entry Points
- `run_streamlit.py` → `src/app.py` → authentication gate → `st.navigation()` using `page_registry.get_navigation_pages()`

### Pages

| Page | File | Purpose |
|---|---|---|
| Welcome | `1_Welcome.py` | Dashboard landing |
| Data Explorer | `2_Data_Explorer.py` | Browse InfluxDB data; build/manage ML dataset |
| Data Visualisation | `3_Data_Visualisation.py` | Temperature + heatload contour plots |
| V-OptimAIse | `4_Recommendations.py` | ML optimizer for blast parameters |
| AI Copilot | `5_AI_Copilot.py` | Channeling analysis, unit cost review, anomaly LLM |
| Material Balance | `6_Material_Balance.py` | Per-element daily mass balance (12 elements, Sankey + bars + closure table) |
| FurnaceMind | `7_FurnaceMind.py` | Custom tool-calling agent with 9 data/plot tools |
| Feedback | `8_Feedback.py` | Feedback ticket board (SQLAlchemy, SQLite/PostgreSQL) |
| Blend Mix Optimiser | `9_Blend_Optimizer.py` | Ore + flux LP blend at a fixed production (BMO) |
| Coke Energy Model | `10_Coke_Energy.py` | Two-zone (Rist) energy balance per shift; coke burnt vs charged vs modelled |
| Burden & Fuel Optimiser | `11_Burden_Fuel_Optimiser.py` | Ore + flux + fuel blend and production level on the energy model (section 11) |

### Key Supporting Modules

| Module | Path | Role |
|---|---|---|
| `DataframesProcessor` | `src/utils/recommendations/data.py` | Merges historical CSV + live InfluxDB for optimizer |
| `run_optimiser` | `src/utils/recommendations/optimiser.py` | Differential evolution optimizer |
| `compute_propensity_suite` | `src/utils/anomaly_propensity.py` | 4 channeling/instability z-score metrics |
| `furnace_tools` | `src/agents/furnace_tools.py` | 9 tool functions (fetch, merge, search, plot) |
| `agent.py` | `src/agents/furnacemind/agent.py` | Custom tool-calling loop + reasoning-model cleanup |
| `QdrantVectorStore` | `src/agents/memory/vector_store.py` | Shift summary semantic search (384-dim, cosine) |
| `StructuredStore` | `src/agents/memory/structured_store.py` | JSON persistence for shift/daily/weekly summaries |
| `Settings` | `src/utils/settings.py` | Pydantic singleton for all FurnaceMind config |
| `OpenRouterClient` | `src/agents/llm/llm_client.py` | LLM wrapper (FurnaceMind agent) |
| `TicketService` | `src/data/tickets/service.py` | Ticket CRUD + audit events (Feedback page) |
| `TicketRepository` | `src/data/tickets/repository.py` | SQLAlchemy ticket persistence |
| `page_registry` | `src/config/page_registry.py` | Central page navigation registry |
| `run_full_balance` | `src/utils/material_balance/compute.py` | Element-balance math: material→element, gas-phase, closure table |
| `MaterialSpec` | `src/utils/material_balance/constants.py` | Declarative spec per raw material (composition → element mapping) |
| `material_balance_plots` | `src/plotters/material_balance_plots.py` | Sankey, per-element bars, closure styler, furnace diagram |

### Authentication
- Cookie-based sessions (`streamlit-cookies-manager`, prefix `bf_dashboard_`)
- `src/utils/session.py` — `is_logged_in()`, `is_admin()`, `is_supervisor()`
- Three roles: `admin`, `supervisor`, `user`

### Configuration Files
- `src/config/setting_ds_dv.yml` — InfluxDB mappings, furnace geometry, sensor layout
- `src/config/setting_vsense.yml` — V-OptimAIse: 3 models, control/input/output params, `LAMBDA_REG`, `OPTIM_STEPS`, `TIMESTEPS`
- `src/config/materials.yml` — Hoppers, materials, burden fields (for PostgreSQL `Database`)
- `src/config/material_balance.yml` — Element list, ash assumptions, DPR field mapping, closure thresholds, future-stream hooks
- `src/config/page_registry.py` — Central page navigation registry (`PAGE_REGISTRY` tuple)
- `src/config/logger_setting.yml` — Logging configuration (YAML-based)
- `.env` — All secrets

### Key Patterns
- **SCD Type-2** for PostgreSQL history tables — `valid_upto IS NULL` = current row
- **Data fetcher adapter** — all InfluxDB fetchers extend `BaseDataFetcher`; mappings from `data_mapping` in yml
- **Settings singleton** — `from utils.settings import settings` for all FurnaceMind config
- **Page registry** — `src/config/page_registry.py` defines all pages; `app.py` uses `get_navigation_pages()`
- **Tickets layered pattern** — `data/tickets/` follows service → repository → models (SQLAlchemy 2.0 ORM)
- **Shift windows** — always 8-hour A/B/C; `ShiftBuilder` creates them, `ShiftAnalyzer` processes
- **KPI priority** in all LLM prompts — Fuel Rate → ETA CO → Production Rate → Quadrant heat loads; ACTION/REASON/MAGNITUDE discipline enforced

## 9. Feedback & Support Desk (Page 8)

**File:** `src/custom_pages/8_Feedback.py`

A shared ticket board for operators and engineers to report bugs, suggest improvements, and track resolution.

### Data Layer (`src/data/tickets/`)

| File | Role |
|---|---|
| `models.py` | SQLAlchemy 2.0 ORM: `Ticket`, `TicketEvent`, `TicketImage` + enums |
| `engine.py` | Engine/session factory; SQLite default at `src/storage/feedback/tickets.db` |
| `repository.py` | Low-level CRUD (session-scoped) |
| `service.py` | Business logic + Pydantic view models (`TicketService`, `TicketView`, etc.) |
| `__init__.py` | Public API re-exports |

### Enums
- `TicketCriticality`: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`
- `TicketStatus`: `OPEN`, `IN_PROGRESS`, `RESOLVED`, `DEPENDENCY_CONFLICT`, `CLOSED`

### Tables (3)
- `tickets` — main ticket record (page_name, criticality, description, status, audit fields)
- `ticket_events` — audit trail (status transitions + comments)
- `ticket_images` — screenshot metadata (file path + original filename)

### Authorization
- All logged-in users can create tickets and view the board
- Only `admin` / `supervisor` roles can update status, delete tickets, or access the management panel

### Storage
- SQLite by default: `src/storage/feedback/tickets.db`
- Override via `TICKETS_DB_URL` env var for PostgreSQL
- Schema auto-created via `Base.metadata.create_all()` (no Alembic)

### UI Helpers
- `src/utils/feedback_page.py` — `render_board()`, `render_overview_kpis()`, `render_management_panel()`
- `src/assets/css/feedback_style.css` — ticket card styling

---

## 10. Neon DB Offline Data Layer

All "offline" manual-entry data has migrated from InfluxDB (`bf2_evonith_offline_utc`, section 2 above is historical) to **Neon PostgreSQL**. The shared library is `furnace_data/furnace_data/offline.py` (whitelist `offline_tables.yml` beside it) in the editable package `furnace_data/`, consumed by the webapp, the `furnace-data-service` sidecar, and the `DatasetService` pipeline.

### PostgreSQL Schema Structure (4 schemas)

| Schema | Purpose |
|---|---|
| `offline_feed` | Operational offline data — charge, DPR, HM/Slag, raw material chemistry, static ML dataset |
| `ops_config` | Operator configuration snapshots — burden distribution, hopper material assignments |
| `plant_master` | Reference data — materials, hoppers, units, material categories |
| `identity` | User auth — users, user_roles |

### Key Tables (`furnace_data/furnace_data/offline_tables.yml`)

**`offline_feed` schema:**
| Table | Time col | Aggregatable | Key columns |
|---|---|---|---|
| `charge_data` | `date_time` | yes | sinter/pellet/ore/flux/coke/nut_coke/pci _mt (1..N variants) |
| `dpr_data` | `date_time` | yes | same + dust/slag/hm mass columns |
| `hot_metal_slag_analysis` | `date_time` | yes | chem_pct_c/mn/si/s/p/ti/fe, slag_pct_sio2/cao/mgo/al2o3/feo/s/na2o/k2o/tio2 |
| `ore_chemistry` | `date_time` | yes | material_code, fe_t, sio2, al2o3, cao, mgo, loi, tm, p, tio2, na2o, k2o, mno |
| `sinter_chemistry` | `date_time` | yes | material_code, fe_t, feo, sio2, al2o3, cao, mgo, basicity |
| `fuel_chemistry` | `date_time` | yes | material_code, tm, moisture, ash, vm, fc |
| `flux_chemistry` | `date_time` | yes | material_code, cao, mgo, sio2, al2o3, fe2o3, loi, tm |
| `raw_material_strength_analysis` | `date_time` | yes | ai, ti, rdi, ri |
| `raw_material_stock` | `date_time` | yes | material_code, stock_mt |
| `v_charge_material_quantities` | `date_time` | no | charge_data_id, material_code, quantity, unit_code |
| `v_dpr_material_quantities` | `date_time` | no | dpr_data_id, material_code, quantity |
| `feed_material_columns` | — | no | feed_name, source_column_name, material_code |
| `historical_static_ml_dataset` | `date_time` | no | allow_all_columns: all ML feature columns |

**`ops_config` schema:**
| Table | Description |
|---|---|
| `burden_history` | Wide snapshot: coke/noncoke _p01..p11 _rings/_angles, discharge_time, charge_pattern, purpose |
| `hopper_raw_material_history` | Wide snapshot: hopper_01..hopper_19 material codes |

**`plant_master` schema:** `materials`, `hoppers`, `units`, `material_categories`

### Logical Report Types (7 — `report_map` in `offline_tables.yml`)

| Report Key | Tables Joined |
|---|---|
| `HM_SLAG` | `offline_feed.hot_metal_slag_analysis` |
| `CHARGE` | `offline_feed.charge_data` |
| `DPR` | `offline_feed.dpr_data` |
| `RM_COMPOSITION` | ore_chemistry + sinter_chemistry + fuel_chemistry + flux_chemistry + material_fines_analysis + raw_material_strength_analysis + plant_master.materials |
| `RAW_MATERIAL_STRENGTH` | `offline_feed.raw_material_strength_analysis` |
| `BURDEN_DISTRIBUTION` | `ops_config.burden_history` |
| `HOPPER_MANAGEMENT` | `ops_config.hopper_raw_material_history` |

`RAW_MATERIAL_COMPOSITION` is a legacy alias of `RM_COMPOSITION` (label "Bunker Report" in `src/data/fetch_presets.py`).

### Query Types

| `query_type` | Description |
|---|---|
| `ts` / `raw` | Raw time-series rows, ordered by time |
| `average` | Single average row over entire window |
| `windowed-average` | Time-binned averages via PostgreSQL `date_bin()` |
| `hourly-average` | Alias for windowed-average with 1-hour bin |

### Core Library (`furnace_data/furnace_data/offline.py`)

```python
fetch_offline_data(table_name, time_range, query_type, window, columns, database_url) -> pd.DataFrame
fetch_offline_report(report_type, time_range, query_type, window, database_url) -> pd.DataFrame
get_offline_table_bounds(table_name) -> (start, end, count)
get_offline_report_bounds(report_type) -> (start, end, count)
resolve_offline_table_name(alias_or_full_name) -> canonical_name
list_offline_tables() -> dict  # JSON-serialisable whitelist snapshot
OFFLINE_TABLES, OFFLINE_REPORT_MAP  # whitelist and report map loaded from offline_tables.yml
```

`time_range` accepts: preset string (e.g. `"last 1 week"`), `"full"` (2023-01-01 → now), or `(start, end)` tuple.

Table whitelist enforced: unknown columns raise `ValueError`. `non_averaged_columns` (id, import_batch_id, date_time, etc.) are excluded from AVG aggregates.

### 4-Step Interactive ML Dataset Pipeline (`furnace_data/furnace_data/dataset/service.py`)

`DatasetService` feeds the interactive date-range selector in the Data Explorer:

- **Step 1 (`fetch` / `fetch_step1`)** — historical static: queries `offline_feed.historical_static_ml_dataset` for the pre-cutoff range
- **Step 2 (`fetch_rm_data` / `fetch_step2`)** — post-cutoff: fetches `charge_data` or `dpr_data` + `raw_material_strength_analysis` + weighted chemistry (ore/sinter/fuel/flux via `v_charge/dpr_material_quantities` and `merge_asof` to match latest lab sample before each charge)
- **Step 3 (`fetch_hotmetal_hourly`)** — `hot_metal_slag_analysis` interpolated onto a regular hourly grid
- **Step 4 (`fetch_distribution_data`)** — `ops_config.burden_history` via ORM, pivoted to daily rows with derived `total_coke_portions`, `weighted_coke_angle`, etc.

`DatasetFetcher` (`fetcher.py`) wraps `DatasetService` with a range-aware in-memory cache (`RangeCache`) and incremental fetch logic (only fetches missing date slices).

### Static ML Dataset (from Neon)

`src/data/ml/static_csv.py::fetch_static_dataset_from_database()`:
- Queries `offline_feed.historical_static_ml_dataset` with `query_type="raw"`
- Selects only columns present both in the DB table and in `setting_ds_dv.yml` cleaning config
- Normalises index: UTC → IST (Asia/Kolkata), tz-naive
- Applies `rename_dict` from config

`StaticDatasetManager` (`src/data/ml/static_dataset_manager.py`):
- Maintains a rotating local CSV cache (max 3 versioned files, e.g. `furnace_dataset_20260512_...csv`)
- `update_static()` → fetch from DB → `DataCleaner.clean()` → `save()` (atomic copy + metadata)
- Background refresh via `dataset_refresher.py::maybe_refresh()` — triggers if cache > 6 hours old

### FastAPI Sidecar (`furnace-data-service/`)

REST endpoints (`app/routes/data.py`, `dataset.py`, `health.py`; port 8000 on the Jetson, `bf-furnace-data.service`):

| Method | Path | Description |
|---|---|---|
| `POST` | `/data/offline/fetch` | Fetch offline data by report type or explicit table name |
| `GET` | `/data/offline/report-types` | List report types → table mappings |
| `GET` | `/data/offline/tables` | Full whitelist: tables, columns, aliases |
| `POST` | `/data/rm/live` | Latest RM composition (`RM_COMPOSITION`, last N days) |
| `POST` | `/data/online/fetch` | Online InfluxDB fetch |
| `GET` | `/data/online/measurements` | List InfluxDB measurements |
| `POST` | `/dataset/fetch`, `/dataset/update-static` | Background dataset tasks (`GET /dataset/status/{task_id}`, `/dataset/download/{task_id}`, `/dataset/static`, `/dataset/cache-info`) |
| `GET` | `/health` | Liveness |

`OfflineFetchRequest` schema:
```python
report_type: OfflineReportType  # HM_SLAG, CHARGE, DPR, RM_COMPOSITION, RAW_MATERIAL_STRENGTH, BURDEN_DISTRIBUTION, HOPPER_MANAGEMENT
table_name: Optional[str]       # explicit table override (alias or schema-qualified)
preset: Optional[str]           # e.g. "last 1 month"
start_time / end_time: Optional[datetime]
query_type: QueryType           # ts, windowed-average, average
window: Optional[str]           # PostgreSQL interval, e.g. "1 hour"
format: ResponseFormat          # json (default) or csv
```

### Data Explorer Integration (`src/custom_pages/2_Data_Explorer.py`)

- Imports `OFFLINE_REPORT_MAP as OFFLINE_DATABASE_REPORT_MAP` and `OFFLINE_TABLES as OFFLINE_DATABASE_TABLES` from `furnace_data.offline`
- Two browse modes: **"Logical report"** (uses report map) and **"Table"** (explicit table from whitelist)
- `OFFLINE_REPORT_LABEL_MAP` in `src/data/fetch_presets.py` provides UI labels for the 7 report types + the legacy alias

### FurnaceMind Tool Integration

`fetch_offline_data` tool in `src/agents/furnace_tools.py` routes through `furnace_data.offline` (`fetch_offline_data` / `fetch_offline_report`, imported as `_fetch_offline_table_df` / `_fetch_offline_report_df`). The `RAW_MATERIAL_COMPOSITION` alias is mapped to `RM_COMPOSITION` internally (`_OFFLINE_REPORT_TYPE_ALIASES`).

---

## 11. Burden & Fuel Optimiser (Page 11)

**File:** `src/custom_pages/11_Burden_Fuel_Optimiser.py` · full guide `docs/burden_fuel_optimiser.md` · epic #260

Optimises the ferrous blend and flux for **ore + flux + fuel** cost per tHM and the **production level** under the
day's limits. Coke for every candidate blend comes from the two-zone (Rist) balance in `utils/coke_energy`
(page 10's model, unchanged), calibrated on the last 14 days of stable shifts. PCI and nut coke are fixed inputs per
run; page defaults (`scenarios.fuel_defaults`, user decision 7 Nov 2026): PCI the recent coal rate (API / worker / SPA:
the recent-controls cascade below, 1 Dec 2026; page 11: the live tag's 1-h mean, `services.optimiser.live_pci_kg_thm`,
`BF_LIVE_PCI=0` in tests; else the regime median, then the calibration), nut coke
70 kg/tHM **dry, the plant's nut-coke rate** (26 Nov 2026: every boundary input — the config, the API's
`nut_coke_kg_thm`, page 11's field — is the dry rate and `scenarios.nut_as_charged` converts it once to the engine's
`Settings.nut_plant`, as charged, with the calibration case's nut-coke moisture; an explicit `nut_plant=` stays as
charged); page 11 has an *Override PCI* toggle, the SPA field overrides when filled.

- **Modes:** Step 1 cheapest production level (`Engine.min_total_cost` + frontier), Step 2 fixed production
  (`min_cost(fuel=True)` next to `fuel=False`, the page-9 objective), maximum production (`max_production`).
- **Controls held (user decision 1 Dec 2026; API, worker and SPA, `OptimiserRunParams.controls` "held", the
  default):** every mode holds hot-blast temperature, O₂ per air, top pressure, PCI and steam at the recent values,
  `services/recent_controls.py`: the median of the 10-min means of `process_params` over the last 1 h when every bin
  ran (hot blast ≥ 60,000 Nm³/h), lies in its band and the span is steady (max − min within the tag's `steady`), else
  the last 3 h on the same test, else the running in-band bins of the last 8 h (≥ 50 % of them), else the 14-day
  median of the calibration's regime, else a default (steam 0); a newest bin older than 30 min skips the InfluxDB
  levels; settings `burden_optimiser.yml → recent_controls` (tag, band, steady, scale: the steam tag is kg/h, held in
  t/h); a plan of another day or on the reference yard takes the 14-day median; `BF_RECENT_CONTROLS=0` (tests) skips
  the read; `GET /api/optimiser/recent-controls` gives what a run started now would hold (the run form's hints). A
  request's setting replaces a held value. Step 1 and maximum production do not push the controls to their limits or
  search oxygen (`Limits.hold_controls`, `Engine.held_settings`); a fixed production is held to the blast limits
  (`Limits.blast_limits`: blast pressure ≤ min(hot-blast pressure max, top pressure + pressure-drop max), hot blast,
  oxygen flow, as hard rows); a target the blast limits refuse is infeasible and the result carries `attainable`
  (`scenarios.attainable_production`: maximum production with the same controls, the limits broken and binding).
  Steam (`Settings.steam_g_nm3`, API `steam_t_h` converted at the recent hot blast) adds to the blast moisture of the
  balance and RAFT. Every result carries `controls` (`optimiser_results.ControlUsed`: each held control with its value,
  source and span, and the max pushable value with every other input as planned, `Engine.pushable`, and the limit
  that sets it; then hot-blast pressure needed, hot blast, oxygen flow and RAFT against their limits with the
  furnace's recent value), shown by the SPA's *Controls used* panel as "value (max …)". `controls` "limits" keeps the
  case report's search (Step 1 and maximum production at HBT max with oxygen searched, Step 2 without blast rows):
  the case-report tests, page 11 and the chart fixture run it.
- **Oxygen is one setting; the charges are a result (user decision 8 Dec 2026; held controls only):** O₂ per air,
  enrichment and oxygen flow are one quantity (flow = O₂ per air × air). `OptimiserLimits.o2_per_air_max`
  (`Limits.o2_per_air_max`, the SPA's *Oxygen per air, max*): unset holds the recent O₂ per air; set, it is the most
  the plant may use. `Engine.oxygen_range` (recent value, or the entry when lower, up to the entry trimmed to RAFT max),
  `Engine.oxygen_grid`; a fixed production starts at the low end and raises O₂ per air only when a blast row binds or
  breaks (`scenarios.fixed_oxygen`: 4 levels up to the entry in parallel items, bracket rounds to 5e-4, cheapest
  feasible); Step 1 and maximum production search the range; `attainable` too. The result carries `oxygen`
  (`scenarios.oxygen_record`: recent, range, entry, value used, raised, levels), shown on the O₂-per-air row of
  *Controls used*. With held controls there is no oxygen-flow row and no charging row (production is limited by the
  oxygen and the blast: hot-blast pressure / pressure drop, hot blast, RAFT; client and literature,
  `claude/oxygen_led_fixed_production_2026-12-08.md`): `charges_per_h` is reported (`charge_t` divides the non-coke
  t/h), `charging_cap_th` and the view's `charges_per_h` / `o2_flow_max_nm3h` limits are None. The SPA form has no
  oxygen-flow, enrichment-tag or charging entry. `controls` "limits" keeps all three rows (case report, page 11).
  **Charges ceiling (user decision 9 Dec 2026, held controls):** a ceiling above the normal rate (the plant: median
  6.25, p99 7.0 charges/h per hour of Jun–Dec 2026), so the oxygen limits the production and the ceiling binds only
  now and then: `burden_optimiser.yml → charging.ceiling_per_h` (7.2; `limits_from` → `Limits.charges_ceiling`; every
  held-controls run, the worker's included; null = none), replaced for one run by
  `OptimiserLimits.charges_ceiling_per_h` (the SPA's *Advanced settings*, administrators, kept out of the main form; a
  read-only caption gives the charge size and ceiling × charge size in t/h; `GET /api/optimiser/reference` →
  `charging` gives the form the configured charge size, ceiling and normal rate). The engine default is None. `Limits.charging_rate`
  is the rate in force (`charges_per_h` without held controls, the ceiling or None with them): the charging row, the
  violation, `charging_cap_th`, the view's `charges_per_h` (+ `charges_ceiling_per_h`), the value-of-limits step
  *Charges ceiling +0.1 per hour*, and a fixed production that breaks it reports `attainable` (`CAPACITY_ROWS`).
  `run_today` lifts it. Tests `tests/test_burden_engine_oxygen.py`.
  **Today beside the plan (SPA, user decision 9 Dec 2026):** `services/plant_today.py`, `GET /api/optimiser/today`
  (Neon at most once per 5 min): the slag analyses of the 24 h ending at the newest complete sample (Al₂O₃, MgO,
  means of the per-sample B2 / T-basicity / IB4 / MgO/Al₂O₃) and the charge record's last 24 h (charges/h, non-coke t
  per charge). Each slag tile: constraint, plant p5–p95 band (`slag_bands.PLANT_SLAG_CHEMISTRY_BANDS` adds Al₂O₃,
  MgO, MgO/Al₂O₃ on the same basis; page 9 does not read them; `SlagBand.unit`), chip and gauge, today at the right
  of the band (`KpiTile.reference`, hollow marker; the word gives way to the dot in a tile under 15rem); the Charges
  tile and the ceiling caption carry today's rate. Run-form hints read "Default: …" / "Last run set …"; long
  explanations sit behind `components/InfoTip` (dust, controls held, blast limits); a held control's span times are
  the hint's title (`cascadeNote`, `NumberInput.hintTitle`).
- **Model check** (top of the page): latest shift's burnt coke next to the energy- and oxygen-balance predictions at
  its HMT / Si, the window record and a trend (`utils/burden_engine/model_check.py`, from the Coke Energy pipeline's
  `shifts` table; thresholds in `burden_optimiser.yml → model_check`). Step 2 also prices today's charged blend
  (`run_today`, last 24 h of `charge_data`) and shows the saving against it. A second tab compares burnt with charged
  coke per averaging window (`utils/coke_energy/transit.py`, CCC and Bland–Altman; `docs/burnt_vs_charged_coke.md`).
- **Layout and commentary:** results follow page 9 (overview strip, Cost / Fuel / Slag / Charging panels with the plant
  bands from `utils/slag_bands.py`, blend table beside a donut; blend shares / kg with two decimals on page 11 and the
  SPA, so the parts add up as shown (user decision 11 Nov 2026). **Fuel figures on the plant's basis since 26 Nov 2026**
  (the plant's rate tags are dry; this replaces "as charged first" of 11 Nov): coke dry + nut coke dry + PCI (the coal
  rate, dry) = fuel rate (`out.fuel_rate`, BAND-01's basis in the LP row and `violation`; `scenarios.fuel_split`), with
  the as-charged figures beside (`K_wet`, `nut_wet`, `fuel_charged`; API `coke_wet_kg_thm`, `nut_coke_wet_kg_thm`,
  `fuel_charged_kg_thm`); the run list's `coke_kg_thm` is dry (a run stored before keeps the as-charged value it was
  stored with); cost and charging tonnes stay on as-charged tonnes). *Generate commentary* sends the optimiser notes
  (`src/assets/burden_engine/optimiser_notes.md`), the fact register as a table and the run to the LLM; context is
  built in `utils/burden_engine/commentary.py` (pure, tested), the panel is `ui/burden_optimiser/commentary.py`.
- **Engine:** `src/utils/burden_engine/` — pure numerical (no Streamlit). Sequential LP (HiGHS) re-linearising the
  balance; blast limit (Pb² − Pt²) = K·V^1.8 with burden-resistance rules; RAFT from `utils.energy_balance.raft`.
- **Shaft efficiency:** Fixed-ω (Rist baseline, held at the calibration; ASM-01, `Settings.omega_mode="fixed"`, the
  engine default and, since 11 Nov 2026, the page / API default; the SPA's default is STRATA-ω since 1 Dec 2026, issue #336) or STRATA-ω (ASM-18): `utils/burden_engine/omega_model.py` +
  `assets/burden_engine/omega_model.json` (**STRATA 1.5** — Stratified Transport & Reduction Analytics, formerly OMEGA:
  STRATA-Flow ring counter-current model of the thermal reserve zone; RI and RDI from the Evonith laboratory tests
  (set T26, GAS-21; Gomti 65 % without test), rate law [ln(1−RI)/ln(1−RI_sinter)]^β (11.25/d)^n with β 0, n 1.0
  calibrated on the plant data; plant-data scales for pellet (1.40 ± 0.45) and lump ore (0.91 ± 0.46), an
  other-operation channel (coke layers, fuels, O₂, blast; 0.87 ± 0.28) and a nut-coke term (0.0008 ± 0.0004 per
  kg/tHM dry; refit of 29 Nov 2026 on dry-basis evidence) from an out-of-sample-tested AR(1) posterior, GAS-13..26; **no production channel** since 1.4
  (`operating_scales.production_channel: false`, scale 0: it failed the strict 2023–24 test, GAS-16 retired, GAS-25);
  **no moisture term** since 1.5 (`moisture.coef` 0: the day's Open-Meteo moisture acts through the balance, GAS-19
  retired); gas-capacity channel retired), solved inside the balance via `rist.solve_2z(omega_fn=)`. Validation (Open-
  Meteo daily moisture): 2026 expanding test RMSE 6.09 vs 6.49 kg/tHM for Fixed-ω (coke skill +0.119; dry fuel basis); strict 2023–24 test with frozen parameters, 411 days, RMSE 8.00 vs 8.23
  (`validation.strict_2023_24` in the asset; on the smoothed day-of-year moisture 1.4 gave 7.40 vs 7.95).
  **No surrogate:** the ring quantities
  come from the STRATA-Flow network itself (`src/utils/strata_flow/`, vendored bf2_momentum v0.4.1, ~1.1 s per solve)
  through `utils/burden_engine/strata_network.py`: a solve at the calibration plus its Jacobian (16 solves, cached in
  `src/storage/strata_flow/` per calibration and catalogue), one solve per SLP iterate (plan blend), the plan's three
  states (blend, blend + production, full operation) before a final LP step and again for the reported plan; the
  Jacobian is used only between solves and each result reports its solves and distance from the nearest solve. The
  production state is still solved: the other-operation channel is defined against it, and `d_prod_phys` is reported.
  Production searches reuse solves within `Engine.SEARCH_TOL` (1 scaled unit) and `Engine.refine` re-solves the plan
  they return exactly. When the first STRATA-ω linearisation has no feasible LP, `Engine.slp` re-starts from the
  Fixed-ω optimum of the same case; inside the searches a point that stops with a small limit breach on coarse solves
  (total < `Engine.SEARCH_RETRY_VIOL`, 0.1), and any failure at the low end of a search, is re-solved exactly before it
  counts as infeasible (`Engine._try_search`). Parallel solves (SV-1.8): independent states go through
  `NetworkParts.solve_many` / `anchor_many` (the Jacobian, a plan's three states, the twin window's three states), and
  the searches' independent items through `Engine.run_items` (Step 1: oxygen grid and bracket rounds of both oversize
  options together, `bracket_rounds`, `o2_points` 4 per round, replacing the golden section over oxygen, then the
  frontier levels of both options; maximum-production grid; value-of-limits relaxations): every item starts from the anchors present before the items, the anchors are
  merged in item order, so serial and parallel give the same plans, anchors and solve counts (a serial run solves more
  than SV-1.7: Step 2 73 vs 52); executor `strata_network.start_solvers(n)` / `solver_processes(n)` (`BF_STRATA_SOLVERS`,
  else min(8, cpus); `__main__` empty while they start; the forkserver builds the STRATA-Flow context once via
  `strata_preload` when `src` is on `PYTHONPATH`; a context variable per thread / asyncio task; a pool that fails
  leaves the solves serial with a warning), used by `services.optimiser.solve_case` (the worker's and page 11's
  STRATA-ω runs), the nightly Jacobian and twin backfills of ≥ 3 windows; the anchors of a calibration are locked
  (`NetworkParts.lock`, held by `Engine.run_items`); benchmark `scripts/optimiser_bench.py`.
  `OmegaModel.load(backend="surrogate")` keeps the STRATA 1.2
  surrogate for diagnostics only. Two oversize types: ore_6 Lloyds fines oversize (reduction rate at the Lloyds CLO
  size, no size credit) and ore_11 Donimalai oversize return (= Donimalai). Blend mode adds σ(coke), certainty tiers High / Medium / Low / Investigate (pellet > 25 %
  or σ > 8 kg/tHM; GAS-18), a certainty filter (`Settings.certainty`, page default "low" = all but Investigate), risk
  aversion (`Settings.risk_k`), critical assumptions per plan (`Engine.critical_assumptions`; no production row in 1.4)
  and auto mode (`scenarios.run_candidates` + `auto_review.py`: fixed rule picks, never an Investigate plan; the LLM
  only reviews). Fact-register groups MOD (Fixed-ω vs STRATA-ω responses) and VAL (per-blend out-of-sample) are
  generated by `python -m utils.burden_engine.model_facts --write`.
- **STRATA-Learn (shadow mode):** `utils/burden_engine/learn/` — evidence store (seed
  `assets/burden_engine/strata_evidence_seed.csv`), random-walk Kalman filter on the plant-data scales, champion /
  challenger gate (60 days, Diebold–Mariano), CUSUM drift alarm, register proposals (automatic within 2 se; status
  changes need approval), Thompson-sampling exploration under a regret budget. `python -m utils.burden_engine.learn.run`.
  Never changes the asset, the register or the page. λ_production (STRATA 1.4) and a_moisture (STRATA 1.5) are held
  at 0 (prior sd 0, no random walk; `channel_scales.fixed`); the q_prod and d_humidity_g columns stay in the evidence
  for a later re-test. Seed rebuilt on the STRATA 1.5 channels (191 days).
- **Prices and slag credit:** ferrous and flux prices from the plant (23 Oct 2026), fuels from the BF-2 cost sheet
  (FTD Costing 22 Oct 2026) — DATA-14 — in `bmo_operator_inputs.yml` (live) and `burden_optimiser.yml → prices`
  (reference yard). The objective credits the slag sold (`fuel["slag_price"]`, granulated slag 457.85 Rs/t, ASM-20):
  cost `total` = ore + flux + fuel − slag credit (`gross` before the credit).
- **Slag on page 9's basis** (user decision 11 Nov 2026, one slag for one blend): the engine's plans compute slag with
  `utils/coke_energy/slag_basis.py`, the Blend Mix Optimiser's ledger (`utils/bmo/slag_balance.py`) on the two-zone
  case: hot-metal Si / S / C held for the slag side (`setting_bmo.yml → slag_balance`, operator-editable on page 9;
  the thermal `Settings.hm_Si` of the coke balance stays 0.38), top-gas dust as the plant burden sheet's one row
  (530 kg/charge, CaO 5.63 %, MgO 3.57 %, held constant × the blend's charges per tHM; user decision 11 Nov 2026 to
  match the client's sheets; `setting_bmo.yml → data_sources.dust_quantity_source: configured`, `dpr` restores the
  DPR's measured dust-catcher / GCP streams), minor oxides from the analyses (alkalis
  80 % to slag, sulphur less the pig iron's and 10 % to gas) instead of the flat 1.2 %, FeO from 0.1 % of the Fe
  charged less the dust's. The basis is built by `data/burden_engine/inputs.py::slag_basis` from page 9's config,
  operator inputs and DPR rates (`load_yard`; `reference_slag_basis` offline) and travels in the engine inputs
  (`inputs["slag_basis"]`, so `run_today`, the relaxations and the solver processes share it); without it
  (`Engine(cal=...)` alone, the pipeline, the calibrations) `bf_balance.slag_and_flux` keeps its own rule. Parity with
  page 9 to 1e-9: `tests/test_burden_engine_slag_basis.py`. With the basis every plan carries page 9's *Slag Balance
  Details* (`slag_basis.slag_detail` → `out.slag_detail`: per material Fe / slag-forming oxides / kg per charge /
  cost, the slag's components, where each component goes, per-source rollup, hot-metal removals): page 11's Blend and
  Slag tabs (`scenarios.material_rows`, `slag_components_table`, `slag_balance_table`, `slag_rollup_table`,
  `slag_removals_table`, `slag_basis_note`), the API (`BlendRow.fe_kg_thm` …, `SlagView.components` / `balance` /
  `rollup` / `removals` / `basis`), the SPA Blend panel columns and `SlagBreakdownPanel`; a plan on the calibration's
  rule carries none (empty lists). TiO₂ is left out of the slag total since 11 Nov 2026 (user decision, as the UAT
  page 9; `slag_balance.tio2_to_slag: false`, about 4 kg/tHM; `true` counts it, which the lab replay favoured;
  `docs/burden_fuel_optimiser.md`, "Slag breakup on the page"). Page 9's fuel-ash inputs and dust rows are on every
  plan as well (`slag_detail.by_fuel` / `dust` → `scenarios.fuel_ash_table`, `dust_table`; `SlagView.fuel_ash` /
  `dust`; `RunYard.dust` = the streams in force), and the dust's kg per charge and analysis are editable where the
  plan is made: page 11's *Top-gas dust and fuel ash* expander (`sections.render_dust_editor`, applied to the run;
  *Save as operator inputs* for supervisor / admin → `ui.bmo.operator_inputs.save_dust_preferences`) and the SPA yard
  panel's *Operator inputs in force* (dust row editor → `PUT /api/operator-inputs` `dust_editor`): both write the
  `dust_editor` section that `slag_basis` lays over `setting_bmo.yml`, so page 9, page 11, the API and the worker read
  one dust. The 16 Oct case report tests run without the basis; through the API (reference yard, basis on) Step 2 at
  2,270 t/d is sinter 62.5 / Geomin 14.1 / Lloyds CLO 13.4 / pellet 10 %, quartz 2.45 kg, coke 302.2, Rs 30,092/tHM.
- **Sinter RI / RDI:** from the latest raw-material strength data (calibration `sinter_strength`, pipeline columns
  SINTER_HOT_STRENGTH_RI / _RDI), not from the laboratory report.
- **Blast moisture:** Open-Meteo daily mean RH at Wardha (`utils/coke_energy/weather.py`, DATA-11, STRATA 1.5):
  default `open_meteo` — daily RH mapped linearly to 7–21 g/Nm³ (RH 26.1 → 7, 86.2 → 21), no smoothing; validated on
  the top-gas H₂ (+0.041 pt H₂ per g/Nm³ in 2026, +0.038 in 2023–24, the physical slope; DATA-16). Shipped file
  `assets/coke_energy/open_meteo_rh_wardha_daily.csv` (1 Jan 2023 – 15 Oct 2026); later days from the Open-Meteo
  forecast endpoint (`blast_moisture.open_meteo`: refresh 6 h, failure retry 60 min, cache
  `src/storage/coke_energy/`; `COKE_ENERGY_WEATHER_LIVE=0` disables the fetch, set in `tests/conftest.py`); missing
  days use the Open-Meteo day-of-year mean, then the monthly table. `rh_scaled` (31-day centred RH of the 2025–26
  weather record, the STRATA 1.4 basis), `psychrometric` and `table` remain selectable in
  `config/coke_energy.yml → blast_moisture.source`. Used everywhere blast moisture enters (user decision 25 Oct 2026):
  the Coke Energy pipeline (`run_shifts.case_from_shift`, each shift's day); a calibration (its window's Open-Meteo
  mean; the shipped `cal_2z_jul_oct_2026.json` is re-solved at 18.45 g/Nm³ instead of 15); every plan (the plan day's
  value, fetched live: `weather.plan_blast_moisture`, the engine `Settings()` default, page 11 default; today's value is
  fetched again every 6 h); the Blend Mix Optimiser energy balance and RAFT (`energy_balance.blast_moisture_g_per_nm3:
  null` → the day's value unless the operator enters one). `Engine.cal_settings()` = the calibration point (engine
  calls without settings). `COKE_ENERGY_TODAY=YYYY-MM-DD` fixes the plan day (tests: 2026-10-15). The 16 Oct case report
  (15 g/Nm³) is reproduced by the tests on `tests/fixtures/cal_2z_jul_oct_2026_case_report_15g.json`. The asset's
  `moisture.source` must match (tested).
- **Fact register:** `src/config/facts_register.json` v1.10, 117 facts (schema in `config/schemas/`; v1.10 of 29 Nov 2026, user decision:
  **every fact on the dry fuel basis**, DATA-17: COKE-01..16 re-derived on the shipped calibration (ω 0.787; PCI and nut coke per
  +10 kg/tHM dry; reproduced by `tests/test_services_whatif.py`), ASM-01/03/08, DATA-01/05/06/12, GAS-10/11 from the dry-basis
  pipeline, GAS-14/15/20/23 from the STRATA refit, MOD / VAL regenerated; BAND-01 on the plant's fuel rate, coke dry + nut coke
  dry + PCI, the coal rate, dry). Every coefficient outside the
  balance, the plausibility bands (fuel rate 520–600 kg/tHM, HMT 1,440–1,520 °C, Si 0.20–0.80 %) and default limits.
  Change values there, not in code; retired facts are refused by `FactRegister.active()`. The register also holds the
  **trial list** (`trials`, `trial_rules`; user decision 13 Nov 2026, from slides 36 and 46 of the client deck of 27 Oct
  2026): T1, T2, T3, T5, T6, T7, T8, TR-2, TR-3, TR-1b in rank order (money at stake × uncertainty), each with the
  change, the facts it tests, the benefit at plant prices (`rs_thm` low-high, negative = saving), the design, a status
  (Proposed / Planned / Running / Done / Dropped) and `plant` wording where the deck's words name a model or method.
  `FactRegister.trials`; `register_problems` refuses a trial naming a missing fact or listed twice; `next_test_codes`
  and `trial_links` join facts and trials. The Q1-Q12 questions and T4 / T9 are named by facts but not defined in the
  deck.
- **Adapters:** `src/data/burden_engine/inputs.py` (yard from `EvonithBmoContextProvider` + `bmo_operator_inputs.yml`),
  `src/data/burden_engine/calibration.py` (live calibration from the Coke Energy pipeline result, fallback to
  `src/assets/burden_engine/cal_2z_jul_oct_2026.json`).
- **UI:** `src/ui/burden_optimiser/` (sections, cached loaders, frontier figure). Config `src/config/burden_optimiser.yml`.
- **Offline:** without Neon / InfluxDB the page uses the reference yard (16 Oct 2026) and the shipped calibration, labelled.
- **Tests:** `pytest tests/test_burden_engine*.py` reproduce the 16 Oct 2026 case report; `BURDEN_ENGINE_FAST=1` skips
  the slow production cases.

---

## 12. Svelte Frontend, twin-api and Service Layer (programme #262, milestone #M5)

Branch `feature/262_svelte_twin`; plan in the epic #262 and its phase epics #263-#269 (child issues SV-x.y = #270-#321).

| Part | Path | Rule |
|---|---|---|
| SPA | `frontend/` | SvelteKit 3 (config inside `sveltekit()` in `vite.config.ts`, no `svelte.config.js`), Svelte 5 runes, TypeScript 6; imports from `src/lib` as `#lib/...` **with the file extension** (`#lib/api/client.ts`; `$lib` is removed in Kit 3, and TypeScript does not resolve extensionless `#lib` paths); static build with `200.html` fallback |
| twin-api | `src/api/` | FastAPI, run with `src/` on the path (`uvicorn api.main:app --app-dir src`); routers (`auth`, `system`, `stream`, `jobs`, `twin`, `optimiser`, `reports`, `admin`, `status`, `operator_inputs`, `trace`, `furnacemind`, `bmo`; SV-1.6: twin now / series / transit / alarms, optimiser runs, latest plan, audited decisions; SV-2.3: `GET /api/reports`, `/api/reports/{id}`, `POST /api/reports/live`; SV-2.4: `/api/reports/thresholds`, report `kpis`; SV-2.1: `GET /api/status/snapshot`, `/api/status/trend`; SV-2.2: `/api/status/settings`; SV-4.1: `GET /api/admin/audit`, admin only; SV-4.2: `/api/admin/facts` register, versions, review, diff, export, admin only; SV-3.1: `GET` / `PUT /api/operator-inputs` (user / supervisor); SV-5.1: `POST` / `GET /api/fm/conversations[/{id}]`, `POST /api/fm/conversations/{id}/messages` as `text/event-stream` (user); SV-5.2: `GET /api/fm/skills`, ask with `skill`, `PUT /api/fm/conversations/{id}/messages/{seq}/feedback` (owner, audited `fm.feedback`), `GET .../datasets/{artifact_id}/csv`; store dependency `api.store`, views `services.twin_views`) call `services.*` only; errors are RFC 7807 problems (`api.errors.ApiError`); after changing a route run `make client` (or `python scripts/export_openapi.py && pnpm --dir frontend api:types`) and commit `frontend/src/lib/api/openapi.json` + `schema.d.ts` (a test fails on drift) |
| Service layer | `src/services/` | All data assembly and model orchestration shared by the API, the worker and Streamlit. **No Streamlit or `ui.*` import** (tests/test_services_architecture.py, also transitive) |
| Worker | `src/worker/` | `python -m worker`: arq 0.28 on Redis (`BF_REDIS_URL`); job kinds in `services.jobs.CATALOG` (role, time limit, retries, IST schedule, parameter model), handlers in `worker/kinds/` (`@handles("kind")`, `JobContext.progress`, CPU work through `ctx.run_cpu` in the process pool); events to the Redis stream `twin:events` (`services.events`, typed `StreamEvent`), forwarded by the API as SSE (`/api/stream`). Live forecasts (SV-1.5): `forecast.si` every 5 min, `forecast.charged_coke` at HH:07 (`services/forecasts.py`, `worker/kinds/forecasts.py`), same ledgers as page 9 (format unchanged; `utils/jsonl_log.py`: incremental reads, cross-process append lock); page 9 reads them per `setting_bmo.yml → bmo.forecast_issuer` (auto / worker / page); attempts in `attempts/YYYY-MM.jsonl` of each storage folder; gap check `scripts/forecast_gaps.py`. Schedule (SV-1.7, IST): `twin.evaluate` HH:10 (`worker/kinds/twin.py`: the window's last hourly row is in the build of about HH:06; retried to HH:25; backfill of 24 h; drift alarm; `twin.snapshot` event), `optimiser.step2` 06:15/14:15/22:15 (Fixed-ω and STRATA-ω in parallel at the configured target, 2,270 t/d; user decision 11 Nov 2026: no production from the twin window or the regime unless a request gives one), `optimiser.step1` 06:30/14:30/22:30, `calibration.nightly` 02:30 (`services/day_calibration.py`: the day's calibration of every worker optimiser run + its network Jacobian; page 11 stays live), `learn.shadow` 03:00 (`services/learn.py`), `report.shift` 06:05/14:05/22:05 (SV-2.3, the closed shift; 5 min after it, issue #335; `report.live` on demand), `shift.close` 06:10/14:10/22:10 (SV-2.5, handover record; retried to HH:30), housekeeping 04:00 (runtime statistics in its result). Every scheduler job carries `scheduled_for` (its slot); `services/schedule.py`: slots, catch-up at start (latest slot within 30 min runs, other slots since the last heartbeat `twin:worker:alive` recorded as `scheduler (skipped)`), audit; `services/jobstats.py` (p50/p95 of `run_s`, the execution time over the tries); routes `GET /api/jobs/stats`, `/api/jobs/schedule`; check `scripts/schedule_audit.py --days 14` |
| Cache | `src/utils/memo.py` | `@memo(ttl_seconds=, max_entries=, copy=)` replaces `st.cache_data` outside Streamlit; key = argument values |
| Twin evaluation | `src/services/twin.py`, `src/utils/coke_energy/twin.py`, `src/utils/burden_engine/strata_window.py` | Window W = [t − 8 h, t) aggregated and balanced by the pipeline's statements (`build_shift_inputs(key_fn=window_key(...))`); calibrated quantities (FORGE's ω, Q_LZ, Q_UZ, r_H; TRACE's charged − burnt offset) from the stable shifts of the pipeline result by the pipeline's calibration (`pipeline.calibration_values`; `coke_energy.yml → calibration_tracker`, user decision 12 Nov 2026: exponential weights 0.5^(age / 3 d) over the stable shifts that ended before the window began and are at most 14 d old, at least 4; `method: median` restores the web's 14-day median, which stays for the oxygen-balance model's heat allowance U and is the `PipelineSettings` default the older twin tests run on; FORGE − TRACE SD per stable shift 6.9 → 5.9 kg/tHM on Dec 2025 – Nov 2026, 9.0 → 7.4 on 2023–24, TRACE against 3-day charged coke 5.2 → 3.9); a window on a completed shift must equal page 10 (`tests/test_twin_window.py`, `tests/test_coke_energy_tracker.py`); the FORGE calibration view and the TRACE correction list each shift's share. The optimiser's own calibration (`data/burden_engine/calibration.py`, pooled 14 days) is unchanged. K_STRATA = the K_FORGE balance at ω_STRATA (anchor A = the stable shifts dated in the 14 days before, ω_A = ω_cal, states B / P / F of the window, network in exact mode: `OmegaModel.calibrate(..., jacobian=False)`). Drift alarm `services/drift.py` + `utils/coke_energy/drift.py`: CUSUM on AR(1) innovations of ω_imp − ω_STRATA between non-overlapping windows (lag 8 h), alarm `omega_drift` high / low, settings `coke_energy.yml → twin.drift`. Burden column `utils/coke_energy/burden_column.py` + `services/transit.py`: descent times, ledger of the charges by zone, coke in transit, implied lag (`twin.transit`). HMT forecast `utils/coke_energy/hmt_forecast.py` (gated: shown only with `twin.hmt_forecast.gate.status: passed`; gate run `scripts/hmt_gate.py`) |
| Blend Mix Optimiser | `src/services/bmo.py` | Page 9's orchestration (SV-3.4): `BlendCase`, `run_balanced` / `run_intensive` / `fall_back_to_lp`, `comparison_view`, `charged_prediction`, `si_forecast_for_page`, `take_snapshot`. Provider, model service, dataset, clock and live tags are arguments, so the Sandbox still swaps page 9's loaders. Golden page-9 runs: `tests/test_bmo_golden.py` (5 plant days, AppTest, about 4 min); rebuild with `python -m tests.bmo_golden --write` and review the JSON diff |
| FurnaceMind service | `src/services/furnacemind.py`, `src/agents/furnacemind/turn.py`, `tool_state.py` | SV-5.1: page 7's turn (`turn.run_turn`) shared by page 7 and the API; the tools' state is a bound mapping (`tool_state`, st.session_state inside Streamlit), so `agents/furnace_tools.py` has no Streamlit import. Conversations in the twin store; turns in a 4-thread pool (never on the event loop), one per conversation (409); SSE events message.user, token, tool.call, tool.result, artifact (Plotly JSON, dataset preview), message.assistant | error. Parity: `tests/test_services_furnacemind.py` (20 reference questions, page 7 under AppTest vs the API, scripted fake LLM `tests/furnacemind_fakes.py`). SV-5.3 twin tools (`agents/twin_tools.py`, in the schema list and dispatcher of `furnace_tools`): `get_twin_snapshot`, `get_twin_series` (also a dataset for the plot tool), `get_transit`, `get_optimiser_result` read the process's twin store through the routes' compositions (`services.twin_reads` now / gaps / series / run_summary, `services.transit.view`, `optimiser_results.result_view`); JSON with IST (+05:30) times, units, warnings and a `cite` line the answer quotes; routing in `prompts.TOOL_POLICY` and `storage/furnacemind/TOOLS1.md`; `tests/test_services_furnacemind_twin.py` SV-5.2 (page `/furnacemind`, `frontend/src/lib/furnacemind/`): page 7's quick skills (`SkillRegistry` / `SkillEngine`, now on `tool_state`, no Streamlit) run in the turn thread, their prompt stored as the question (`meta.display`); full dataset CSV while the process holds it (`artifact_id`, 12 per conversation); feedback up / down + comment in `twin.fm_feedback`; agent stack imported at API start (`BF_API_FM_WARM_UP`, 4.4 s otherwise on the first turn). SPA: SSE over `fetch` (`sse.ts`), safe Markdown (`markdown.ts`), Plotly.js (`plotly.js-dist-min` 3.7.0, plotly.js 3 schema as Python plotly 6) only through `import()` in `plotly.ts` (own 4.6 MB chunk, `plotly.test.ts`). Tests `tests/test_api_furnacemind_page.py` |
| TRACE page (SV-1.10) | `src/services/trace.py`, `src/api/routers/trace.py`, `frontend/src/routes/admin/trace/`, `frontend/src/lib/trace/` | `/api/trace` (summary), `/series` (hour / shift / day), `/agreement`. Job `twin.trace` (HH:20) builds `src/storage/coke_energy/trace_view.json` from the Coke Energy page data (shift table = page 10, day = `accuracy.window_means` w 3, agreement = `transit.summary` + `transit.window_pairs`); per hour from the twin snapshots; a request never runs the pipeline. Freshness is assessed at the build (when the sources were read), the view's age separately (`age_s`, stale after 2 h) |
| STRATA page (SV-1.12) | `src/services/strata.py`, `src/api/routers/strata.py`, `src/worker/kinds/strata.py`, `frontend/src/routes/admin/strata/`, `frontend/src/lib/strata/` | `/api/strata/omega` (snapshots; CUSUM = `services.drift.evaluate` on the alarm's `history_days` only, band ω_STRATA + μ ± 2σₑ), `/summary` (asset `validation`, register VAL / MOD, `OmegaModel` tiers, tier of the latest window's `flags.strata`), `/live-point` (file `src/storage/burden_engine/strata/live_point.json`). Job `strata.live_point` (03:15 IST, supervisor on demand): `model_facts.model_facts(model_facts.reference_engine(cal))` on the day's calibration + ring view (`OmegaModel.rings` on the network parts at the calibration state, no surrogate); a request never solves the network |
| BMO API | `src/services/bmo_case.py`, `src/services/bmo_views.py`, `src/api/routers/bmo.py`, `src/utils/bmo/editor_tables.py` | SV-3.5: page 9's run inputs as functions shared by the page and the service (`compose_case(CaseSources, CaseInputs)`, `plan_lp`, `run_lp`; editor-table builders moved out of `ui/bmo/` and re-exported there). `bmo_views.run_case(BmoRunParams)` equals page 9 on the 5 golden days (`tests/test_services_bmo_case.py`, about 1 min); its job `bmo.run` and `POST /api/bmo/runs` were removed on 12 Nov 2026 (user decision: the LP stays in Streamlit). `GET /api/bmo/plan`, `POST /api/bmo/plan/runs` (SV-7.4) remain. `GET /api/bmo/forecasts/si`, `/charged-coke` read the SV-1.5 ledgers (`si_for_page` / `charged_for_page`), never issue; `GET /api/bmo/snapshots[/{id}]` without the frozen plant data. Model modules imported lazily in `bmo_views` (API start) |
| What-if (SV-4.3) | `src/services/whatif.py`, `src/api/routers/whatif.py`, `src/worker/kinds/whatif.py`, `frontend/src/routes/admin/what-if/`, `frontend/src/lib/admin/whatif.ts` | Admin only. `/api/admin/whatif/basis` (stored what-if days, calibration point, register version, materials), `/cases` (per-user CRUD in `twin.whatif_case`, twin_0009, audited `whatif.save` / `whatif.delete`), `/runs` (1-4 saved cases). `whatif.forge`: levers via `coke_energy.whatif.run_scenario` (= ηCO-held column), then `rist.solve_2z` with ω, Q_LZ, Q_UZ (GJ/h), r_H held and CaO/SiO₂ held by `flux_needed` (the deck's two-zone column; reproduces COKE-01..08/14 on the 15 g/Nm³ fixture). `whatif.strata`: `optimiser.default_case(plan_day=, calibration_info=)` + forced blends `scenarios.run_today(tol_pct=0)` or `Engine.min_cost`. Calibration = the day's stored calibration (never a fallback) or the shipped one; each result stores basis + `FactRegister.label` with its case (owner and unchanged inputs only) |
| Jobs and health (SV-4.8) | `src/api/routers/admin_jobs.py`, `src/services/job_history.py`, `system_health.py`, `host_health.py`, `frontend/src/routes/admin/jobs/`, `frontend/src/lib/admin/jobs.ts` | Admin only. Every cancel (also `POST /api/jobs/{id}/cancel`) and retry is audited (`services.job_audit.cancel` / `.retry`: `job.cancel` written before the job changes, `job.retry` = a start with `retry_of`; 503 without the twin store). `GET /api/admin/jobs`: `twin.jobs` (92 d) merged with the Redis records (live state wins). `GET /api/admin/health`: every source with last timestamp and age (`twin_views.source_freshness` + the twin evaluation), services (API, Redis, twin store, worker heartbeat `twin:worker:alive`), host via `tegrastats` on the Jetson else `psutil` (limits `host_health.LIMITS`, reading memoised 5 s) |
| Twin store | `src/data/twin/`, `alembic/twin/` | SQLAlchemy 2.0 models and repositories (`TwinStore`) of the Neon schema `twin`: jobs (twin_0002: `scheduled_for`, `run_s`), snapshot, optimiser_run, plan_decision, shift_record, alarm_event, facts_version, audit_log (twin_0003: `before`, `after`, JSONB), shift_report (twin_0004), operator_inputs (twin_0005, SCD-2: trigger `operator_inputs_scd2`, one current row by `uq_operator_inputs_current`), fm_conversation / fm_message (twin_0006, `seq` per conversation under a row lock), fm_feedback (twin_0008, one row per answer, audited), whatif_case (twin_0009, per owner, audited). Migrate with `alembic -n twin upgrade head` (`make db-upgrade`; URL `BF_TWIN_DB_URL`, else `DATABASE_URL`). A model change needs a migration (`tests/test_twin_store.py` compares both). shift_record, plan_decision, audit_log are append-only (trigger); user actions write their audit row in the same transaction. The worker archives job records into `twin.jobs` (`services.job_archive`) |

- Pattern: a service exposes uncached building blocks (`load_*`, `read_*`, `build_*`, `compute_*`) and memoised
  entry points for the API/worker. Streamlit loaders (`ui/*/loaders.py`) wrap the uncached blocks in `st.cache_data`
  (spinners, copy-on-read) and pass them to the same composition, e.g. `services.coke_energy.build_page_data(keys,
  settings, loaders)`. Never compose a quantity twice.
- Auth: every router declares its minimum role, `APIRouter(..., dependencies=[Depends(require_role("user"))])` or per
  route (`api.auth`; admin > supervisor > user); only `api.auth.PUBLIC_PATHS` answer without a session, and
  `tests/test_api_auth.py` fails on a route without a role. Accounts come from Neon `identity.users` through
  `services.auth.NeonIdentityStore` (never seeds users). `BF_API_JWT_SECRET` (>= 32 characters) is required in prod.
  The SPA guards pages in `frontend/src/routes/+layout.ts` (session) and per section (`routes/admin/+layout.ts`).
- Single sign-on with `/legacy` (SV-6.6): the session cookie has path `/`; `services/session_tokens.py` (no FastAPI,
  no Streamlit) holds the token rules, `SessionSettings` (`BF_API_JWT_SECRET`, `BF_API_COOKIE_NAME`, `BF_REDIS_URL`)
  and `RedisRevocations` (`twin:auth:revoked:<jti>`, shared by the API deny list and Streamlit when Redis is
  configured). `utils.session.sync_api_session()` (called in `app.py` before the login gate) signs the Streamlit
  session in from a valid cookie with the token's user and role, ends it when the token expires or is revoked, and
  the Streamlit login form stays the fallback; a Streamlit sign-out revokes the API session. Tests
  `tests/test_session_sso.py`, `tests/test_services_session_tokens.py`.
- Admin space (SV-4.1): the views are `ADMIN_VIEWS` in `nav.ts`, listed by `shell/SectionNav`, one folder each under
  `routes/admin/<view>/`. Admin writes go through `services.audit.admin_write(store, actor, action, object_type,
  object_id)`: write through `write.session`, set `write.before` / `write.after` (`row_values`); one `twin.audit_log`
  row with before and after in the same transaction. Read the log through `GET /api/admin/audit` (admin only).
- Fact register editor (SV-4.2, `/admin/facts`; tab **Trials** since 13 Nov 2026: the register's trial list with the
  facts each settles, those naming it folded behind "+N", the trial rules and the codes facts name that are not on the
  list; `register_view` → `trials`, `trial_rules`, `other_tests`): `services/facts.py` + `api/routers/facts.py` (`GET /api/admin/facts[?version]`,
  `/versions`, `POST /versions` propose, `POST /versions/{n}/review`, `/diff`, `/export`; admin only). A version of
  `twin.facts_version` is a cumulative overlay `{fact id: {value?, band?, status?}}` on the repository file, made from the
  version in force (409 otherwise), schema- and engine-checked on proposal and approval; a status change needs a second
  administrator; writes audited (`facts.propose`, `facts.review`). `utils.burden_engine.facts.load_register()` = the file
  with the latest approved overlay made against its version (`services.facts.approved_overlay`, memo 60 s), else the
  file; `load_register(path)` / `overlay=False` read the file only; retired facts refused (`RetiredFactError`). The
  export is the next file version (v1.10 -> v1.11, changed facts stamped with the approval day IST, revision-log entry).
- Burnt vs charged (SV-4.4, `/admin/burnt-vs-charged`): `services/burnt_vs_charged.py` (windows 1 shift - 1 month via
  `transit.window_pairs` + `concordance` = `window_agreement`, `decompose_window_sd`, `lag_scan`, `closure` + per month;
  leak-water check `utils/coke_energy/leak_check.py`: recent 3 d vs 14 d step of charged - raw burnt, top-gas H2, RAFT,
  model `strata_flow.plant_effects.leak_for_gap`, thresholds `coke_energy.yml -> twin.burnt_vs_charged.leak_check`),
  bases all / stable; 8 s for both on 1,325 shifts, so `twin.trace` builds it after the TRACE view (`trace.refresh`) into
  `burnt_vs_charged.json` beside it; `GET /api/admin/burnt-vs-charged?basis=` (`api/routers/burnt_vs_charged.py`, admin).
  Charge-record check (20 Nov 2026; dry basis 25 Nov 2026): the pipeline leaves out a shift whose charge record on
  the tag's basis (dry coke + dry nut coke + the coal rate, dry, `pipeline.RECORD_FUELS`) lies outside ±9 % of the
  plant's fuel-rate tag (`ACT. FUEL RATE`; `pipeline.exclusion_reasons`,
  `coke_energy.yml → charge_record_check`, `PipelineSettings.fuel_rate_band_pct`, None = the web model): coke counted
  at half in Nov 2025, PCI read high on 6-16 Dec 2025 and 16-21 Oct 2026. The twin window fails with the reason; the
  analysis lists them (`excluded`, page panel *Shifts left out*). All-shift CCC 0.32 / 0.29 / 0.25 → 0.81 / 0.90 / 0.96
  (shift / day / week); no stable shift is among them (docs/burnt_vs_charged_coke.md, update of 20 Nov 2026).
  Re-evaluation (21 Nov 2026): `services.twin.due_windows` also takes failed windows of the backfill period and, over
  `coke_energy.yml → dpr_carry_forward_days` (7; was a fixed 3), windows flagged `provisional_dpr` whose day's DPR has
  arrived since (`twin.provisional_dpr_dates`); before, a window that failed on a late DPR stayed failed. The
  18–20 Nov charged − burnt step (+28 kg/tHM) is attributed in docs/burnt_vs_charged_coke.md (update of 21 Nov 2026).
- **Dry basis of coke and nut coke (25 Nov 2026, branch `fuel_correction`, user decision):** the charge record weighs
  coke and nut coke wet; the plant's coke-rate, nut-coke-rate and fuel-rate tags are dry (fuel-rate tag = coke rate +
  nut-coke rate + PCI rate). `offline_feed.fuel_chemistry` holds `tm` (total moisture as charged: coke 2-6 %, nut coke
  5-10 %) and `moisture` (inherent, 0.45 %). The hourly dataset's `COKE_MOIST%` / `NUTCOKE_MOIST%` held the total
  moisture up to 6 Dec 2025 and hold the inherent one since; **they keep their values** (features of the BMO fuel, Si
  and unit-cost models), the dataset builder adds `COKE_TM%` / `NUTCOKE_TM%` beside them. The balance takes the total
  moisture from the laboratory: `utils/coke_energy/fuel_moisture.py` (`hourly_total_moisture`: each coke type's latest
  `tm` before the hour ends, weighted by the tonnes of that type in `charge_data`; `with_total_moisture`;
  `on_total_moisture` in `build_shift_inputs`), `data.coke_energy.sources.fetch_fuel_moisture`, the `moisture` step of
  `services.coke_energy.Loaders` and `hourly_frame` (page 10 and `services.twin.load_frames` build from the same frame;
  a window fails as on a missing tap when the laboratory cannot be read; a loader set without the step reads the
  dataset's columns). **The plant's coal rate (PCI) is already dry** (user, 26 Nov 2026): `PCI_DRY = PCI_CALC_MT`, no
  deduction (the web model deducted `PCI_IM%`); the inherent moisture stays in the balance as water injected with the
  coal (`rist.py`). Wet in the charge: coke, nut coke, ores, pellet; dry: sinter, PCI. On the dry basis the record equals the
  coke-rate tag within 0.3 % per month (was +2.1 %); charged, TRACE and FORGE are 6 kg/tHM lower, model error against
  charged coke unchanged (FORGE SD 10.6 -> 10.3, FORGE - TRACE 5.8 -> 5.8 over the stable shifts), the raw oxygen
  balance closes at 102.9 % (the blast meter reads 4 % high; TRACE offset about −11 kg/tHM in 2026, near 0 since Oct
  2026), calibrated Q_LZ / Q_UZ lower (docs/burnt_vs_charged_coke.md, update of 25-26 Nov 2026). The
  stable filter's blast-meter band moved with the basis, `whatif.STABLE_BOUNDS` -9..+15 -> -6..+18 % (a shift's
  meter-against-reconciled figure rose 2.9 points; the same shifts stay stable; a threshold on a
  basis-dependent quantity moves with the basis). Shipped calibration `cal_2z_jul_oct_2026.json` recalibrated (81
  shifts: K 300.0, nut coke 69.3, PCI 184.6 dry, omega 0.787, Q_LZ 28.9, Q_UZ 14.7 GJ/h, 17.8 g/Nm3; the 15 g
  case-report fixture is unchanged). Test data: `tests/twin_data.TOTAL_MOISTURE` puts the
  synthetic world on the basis, `shift_rows()` the recorded fixture rows (`golden_web.json` checks them as recorded). Twin
  snapshots carry `versions.coke_basis` (`services.twin.COKE_BASIS`); `due_windows` takes stored windows of the
  backfill period on another basis (after a release run `twin.evaluate` with `backfill_hours: 168` once). Page 9's
  fuel-ash inputs already used `tm` (`data/bmo/context_provider.py`). Tests `tests/test_coke_energy_fuel_moisture.py`.
  **One source of truth (29 Nov 2026):** the branch `feature/coke-moisture-dry-basis` (a second implementation of the
  same change: TM mapped into `COKE_MOIST%` by the dataset builder with a default TM, band left at -9..+15 %, STRATA
  seed and posterior refitted, COKE facts restated) is merged here with this branch's design kept throughout; taken
  from it: `hmt_forecast.k_arr` reads `COKE_TM%` where joined, the charged-now default factor 1.70 -> 1.66
  (`charge_record.Settings`), `value_of_limits` keeps the step order among equal savings (the fixture no longer
  depends on the platform), the test fakes patch `sources.fetch_fuel_moisture` (those tests read the plant database
  before), and the reference results of `optimiser_notes.md` section 7 recomputed on the present basis.
  **Dry basis only (29 Nov 2026, user decisions):** (1) a missing moisture takes the previous measured value:
  `fuel_moisture.MAX_GAP_HOURS = None` (no limit on the carry-forward; 24 h before, after which the hour fell back to
  the dataset's inherent moisture), a coke type without a sample in the last 48 h takes the median of its last three
  (`FRESH_HOURS`, `DEFAULT_SAMPLES`), hours before the first value take the first (`carried_forward`); there is no
  fixed default. (2) Nothing on the earlier basis is kept: fact register v1.10, the STRATA 1.5 posterior refitted on
  dry-basis evidence (`omega_model.json`, `strata_evidence_seed.csv`: the seed's day values moved by their change
  with the basis over the 622 shifts stable on both; network channels as in the seed), and nut coke and PCI enter
  the STRATA state dry (`OmegaState.nut` / `.pci`: `Engine._omega_ref_state`, `plan_state` via `nut_dry` / `pci_dry`,
  `strata_window.omega_state` from `NUT_DRY`); MOD-11 and COKE-01/02 are per +10 kg/tHM dry. `Settings.nut_plant` /
  `pci_plant` and the What-if page's levers remain the masses charged and injected (labelled). (3) Re-tests on dry
  coke (tracked coke, thermal forecasts, burnt against charged): no change of any scatter; the plant's coke-rate,
  nut-coke-rate and fuel-rate tags are dry set-points and its charging system adds the laboratory's moisture
  (2.52 % against 2.52 %), so the dry basis corrects the model's level only (project doc
  `claude/dry_basis_restatement_2026-11-29.md`).
- Calibration console (SV-4.6, `/admin/calibration`): `services/calibration_console.py` reads what `calibration.nightly`
  stored (`day_calibration`, now with the window's `mask` = `utils.burden_engine.calibration.shift_mask` over
  `whatif.STABLE_BOUNDS` and the calibration `settings`; values unrounded = `live_calibration`), the Jacobian cache
  (`src/storage/strata_flow/`, `NetworkParts.stats()['cache_file']`) and the job's runs; `GET /api/admin/calibration[?day]`,
  `POST /api/admin/calibration/run` (admin). Kinds with `JobKind.audited` (`calibration.nightly`) are started through
  `services.job_audit.submit` (also via `POST /api/jobs`): audit `job.start`, 503 without the twin store, the job
  cancelled when the entry cannot be written.
- User, hopper and burden admin (SV-4.7, `/admin/users`, tabs `?tab=hoppers|burden`): the Welcome page's tools
  (`ui/user_management`, `hopper_admin_page`, `burden_admin_page`) and `services/plant_admin.py` share the form logic
  (`domain/plant_config.py`) and the session-level writes of `furnace_data.relational` (`UserRepository.create_user`,
  `HopperHistoryRepository` / `BurdenHistoryRepository.add_snapshot` and `delete_rows`); the service reads and writes
  them on the plant database (`services/plant_db.py`: `BF_PLANT_DB_URL`, else `DATABASE_URL` = the Streamlit tools',
  the sign-in's and the data fetches'; 25 Nov 2026: `BF_TWIN_DB_URL` is the Neon `developer` branch, whose `identity` /
  `plant_master` / `ops_config` copies stop in May 2026) inside `audit.admin_write(..., target=)` (`user.create`,
  `hopper.assign`, `hopper.delete`, `burden.update`, `burden.delete`; audit row in the twin store, one transaction when
  both are one database, else the audit row commits just before the change). A save adds a wide snapshot effective from an
  aware time and keeps the earlier rows (SCD-2). `GET/POST /api/admin/users|hoppers|burden`, `DELETE
  .../hoppers|burden/history?ids=` (admin); 503 when the plant tables are missing.
- Validation and STRATA-Learn console (SV-4.5, `/admin/validation`): `services/learn_console.py` reads what `learn.shadow`
  stored (`strata_learn_state.json` = `learn.run.shadow_run` without history, `strata_learn_history.csv` now at full
  precision, `runs/`; numbers unrounded) and the asset's tests via `services.strata.validation`; VAL facts in force via
  `facts.register_view`. `GET /api/admin/learn`, `POST /api/admin/learn/decisions`, `POST /api/admin/learn/run` (admin;
  `learn.shadow` now `audited`). A proposal = `<IST date>/<hash of its items>`; approve = `facts.propose` of the items'
  value / status (se, params not carried) as one pending version + `learn.approve` audit row in the same transaction
  (`facts.propose(also=)`), reviewed in the fact register; reject = `learn.reject`; an item whose version the editor
  rejected is open again.
- Shift reports (SV-2.3): `services/reports.py` composes the FurnaceMind Reports tab's `ShiftReportService.build` /
  `build_previous` / `document`; `report.shift` (closed shift) and `report.live` store into `twin.shift_report`. The
  narrative uses page 7's `OpenRouterClient` (120 s per call, 1 retry); when the LLM fails the report is stored
  without it (`narrative_status` failed).
- Shift handover record (SV-2.5): `services/shift_records.py` + `worker/kinds/shift.py`; `shift.close` freezes the closed
  shift once into `twin.shift_record` (hourly snapshots ending in the shift, the shift window's K / ω as columns, latest
  plan decision in the shift with its run, `report_ref` = `/reports?date=…&shift=…`, the shift's newest report);
  waits for the shift window to HH:30, then freezes what there is; idempotent per shift, backfills 3 shifts without a
  record. `GET /api/shift-records`, `/{shift_key}` (user, read-only: 405 on writes, trigger on the table); a report's
  `record` links it, the /reports page shows it (`#handover-record`, not printed).
- Charge balance (user decision 1 Dec 2026, Furnace Status page, `lib/status/ChargeBalancePanel.svelte`):
  `services/charge_balance.py`, `GET /api/status/charge-balance?hours=` (user). Each hour of the hourly dataset (the
  charge record's tonnes, the latest analyses, the laboratory's coke total moisture as the twin's frame) through page
  9's ledger `calculate_full_slag_balance` with page 9's held C / Si / S and dust rows (operator inputs laid over
  `setting_bmo.yml`; no DPR): burden Fe (dry), Fe charged, model hot metal (Fe less the dust's, closed on the held
  chemistry) and slag per hour and per charge, slag CaO/SiO₂ / Al₂O₃ / MgO beside the tap analyses, the production tag
  and the running 3 h against it (flag ±8 %: Apr 2025 – Dec 2026 the 3-h gap is −8.5 / −0.7 / +6.1 % at p5 / p50 /
  p95, the single hour ±14 %, as the record lumps the hour's 6-7 charges). `PELLET_PCT_FE2O3` of the dataset holds
  the pellet's Fe(T) (about 63.7 %) and is read as Fe. Per charge = the hour's / its charges until the record is
  written per charge.
- Furnace status (SV-2.1): `services/status.py` gives the V-Board snapshot and trend views; limits come from the fact
  register via `limits: {fact, low, high}` in `furnace_status.yml`. `services/live_status.py`: API processes write their
  SSE client counts to `twin:live:subscribers:*` (TTL 20 s); while the total is above 0 the worker heartbeat takes one
  snapshot per 10 s, writes `twin:live:status` and fills `LiveStatusData` of `live.status`. `BF_WORKER_LIVE_STATUS=0`
  turns the producer off (tests).
- Operator inputs (SV-3.1): `services/operator_inputs.py` reads and writes the `bmo_operator_inputs.yml` document as
  SCD-2 versions in `twin.operator_inputs` (audit `operator_inputs.update`; the first save seeds the YAML as v1); the
  YAML is the fallback when the store is off, empty or unreachable. Page 9 (`ui/bmo/operator_inputs.py`), page 11 and
  the worker (`load_yard` → `EvonithBmoContextProvider.get_operator_inputs`) and `GET` / `PUT /api/operator-inputs`
  (`?at=` date = end of the IST day) all read this one source.
- **Blend & Fuel Optimiser** (`routes/optimiser`; `/bmo` redirects there; one nav entry): the Blend Mix Optimiser
  (SV-3.6 / SV-7.4) and the Blend Simulator (SV-3.3) merged on 12 Nov 2026 (user decision). Top: the yard inputs
  (`bmo/ConstraintsPanel`: the ores with a **tick** per row (`ore_editor.selected_ore_ids`, one save per tick),
  price, bounds, stock and the composition (six oxides, *Full composition* toggle for the rest), flux, fuel, live
  inputs) and page 11's run form (`optimiser/RunPanel`: modes *Fixed production* / *Cheapest production level* /
  *Maximum production* on the two-zone engine; STRATA-ω the default, the shaft efficiency, certainty filter and risk aversion (*Advanced settings*) for administrators only (issue #336); the production target and the slag /
  charging limits are entered here only (user decision 12 Nov 2026: one place per entry; page 9's production /
  slag-window / charging sections left the panel); *Top-gas dust and fuel ash* = page 11's expander, entries per
  stream → `OptimiserRunParams.dust`, applied by `services.optimiser.dust_overrides`, recorded as `RunCase.dust_set`,
  *Save as operator inputs* writes `dust_editor`). **Page 9's LP is not in the Svelte app** (user decision 12 Nov
  2026: `bmo.run`, `POST /api/bmo/runs`, `PlanTabs` and the Si / charged-coke forecast panels removed; the Streamlit
  page 9 keeps all of it, and the SV-1.5 forecast jobs keep feeding it). The runs (engine runs; filters mode /
  period / mine, grouped by IST day) are a **floating window** (`optimiser/RunsWindow`, `components/FloatingWindow`:
  draggable, resizable, foldable, place remembered per viewer; a bottom sheet below 1024 px). Result: the plan panel
  with *Accept plan* (supervisor, `POST /api/optimiser/runs/{id}/decision`), one *Overview* panel of tile rows, then
  tabs Blend / Slag balance / Limits and process / Frontier / **Live model** / Commentary / Yard and inputs (+ the
  Streamlit page 9 links) / Facts and assumptions. **Live model** (`optimiser/LiveModelPanel`, state
  `lib/optimiser/live-model.svelte.ts` shared with the plan panel, builders `lib/optimiser/live-model.ts`,
  `GET /api/optimiser/live-model?hours=&days=` = `services/live_model.py`; user decisions 12 Nov 2026): (1) data
  clock: age of the process tags (10 s), the charge record (`offline_feed.charge_data`, one row per charge,
  published once an hour) and the taps, with the notice that every per-tonne figure follows the charge record;
  (2) fuel and blast now from the furnace-status snapshot (PCI t/h = PCI rate × production; followed on
  `live.status`); (3) coke balance, dry kg/tHM: *Charged now* = coke / ferrous of the last 6 charges × the factor
  K_charged / (coke / ferrous) of the stored 8-hour windows (`utils/coke_energy/charge_record.py`), burnt (TRACE)
  and model (FORGE, Fixed-ω) of the newest window, model − burnt against the model check's bias limit, and the
  hourly windows of the last 24 / 48 / 72 h (STRATA-ω on a toggle); a window whose PCI is outside
  `twin.live_model.pci_valid_kg_thm` (80–320: tag stuck, injection off) carries no coke rates; (4) hot-metal
  temperature from the tap filter (`utils/coke_energy/hmt_filter.py`: level as a random walk + deviation with a
  4.06 h time constant + scatter of a single tap; parameters in `coke_energy.yml → twin.live_model.hmt.filter`,
  fitted on Jan–Jun 2026): last tap, estimate now, next tap with the chance of a tap below the lower edge of BAND-02 (1,440 °C; `cold_tap_c` overrides),
  6 h ahead, each ±1σ; taps as points (`TimeSeries.marksOnly`), the estimate, the forecast with a band that widens
  with the lead, BAND-02 behind; score = every tap of the last 14 days against the forecast made 2 h and 6 h before
  it with the taps published by then (`created_at`), next to the last tap held; watch when the newest tap is beyond
  2σ or two in a row beyond 1σ on one side. The SV-1.4 forecast (`hmt_forecast_c` of the snapshots, gate pending)
  is no longer shown here: it divides a coke surplus by dK/dHMT = 0.09 kg/tHM per °C, so 1 kg/tHM of noise is
  11 °C. **Fuel delivered as an input of the tap forecasts, and the hot-metal Si** (user decision 30 Nov 2026):
  `utils/coke_energy/fuel_input.py` (`Delivered.deviation(target, origin)`: dry kg/tHM of coke + nut coke per
  tonne of ferrous burden of the charges dumped 4–8 h before a tap, at the factor of `charge_record`, against the
  `ref_h` before that band; a forecast uses the charges published by its origin and fills the rest of the band
  with the newest 2 h of charges × 0.85 per hour of lead); `hmt_filter.run / filter_taps / backtest(effect=)` run
  on the taps less `gain × deviation` and a forecast adds the effect of its target. HMT: gain 0.125 °C per kg/tHM,
  reference 24 h (`twin.live_model.hmt.fuel_input`). Si: the same filter with its own parameters (τ 3.45 h,
  s_d 0.174 %, r 0.117 %; `twin.live_model.si`, horizon 4 h, scored at 2 h and 4 h, low limit = lower edge of
  BAND-03), gain 0.0040 % per kg/tHM, reference 168 h; `SiView` (`LiveModelView.si`, None when the taps carry no
  Si), `FuelInput` on both views, every score with `rmse_no_input_*` (a second back-test without the input). Test
  on 5 Sep 2025 – 30 Nov 2026 with each period scored on the other's fit, RMSE with / without the input: Si 0.94 /
  0.93 at 2 h / 4 h on Jun–Nov 2026 and 0.98 on Sep 2025 – May 2026; HMT 0.993–1.000, intervals include 1; the
  shipped values on 13–30 Nov 2026 (after the fit record): Si 0.963 / 0.958, HMT 0.994 / 0.992 (the gate G4 of
  13 Nov 2026, 5 % at 2 h and 4 h on two periods, is met by the Si forecast on Jun–Nov 2026 only; the input is in
  the model by the user's decision; the Si gain comes from the fuel level against the week, below 1 % with a 24-h
  reference). The charge record is read over `Settings.fuel_days` (33 d: scored
  days, settling days, longest reference). SPA: `siTiles`, `siSeries`, `siPlantBand`, `fuelTile` in
  `live-model.ts`, the *Hot-metal silicon* block of `LiveModelPanel`, entity colour `series-si` (= slot 6, also
  the Live Twin's Si). Tests `tests/test_fuel_input.py`, `tests/test_services_live_model.py`; (5) a folded chart of ηCO and top-gas temperature measured vs the balance's; below it page 11's model
  check per shift over 7 / 14 / 30 days on the FORGE view (`utils.burden_engine.model_check` verdict, thresholds
  `burden_optimiser.yml → model_check`). Read again every 5 min and on every `twin.snapshot` event; the taps and the
  charge record are read from Neon at most once per 5 min. The plan panel (`PlanPanels`, props `live`, `acceptedAt`) shows one
  coke, the plan coke the blend needs (`overviewTiles` *Plan coke, dry* with σ and the change from today's blend; issue
  #336: charged now, burnt and model are on the Live model tab), the shift record's verdict as a chip (bias and typical
  error in its title) and, for an accepted plan, when its first charge reaches the cohesive zone and the
  raceways (`tau_cz_h`, `tau_raceway_h` of the newest window). Uncertainty bands of `TimeSeriesChart` are drawn
  above the plant band and the future shading (z 2). The run form
  always opens on Fixed production and STRATA-ω (no mode adopted from the shown run, user decision 12 Nov 2026; STRATA-ω
  since issue #336); the
  SPA copy names no Streamlit page number. Chart end labels of different series are kept a line apart
  (`timeseries.spreadLabels`, `plotHeight` from the component). Ore
  editing: every role ticks and sets price and bounds; **administrators also replace the composition**
  (`OreInputRow` chemistry fields, `services.operator_inputs.ORE_CHEMISTRY_FIELDS`; the route answers 403 to other
  roles; `data.burden_engine.inputs.yard_rows` lays it over the laboratory's values, `chem_source` "operator inputs";
  page 9's editor shows it and `merge_ore_editor` keeps it). Administrators also **enter an ore's stock** (user
  decisions 22 Dec 2026, the stock feed stopped on 13 Dec, and 23 Dec 2026, administrators only; no stock in
  `setting_bmo.yml`): `OreInputRow.stock_mt` with `stock_at` stamped by `operator_inputs.write` (`stamp_stock`, only
  when the stock changes); `data/bmo/operator_stock.lay_over` puts it over `offline_feed.raw_material_stock` in
  `EvonithBmoContextProvider.get_stock_snapshot` (the table read alone is `read_stock_table`) and
  `services.live_inputs.stock_read`, until the table has a newer reading of the material (source `operator_entry`,
  *Entered by hand*; an emptied field removes the entry; supervisors see the stock read-only in the drawer). The role
  rule is in `operator_inputs.write`, against the version in force: an actor other than an administrator that changes an
  ore's composition or entered stock gets `AdminOnly` (API 403, nothing stored), while values sent back unchanged with
  the whole ore section pass (`admin_only_changes`); tests `tests/test_operator_stock.py`,
  `tests/test_api_operator_inputs.py`. Runs go through `POST /api/optimiser/runs` (the Live Twin card's endpoint and store), result
  `GET /api/optimiser/runs/{id}/result` (also the case in API names, the yard, page 11's lead line, plan limits, labels
  of binding limits), `GET /api/optimiser/reference` (plant slag bands of `utils/slag_bands.py`, BAND-01..03, the
  engine's facts, MOD / VAL, `assets/burden_engine/assumptions.md` shared with page 11); yard edits save operator-input
  versions. Parity: `lib/optimiser/fixtures/result.json` (`make fixtures`, page 11's figures, relative 1e-6).
- FORGE page (SV-1.11): the `twin.forge` job (HH:20 IST, `services/forge.py` `refresh`) stores the Coke Energy
  pipeline's balanced shifts and Rist frames in `src/storage/forge/`; `GET /api/forge/prediction | rist | calibration`
  (role user) only read that view. Statistics are page 10's (`accuracy.period_rows` / `accuracy`; the rolling window
  is the `twin.forge.stats_days` before each day and the day, 31 days), Rist lines are `rist_diagram`'s points
  (`tests/test_services_forge.py`). Bands in `TimeSeriesChart` stack with `stackStrategy: 'all'` (negative edges).
- UI: look of the V-OptimAIse product family as in Optimus (user decision 27 Oct 2026): dark green-charcoal sidebar,
  light canvas, white panels, yellow accent, Inter, tracked upper-case section labels. Colours, sizes and spacing only
  from `frontend/src/lib/theme/tokens.css` (no hex values in components); build pages from
  `frontend/src/lib/components/` (catalogue at `/dev/components`, rules in `frontend/DESIGN.md`): status always with
  icon and word, `updatedAt` on live panels, units on every readout joined by a no-break space (`formatQuantity`),
  chemical labels with Unicode subscripts (SiO₂). New nav pages go into `frontend/src/lib/nav.ts` and the audit's
  `ROUTES` (`frontend/scripts/ui-audit.mjs`; `mocked: false` audits the error state, any other unmocked /api read
  fails). Check with `make audit-ui` (axe-core, four viewports including a 390 px phone, horizontal overflow, console
  errors; layout rules for the phone in `frontend/DESIGN.md` section 3, rule 10). An `$effect` that starts a
  controller or a load calls it in `untrack(...)`: a synchronous read and write of `$state` restarts the effect
  (effect_update_depth_exceeded); `bind:` never targets an undefined entry of a prop with a fallback.
- Charts in the SPA: `#lib/charts/` (`TimeSeriesChart`, `ScatterChart`, `BarChart`, `DonutChart`, `RistDiagram`;
  ECharts 6 SVG, loaded lazily; pure option builders with unit tests) and `#lib/furnace/FurnaceSchematic.svelte`.
  Series colours only by token: categorical slots `cat-1..6` in fixed order, entity aliases `series-trace` / `-forge` /
  `-strata` / `-hmt` (slots 1-4), `series-context` for references; never a second value axis. After changing
  `utils/coke_energy/rist_diagram.py` or `ui/furnace_status/schematic.py` run `make fixtures` and commit the JSON
  (`tests/test_chart_fixtures.py` fails on drift). Rules in `frontend/DESIGN.md` section 6.
- One origin in production: `deploy/jetson/Caddyfile` (SPA with `200.html` fallback, `/api` with `flush_interval -1`, `/legacy` to Streamlit with WebSocket, HTTP to HTTPS; settings from `BF_*` variables, see `deploy/jetson/README.md`). Link to a Streamlit page with `legacyHref('<title>')` from `#lib/legacy.ts`; the titles are generated from `config/page_registry.py` (`make fixtures`, checked by `tests/test_legacy_pages.py`), so a renamed page fails the type check.
- Release (SV-6.4): `sudo deploy/jetson/release.sh <tag>` (CI release + source archive, `SHA256SUMS`, `uv sync --frozen`, `alembic -n twin upgrade head`, switch `current`/`previous`, restart, smoke test through Caddy, automatic rollback, exit 3), `rollback.sh [<tag>]`; tested on a fake host (`tests/test_jetson_release.py`). It writes `<release>/RELEASE.json`, read by `services/release.py` for `GET /api/version` (`release`, `installed_at`, `frontend_build`) and the footer (`shell/VersionInfo`). SPA build version: `BF_BUILD_VERSION` (release.yml: the tag), else `git describe`; read it from `$app/env` (Kit 3), `updated` of `$app/state` offers the reload.
- Jetson base system (SV-6.1): `deploy/jetson/provision.sh` (root, idempotent: JetPack 6 check, NVMe by UUID at
  `/var/lib/bf-webapp`, MAXN + jetson_clocks unit, chrony to the plant NTP only, ufw 443/80 + 22 from the admin subnet,
  user `bfapp`, `/opt/bf-webapp/releases` + `current`, `/etc/bf-webapp/env` root:bfapp 0640, 14-day logs) and
  `verify_base.sh` (offset < 100 ms, units back after a reboot, open-port list); name service units `bf-*` with
  `RequiresMountsFor=/var/lib/bf-webapp`; tests `tests/test_jetson_scripts.py` (bash via Git Bash on Windows).
- Jetson services (SV-6.3): `deploy/jetson/systemd/` (`bf-redis` 127.0.0.1:6379, `bf-furnace-data` :8000, `bf-twin-api`
  uvicorn 2 workers :8100, `bf-twin-worker` pool 8, `bf-streamlit` :8501 `/legacy`, `bf-caddy` :443, all `WantedBy=` /
  `PartOf=bf-webapp.target`; `bf-healthcheck.timer` = `deploy/jetson/healthcheck.sh`, restarts a unit after 2 failed
  probes), installed and enabled by `provision.sh` step `services` (Caddy 2.10.2 from the release, package units
  masked). User `bfapp`, `EnvironmentFile=/etc/bf-webapp/env`, `Restart=always` 2 s, `MemoryMax`; `Wants=` (never
  `Requires=`) between services; Python units run `./.venv/bin/python` relative to
  `WorkingDirectory=/opt/bf-webapp/current` (release pinned at start). Ports and keys checked by
  `tests/test_jetson_units.py`; change a port in the unit, the Caddyfile and the health check together.
- Outages (SV-6.5): `services/source_health.py` (registry `HEALTH` of the five sources InfluxDB / hourly / HM-slag /
  DPR / Open-Meteo: `record_ok` / `record_failure` from `services.twin.load_frames`, every status snapshot view, the
  hourly-dataset refresh (`record_dataset_refresh`; the refresh returns its error) and the Si source's reads
  (`forecasts.live_si_source`); a source that failed is `down` for `RETRY_AFTER_S` (5 min): `twin.evaluate`,
  `forecast.si` and `forecast.charged_coke` skip (`worker.runtime.SkipJob(reason, source=)`: job `cancelled` with the
  reason, the source's `source_stale` alarm instead of `job_failed`, a `skipped` forecast attempt) and do not retry;
  the worker writes its registry to Redis every beat (`twin:sources:health`), `/api/twin/now` merges it and its
  sources carry `down` / `error`, so the SPA shows "Down" at once). Twin-store writes of the worker (snapshots, job
  upserts, the job archive) go through `services/outbox.py` (`BufferedTwinStore` over `data/twin/outbox.py`, SQLite WAL
  + `synchronous=FULL` at `BF_TWIN_OUTBOX`, default `src/storage/twin/outbox.sqlite`): writes Neon cannot take are
  queued and replayed in order by the heartbeat every 30 s, `twin.evaluate` and housekeeping; idempotent (upserts by
  key), the entry is deleted after the Neon commit. Tests `tests/test_outbox.py`, `tests/test_source_health.py`.
- Client navigation (SV-7.2, #325): a `user` sees Furnace (Furnace status at `/status`, the landing page: `/` redirects
  to it in `routes/+page.ts`; Shift reports; FurnaceMind), Optimisers (Blend Mix Optimiser; `/optimiser` labelled
  *Blend Simulator*) and Digital twin with the one entry Models (`/models`, planned page until SV-7.6, #329). The
  model views Live Twin, TRACE, FORGE and STRATA are developer views under Admin (`routes/admin/live-twin|trace|forge|
  strata/`, `MODEL_VIEWS` in `nav.ts`, the second row of `ADMIN_ROWS`; `SectionNav` shows one labelled line per row);
  nothing deleted. `HOME_PATH` in `nav.ts` is the landing page.
- Live Twin page (SV-1.9, `routes/admin/live-twin/+page.svelte`): state in `#lib/twin/live-twin.svelte.ts` (`LiveTwin.start()` returns
  the dispose; bounded buffers `MAX_ROWS` / `MAX_SAMPLES`), pure builders in `#lib/twin/live-twin.ts` tested on the
  recorded payloads of `#lib/twin/fixtures/payloads.ts`; API additions `/api/twin/now` sources and gaps,
  `/api/twin/window`, `/api/twin/hot-metal`, `/api/twin/transit` blend change; alarms `services/twin_alarms.py`
  (STRATA − TRACE gap, stale source, implied lag, job failed; `coke_energy.yml -> twin.alarms`, `twin.freshness`);
  optimiser runs store `result.critical_assumptions`. `FurnaceSchematic` takes an `overlay` snippet.
- Furnace Status page (SV-2.2, `routes/status/+page.svelte`): state in `#lib/status/furnace-status.svelte.ts`
  (`FurnaceStatus.start()` returns the dispose; 10 s = every `live.status` beat with a snapshot reads
  `/api/status/snapshot` from the worker's Redis copy, polls after 2.5 silent beats; 30 s / 1 min / 5 min poll; an open
  trend follows the cadence unless custom), pure builders in `#lib/status/status.ts` (V-Board layout, row and callout
  texts, zone status, strip spreads, heat-load shares, trend series and stats, IST custom range) tested on the recorded
  snapshot `#lib/status/fixtures/snapshot.json` (written by `scripts/export_chart_fixtures.py`, checked by
  `tests/test_chart_fixtures.py`). `GET /api/status/settings` serves the display rules of `furnace_status.yml`
  (stale-after, live-age, refresh choices, trend intervals, longest custom range, operating-state rule, zones); the SPA
  holds no copy. `FurnaceSchematic` takes `zoneStatus` (icon and word per zone button) and `onselect`. Board grid (issue #336): one
  column below 1100 px; two at 1100–1599 px with the heat load (its own grid item) under the furnace and the performance
  under the left panels; three from 1600 px (performance and heat load in the right column).
- Shift Reports page (SV-2.4, `routes/reports/+page.svelte`, URL `?date=&shift=&id=`; since 12 Nov 2026 the report
  list is a strip above the full-width report, `ReportList horizontal`, user decision): state in
  `#lib/reports/shift-reports.svelte.ts` (list, report, thresholds, twin row of the shift via `/api/twin/series`
  `resolution=shift`, or the latest hourly window of a running shift; regenerate = `report.shift` with `shift_key`,
  supervisor, or `report.live`, user; the page calls `jobFinished()` when the tracker reads done), builders in
  `#lib/reports/reports.ts` with the tab's decimals (parity with the document of `#lib/reports/fixtures/report.json`,
  written by `scripts/export_chart_fixtures.py`). KPI levels: `reports/furnace_report/status.py`, one rule for
  `builder._status` and `services.reports.kpi_checks`; thresholds read from `shift_report.yml` per request. Seven
  checks since 3 Nov 2026: ETA CO, fuel rate (warning / critical), RAFT, permeability, hot-metal temperature (BAND-02),
  slag basicity (ASM-12) as normal bands, hot-metal Si with a normal and a critical band (BAND-03); the values were set
  from the Jun-Nov 2026 shift record (409 running shifts; a warning is about the worst 5-10 %, a critical level the
  worst 1-2 %), with the share of shifts each edge flags in the YAML comments. Change a threshold there, then
  `make fixtures` (the report fixture) and the tests of `tests/test_services_report_status.py`. Print
  theme: `--vo-print-*` tokens (paper #FFFBE6), `theme/print.css` (`@page` A4, `data-print="hide"`), print rules in
  Panel (`breakable`), DataTable, AppShell, PageHeader; `#lib/reports/print.ts` plans the pages (limit 3).
- Page 9 in the Svelte app (SV-3.6, now part of the Blend & Fuel Optimiser): the LP plan view left the SPA on 12 Nov
  2026; `bmo_views.page_outcomes` = `services.bmo.comparison_view` stays for page 9's parity with the recorded cells on
  the 5 golden days (`tests/test_services_bmo_case.py`), plant bands `slag_bands` from `utils.slag_bands`.
  Sections of page 9 in Streamlit: `PageSection` in `config/page_registry.py` → `LEGACY_SECTIONS` (`make fixtures`)
  → `legacyHref(page, section, params)`; page 9 opens `?section=sandbox|replay&snapshot=` in
  `ui.bmo.snapshot_panel.open_linked_section` and `#de-search` is the run form's heading anchor.
- FurnaceMind windows (12 Nov 2026, user decision): the conversations list and the answer artifacts are floating
  windows (`furnacemind/ConversationsWindow`: grouped by IST day, those older than a week behind *Show older*, title
  and date filters; `furnacemind/ArtifactsWindow`: Chart / Dataset tabs, opens by itself when an answer brings a new
  artifact); the chat takes the page's width. `PlotlyFigure` hands Plotly a `$state.snapshot` of the figure (Plotly
  mutates what it draws; the reactive figure made the effect re-run itself) and retries a failed library load once;
  `vite.config.ts` pre-bundles `plotly.js-dist-min` and `echarts` (a dependency Vite discovers later is re-optimised
  and the open tab's import answers 504 "Outdated Optimize Dep").
- **FurnaceMind skills and scheduled jobs** (11-12 Dec 2026, branch `feature/fm-scheduled-tasks`, for the demo first;
  the pattern of Optimus 2.O's skill versions and job runs). **Skills** (`services/fm_skills.py`, page
  `/furnacemind/skills`, nav *Skills* under Furnace): a skill is a header (name, description, button text, an optional
  plant analysis of the seven, the tools it may use) and a Markdown body; two collections of one store, `quick` (the
  chat's buttons, at most 10, in order) and `library` (what jobs run, at most 20, in one level of folders), copies
  between them by *Copy to*. Tables `twin.fm_skill` / `twin.fm_skill_version` (twin_0011): at most one draft and one
  published version per skill, publishing supersedes the one before, a trigger keeps published versions unchanged
  (PostgreSQL), `restore` makes a draft of an old version; every write states the skill's `base_revision` (409 when
  it moved on) and is audited (`fm.skill.create` / `save` / `publish` / `discard` / `restore` / `archive` /
  `unarchive` / `move` / `reorder` / `seed`); archiving a library skill a job uses is refused and names the jobs. Text
  checks: quick buttons and analysis skills use `skill_guard.SKILL_TOOLS` only, no `METHOD_WORDS`, only the
  variables the analysis gives (`skill_forms`, `values_for`). Files: YAML front matter + body (`to_markdown` /
  `from_markdown`, `template_markdown`, `export_zip`, names replaced in demo); an upload whose slug is in the collection
  becomes that skill's draft. `ensure_defaults` (first read of a collection, idempotent) seeds v1 of the seven plant
  skills in both collections (names from `SkillRegistry.available_skills()`) and three question skills in the
  library (`handover_note`, `daily_kpi_summary`: the KPIs from the live process data, means printed by the plot
  sandbox, `twin_brief`). A store a release has not yet migrated to twin_0011 (`fm_skills.ready`, asked again each
  minute): the chat keeps the code's buttons, `/api/fm/skill-files` and `/api/fm/tasks` answer 503
  (`api.store.fm_skill_store`), the worker's dispatcher waits. Routes `api/routers/fm_skills.py`
  (`/api/fm/skill-files`: read user, write supervisor; `/options`, `/template`, `/export.zip`, `/{id}`, `/history`,
  `/versions/{n}`, `/export`, `PUT /{id}/draft`, `/publish`, `/restore/{n}`, `/archive`, `/unarchive`, `PATCH` folder,
  `PUT /order`, `/copy`, `POST /import` with the file's text as JSON). The chat (`GET /api/fm/skills`) lists the
  published quick skills with `version` / `editable` (the code's built-ins, read-only, without the store); a skill
  turn records `meta.skill_version`; *Try draft* opens `/furnacemind?try=<id>&v=<n>` (supervisor). SPA
  `lib/fmskills/` (`skills.ts`, `skills.svelte.ts`, `SkillEditor`, `SkillHistory` with a line diff against the
  published version). **Jobs** (page `/furnacemind/tasks`, nav *Scheduled jobs*; the code keeps *task*): up to 5
  library skills in order, each the latest published version or a pinned one (`fm_task.skills` [{slug, version}],
  `revision`), then an instruction that combines their notes (either alone is enough), at IST times on chosen
  weekdays, every 15 min to 1 day (`every_minutes` ∈ `INTERVAL_MINUTES`, slots from IST midnight + `minute`;
  `every_hours` still read; the *After every shift* preset and the handover template at 06:05 / 14:05 / 22:05,
  `SHIFT_END_TIMES`, beside the Shift Reports page's `report.shift`, user decision 15 Dec 2026) or on request only,
  on a reasoning profile (default Medium) with the tools it allows (`services/fm_tools.TOOLS`, 16 tools in groups; equal to `get_openai_tool_schemas()` and `SKILL_TOOLS`,
  tested). Tables `twin.fm_task` / `twin.fm_task_run` (twin_0010, 0011: run status `partial`); `services/fm_tasks.py`
  (schedule math `next_run` / `slots_between` / `describe` / `runs_per_day`, presets, seven templates naming library
  slugs, `save_task` / `delete_task` audited `fm.task.save` / `fm.task.delete`, `dispatch`, `execute_run`); routes
  `api/routers/fm_tasks.py` (`/api/fm/tasks`: read user, write supervisor, change owner or admin; `POST /{id}/runs` =
  Run now, 409 while a run goes); job kind `fm.task` (`worker/kinds/fm_tasks.py`, supervisor, 1800 s, one try). The
  worker's dispatch loop (every 30 s; `BF_WORKER_FM_TASKS=0` turns it off, tests) claims each due slot once
  (`FmTaskRepository.claim`); of the due slots the newest runs when at most min(30 min, interval) late, the older ones
  go into one `skipped` run naming them ("the worker was not running"), a slot whose previous run still goes is
  skipped, and a run without an end after 40 min is closed as failed. A run (`agents/furnacemind/job_graph.py`, a
  LangGraph: prepare → one step per skill → compose → check) is a FurnaceMind conversation of the job's owner titled
  "Job: <name> · <IST time>": `prepare` pins the versions and stores the job's snapshot in the run; each skill step is
  one turn on the shift that closed before the slot (`fm_tasks.closed_shift`, so a 14:05 handover reads shift A) with
  the tools its skill names that the job allows (an analysis also `show_skill_chart`; `skill_turn_tools`); a failed
  step leaves the run `partial` and the next step runs; `compose`
  (an instruction, or several skills) gets the notes and the job's tools, and when it fails the notes are the answer.
  Turns go through `services.furnacemind` with `TurnRequest.allowed_tools` (only those tools are offered; the graph
  refuses another, `graph._execute_tools`), `system_note` (no one answers questions; step i of n; times IST) and
  `answer_without_tools` (a turn that reaches the iteration limit gets one more call without tools,
  `graph.FINAL_ANSWER_REQUEST`). Every model call of a job goes through `agents/llm/resilient.ResilientChat`:
  retryable errors (`agents/llm/errors.is_retryable`: 429, 5xx, timeouts, connection, empty completions) are tried 3
  times with 20 / 60 s pauses, then the first `fallback_models` profile that is not the job's answers once; the run
  and each step record `retries` and `fallback_used`. Settings `config/furnacemind_jobs.yml` (retry, fallback models,
  run budget 1500 s, note length, catch-up). Each run stores its summary (first 600 characters), duration, tool
  calls, figures, datasets, model and steps; the page shows the steps, the answer with its charts and datasets
  (preview CSV only: the worker held the frames) and links to the conversation in FurnaceMind (`/furnacemind?c=<id>`,
  `FurnaceMindChat.start(openId)`). SPA `lib/fmtasks/` (`tasks.ts` pure helpers, `tasks.svelte.ts` page state
  following `job.progress` / `job.done` of `fm.task` and polling every 10 s while a run goes, `TaskEditor` with the
  ordered skills, tool warnings and the model, `RunAnswer` with the steps). The rail marks the most specific item
  (`NavRail`). Tests `tests/test_services_fm_skills.py`, `test_api_fm_skills.py`, `test_services_fm_tasks.py`,
  `test_api_fm_tasks.py`, `test_furnacemind_job_graph.py`, `lib/fmskills/skills.test.ts`, `lib/fmtasks/tasks.test.ts`.
- **No model names** (user decision 15 Dec 2026): the reasoning profiles `Low` / `Medium` / `High` (stored keys) read
  **Fast**, **Medium** and **High reasoning** (`services/model_names.LEVEL_LABELS` = the SPA's `REASONING_LABELS` in
  `lib/furnacemind/furnacemind.ts`, tested). No view carries a model id: the FurnaceMind message (no `model`;
  `meta` without `primary_model` / `actual_model` / `reasoning_effort`, `visible_meta`), the job options (`key`,
  `label`, `recommended`), job, run and step views, the run detail, the optimiser commentary and the shift report's
  narrative (no `narrative_model`); errors pass `model_names.hide`. The rows keep the model for the record (the run's
  snapshot `task.model`). Every `/api` body then passes `api.redaction.ResponseRedaction` (outermost middleware, demo
  mode or not): each configured model id (the profiles', `OPENROUTER_MODEL`, `OPENAI_MODEL`, the memory model; with
  or without provider, tag or date) becomes its profile's label, another configured model `AI model`. Streamlit
  (`/legacy`) is unchanged. Tests `tests/test_services_model_names.py`.
- **AI credits** (user decisions 16 Dec 2026; plan and examples `docs/ai_credits_and_feedback.md`): every AI model
  call and every document or shift-history search is charged in **credits only** (no money anywhere), against a
  monthly budget of **10,000 credits** per account (IST calendar month; `plant` for UAT / production, `demo` whenever
  `BF_DEMO` is on). Ledger **only in Neon**, schema `billing` with its own chain (`alembic -n billing`, URL
  `BF_BILLING_DB_URL`; no fallback to another database, no SQLite): account, rate_card / meter_rate (versioned),
  operation, call, entry (append-only journal of grant / spend / adjust). Rates `config/billing.yml` (per 1,000 tokens
  read / written: Fast 0.01 / 0.06, Medium 0.025 / 0.15, High 0.10 / 0.60, at least 0.02 a call; a search 0.10; a
  Medium question ≈ 1 credit). Metering `agents/llm/meter.py`: `meter.operation(key, feature, ...)` (a context variable;
  a nested one joins the outer, so a job's turns are steps of the run), `record_llm` from `OpenRouterClient` (the
  streamed call asks for usage), `record_search` in the two search tools; a failed call is free. Operations: a
  question or quick skill `chat:<conversation>:<turn>` (`services.furnacemind`), a job run `fmrun:<run>`, a report
  narrative `report:<job>`, a commentary `commentary:<job>`, a feedback check `feedback:<id>:<ts>`. `services/billing.py`:
  modes enforce (default) / shadow (count, never refuse) / off (`BF_BILLING_MODE`); `check` before work starts (work
  that started finishes, so the balance can go slightly below 0); charges wait in memory while Neon does not answer.
  Used up: a question answers 402 (`CreditsUsedUp`, `api.errors`), a job slot is skipped, Run now fails, a report is
  made without its narrative, a commentary is refused. Credits are stored on the message (`credits`, `billing_key`),
  run, step, job (`credits_month`), report (`narrative_credits`) and commentary. Routes `api/routers/credits.py`
  (`/api/credits`, `/summary`, `/operations[/{key}]`, `/rates`; `PUT /budget` admin). Tests `tests/test_billing.py`
  (PostgreSQL), `tests/test_billing_wiring.py`.
- **Feedback and preferences** (16 Dec 2026, twin_0012): under an answer, Useful saves at once and Needs work opens a
  note ("What was wrong or missing?"); the conversation's ratings and notes, and the tools that failed in the previous
  answer, go into its next turn (`services.furnacemind.conversation_notes`). A note is checked by the AI (job
  `fm.feedback_review`, Fast, `worker/kinds/fm_feedback.py`, `fm_preferences.review_feedback`): a general wish becomes
  the author's personal preference (`twin.fm_preference`, audited `fm.preference.*`), anything else stays in the
  conversation (`fm_feedback.review`, a deferred column read only when the store has it; `review_pending` for at most
  `REVIEW_WAIT_S` 5 min). Preferences: personal (at most 20 in force) or plant-wide (30; supervisors and administrators
  write them and make a personal one plant-wide), 300 characters, one block of at most 2,500 characters
  (`fm_preferences.prompt_block`) in every AI output: chat and skills (plant + the person's), job runs (plant + the
  owner's, plus the feedback on the job's previous run, `fm_tasks.previous_feedback`), commentaries (plant + the
  requester's), report narratives (plant only). A job's owner rates the run's answer (`answer_seq`). Routes
  `api/routers/fm_preferences.py` (`/api/fm/preferences`, `/api/fm/feedback`; 503 before twin_0012). SPA: page
  `/ai-control` (Furnace group, every role; tabs Credits / Preferences / Feedback, `lib/aicontrol/`), the credits badge
  in the page header (`shell/CreditsBadge`, read every 2 min), `FeedbackControls` (Edit / Undo of a preference made from
  a note), credits under answers, runs, steps, the narrative and the commentary. Tests `tests/test_fm_preferences.py`,
  `tests/test_furnacemind_context_notes.py`, `lib/aicontrol/aicontrol.test.ts`.
- Retirement of Streamlit pages (SV-6.7): `docs/retirement.md` lists per page the Svelte replacement, parity tests,
  gate, shadow use and sign-off (none retired yet; G2 / G3 pending). Retire with `retirement=Retirement(date,
  routes)` on the `AppPageDescriptor`: the page leaves the navigation, the Welcome tiles, the feedback list and
  `LEGACY_PAGES` (SPA links to it fail the type check); administrators open it at its URL, hidden, with a banner,
  for 30 days (`served_pages`); then nobody, and `tests/test_page_registry.py` fails until it is deleted.
- Live data in the SPA: subscribe through `#lib/live/stream.svelte.ts` (`live.on(type, handler)`, one EventSource
  per tab); follow jobs with `JobTracker` (`#lib/live/jobs.svelte.ts`). A new event type is added to `EventType` and
  the payload models in `services/events.py`, then the OpenAPI client is regenerated (`make client`).
- Dev: `python scripts/dev.py` (SPA 5173 + API 8100 + worker + Streamlit under `/legacy` on 8501; the worker only
  when Redis answers). Lint the new Python with `uvx ruff@0.17.2` (paths in the Makefile). Lock changes with
  `uvx --from "uv==0.7.13" uv lock` (keeps `uv.lock` at revision 2 with pure additions; uv 0.11 rewrites it to
  revision 3 and later 0.7.x releases add marker churn), then `uv sync --frozen`.
- CI (`.github/workflows/`, SV-0.11): **manual runs only** (`workflow_dispatch`; user decision 29 Oct 2026, to save
  GitHub Actions minutes: nothing runs on push, pull request, schedule or tag; run the checks locally and start a
  workflow by hand when needed, `gh workflow run ci.yml --ref <branch>`). `ci.yml` (`static`:
  `make lint-py`, `make lock-check`; `python-tests`: pytest with PostgreSQL, Redis and Caddy,
  `BF_TEST_REQUIRE_SERVICES=1`, `BURDEN_ENGINE_FAST=1`; `frontend`: lint, check, Vitest, `schema.d.ts` against
  `openapi.json`, build, UI audit), `nightly.yml` (full suite), `release.yml` (dispatched on a tag `v*`:
  `frontend-build.tar.gz`, `uv.lock`, `pnpm-lock.yaml`, `SHA256SUMS`). Keep every CI step runnable as a Make target or pnpm script, and run
  it through `bash scripts/ci/step.sh "<title>" <command>` (a failure's last 50 lines become an error annotation,
  readable through the Checks API: `gh api repos/:owner/:repo/check-runs/<id>/annotations`). Servers started by a
  check bind to `127.0.0.1`, not `localhost` (`::1` first on the runners).
- A new Python package needs a linux-aarch64 wheel for the Jetson (`make lock-check`: glibc 2.35, CPython 3.12), or
  an entry in `JETSON_SOURCE_BUILDS` (Makefile) with the reason. Never write `-o /dev/null` for a uv command: uv
  replaces the output file by a rename, which turns `/dev/null` into a regular file when run as root.
  After a lock change re-run the wheel audit (`python scripts/jetson_wheel_audit.py --write` → `docs/jetson_wheel_audit.md`;
  `tests/test_jetson_wheel_audit.py` fails on drift). On the device (SV-6.2): `deploy/jetson/install_python.sh` (uv
  0.7.13, uv-managed CPython 3.12, `/etc/bf-webapp/uv.env`; `--release DIR`: `uv sync --frozen` as DIR's owner, import
  check), then `deploy/jetson/benchmark.sh --open-issue` (→ `docs/jetson_benchmark.md`; targets solve 2.8 s, Jacobian
  6 s, Step 2 90 s, maximum production 300 s, Step 1 600 s).
- Tests: never write stubs into `sys.modules` while a file is collected (they stay for the session and break later
  files); import the module under test with `tests/module_stubs.import_with_stubs`. Tests that need a service use
  the `requires_service` marker (`needs_postgres`, `needs_redis`). `tests/conftest.py` sets placeholder
  `QDRANT_URL` and `OPENROUTER_API_KEY` for the import-time validation of `utils.settings`.
- Optimiser API (SV-3.2): `POST /api/optimiser/runs` (`OptimiserRunParams`: mode, ω mode, `calibration`
  day / live / reference, `yard` live / reference, `settings` / `limits` overrides in API names →
  `services.optimiser.SETTINGS_FIELDS` / `LIMITS_FIELDS`, applied last; BAND-01 stays the register's);
  `GET /runs/{id}/result` = `services.optimiser_results.result_view` (typed plan from `scenarios.plan_tiles`, ore +
  flux plan, today's blend, frontier, value of limits, critical assumptions, network solves);
  `POST|GET /runs/{id}/commentary` = job `optimiser.commentary` (`services.optimiser_commentary`: page 11's
  `build_context` on the stored case, one LLM retry) into `twin.optimiser_commentary` (twin_0007). The case report is
  reproduced through the API in `tests/test_api_optimiser.py`.

## 13. Demo mode (branch `demo`, user decision 16 Nov 2026)

For showing the product to a prospective client: `python scripts/dev.py --demo` (SPA, twin-api, worker; no Streamlit).
Nothing here changes the app outside demo mode.

- **Names:** `BF_DEMO=1` turns on `utils/demo.py` with the rules of `config/demo.yml` (plant, company, site, suppliers,
  mines, deck and bucket names; case-insensitive, word-bounded, case style kept: `LLOYDS CLO` → `SOURCE B CLO`). Ids
  joined by underscores (`lloyds_clo`) are left alone on the wire, because the SPA sends them back on a save; read-only
  views that draw ids as text get them replaced too (`id_paths`: `/api/strata`). Host paths (the Jobs and health disk
  rows) become "the app disk"; a regex rule that starts with "/" says `bounded: false`. Applied (1) to every `/api` response by `api.redaction.ResponseRedaction` (outermost ASGI middleware: JSON,
  problem+json, CSV, text, server-sent events per event), (2) to every message the LLM reads, ids included
  (`agents.llm.llm_client.messages_for_model` in `OpenRouterClient._base_kwargs`; also the FurnaceMind tool results in
  `furnace_tools.execute_openai_tool_call` and the skill question / system prompt in `services.furnacemind.start_skill`),
  so answers, commentaries and narratives cannot repeat a name; the tool schemas' descriptions too
  (`llm_client.tools_for_model`; names and enum values stay, the dispatcher reads them). Stored usernames show as
  `person` (`demo.person`).
- **Labels:** `GET /api/version` carries `product`, `furnace`, `site` (outside demo `utils.demo.PLANT`, product
  V-OptimAIse), `demo`, `demo_notice`; the SPA reads them in `#lib/plant.svelte.ts` before the first page is drawn (root
  `+layout.ts`), so the build holds no plant name. In demo the product is **CoOperate** (user decision 16 Nov 2026:
  wordmark, tab title, drawer; the "by V-OptimAIse" vendor lines stay), the shell shows the notice above every page and
  on the sign-in page, the rail leaves out Models and the Streamlit link, Admin holds every view except Users (`nav.ts`
  `DEMO_ADMIN_HREFS` / `demoRows` / `demoAdminPath`; `/admin/users` redirects to `/admin`), the optimiser hides its
  Streamlit links.
- **Store:** the demo runs on its own twin store, `src/storage/demo/twin_demo.sqlite` (git-ignored), Redis database 1,
  its own outbox, no scheduled jobs (`DEMO_SKIP_SCHEDULES`), and the plant's admin tables on the demo store
  (`BF_PLANT_DB_URL=twin`, since the 25 Nov 2026 change that sends admin writes to the plant database: no demo write
  reaches it; the views answer 503). `scripts/demo_seed.py` (run by `--demo` when the file is
  missing; `--reseed` rebuilds) copies from the normal store, anonymised: optimiser runs of 4 days, twin windows, shift
  reports and records of 10 days, leaving out shifts whose closing twin window did not evaluate (`--keep-failed` keeps
  them), stamped at the head migration; an existing store gets the tables of a later release at every `--demo` start
  (`demo_seed.upgrade`, also `--upgrade`; its records stay: a table whose definition changed is rebuilt with its rows,
  `CARRY` fills a new column from the old ones, e.g. `fm_task.skills` from the retired `skill`). Scheduled FurnaceMind
  jobs run in the demo (the dispatch loop is not a scheduled kind), so a job made before the presentation has answers;
  the skill store is seeded on the demo store at the first read. Times read from a SQLite store get UTC attached (`data/twin/models.py`,
  `_utc_on_sqlite`). Tests `tests/test_utils_demo.py`, `frontend/src/lib/plant.test.ts`, `nav.test.ts` (demo mode).
- Live readings (status, live model, FurnaceMind's data tools) are the plant's own, with names replaced; the numbers are
  real plant figures and prices.

## Environment Variables

```
LLM:        LLM_PROVIDER, OPENAI_API_KEY, OPENAI_MODEL, OPENAI_API_MODE, OPENROUTER_API_KEY
Embeddings: LOCAL_EMBEDDING_*, CLOUD_EMBEDDING_*
Qdrant:     QDRANT_ENDPOINT or QDRANT_URL, QDRANT_API_KEY
            SHIFT_QDRANT_COLLECTION, KNOWLEDGE_QDRANT_COLLECTION
Database:   DATABASE_URL (PostgreSQL/Neon)
Tickets:    TICKETS_DB_URL (SQLite default; set for PostgreSQL override)
InfluxDB:   INFLUX_ONLINE_TOKEN, INFLUX_OFFLINE_TOKEN
twin-api:   BF_API_JWT_SECRET (required in prod), BF_API_COOKIE_SECURE, BF_API_TRUSTED_PROXIES, BF_API_STATIC_DIR,
            BF_API_ENVIRONMENT, BF_API_SESSION_HOURS, BF_API_LOGIN_MAX_FAILURES, BF_API_LOGIN_WINDOW_S,
            BF_API_STREAM_HEARTBEAT_S, BF_API_FM_WARM_UP (0: no FurnaceMind agent-stack import at start; tests: 0)
Worker:     BF_REDIS_URL (API and worker), BF_WORKER_POOL, BF_WORKER_MAX_JOBS, BF_WORKER_JOB_TIMEOUT,
            BF_WORKER_SKIP_SCHEDULES (kinds or prefixes left unscheduled; tests: forecast.,twin.,optimiser.,calibration.,learn.,report.),
            BF_WORKER_CATCH_UP (0 = no catch-up of missed slots at start; tests: 0),
            BF_WORKER_LIVE_STATUS (0 = no live furnace-status snapshots from the heartbeat; tests: 0),
            BF_WORKER_FM_TASKS (0 = no dispatch of scheduled FurnaceMind tasks; tests: 0),
            BF_STRATA_SOLVERS (network-solver processes per STRATA-ω run; default min(8, cpus); 0 or 1 = serial; tests: 0)
Optimiser:  BF_RECENT_CONTROLS (0 = no InfluxDB read of the recent controls, the 14-day median; tests: 0),
            BF_LIVE_PCI (0 = no live PCI default on page 11; tests: 0)
Twin store: BF_TWIN_DB_URL (default DATABASE_URL; `off` disables), BF_TEST_DATABASE_URL (tests; else a local cluster)
Plant admin: BF_PLANT_DB_URL (admin users / hoppers / burden; default DATABASE_URL; `twin` = the twin store's database;
            tests: twin, since data.db loads .env)
Demo:       BF_DEMO (1: names replaced, demo notice; set by `scripts/dev.py --demo`, section 13)
Credits:    BF_BILLING_DB_URL (the Neon ledger, schema billing; unset or `off`: credits not counted),
            BF_BILLING_ACCOUNT (default the config's `plant`; demo mode always `demo`),
            BF_BILLING_MODE (enforce / shadow / off; default config/billing.yml)
```
