# Burden & Fuel Optimiser (page 11)

Epic #260 · milestone #M4 · issues #250–#259

The Blend Mix Optimiser picks the cheapest ore + flux blend for a fixed production; fuel (about half the cost of a
tonne) stays out of the choice. This page optimises **ore + flux + fuel** per tonne of hot metal, and the **production
level** the day's limits allow. Coke is not a hand coefficient: for every candidate blend it is the coke the two-zone
(Rist) heat and mass balance needs for the target HMT and Si, calibrated on recent stable shifts (the Coke Energy
model, page 10, unchanged). PCI and nut coke are fixed inputs.

## What the operator gets

**First, the model check** (top of the page, before any plan): is the energy model right on today's furnace? For the
latest scored shift it shows the coke the blast actually burnt next to what the energy balance (the optimiser's model)
and the oxygen balance predict for that shift's HMT, Si, blast and burden, both out of sample (calibrated only on the
14 days before the shift). Below that, the model's record over the last 7 / 14 / 30 days on stable shifts and a trend
of burnt coke against both predictions per shift. *On track* when the energy model's bias is within ±8 kg/tHM and its
typical error within ±12 (about 1.5 × the validated ±7.7, register DATA-06); otherwise *Check before trusting the
plan*, with the reason. A warning appears when the latest scored shift is more than 2 days old. Thresholds and the
default period are in `burden_optimiser.yml → model_check`. The numbers are the Coke Energy pipeline's shift table
(`PipelineResult.shifts`: `K_burnt`, `K_energy`, `K_obal`), the same result the optimiser calibrates on; the page
does no physics of its own here (`utils/burden_engine/model_check.py`).

The model check has a second tab, **Burnt against charged coke** (`utils/coke_energy/transit.py`): Lin's concordance
(CCC) and Bland–Altman per averaging window, the part of the spread that does not average out, and the lag
correlation. On 610 shifts: CCC 0.86 per shift, 0.88 per day, 0.93 per week, no level or scale gap, burnt follows
charged. Method, results and limits: `docs/burnt_vs_charged_coke.md`.

**Then the plan:**

| Mode | Question | Engine call | Typical time |
|---|---|---|---|
| Step 1 · Cheapest production level | Under today's limits (blast, O₂, pressures, HBT, charging, yard, slag), what output is cheapest per tHM, how far can output go, and what does each extra tonne cost? | `min_total_cost` (+ frontier) | ~50 s Fixed-ω; ~20 min STRATA-ω |
| Step 2 · Fixed production | For a target t/d, which blend minimises ore + flux + fuel, and how does it differ from the ore + flux answer? What is relaxing each limit worth? | `min_cost(fuel=True)` and `min_cost(fuel=False)` | ~1 s Fixed-ω; ~1 min STRATA-ω |
| Maximum production | The ceiling for the day, the blend and controls that reach it, and what binds | `max_production` | ~10 s Fixed-ω; ~4 min STRATA-ω |

The STRATA-ω times are those of the reference hosts in `docs/jetson_benchmark.md` (the page shows the
expected time next to *Optimise* and a progress bar). The same engine runs three other ways: the worker's scheduled
jobs `optimiser.step2` (06:15 / 14:15 / 22:15 IST, STRATA-ω and Fixed-ω side by side) and `optimiser.step1`
(06:30 / 14:30 / 22:30), the API (`POST /api/optimiser/runs`, `GET /api/optimiser/runs/{id}/result`) and the SPA page
`/optimiser` (*Blend Simulator*), whose empty fields take this page's defaults (CLAUDE.md section 12).

**Step 2 against today's blend.** With the live yard, Step 2 also prices the ferrous blend actually charged in the
last 24 h (`charge_data`, `load_charged_blend`) at the same production, HMT / Si target and controls
(`run_today`: shares pinned, flux chosen to the same basicity band, slag-quality, charging and stock limits lifted
because that blend did run). The plan opens with one line an operator can act on: what to charge, the cost, and how
much less (or more) it costs than today's blend in Rs/tHM and Rs lakh/day. The KPIs, blend, flux, cost and slag
tables show *Today* next to *Plan*. On the Neon export of 19 Oct 2026 (shipped calibration): today's blend (sinter
60.8 / Lloyds CLO 14.1 / Geomin 9.7 / NMDC ROM 5.3 / pellet 10.1 %) costs Rs 30,357/tHM at 2,270 t/d; the plan
(sinter 58 / Lloyds CLO 19 / Geomin 13 / pellet 10 %, limestone 8 kg) Rs 30,144, Rs 214/tHM (Rs 4.9 lakh/day) less
for 1.6 kg/tHM more coke. Raw-material chemistry is each material's latest valid lab sample
(`burden_optimiser.yml → yard.chemistry_mode: latest`, 10 Nov 2026), never a window average; charged materials
without any lab chemistry are listed and left out.

**Layout (as page 9).** Each plan opens with its title and a feasibility badge, an overview strip (ore + flux + fuel,
production, burden Fe, saving against today's blend in Rs lakh/day or the change of production against today), then
four bordered panels in process order: 💰 Cost (ore, flux, fuel, total), 🔥 Fuel rates (coke dry, nut coke dry, PCI,
fuel rate; as charged in the caption),
🌋 Slag (rate, t/d, Al₂O₃, MgO; CaO/SiO₂, T-basicity and IB4 against the plant's own p5–p95 bands, MgO/Al₂O₃) and
🚚 Charging (coke, nut coke and PCI t/d, charges/h, hot metal per charge, flux rate). With today's blend the panels
show the change from it. The 🧱 Blend tab is the comparison table beside a donut of the ferrous charge (Plan / Today,
one colour per material). The plant bands are shared with page 9 (`utils/slag_bands.py`).

**Today beside the plan (SPA, user decision 9 Dec 2026).** Every slag tile of the Svelte page gives four things: the
constraint when the run has one (*Constrained ≤ 20.0 %*), the plant's p5–p95 band (*Plant 16.38–20.57*), the
in-band chip with the gauge, and at the right of the band today's measured value (*Today 20.23 %*, a hollow marker
on the gauge as well): Al₂O₃, MgO, B2, T-basicity, IB4 and MgO/Al₂O₃. Today is the mean of the slag analyses of the
24 h ending at the newest complete sample (`offline_feed.hot_metal_slag_analysis`; the ratios as means of the
per-sample ratios, the basis of the bands). Al₂O₃, MgO and MgO/Al₂O₃ have plant bands of their own on the same basis
(`slag_bands.PLANT_SLAG_CHEMISTRY_BANDS`: 16.38–20.57 %, 6.91–8.69 %, 0.365–0.485; first 6,515 valid hours of the
hourly dataset, 1 Apr 2025 – 11 Aug 2026; page 9 does not read them). The slag rate keeps its change against today's
blend (model) in Step 2. The Charges tile shows today's rate from the charge record (charges of the last 24 h ÷ 24),
and the run form's ceiling caption gives today's rate, the non-coke burden per charge and the t/h at the ceiling.
Source: `services/plant_today.py`, `GET /api/optimiser/today` (read from Neon at most once per 5 min; each part
fails on its own with a message).

**Furnace commentary.** Below the plan, *Generate commentary* sends the model the optimiser notes
(`src/assets/burden_engine/optimiser_notes.md`: how every number is made, validated and where it is weak), the fact
register as a table, and the run (set-up, model check, burnt against charged coke, the plan in the panel grouping,
today's blend and the ore + flux answer side by side, binding limits and shadow prices, value of limits, frontier,
yard). Context assembly is pure (`utils/burden_engine/commentary.py`, no LLM inside, unit-tested); the call uses the
app's LLM client (`ui/burden_optimiser/commentary.py`). The full context is shown and can be downloaded.

Every plan shows: blend (wet % of ferrous, kg/tHM, t/d), fuel & cost split, slag (rate, CaO/SiO₂, Al₂O₃, MgO,
MgO/Al₂O₃ against the limits), process (fuel rate, ηCO, top gas, blast, O₂, enrichment tag, RAFT, pressure needed,
charging), binding limits with their shadow prices, value in use per tonne of Fe, and the facts it rests on.

## How it works

```
 yard (BMO provider + saved inputs) ──► data.burden_engine.inputs ──► engine inputs
 Coke Energy pipeline (page 10 cache) ─► data.burden_engine.calibration ─► calibration + operating regime
 facts_register.json ──────────────────► utils.burden_engine.facts ──► rules, bands, default limits
                                                  │
                         utils.burden_engine.engine.Engine  (sequential LP, HiGHS)
                         coke, blast, O₂, slag, top gas = two-zone balance (utils.coke_energy.rist)
                                                  │
                         utils.burden_engine.scenarios ──► ui.burden_optimiser ──► page 11
```

* **Sequential LP.** Coke, blast and O₂ per tonne, slag oxides, top-gas temperature and the Fe balance are
  linearised around the current blend; HiGHS solves the LP with the page-9 rows (slag rate, basicity, Al₂O₃, MgO,
  MgO/Al₂O₃, shares, charging) plus the process rows; the balance is re-solved at the new blend; 2–5 LPs.
  Physics rows are elastic, so an infeasible day reports which limit blocks it.
* **Blast limit.** (Pb² − Pt²) = K·V^1.8 (bar absolute). Burden resistance K moves with pellet share, Gomti share,
  Lloyds oversize, O₂ and coke rate (register FLOW-02..07), relative to the calibration window's own operating point.
* **Calibration** (`live_calibration`): the stable shifts of the 14 days before today, from the same pipeline result
  as the Coke Energy page — shaft efficiency, lower / upper-zone losses (GJ/h), r_H, fuel and hot-metal analyses,
  dust, packed-bed anchor. Fewer than 10 stable shifts → the shipped Jul–Oct 2026 calibration, and the page says so.
* **Operating regime**: 14-day medians of HBT, blast, O₂, pressures, ΔP, HMT, Si, production, ηCO, top gas.
  They appear as "today" next to each limit and are the last level of the recent controls.
* **Recent controls held (user decision 1 Dec 2026; SPA, API and worker).** Hot-blast temperature, O₂ per air, top
  pressure, PCI and steam are held in every mode at the median of the 10-min means of the last 1 h when the furnace
  ran (hot blast ≥ 60,000 Nm³/h) in every bin, every value lies in its band and the span is steady; else the last 3 h
  on the same test; else the running in-band bins of the last 8 h; else the 14-day median
  (`services/recent_controls.py`, `burden_optimiser.yml → recent_controls`). A value set in the run form replaces the
  held one. Step 1 and maximum production evaluate the frontier and the ceiling at these controls (no push to HBT max,
  no oxygen search); a fixed production is held to the blast limits (blast pressure ≤ min(hot-blast pressure max, top
  pressure + pressure-drop max), hot blast, oxygen flow) and an infeasible target reports the production the limits
  allow at the same controls. The result lists every held control with its source and the highest value it could be
  pushed to, with every other input as planned, and the limit that sets it (`Engine.pushable`). Steam enters the
  balance and RAFT as blast moisture. `controls: "limits"` reproduces the case report's search.
* **Oxygen is one setting; the charges are a result (user decision 8 Dec 2026; held controls).** O₂ per air,
  enrichment and oxygen flow are the same quantity (flow = O₂ per air × air), so the run form has one oxygen entry,
  *Oxygen per air, max* (`OptimiserLimits.o2_per_air_max`). Empty: the recent O₂ per air is held. Entered: the most
  the plant may use; a fixed production starts at the recent value and raises O₂ per air only when a blast row binds
  or breaks (`Engine.oxygen_range`, `scenarios.fixed_oxygen`), Step 1 and maximum production search up to it. With
  held controls the LP has no oxygen-flow row and no charging row: production is limited by the oxygen, the blast
  (hot-blast pressure, pressure drop, hot blast), RAFT and the slag limits, and the charges per hour are reported
  (non-coke t/h ÷ `charge_t`). Basis: `claude/oxygen_led_fixed_production_2026-12-08.md` (the 6.5 charges/h row bound
  before the oxygen and blast rows from about 2,300 t/d; the plant ran above 6.5 charges/h in 30 % of 8-h windows).
* **Charges ceiling (user decision 9 Dec 2026; held controls).** Every held-controls run has a ceiling on the
  charges per hour above the normal rate, `burden_optimiser.yml → charging.ceiling_per_h` = 7.2 (Jun–Dec 2026: median
  6.25, 99th percentile 7.0 charges/h per hour), so the oxygen still limits the production and the ceiling binds only
  now and then; then the charging row returns at the ceiling (a fixed production takes a richer blend, Step 1 and
  maximum production stop at it). Administrators may replace it for one run under the run form's advanced settings
  (*Charges per hour, ceiling*, `OptimiserLimits.charges_ceiling_per_h`); a read-only caption under it gives the
  non-coke burden per charge (26.46 t) and the t/h at the ceiling (7.2 × 26.46 = 190.5 t/h).
* **Fact register** (`src/config/facts_register.json`, v1.10, every fact on the dry fuel basis): every coefficient outside the balance, the plausibility
  bands and the default limits. Retired facts (COKE-17 webapp hand coefficients, DATA-10 regressed RAFT) are
  refused in code.
* **Bands.** Fuel rate (coke dry + nut coke dry + PCI, all dry: the basis of the plant's fuel-rate tag) above
  600 kg/tHM is a limit row; below 520 the result is marked infeasible and not reported (a row there would make the
  optimiser burn coke). HMT outside 1,440–1,520 °C and Si outside 0.20–0.80 % are refused.
* **RAFT** is the plant workbook (`utils.energy_balance.raft`) at the input blast moisture (not measured at BF-02;
  default = the day's Open-Meteo estimate, DATA-11).

## STRATA-ω shaft efficiency (#262, closes the certainty menu of #259) — STRATA 1.5

**STRATA** (Stratified Transport & Reduction Analytics) is the name of the BF-02 gas-flow / shaft-efficiency model,
formerly OMEGA. Modules: **STRATA-Flow** (layered packed-bed gas-flow model of BF-02, ring description of the thermal
reserve zone; vendored in `src/utils/strata_flow/`), **STRATA-ω** (blend- and operation-dependent shaft efficiency,
this section) and **STRATA-Learn** (continuous learning, shadow mode). The page switch offers **Fixed-ω (Rist
baseline)** — omega held at the calibration, ASM-01; the default on the page, the SPA and the API since 11 Nov 2026
(user decision), with Step 2 at the configured 2,270 t/d rather than the twin's or the regime's production — and
**STRATA-ω** (ASM-18; `Settings.omega_mode="blend"` in code).

```
 omega(plan) = omega_cal                                   14-day calibration (the anchor, ASM-01)
             + [w(blend, op_cal) - w(cal)]                 network blend term (GAS-13)
             + sum_c (lam_g - 1) g_c (s_c - s_c,cal)       plant-data scale per group: pellet 1.40, lump ore 0.91 (GAS-14)
             + 0 x [w(blend, op_cal, P) - w(blend, op_cal)]           production / TRZ residence: no channel (GAS-16 retired)
             + lam_rest [w(blend, op) - w(blend, op_cal, P)]          coke layers, fuels, O2, blast, 0.80 +/- 0.28
             + 0 x (moisture - moisture_cal)               no moisture term: the day's moisture is in the balance (GAS-19 retired)
             + 0.0010 (nut - nut_cal)                      nut coke in the ore layer, +/- 0.0003 (GAS-23)
```

### No surrogate: the network is solved in the optimiser

* **w** is STRATA-Flow reduced to its thermal reserve zone: six rings, each a counter-current exchanger between the
  gas (capacity R·f_i) and the ore's wüstite oxygen (o_i); NTU = κ·k·t_TRZ·C_s/C_min with k the Fe-weighted reduction
  rate and t_TRZ the residence time. f, o, t come from **network solves** (`utils/burden_engine/strata_network.py`,
  about 1.1 s each): one at the calibration plus 16 for the network Jacobian (cached in `src/storage/strata_flow/`
  per calibration and catalogue; about 20 s the first time), **one per SLP iteration** at the iterate's blend, and
  **three per reported plan** (blend; blend + production; full operation at the plan's coke rate). Between solves —
  the finite differences of one SLP iteration and the coke fixed point of the balance — the network Jacobian moves
  the ring quantities from the nearest solve. At convergence the SLP solves the plan's three states and takes one more
  LP step on them, so the reported plan meets its limits on the network itself. Every result reports the solves made
  and its distance from the nearest solve (0 = solved at the plan). A fixed-production plan takes 10–15 s and about 8
  solves. The production searches (Step 1, maximum production, frontier) reuse a solve within 1 scaled unit (1 pt of a
  share, 5 kg/tHM coke, 1 t/h) and re-solve the plan they return exactly (`Engine.network_tolerance`,
  `Engine.refine`). Independent solves and search items (oxygen and frontier levels, grid points, relaxed limits) run
  on solver processes (SV-1.8, README "STRATA-Flow throughput"); each item starts from the solves present before the
  items, so the plans do not depend on the number of processes. Reference case (16 Oct 2026 yard with the Lloyds fines
  oversize, both oversize options searched; development host, 2 vCPU, serial / 2 solver processes): Step 2 with the
  value of limits 73 solves, 72 / 48 s; maximum production 347 solves, 393 / 246 s; Step 1 with the 9-level oxygen
  search 1,260 solves, 19.3 min on 2 processes (solving occupied 53 % of the two processes; the steps that ran one
  after the other, among them the golden section over oxygen, took the rest). Step 1 search order since #288: at each
  oxygen level a golden section on production (`Engine._cheapest_at_level`); over oxygen, the best of the 9 grid
  levels is refined between its neighbours by bracket rounds (`bracket_rounds`: 4 evenly spaced levels per round, the
  bracket narrowed to the neighbours of the cheapest evaluated level, until it is 10⁻⁴ O₂/air wide; 4–5 rounds where
  the golden section took 10 levels one after the other), and the two oversize options are searched side by side:
  their grid levels, each bracket round and their frontier levels each go to the solver processes as one
  `Engine.run_items` call. Reference case on the Windows laptop (4 cores / 8 threads, 4 solver processes, other test
  runs holding the CPU at 100 %, 6.0 s per solve against 1.1 s on the development host): 1,296 solves, 53.3 min,
  solving occupied 61 % of the four processes. Two safeguards keep the
  searches from declaring a feasible point infeasible: when the first STRATA-ω linearisation has no feasible LP the
  plan is re-started from the Fixed-ω optimum of the same case (`Engine.slp`; e.g. sinter ≥ 65 %), and a point that
  stops with a small limit breach on coarse solves (total < 0.1, e.g. basicity 0.009 below its floor), and any
  failure at the low end of a production search, is re-solved exactly before it counts as infeasible
  (`Engine._try_search`). Without the second, Step 1 returned no plan on the
  PCI 150, PCI 220, nut coke 50 and dry / wet season days, and maximum production stopped early on PCI 150 and
  HMT 1,490 °C (PCI 150: 2,254 t/d instead of 2,413). The exact re-solves lengthen a difficult search (PCI 150:
  maximum production about 15 min on two cores).
* STRATA 1.2 used a quadratic surrogate of the network (520-state design); it stays in the asset for diagnostics only
  (`OmegaModel.load(backend="surrogate")`). The network extrapolates by its physics where the surrogate's design
  space ended.
* κ is re-fitted at start-up so that w(calibration state) equals the calibrated omega. The network context (charging
  matrix, top-gas η_CO, H₂, temperature, HBT) is the calibration window's: the asset's for the shipped calibration;
  a live calibration passes its own top gas and HBT (`cal["strata_flow"]`).

### Reducibility and RDI from the laboratory (GAS-21, DATA-13)

* RI (IS 8167:1989) and RDI (ISO 4696-1) from the Evonith laboratory report (48 tests, 2015–2026), **values as given**:
  the test of the same source nearest the model period; the tested sample's Fe, SiO₂ and Al₂O₃ are within normal
  supply variation of the period ore, and the composition adjustment by the report's own slopes is below 0.4 pt RI
  and 0.9 pt RDI. Sinter is not from the report: its RI and RDI are the latest raw-material strength test (calibration
  `sinter_strength`; shipped calibration 4 Oct 2026: RI 66.0, RDI 30.06). RI: pellet 82.4, Lloyds CLO 84.5, Lloyds fines oversize 83.9, Geomin
  79.2, NMDC ROM 60.6, Donimalai 78.4, Gomti 65 (no test). RDI: pellet 14.5, Lloyds CLO 22.1, oversize 22.6, Geomin 6.8,
  NMDC ROM 27.8, Donimalai 18.8 %.
* The ore and pellet RDIs act in STRATA-Flow as sinter RDI already did: a share of the RDI appears as fines in the ore
  layer of the shaft (bed resistance, gas distribution). Out of sample the change is neutral (coke skill 0.128 with,
  0.129 without).
* **Link from RI to rate, calibrated on the plant data:** k_m = [ln(1−RI_m)/ln(1−RI_sinter)]^β · (11.25/d_m)^n. With the
  first-order link (β = 1, n = 1.5) the laboratory spread (NMDC ROM 61 to Lloyds CLO 84) gives out-of-sample coke
  skill 0.037; the skill rises as β falls and is highest at **β = 0, n = 1.0** (0.128): the measured RI differences
  show no effect on the plant's omega, the particle size does (`s13/ri_link_scan.py`; user decision 23 Oct 2026).
  Likely causes: the 180-min test at 900 °C on 10–12.5 mm pieces saturates for these ores while 15–25 mm lumps in
  the shaft are limited by gas diffusion; supply variation (Lloyds 51–84 % since 2022); the sinter routine RI may be on
  another basis (a sinter test in the same laboratory settles it). The critical assumptions of every plan show
  β 0 → 0.25 and n 1.0 → 1.5.

### Two oversize materials (GAS-24)

* **ore_6 LLOYDS FINES OVER SIZE** — Lloyds CLO chemistry, 8–16 mm (−6 mm 3.9 % against 1.0 % for Lloyds CLO). Its
  reduction rate is taken at the Lloyds CLO size (no credit for its smaller size); with the credit the model rated it
  better than sinter, against the plant data (out-of-sample coke skill 0.116 with the credit, 0.128 without; split
  Dec–May → Jun–Oct 0.024 / 0.061). STRATA-Flow packing keeps its sieve size.
* **ore_11 DONIMALAI OVER SIZE RTRN** — Donimalai chemistry (Fe 59.3, SiO₂ 10.5 %); now modelled as Donimalai (STRATA
  1.2 counted it as Lloyds oversize).

### Data scales, moisture, PCI and nut coke

* **What the scales are.** λ multiplies the network's own Δω for one channel: Δω_channel = λ × Δω_physics. λ = 1 takes
  the physics as it is; λ > 1 means the plant responds more than the physics, λ < 1 less. Channels: pellet (the blend
  term of pellet replacing sinter), lump ore (Lloyds CLO, Geomin, NMDC ROM, Donimalai, Gomti, oversize), production
  (TRZ residence at the plan's production; scale fixed at 0 since STRATA 1.4) and other operation (coke layers, fuels,
  oxygen, blast). AR(1) Bayesian posterior of the daily change of omega against its 14-day anchor on exact network
  channels (191 days, 15 Dec 2025 – 7 Oct 2026, Open-Meteo daily moisture), priors N(1, 0.5²): pellet 1.40 ± 0.45,
  lump 0.91 ± 0.46, other 0.87 ± 0.28 (dry fuel basis, refit of 29 Nov 2026; 1.42 / 0.92 / 0.80 on the evidence before the
  restatement, all changes below 0.25 se). STRATA 1.3 had a
  production channel (0.59 ± 0.30); it was removed after the strict 2023–24 test (below). Stored as (x_blend = 1, b_c = (λ_g − 1) g_c) so
  `PlanOmega` reads them as in v1.0.
* **Blast moisture** (DATA-11, STRATA 1.5): the day's Open-Meteo relative humidity at Wardha mapped to 7–21 g/Nm³.
  It is the better input: top-gas H₂ follows it day by day with the physically expected slope (+0.041 ± 0.003 pt H₂
  per g/Nm³ in 2026, +0.038 ± 0.003 in 2023–24; the RH-scaled record gave +0.020 ± 0.011; DATA-16). With it in the
  pipeline the energy model tracks burnt coke more closely (SD per shift 7.82 → 7.31 kg/tHM) and the Fixed-ω error
  falls (RMSE 6.94 → 6.39). With the moisture in the balance a moisture term on ω is zero (0.0000 ± 0.0009 per
  g/Nm³) and lowers out-of-sample skill, so STRATA 1.5 has none (GAS-19 retired). Moisture acts on coke through the
  balance (+0.8 kg/tHM per g/Nm³). Study: project document `claude/moisture_open_meteo_study.md`.
* **PCI and nut coke** vary shift to shift. Both enter (1) the two-zone balance of every shift and plan (carbon,
  energy, H₂), (2) the network's other-operation channel (nut coke −0.0002 ω per kg as coke-layer mass, PCI about 0)
  and, for nut coke, (3) a data term +0.0008 ± 0.0004 ω per kg of dry nut coke (GAS-23: nut coke mixed in the ore layer raises the
  shaft efficiency; out-of-sample coke skill 0.119 with it, 0.108 without). A PCI data term is not used. The page defaults PCI to the live tag's 1-h mean (else the regime window's median) and nut coke to 70 kg/tHM
  (user decision 7 Nov 2026); an override replaces either. The PCI and nut-coke inputs (config, page, API, the live
  tag, the regime median, the calibration) are the plant's rates, dry; `scenarios.pci_as_injected` and
  `scenarios.nut_as_charged` convert them once to the engine's `Settings.pci_plant` (as injected) and
  `Settings.nut_plant` (as charged) at the moistures of the calibration (70 dry nut coke is about 74 as charged; the
  coal carries about 1.5 %). Fuel figures are reported on the plant's basis (coke dry + nut coke dry + PCI = fuel
  rate, BAND-01), the as-charged / as-injected figures beside them (`scenarios.fuel_split`); costs and charging
  tonnes stay on the as-charged tonnes.
* **Uncertainty and certainty** (`omega_model.OmegaModel`): σ(omega) from the posterior of the blend scales, the
  other-operation scale and the nut-coke coefficient, converted with the loop-inclusive dK/dω.
  Tiers (GAS-18): **High** σ ≤ 2 kg/tHM and inside the 1st–99th percentile of what BF-02 ran; **Medium** σ ≤ 5 and
  within 5 pt / 3 t/h; **Low** otherwise; **Investigate** pellet > 25 % of ferrous or σ > 8 kg/tHM.
* **Optimiser options.** Certainty filter (`Settings.certainty` = low (all but Investigate, page default) / medium /
  high); risk aversion (`Settings.risk_k`); auto mode (candidates A, B with `certainty="low"`, C High only, T today;
  the rule never picks an Investigate plan; a language model reviews the pick).

### Prices and slag credit (DATA-14, ASM-20)

* Yard prices (plant, 23 Oct 2026), Rs/t: NMDC ROM 10,323, Lloyds CLO 8,877, NMDC Donimalai 6,141, Geomin 4,204,
  sinter 8,784, Lloyds pellet 10,515; limestone 2,369, dolomite 1,196, quartzite 1,792. Materials without a given
  price keep the operator's saved value. Fuels from the BF-2 October-26 cost sheet (FTD Costing 22 Oct 2026): coke
  31,960, nut coke 26,292, PCI 21,168. Live yard: `bmo_operator_inputs.yml`; reference yard: `burden_optimiser.yml →
  prices`.
* Slag credit: objective = ore + flux + coke − slag sold × slag price; the reported total is net of the credit
  (`cost["gross"]` before it). Granulated slag sale price 457.85 Rs/t (plant, 23 Oct 2026; config
  `prices.slag_price_rs_per_t`; the operator's saved value takes precedence). Between two blends of nearly equal cost
  the one with more saleable slag is preferred; with the slag cap binding (340 kg/tHM in the reference case) the credit
  does not move the plan. Reference plan at 2,270 t/d (16 Oct yard, plant prices, credit ₹156/tHM; Open-Meteo basis:
  calibration at 18.45 g/Nm³, plan day 15 Oct 2026 at 15.2 g/Nm³): Fixed-ω ₹29,828/tHM (sinter 58.0 / Lloyds CLO 18.5 /
  Geomin 13.5 / pellet 10.0 %, limestone 13.6 kg, coke 303.2); STRATA-ω ₹29,860 ± 12/tHM (sinter 61.5 / Lloyds CLO 16.0 /
  Geomin 12.5 / pellet 10.0 %, no flux, coke 302.0 ± 0.4, High). At the UAT prices: ₹30,054 and ₹30,095 (case report
  basis, 15 g/Nm³: ₹30,139). Those are the figures of 25 Oct 2026 (earlier fuel basis, the calibration's own slag
  rule). On the present basis (29 Nov 2026: shipped calibration on the dry fuel basis, 17.8 g/Nm³; page 9's slag
  basis; PCI 190 and nut coke 70 kg/tHM dry): Fixed-ω ₹29,757/tHM (sinter 62.5 / Geomin 17.1 / NMDC ROM 10.4 / pellet
  10.0 %, quartz 0.3 kg, coke 288.4 dry); STRATA-ω ₹29,734 ± 11/tHM (sinter 62.6 / Geomin 14.2 / Lloyds CLO 13.2 /
  pellet 10.0 %, quartz 3.7 kg, coke 287.7 ± 0.4 dry, High). The sweep table further below is on the earlier basis;
  on the present one STRATA-ω coke falls 1.2 kg/tHM per 2.5 pt of pellet and its cost is flat within ₹35/tHM from 0
  to 12.5 % pellet (`src/assets/burden_engine/optimiser_notes.md`, section 7).

### Out-of-sample test (GAS-20, VAL-01..12)

Day minus its 14-day anchor; channels from network runs of each day; parameters from earlier days only (monthly
refit); 175 days, 1 Jan – 7 Oct 2026; skill = 1 − MSE/MSE(Fixed-ω) on the same moisture basis. Each moisture basis
moves the Fixed-ω baseline itself (RMSE 8.11 on the stepped psychrometric series, 6.94 on the RH-scaled record, 6.39
on the Open-Meteo daily RH), so skills are compared within a basis and RMSEs across bases.

| Test (burnt coke unless stated) | STRATA 1.3 (RH-scaled) | STRATA 1.4 (RH-scaled) | STRATA 1.5 (Open-Meteo) |
|---|---:|---:|---:|
| Fixed-ω RMSE, kg/tHM | 6.94 | 6.94 | 6.39 |
| Expanding, omega, day | +0.160 | +0.155 | +0.144 |
| Expanding, day (RMSE) | +0.128 (6.48) | +0.139 (6.44) | +0.120 (5.99) |
| Expanding, 7-day | +0.219 | +0.221 | +0.221 |
| Train Dec–May, test Jun–Oct, day | +0.061 | +0.147 | +0.095 |
| Train Jun–Oct, test Jan–May, day | +0.134 | +0.114 | +0.111 |

On the dry fuel basis (evidence restated on 29 Nov 2026, same protocol and days): Fixed-ω RMSE 6.49, STRATA 1.5 6.09 kg/tHM;
skill omega +0.127, coke +0.119 (day) and +0.217 (7-day); time splits +0.101 and +0.117. The moisture term and the production
channel lower the skill on this basis as well (0.085 and 0.095).

By blend family (VAL facts, STRATA 1.5): Supported — no pellet with oversize; no pellet with ROM; pellet with CLO;
pellet with ROM; all days; ROM ≥ 10 %; pellet ≥ 12 %. Neutral — no pellet, sinter + CLO (bias +0.8 kg/tHM). Modelled only
(< 10 days) — Gomti (bias +2.5 ± 2.5), ROM + oversize, pellet + oversize (+3.9 ± 1.9, June 2026,
the first month of pellet), pellet + ROM + oversize (+0.5 ± 2.4). No family is Disputed. Per-ore credit
test (slope of the error on the share change, per +10 wet pt, HAC): all |t| < 1.5 for STRATA 1.5, joint p
0.45; Fixed-ω joint p 0.72 on the same basis (0.044 on the RH-scaled record; GAS-26).

### Strict out-of-sample test on 2023–24 data (GAS-25, DATA-15)

STRATA 1.5 (Open-Meteo daily ambient moisture + measured steam, 411 days, parameters frozen at the 2026 fit): day
RMSE of burnt coke Fixed-ω 8.23, STRATA 1.5 8.00 (skill +0.055, 7-day +0.061, ω +0.081; paired ΔMSE −3.7 ± 2.0,
t −1.9); pellet era 7.88 / 7.69, lump era 8.50 / 8.24. Against the smoothed day-of-year moisture below, Fixed-ω is 0.28 and STRATA 0.60 kg/tHM
worse: in 2023–24, with steam injection, the burnt coke did not follow the day-to-day ambient
moisture (−0.10 ± 0.16 kg/tHM per g/Nm³ within months, against +0.41 in the balance). Re-estimated on 2023–24 alone the
scales are pellet 1.59 ± 0.39, lump 1.11 ± 0.50, other 1.10 ± 0.39: within 1 SD of the 2026 fit. Credit test: CLO
+8.2 ± 3.1, NMDC +12.1 ± 3.9 kg/tHM per 10 pt (Fixed-ω +8.4 / +13.2). Scripts `y24/eval_strict15.py`.

STRATA 1.2–1.4 (RH-scaled day-of-year ambient + steam): 413 stable days, 5 Mar 2023 – 11 Jul 2024, not used in any fit; every parameter frozen at the 2026 fit; ω anchor and
zone losses from the 14 previous days; network solved per day; blast moisture = RH-scaled ambient + steam injection
(0–2.9 t/h in 2023–24). Day RMSE of burnt coke, kg/tHM:

| Days | n | Fixed-ω | STRATA 1.2 | STRATA 1.3 | STRATA 1.4 |
|---|---:|---:|---:|---:|---:|
| All days | 413 | 7.95 | 7.48 | 7.57 | 7.40 |
| Pellet era (Feb - Oct 2023) | 181 | 7.27 | 7.16 | 6.97 | 6.81 |
| Lump era (Nov 2023 - Jul 2024) | 232 | 8.44 | 7.71 | 8.00 | 7.83 |

Skill (day / 7-day / ω): STRATA 1.2 0.115 / 0.228 / -0.007;
STRATA 1.3 0.094 / 0.126 / 0.093; STRATA 1.4 0.133 / 0.149 / 0.124.
Paired ΔMSE 1.4 − Fixed-ω -8.4 ± 3.2 (t -2.7). The gain comes mainly from the moisture
term (steam injection); the gas-flow channels alone give 0.046. The pellet, lump-ore and other-operation
scales re-estimated on 2023–24 replicate the 2026 values within 1 SD; the production scale does not (−0.42 ± 0.28),
which is why STRATA 1.4 has no production channel. The day-level per-ore credit test fails in 2023–24 for every model,
Fixed-ω included (CLO +9, NMDC +12 kg/tHM per 10 pt): an unmodelled sinter-related effect (GAS-26, Measured gap).
Report: project document `claude/strata_strict_oos_2023_24.md`; scripts `y24/` (outside the repository).

* **Fact register groups MOD and VAL** (`utils/burden_engine/model_facts.py`): MOD-01..11 hold the coke response of
  Fixed-ω and STRATA-ω side by side at the reference point (substitutions of 10 wet pt, production +1 t/h, moisture
  +1 g/Nm³, nut coke +10 kg/tHM); VAL-01..12 the per-family out-of-sample result. `python -m
  utils.burden_engine.model_facts --write` regenerates them after a recalibration.
* **Reference results at 2,270 t/d** (16 Oct yard, shipped calibration, blend re-optimised at each pinned pellet):

| Pellet, % | Fixed-ω coke, kg/tHM | Fixed-ω Rs/tHM | STRATA-ω coke ± σ | STRATA-ω Rs/tHM ± σ | Tier |
|---:|---:|---:|---:|---:|---|
| 0 | 301.2 | 29,634 | 307.3 ± 1.4 | 29,850 ± 44 | High |
| 2.5 | 301.2 | 29,673 | 305.9 ± 1.1 | 29,839 ± 34 | High |
| 5 | 301.2 | 29,713 | 304.5 ± 0.8 | 29,830 ± 25 | High |
| 7.5 | 302.6 | 29,767 | 303.2 ± 0.5 | 29,841 ± 17 | High |
| 10 | 303.2 | 29,828 | 302.0 ± 0.4 | 29,859 ± 12 | High |
| 12.5 | 303.2 | 29,889 | 300.8 ± 0.4 | 29,879 ± 14 | High |
| 15 | 303.1 | 29,950 | 299.6 ± 0.7 | 29,900 ± 21 | High |
| 17.5 | 303.1 | 30,011 | 298.5 ± 0.9 | 29,922 ± 30 | Medium |
| 20 | 303.1 | 30,071 | 297.5 ± 1.2 | 29,946 ± 39 | Medium |
| 22.5 | 303.0 | 30,132 | 296.4 ± 1.5 | 29,971 ± 49 | Low |
| 25 | 303.0 | 30,192 | 295.4 ± 1.8 | 29,996 ± 58 | Low |
| 27.5 | 303.0 | 30,252 | 294.6 ± 2.1 | 30,022 ± 68 | Investigate |
| 30 | 302.9 | 30,313 | 295.2 ± 2.4 | 30,064 ± 76 | Investigate |

Plant prices of 23 Oct 2026 with the slag credit; STRATA 1.5; Open-Meteo basis (calibration 18.45 g/Nm³, plan day 15 Oct 2026 at 15.2 g/Nm³); 10 % pellet floor of the yard relaxed in the sweep.

## STRATA-Learn — continuous learning, shadow mode (v1)

`src/utils/burden_engine/learn/` (pure, no Streamlit). The learner never changes the asset, the register or the page;
it writes proposals. The 14-day calibration anchor stays: the learner works on day-minus-anchor changes only.

1. **Evidence store** (`evidence.py`): one row per day — the six channels (pellet, lump ore, production, other
   operation from STRATA-Flow day runs; blast moisture and nut coke against the window; the production column has
   coefficient 0 since STRATA 1.4 and the moisture column since STRATA 1.5; both kept for a re-test), the observed
   change of omega,
   burnt coke, the Fixed-ω prediction, dK/dω, class shares, blend family and a trial flag. Seed:
   `assets/burden_engine/strata_evidence_seed.csv` (191 days, STRATA 1.5 channels, Open-Meteo moisture).
2. **Random-walk Kalman filter** (`kalman.py`) on (λ_pellet, λ_lump, λ_production, λ_other, a_moisture, a_nut) with
   AR(1) day errors (Prais–Winsten form, ρ 0.72, σ_e 0.0178); random-walk sd 0.01 per day on the scales;
   λ_production and a_moisture held at 0 (prior sd 0, no random walk; `from_asset` honours `channel_scales.fixed`). Each day is
   predicted with the previous state before it updates the state, so the prediction history is out of sample.
   Replay of the record from the priors (STRATA 1.5 seed): burnt-coke skill +0.106, omega +0.152 since 1 Jan 2026
   (expanding-window test +0.120 / +0.144); final state within 0.02 of the deployed posterior.
3. **Gate** (`gate.py`): champion = deployed asset, challenger = Kalman state; on the last 60 days after deployment,
   promotion is proposed when the challenger's MSE is ≥ 5 % lower and the Diebold–Mariano t ≥ 2 and no drift alarm
   is open. **Drift**: two-sided CUSUM (k 0.5, h 5) on the AR(1) innovations of the champion's errors.
4. **Register proposals** (`autofill.py`): automatic — GAS-14 / GAS-19 / GAS-23 values and se within 2 registered se, VAL
   counts and means; approval — any status change (e.g. Modelled only → Supported), a value outside 2 se, growth of
   the GAS-18 support envelope (> 0.5 pt), promotion, drift. `apply()` writes approved items with a revision entry.
5. **Constrained exploration** (`explore.py`): Thompson-sampling probability that each candidate plan is optimal and
   its expected regret; a plan is an exploration candidate only outside the Investigate tier and within the regret
   budget (default Rs 15/tHM). Reported, not applied.

Nightly run: `python -m utils.burden_engine.learn.run --evidence <store.csv> --add <new_days.csv> --out <dir>`
→ `strata_learn_report.md`, `strata_learn_state.json`, `strata_learn_history.csv`, `register_proposal.json`.

## Files

| Path | Role |
|---|---|
| `src/custom_pages/11_Burden_Fuel_Optimiser.py` | Page (UI orchestration only) |
| `src/ui/burden_optimiser/` | `sections.py` (renderers), `loaders.py` (cached yard / calibration / today's blend / runs), `figures.py` (frontier, model check) |
| `src/utils/burden_engine/model_check.py` | Model check: scored shifts, window, accuracy and verdict |
| `src/utils/coke_energy/transit.py` | Burnt against charged coke: concordance, window agreement, spread split, lag scan, closure |
| `src/utils/burden_engine/commentary.py`, `src/ui/burden_optimiser/commentary.py` | Commentary context (pure) and panel |
| `src/assets/burden_engine/optimiser_notes.md` | Optimiser notes: the commentary's static context |
| `src/utils/slag_bands.py` | Plant p5–p95 slag bands, shared with page 9 |
| `src/utils/burden_engine/engine.py` | `Engine`, `Settings`, `Limits`, `value_in_use`, `summary` |
| `src/utils/burden_engine/omega_model.py` + `src/assets/burden_engine/omega_model.json` | STRATA-ω shaft efficiency: ring model, posterior, σ, certainty tiers, critical assumptions |
| `src/utils/burden_engine/strata_network.py` | Network solves inside the optimiser: anchors, Jacobian (disk cache), distance reporting |
| `src/utils/strata_flow/` | STRATA-Flow network (vendored bf2_momentum v0.4.1, laboratory RI / RDI catalogue) |
| `src/utils/burden_engine/learn/` | STRATA-Learn shadow mode: evidence store, Kalman, gate, drift, register proposals, exploration |
| `src/utils/burden_engine/model_facts.py` | Fact-register groups MOD (Fixed-ω vs STRATA-ω responses) and VAL (per-blend out-of-sample) |
| `src/utils/burden_engine/auto_review.py`, `src/ui/burden_optimiser/omega_panel.py` | Auto mode rule and review checks (pure); omega settings, panel and review UI |
| `src/utils/burden_engine/hydraulics.py` | Packed-bed limit, enrichment tag, per-tonne RAFT |
| `src/utils/burden_engine/facts.py` | Fact register loader (guarded access) |
| `src/utils/burden_engine/calibration.py` | Two-zone calibration and regime from pipeline frames |
| `src/utils/burden_engine/scenarios.py` | Mode runs (incl. `run_today`), result and comparison tables, operator labels of the limit rows |
| `src/data/burden_engine/inputs.py` | Yard / prices / limits from the BMO provider and `bmo_operator_inputs.yml`; today's charged blend |
| `src/data/burden_engine/calibration.py` | Live calibration over the window, with fallback |
| `src/config/burden_optimiser.yml` | Page config (yard window, charging, thermal basis, frontier grid, calibration window, model check) |
| `src/config/facts_register.json` + `schemas/facts_register.schema.json` | Fact register v1.10 (117 facts, dry fuel basis) |
| `src/assets/burden_engine/` | Reference yard (16 Oct 2026 UAT) and Jul–Oct 2026 calibration |
| `scripts/compare_bmo_vs_burden_engine.py` | Page-9 LP against the engine (ore + flux objective) |
| `scripts/replay_slag_vs_lab.py` | Both slag calculations on each day's actual charge against the lab's slag analysis |
| `scripts/burnt_vs_charged_coke.py` | Burnt against charged coke from a shift table |
| `tests/test_burden_engine*.py`, `tests/test_burden_optimiser_*.py` | Engine, inputs, calibration, scenario, model-check and today's-blend tests |

Also changed on page 9 for this work (all checked against the lab, below):
* `OreChemistry.loi_pct` (default 0; read from the same lab row, so page 9 picks the same rows).
* Titani ferrous CLO mapped to `ore_13` (was `ore_11`, the Donimalai oversize return). `charge_data` has no
  `ore_13_mt` column, so the provider now skips charge columns the table does not have instead of failing the query.
* TiO₂ in the slag total is a switch (`SlagBalanceSettings.tio2_to_slag`, `setting_bmo.yml`): on for the lab replay
  below, off on both pages since 11 Nov 2026 (user decision, to read as the UAT page 9).
* **Top-gas dust from the DPR.** The single "BF Gas Dust" row from the plant BURDEN workbook (530 kg per charge,
  CaO 5.63 %, MgO 3.57 %) is replaced by the two streams the DPR records, dust catcher and GCP dust
  (`data/bmo/dust_inputs.py`). Quantity: the DPR's dust over the charges `charge_data` counts on the same days, last
  30 days, as kg per charge (DPR `flue_dust_mt` = dust catcher, `gcp_dust_mt` = GCP). Chemistry is configured in
  `setting_bmo.yml → dust_inputs` (default `data_sources.dust_chemistry_source: configured`): the means of the
  plant's dust analyses in the hourly dataset `furnace_dataset.csv` (`DUST_1_*` dust catcher, `DUST_2_*` GCP,
  180 days to Oct 2026). `DUST_1` has only a few samples since mid-June (last 23 Jun), so the page does not read
  the dataset by default; set `dust_chemistry_source: dataset` to use its last 60 days. Quantities and chemistry are
  editable under *Advanced Slag Balance Inputs*; Save pins the operator's values, *Use DPR values* drops them.

## Acceptance checklist

Reference: *BF-02 blend optimiser with fuel cost and production: case report* (16 Oct 2026), UAT yard and prices,
PCI 190, nut coke 70, HMT 1,470 °C, Jul–Oct 2026 calibration. `pytest tests/test_burden_engine*.py`
(`BURDEN_ENGINE_FAST=1` skips the three slow production cases).

- [x] Case 2 (fixed 2,270 t/d, with fuel): coke 305.7 kg/tHM dry, slag 340, Rs 30,139/tHM, sinter 58 / Lloyds CLO 18.6 /
      Geomin 13.4 / pellet 10.0 %, limestone 13.7 kg/tHM, RAFT 2,214 °C
- [x] Case 2b (extended yard): Rs 29,306/tHM, Gomti 22 % flagged as extrapolated
- [x] Case 3 (max production): 2,412 t/d, charging binds, pellet 19.8 % flagged
- [x] Case 4 (cheapest level): 2,290 t/d at Rs 29,935/tHM, HBT 1,230 °C
- [x] Case 5b (blast ≤ 105,000 Nm³/h): 2,257 t/d, O₂ 6,490 Nm³/h, blast volume binds
- [x] Value of limits at 2,270 t/d: slag cap +10 → Rs 53, pellet floor −2 pt → Rs 44, basicity floor −0.01 → Rs 27
- [x] Band guards: ideal shaft (fuel 518) and +60 GJ/h lower-zone loss (fuel 611) not reported; HMT / Si out of band refused
- [x] Retired facts refused; engine coefficients equal the register's
- [x] Live calibration reproduces the window's actual coke at its own operating point; falls back below 10 shifts
- [x] Page opens without Neon / InfluxDB (reference yard + shipped calibration, labelled)
- [x] Live yard (Neon export of 19 Oct 2026, read through the app's own loaders): chemistry date and stock shown per
      material; fluxes are page 9's catalogue with saved prices (fixed: they came from the last charge, keyed
      flux_1/2, unpriced, limestone missing). Step 2 at 2,270 t/d: Rs 30,138/tHM, coke 304.7 kg/tHM dry. Step 1:
      cheapest 2,303 t/d at Rs 29,930/tHM, highest 2,407 t/d (shipped calibration; InfluxDB not reachable)
- [x] Slag against 284 days of lab analyses (`scripts/replay_slag_vs_lab.py`, below)
- [x] Model check (shift results of the Coke Energy validation workbook to 8 Oct; InfluxDB not reachable here):
      energy model bias −0.4 kg/tHM, typical error ±3.9 over 40 stable shifts of the last 14 days → *On track*;
      oxygen balance +2.8 / ±4.2
- [x] Step 2 against today's charged blend (Neon export, 19 Oct): Rs 214/tHM less, coke +1.6 kg/tHM
- [ ] On UAT with live data: calibration window = last 14 days; the model check reads the live pipeline (latest shift
      within a day); Step 2 at today's production within a few kg/tHM of the Coke Energy page's energy-model coke
      for the current blend
- [ ] Operator walk-through (below) signed off

## Comparison with the Blend Mix Optimiser LP

`python scripts/compare_bmo_vs_burden_engine.py [--live] [--target 2270]` runs both on the same yard, prices, bounds,
slag limits, page-9 dust rows and page-9 fuel S / alkali, with fuel left out of the objective, and writes the table
below (`--out <file>` for a copy).

**One slag for one blend (11 Nov 2026).** The engine now computes its slag with page 9's own ledger
(`utils/coke_energy/slag_basis.py` = `utils/bmo/slag_balance.py` on the two-zone case): hot-metal Si, S and C held for
the slag side (`setting_bmo.yml → slag_balance`, Si 0.60 %; the coke balance keeps its thermal Si 0.38 %), the
top-gas dust as the plant burden sheet's one row, 530 kg per charge with CaO 5.63 % and MgO 3.57 %, held constant and
spread over the blend's charges per tHM (user decision 11 Nov 2026, to match the client's burden sheets;
`data_sources.dust_quantity_source: dpr` restores the DPR's measured dust-catcher and GCP streams of the lab replay),
alkalis 80 % to slag, sulphur less the pig iron's and 10 % to gas, FeO from 0.1 % of the Fe charged less
the dust's, TiO₂ in the total, phosphorus to the hot metal. The basis is built from page 9's configuration, operator
inputs and DPR rates in `data/burden_engine/inputs.py::slag_basis` and travels with the engine inputs; the same blend
through both ledgers agrees to 1e-9 (`tests/test_burden_engine_slag_basis.py`). Before this the engine removed
SiO₂ at its thermal Si, used the calibration's pooled dust (no MgO), a flat 1.2 % minor-oxide allowance and a slag
FeO %; for one blend that read 4.9 kg/tHM more slag and CaO/SiO₂ 0.044 lower than page 9 (the held Si), ±1 kg on
the dust and the minors. On the reference yard the Step 2 plan at 2,270 t/d moved from sinter 58.0 / Geomin 13.4 /
Lloyds CLO 18.6 / pellet 10 % with 13.7 kg limestone (coke 305.7, Rs 30,139/tHM, the case report) to 61.2 / 14.15 /
14.6 / 10 % with 1.7 kg dolomite and 0.9 kg quartz (coke 302.4, Rs 30,076/tHM) with TiO₂ counted, and to 62.5 /
14.1 / 13.4 / 10 % with 2.45 kg quartz (coke 302.2, Rs 30,092/tHM) with TiO₂ left out (the setting since 11 Nov
2026; the test pins and the SPA fixture): the held Si credits 4.6 kg/tHM more SiO₂ to the hot metal, so the basicity
floor needs less lime. The case-report numbers are kept by the engine tests without the basis.

**Slag breakup on the page (11 Nov 2026).** With the basis every plan also carries page 9's *Slag Balance Details*
(`slag_basis.slag_detail`, in the result as `out.slag_detail`): per material the Fe and the slag-forming oxides
charged (page 9's Fe (MT) and Slag (MT) columns per tHM: dry kg × total Fe %, dry kg × SiO₂ + Al₂O₃ + CaO + MgO + TiO₂ +
MnO + Na₂O + K₂O), kg per charge and cost; the slag's components (kg/tHM and %); where each component goes (charged
by the ore, the flux and the fuel ash, carried away by the dust, taken by the hot metal or the gas, left in the slag);
the per-source rollup adding up to the slag rate; and the worked hot-metal removals with their rules. Page 11 shows
them in the Blend and Slag tabs (`scenarios.material_rows`, `slag_components_table`, `slag_balance_table`,
`slag_rollup_table`, `slag_removals_table`, `slag_basis_note`), the API in `BlendRow` / `FluxRow` (`fe_kg_thm`,
`slag_kg_thm`, `kg_per_charge`, `cost_rs_thm`) and `SlagView` (`basis`, `dust_kg_thm`, `components`, `balance`,
`rollup`, `removals`), the SPA in the Blend panel's columns and the *Slag balance* panel. A plan on the
calibration's own slag rule carries none of it (empty lists, the columns absent). Parity with page 9's own
diagnostics is tested per component, per material and per removal (`test_the_breakup_is_page_9s_slag_balance_details`).

Page 9's two input tables travel with the plan too. *Fuels and ash* (`slag_detail.by_fuel`, `fuel_ash_table`,
`SlagView.fuel_ash`): coke (the plan's), nut coke and PCI (the fixed inputs) as charged and dry, moisture, ash %, ash
kg/tHM, the ash analysis the engine uses (the calibration's coke / nut / PCI analyses from the plant's fuel chemistry;
alkalis, S and P from page 9's `fuel_ash_inputs`) and the slag-forming oxides each brings. *Top-gas dust*
(`slag_detail.dust`, `dust_table`, `SlagView.dust`): each enabled stream's kg per charge, kg/tHM at the plan's
charges per tHM, analysis, and the Fe and slag-forming oxides it carries away. The dust's kg per charge and analysis
are editable where the plan is made: page 11's *Top-gas dust and fuel ash* expander (edits apply to the run; *Save as
operator inputs*, supervisor or admin, writes the `dust_editor` section as a new version) and the SPA yard panel's
*Operator inputs in force* tab (the streams of the shown run with the saved row on top, an editor per row for
supervisors → `PUT /api/operator-inputs`). Both write what `slag_basis` lays over `setting_bmo.yml`, so page 9, page
11, the API and the worker deduct one dust; `RunYard.dust` records the streams a run read.

*Against the UAT branch's page 9 for one blend* (sinter 62.5 / Geomin 14.6 / NMDC ROM 12.9 / pellet 10 % at
2,210 t/d, live yard of 11 Nov 2026). The UAT page 9 runs the ledger before the lab replay of
`docs/slag_replay_vs_lab.md`: the burden sheet's dust row and no TiO₂ in the slag. The user's decision of 11 Nov
2026 restored the burden sheet's dust row on both pages (above): with TiO₂ still counted the same blend read slag
341.1 kg/tHM with 3.8 kg limestone to hold CaO/SiO₂ 1.05 (the sheet's row deducts more CaO than the measured streams
did) against 336.8 kg/tHM on the UAT ledger, Al₂O₃ 19.9 against 20.2 %, the 4 kg/tHM being the TiO₂ (the lab's
analyses carry about 1.1 % of it). The same day the user set `slag_balance.tio2_to_slag: false` as well, which
reproduces the UAT ledger for the blend, so the two pages now read alike ("values are now very close"). The
other differences are inputs (UAT page 9's own coke and PCI rates; its Fe (MT) column is on dry mass, so a wet
quantity with moisture reads a lower Fe %) and limits: the engine's slag ≤ 340, CaO/SiO₂ 1.05–1.15 and Al₂O₃ ≤ 20 %
all bind on this blend, while UAT page 9 runs with CaO/SiO₂ unconstrained and T-basicity 1.20–1.45.

Page 9's slag total counts TiO₂, alkalis (80 % to slag), sulphur (ore, flux and fuel), MnO, FeO and CaF₂ from the
analyses; phosphorus goes to the hot metal. Its dust is the DPR's two streams with the measured dust chemistry.

Before the shared basis, at 2,270 t/d the two blends agreed within 0.3 pt:

| | Reference yard (16 Oct) | Live yard (Neon, 19 Oct) |
|---|---|---|
| Engine | sinter 58.0 / Geomin 13.4 / Lloyds CLO 18.6 / pellet 10.0 %, limestone 13.7 kg | 58.0 / 13.0 / 19.0 / 10.0 %, limestone 7.6 kg |
| Page-9 LP | 58.0 / 13.3 / 18.7 / 10.0 %, limestone 13.5 kg | 58.0 / 12.7 / 19.3 / 10.0 %, limestone 7.0 kg |
| Ore cost, page 9 − engine | +Rs 46/tHM | +Rs 54/tHM |

The cost gap is page 9 charging 4 kg/tHM more ferrous (its Fe balance sizes the dust Fe and pig iron differently). On
the reference yard page 9 still sits on MgO/Al₂O₃ ≥ 0.345 (engine 0.348): its dust takes out about 0.2 kg/tHM MgO that
the engine's MgO-free dust leaves in. Before the dust and TiO₂ changes, page 9 moved about 4 pt from Lloyds CLO to
sinter, Geomin and NMDC ROM and bought 3.7 kg/tHM dolomite.

**One blend through both slag calculations** (engine's ore + flux blend on the reference yard, kg/tHM):

| | Engine | Page 9 now | Page 9 before (workbook dust, no TiO₂) |
|---|---:|---:|---:|
| SiO₂ / Al₂O₃ / CaO / MgO | 116.9 / 67.1 / 122.7 / 23.4 | 117.0 / 67.2 / 122.7 / 23.2 | 117.8 / 67.0 / 121.4 / 22.1 |
| TiO₂ | 4.2 | 4.1 | 0 |
| MnO + FeO | 1.7 | 1.7 | 1.8 |
| S + K₂O + Na₂O | 4.1 (flat 1.2 % of slag) | 3.6 (from analyses) | 3.8 |
| **Slag total** | **340.0** | **339.5** | **333.7** |
| **Al₂O₃ %** | **19.74** | **19.79** | **20.08** |
| MgO % | 6.87 | 6.82 | 6.61 |
| CaO/SiO₂ | 1.050 | 1.049 | 1.030 |

## Slag against the lab: daily replay

`python scripts/replay_slag_vs_lab.py` runs both slag calculations on each day's actual charge (Neon `charge_data`,
lab chemistry per material, DPR hot metal / PCI / dust, the day's hot-metal analysis) and compares them with the day's
mean slag analysis (`docs/slag_replay_vs_lab.md`). 284 days, Sep 2025 – Oct 2026, model minus lab:

| | Engine | Page 9 now | Page 9, workbook dust row | Page 9 before (workbook dust, no TiO₂) |
|---|---:|---:|---:|---:|
| Al₂O₃, % pt | +0.02 | +0.01 | +0.04 | +0.24 |
| MgO, % pt | +0.00 | −0.06 | −0.36 | −0.28 |
| TiO₂, % pt | −0.10 | −0.13 | −0.09 | **−1.13** |
| CaO/SiO₂ | −0.015 | −0.017 | −0.037 | −0.037 |
| Slag, kg/tHM | 338 | 338 | 336 | 333 |

* **TiO₂ belongs in the slag total.** The lab's slag carries 1.13 % TiO₂ on average; leaving it out under-reads it every
  month (−0.8 to −1.4 pt) and puts Al₂O₃ 0.24 pt high.
* **The workbook dust row removed too much CaO and MgO** (MgO −0.36 pt, CaO/SiO₂ −0.037, the same offset every month).
  The DPR quantities with the measured dust chemistry (CaO ~2 %, MgO 0.5–0.8 %) remove it.
* **Page 9 and the engine now match the lab and each other**, with no material bias (MAE: Al₂O₃ 0.54 pt, MgO 0.35 pt,
  CaO/SiO₂ 0.041), and their slag rate equals the Al₂O₃-tracer estimate (338 kg/tHM).

## Operator walk-through

1. **Status line**: yard source (live / reference), calibration window and shaft efficiency, register version.
2. **Model check**: compare the latest shift's burnt coke with the energy-balance figure (same HMT and Si). *On track*
   over the period means the plan's coke figures can be trusted; *Check before trusting the plan* names the bias or
   scatter that is out. Switch the period to 7 or 30 days; click *Charged coke* in the legend to add it. The second
   tab shows burnt and charged coke converging as the window grows: compare them over a day or more.
3. **Step 1**: open *Day limits* and set today's caps (e.g. blast 105,000 Nm³/h on a blower-limited day). Optimise.
   Read the cheapest output, the highest output, the cost of each extra tonne between them, and what binds.
   Switch *Plan shown below* to see either plan's blend and controls.
4. **Step 2**: enter the target t/d (default: today's production). Optimise. Read the plan line (charge, cost, saving
   against today's blend), the *Today* columns, then *Value of limits* for the cheapest limit to relax.
5. **Commentary**: press *Generate commentary* for the model's reading of the run; open *What the model is given*
   to audit it, or download the context.
6. **Warnings** mean a rule is extrapolated (pellet > 16.6 %, Gomti > 11.6 %) or RAFT is outside its band; an error
   names the limit that blocks the plan.

## What the engine does not see

* STRATA-ω holds the charging matrix at the one in force over the calibration window; coke quality (CSR, M40) and
  sinter strength act on omega only through the calibration; PCI and hot-blast temperature act through the balance
  and the network's other-operation channel; nut coke also through its data term (GAS-23). The day-to-day
  spread of omega (out-of-sample RMSE 0.028, about ±8 kg/tHM) is not in σ; it averages out over days.
* Blast moisture is the day's Open-Meteo RH at Wardha mapped to 7–21 g/Nm³ (DATA-11, `config/coke_energy.yml →
  blast_moisture`), everywhere it enters: each shift's day in the pipeline, the window mean in a calibration (shipped
  Jul–Oct 2026 calibration: 18.45 g/Nm³), the plan day in every plan (fetched live, today's value refreshed every 6 h),
  and the day's value in the Blend Mix Optimiser's energy balance and RAFT unless the operator enters one. It is not a
  measurement; the RH mapping may understate the moisture swing by about one fifth (its H₂
  slope is 77 % of the steam slope, DATA-16). Steam injection, when it resumes, is not represented by the 2026 fit
  (in 2023–24 the burnt coke did not follow moisture changes, GAS-19, GAS-25).
* Process limits default to the Jun–Oct 2026 operating envelope, not equipment ratings. Oxygen and stove gas are
  unpriced.
* Not limited: phosphorus, alkalis, zinc, sulphur; the sinter plant's cost of a basicity change.
* Steady day average: no transition between blends; dust and heat losses (GJ/h) stay at the calibration.
