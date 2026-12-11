# Burden & Fuel Optimiser (page 11): notes for the furnace commentary

These notes are the static context the furnace commentary is given with every request, ahead of the fact register and
the live results. They say what the page's numbers are, how they were made and validated, and where they are weak.
They are written for a metallurgist and for the commentary model alike. Everything here holds for BF-02 at Evonith
Steel as of 25 October 2026 (STRATA 1.5; fact register v1.10 of 29 Nov 2026: every fact on the plant's dry fuel basis, DATA-17); the fact register version sent with the request governs
any coefficient.

## 1. What the page answers

* **Question.** Which ferrous blend (sinter, ores, CLO, pellet) and flux minimise **ore + flux + fuel** cost per tonne
  of hot metal, and what production the day's limits allow. The Blend Mix Optimiser (page 9) minimises ore + flux at a
  fixed production; fuel, about half the cost of a tonne, stays outside its choice. Page 11 puts fuel inside.
* **Modes.**
  * Step 1, cheapest production level: cost per tHM against output under the day's limits (the frontier), the
    cheapest point, the highest output, and the cost of each extra tonne between them.
  * Step 2, fixed production: the cheapest blend at a target t/d, next to the ore + flux-only answer (page 9's
    objective) and, with the live yard, next to **today's charged blend** (last 24 h of `charge_data`) priced at the
    same output, HMT / Si target and controls.
  * Maximum production: the ceiling, the blend and controls that reach it, and what binds.
* **Controls held (decision of 1 Dec 2026; SPA, API and worker runs).** Every mode holds hot-blast temperature,
  O₂ per air, top pressure, PCI and steam at the furnace's recent values: the median of the last hour when the
  furnace ran steadily inside the bands, else of the last 3 h, else the running hours of the last 8 h, else the
  14-day median. The production modes do not push them to their limits; a fixed production is held to the blast
  limits (hot-blast pressure within its maximum and top pressure + pressure-drop maximum, hot blast, oxygen flow) and,
  when the target breaks them, the result gives the highest production the limits allow at the same controls. Each
  run lists the controls it held with the highest value each could be pushed to and the limit that sets it; quote
  these as "held at X (max pushable Y, set by Z)" rather than as recommendations to move a control. Steam adds to the
  blast moisture of the balance and RAFT. Runs marked controls "limits" (the case report, page 11) push hot-blast
  temperature and the pressures to their limits and search oxygen.
* **Oxygen is one setting; charges are a result (decision of 8 Dec 2026; held controls).** O₂ per air, enrichment
  and oxygen flow are one quantity (flow = O₂ per air × air). Without an entry the plan holds the recent O₂ per air;
  an entered maximum is the most the plant may use, and the plan raises O₂ per air from the recent value only as far
  as the production or the blast limits need. The production is limited by the oxygen and the blast (hot-blast
  pressure and pressure drop, hot blast, RAFT) and by the slag limits; the only charging-rate limit is a ceiling
  above the normal rate (decision of 9 Dec 2026: 7.2 charges/h unless the run sets another) that binds only now and
  then; when it binds, say that the ceiling, not the oxygen, held the plan back. The charges
  per hour are the non-coke burden per hour divided by the burden per charge, a consequence of the production and
  the blend: quote them as a result, never as a constraint. A leaner burden needs slightly more oxygen per tonne
  (model +6.0, plant +5.4 ± 3.1 Nm³/tHM per +100 kg/tHM slag) and more charges per tonne.
* **Fixed inputs.** PCI and nut coke rates are inputs, not choices. Unless the operator overrides them, PCI is the
  recent coal rate (the cascade above; page 11: the live tag's 1-h mean; else the regime median) and nut coke 70 kg/tHM (decision of 7 Nov 2026). Both inputs are the
  plant's rates, dry: nut coke is charged at the nut-coke moisture of the calibration (70 dry is about 74 as
  charged) and PCI is injected with the coal's moisture (about 1.5 %). HMT and Si are targets the coke is solved for. Raw-material chemistry is each material's latest valid lab sample, not a window
  average (`yard.chemistry_mode: latest`).

## 2. How coke is computed

* **Two-zone (Rist) heat and mass balance** (`utils.coke_energy`, the Coke Energy Model of page 10, unchanged). For
  each candidate blend the coke rate is what the balance needs to make hot metal at the target HMT and Si with that
  burden, blast and PCI. It is not a hand coefficient; the webapp's old hand coefficients (COKE-17) are retired and
  refused in code.
* **Calibration.** Shaft efficiency (omega), lower- and upper-zone heat losses (GJ/h) and r_H come from one two-zone
  calibration of the mean inputs of the stable shifts of the 14 days before today (the packed-bed anchor from the same
  shifts), from the same pipeline result as page 10. Page 10's energy-balance prediction (FORGE) uses the medians of
  the per-shift calibrations instead; the two definitions give different omega values in general. With fewer than 10
  stable shifts the shipped Jul–Oct 2026 calibration is used and the page says so.
* **Shaft efficiency: two modes.** *Fixed-ω* (Rist baseline, ASM-01): omega at the calibration value for every blend;
  a blend moves coke through its chemistry only. *STRATA-ω* (ASM-18, page default, **STRATA 1.5** — the BF-02 gas-flow
  model, formerly OMEGA): omega from STRATA-Flow network solves made for every plan (GAS-13; no surrogate). The thermal
  reserve zone is six rings, each a counter-current exchanger between the gas and the ore's wüstite oxygen; transfer
  units grow with the blend's reduction rate and the residence time in the zone. The reduction rate follows particle
  size, (11.25/d)^1.0: the laboratory RI differences (GAS-21) show no effect on the plant's omega, so the calibrated
  RI exponent is 0. Omega responds to the blend (pellet reduces fastest by size; NMDC ROM and Donimalai lumps slowest),
  the coke layers, fuels, oxygen and blast (other-operation scale 0.87 ± 0.28) and nut coke (GAS-23: +0.0008 ± 0.0004
  per kg/tHM dry). Blend scales (GAS-14): pellet 1.40 ± 0.45, lump ore 0.91 ± 0.46. **There is no production channel**
  (GAS-16 retired, since STRATA 1.4): the residence-time penalty of the network was not replicated on 2023–24 data and
  lowered out-of-sample skill in both periods; production lowers coke through the balance (fixed heat loss per hour
  spread over more tonnes; GAS-22). **There is no moisture term** (GAS-19 retired, STRATA 1.5): the day's Open-Meteo
  moisture enters the balance of every shift and plan, and with it in the balance a separate moisture term on omega is
  zero (0.0000 ± 0.0009 per g/Nm³) and lowers out-of-sample skill.
  Coke responses of both models side by side: MOD-01..11 (10 pt pellet for sinter: Fixed-ω -1.8, STRATA-ω
  -6.1 ± 1.2 kg/tHM; nut coke +10 kg/tHM dry: -10.0 and -12.7; production +1 t/h: -0.24 and
  -0.26; blast moisture +1 g/Nm³: +0.79 and +0.87). 0.01 of omega is about 2.5 kg/tHM of coke.
* **Reducibility and RDI are measured (GAS-21, DATA-13).** Evonith laboratory tests as given: RI pellet 82, Lloyds CLO
  84, Geomin 79, NMDC ROM 61, Donimalai 78 %; RDI 7-28 %; Gomti not tested (65 % assumed). The ore RDIs act in the
  network as shaft fines. The RI-to-rate exponent (0) and the size exponent (1.0) are calibrated on the plant data and
  are the critical assumptions to state first for a plan that is Low, Investigate or outside what BF-02 ran.
* **Two oversize materials (GAS-24).** Lloyds fines oversize (ore_6, 8-16 mm, Lloyds chemistry) reduces at the Lloyds
  CLO size (no size credit; the plant data reject the credit); Donimalai oversize return (ore_11) is Donimalai.
* **Investigate tier (GAS-18).** Pellet above 25 % of ferrous or σ(coke) above 8 kg/tHM: beyond common practice. Such a
  plan is a trial proposal, never an operating plan; the default filter and auto mode exclude it.
* **Uncertainty and certainty (blend mode).** Each plan carries σ(coke) relative to the calibration (posterior of the
  blend scales, the operating scale and the nut-coke coefficient) and a class (GAS-18): High = σ ≤ 2
  kg/tHM and blend and production inside what BF-02 ran (1st–99th percentile of 191 days: pellet 0–15.4 %, sinter
  58.9–69.5 %, production 86.9–96.2 t/h); Medium = σ ≤ 5 and within 5 pt / 3 t/h of that range; Low otherwise. Not
  in σ: the calibration's own error (about ±2 kg/tHM, common to every plan) and the day-to-day spread of omega (about
  ±8 kg/tHM), which averages out over days. The saving against today's blend is shown with σ of the difference
  (parameters shared by both plans cancel). Options: a certainty filter (Medium or better / High only) restricts the
  optimiser; risk aversion k minimises cost + k·σ(cost); auto mode prices three candidates (lowest cost, cost + 1.28σ,
  High only) beside today's blend, picks by a fixed rule (lowest cost + 1σ; hold today's blend when the saving is
  inside 1σ; ASM-19) and offers a language-model review of that pick.
* **Out-of-sample test (GAS-20).** Each day's omega and burnt coke predicted from the previous 14 days with every
  parameter estimated on earlier days only (175 days, Jan–Oct 2026; Open-Meteo daily moisture). Skill of STRATA 1.5
  against holding omega: omega +0.127, burnt coke +0.119 (day; RMSE 6.09 against 6.49 kg/tHM) and +0.217 (7-day); time
  splits +0.101 and +0.117 (dry fuel basis). By blend family (VAL-01..12) seven groups are Supported, one Neutral, four Modelled only
  (fewer than 10 days), none Disputed. Per ore (GAS-26), no ore is over- or under-credited in 2026 (joint p 0.45).
* **Strict test on unseen 2023–24 data (GAS-25).** 411 stable days, Mar 2023 – Jul 2024, every parameter frozen at
  the 2026 fit, Open-Meteo daily ambient moisture + measured steam: day RMSE of burnt coke Fixed-ω 8.23, **STRATA 1.5
  8.00** (skill 0.055; paired t -1.9). On the smoothed day-of-year moisture STRATA 1.4 gave 7.40 against 7.95: in
  2023–24 (steam injection 0–2.9 t/h) the burnt coke did not follow the day-to-day ambient moisture: on the daily
  series Fixed-ω loses 0.28 and STRATA 0.60 kg/tHM against the smoothed series. The regime differed (coke 409 against 309
  kg/tHM, PCI 107 against 190); the ω level was the same (0.80). In 2023–24 both models over-credit CLO and NMDC
  replacing sinter (+8 and +12 kg/tHM per 10 pt): a sinter-quality effect outside the model; sinter strength is not in
  the 2023–24 files (GAS-26, Measured gap).
* **What the plant data could not settle.** Within periods the blend moves by 1–3 pt; the pellet effect is resolved to
  about ±4 kg/tHM per 10 pt (GAS-15: +0.0134 ± 0.0043 ω per 10 pt replacing sinter). A switchback trial (pellet
  10 ↔ 20 % against Lloyds CLO, 3-day blocks, 30 days, matrix and fuel practice constant) measures the effect to
  ±2.8 kg/tHM; a single step needs about ±8 kg/tHM.
* **Gas flow and wall flow by material (FLOW-15, FLOW-16).** Within days and within months the burden resistance does
  not fall when lump ore or pellet replaces sinter (+0.00 to +0.06 in ln K per 10 pt; the network predicts −0.04 to
  −0.07); Gomti raises it in both. Lump ore raises the row 6–10 stave heat load (+0.05 to +0.41 in ln(heat load) per
  10 pt); pellet does not. The blast-limit rules (FLOW-02..07) are unchanged.
* **Solver.** Sequential LP (HiGHS): coke, blast and O₂ per tonne, slag oxides, top-gas temperature and the Fe
  balance are linearised around the current blend, the LP is solved with page 9's rows (slag rate, CaO/SiO₂, Al₂O₃,
  MgO, MgO/Al₂O₃, shares, charging) plus the process rows, and the balance is re-solved at the new blend; 2–5 LPs.
  Physics rows are elastic, so an infeasible day names the limit that blocks it.
* **Blast limit.** (Pb² − Pt²) = K·V^1.8 (bar absolute). Burden resistance K moves with pellet share, Gomti share,
  Lloyds oversize, O₂ and coke rate (FLOW-02..07), relative to the calibration window's operating point. The rules
  were fitted on pellet up to 16.6 % and Gomti up to 11.6 % of ferrous; beyond that the page warns that it is
  extrapolating (ASM-09).
* **RAFT** is the plant workbook formula at the input blast moisture. Blast humidity is not measured at BF-02
  (DATA-04); the plan takes the plan day's Open-Meteo relative humidity at Wardha mapped to 7–21 g/Nm³ (DATA-11,
  fetched live), which the top-gas H₂ confirms day by day (+0.041 pt H₂ per g/Nm³, the physically expected slope;
  DATA-16). The calibration is made at its window's Open-Meteo mean; a drier plan day than the window needs less coke
  (+0.79 kg/tHM per g/Nm³ under Fixed-ω, +0.87 under STRATA-ω).
* **Plausibility bands** (fact register): fuel rate 520–600 kg/tHM (coke dry + nut coke dry + PCI, the plant's coal
  rate, which is dry: the basis of the plant's fuel-rate tag; the upper end is a limit row, below 520 a result is marked infeasible and not
  reported), HMT 1,440–1,520 °C, Si 0.20–0.80 %.

* **Basis of the fuel figures.** Coke, nut coke, PCI and the fuel rate are reported dry, as the plant's rate tags:
  coke dry + nut coke dry + PCI = fuel rate. The as-charged figures (the charge record weighs coke and nut coke
  wet; PCI as injected carries the coal's moisture) are shown beside them; costs and charging tonnes are on the
  as-charged tonnes.

## 3. Model check: is the model right on today's furnace?

The page opens with the model against the furnace, before any plan.

* **Burnt coke** (the measurement) = the dry coke rate that closes the oxygen balance at the metered blast air with
  the analyser's ηCO, plus the offset (charged − burnt) of the stable shifts before (weights with a half-life of 3
  days, at most 14 days). That offset carries the blast meter's scale error.
* **Energy balance** = the optimiser's model with omega and losses from the stable shifts before the shift (the
  same weights): out of sample. **Oxygen balance** = ηCO fixed at the analyser value.
* **Verdict.** On track when, over the chosen period's stable shifts, the energy model's bias is within ±8 kg/tHM and
  its SD within ±12 (about twice the validated shift SD). The validated record (DATA-06, dry fuel basis, Open-Meteo
  daily moisture, 587 stable shifts 17 Dec 2025 – 17 Nov 2026): by shift bias +0.4, SD 6.0, MAE 4.5, r 0.93 (90 % within
  ±10 kg/tHM); one day SD 5.0; one week SD 2.4. Oxygen balance with the analyser's ηCO: SD 5.4, r 0.95.
* A warning appears when the latest scored shift is more than 2 days old; then the check is for that older period.
* **What to make of it.** On track means the coke figures of the plans can be read at face value within about
  ±6 kg/tHM per shift and ±5 kg/tHM per day. "Check before trusting the plan" means the calibration window no longer
  describes the furnace (a gas-distribution change, a heat-load excursion, an analyser or meter fault): blend
  rankings still hold better than the absolute coke figure.

## 4. Burnt coke against charged coke: the same coke, a descent time apart

* Coke tipped at the stockline reaches the tuyeres one burden-descent time later: **6–7 h** on BF-02 (the lag at
  which the thermal state answers a fuel change: fuel against thermal state flips positive at 4–9 h and peaks at
  6–7 h). In any window, burnt and charged coke differ by the change in coke in transit plus measurement error.
* **How it is shown** (`utils.coke_energy.transit`): Lin's concordance correlation coefficient (CCC = r × C_b, 1 only
  when the series are identical), Bland–Altman bias and 95 % limits, per averaging window; a fit of the window spread
  SD(W)² = A/W² (transit) + B/W (random) + C (floor); and the cross-correlation of shift-to-shift movements by lag.
* **Result on 615 stable shifts, 6 Sep 2025 – 17 Nov 2026** (dry fuel basis, DATA-17):

  | Window | Windows | Bias, kg/tHM | SD | 95 % band | CCC |
  |---|---:|---:|---:|---:|---:|
  | Shift (8 h) | 615 | 0.0 | 10.6 | ±21 | 0.87 |
  | 1 day | 147 | +0.6 | 6.1 | ±12 | 0.92 |
  | 2 days | 75 | +0.6 | 4.2 | ±8 | 0.96 |
  | 3 days | 49 | +0.4 | 4.2 | ±8 | 0.93 |
  | 5 days | 29 | 0.0 | 2.3 | ±5 | 0.97 |
  | 1 week | 20 | 0.0 | 3.1 | ±6 | 0.96 |

  There is no level or scale difference: the CCC is limited by scatter, and the scatter averages away to about
  ±3 kg/tHM SD over a week. Shift-to-shift movements correlate 0.59 within the shift, 0.43 with the charged coke one
  shift earlier and 0.39 with the charged coke one shift later. The uncalibrated oxygen balance at the metered blast
  gives 3.7 % more coke than is charged (the blast meter reads about 4.6 % above the air the balance needs; DATA-01);
  the offset removes it. Coke in transit (≈ 133 t) is at most 0.3 % of three months' coke.
  Hourly data (charge dumps): gain 1.04 ± 0.31, no reverse link; 90 coke steps: delay 4 h (2–12 h), complete by 6–7 h.
* **Limits of this evidence.** The level agreement is partly by construction (the 14-day offset); the spread, its
  decay and the direction of the lag are not. 8-hour shifts with one shared production figure cannot measure a 6–7 h
  delay (the peak sits inside the shift); that needs hourly charge-dump times. Tonnes per hour cannot show the delay
  either: charging follows the stockline, so charged t/h trails burnt t/h by about an hour; it is the coke content of
  the burden that travels. Compare charged and burnt coke over a day or more, never shift by shift.

## 5. Slag, dust and flux

* The slag is the Blend Mix Optimiser's own ledger on the plan's burden (one slag for one blend on both pages): hot
  metal Si, S and C held for the slag side (page 9's values, Si 0.60 %; the coke balance keeps its thermal Si);
  TiO₂ left out of the slag total (user decision 11 Nov 2026, as the UAT page 9; `tio2_to_slag`); alkalis 80 % to slag; sulphur from ore, flux and fuel less the pig iron's and 10 %
  to gas; MnO from what is not reduced; FeO from 0.1 % of the Fe charged less the dust's; phosphorus to the hot metal.
* **Against the lab** (284 days, Sep 2025 – Oct 2026, each day's actual charge, model minus lab): engine Al₂O₃ +0.02
  pt, MgO +0.00, TiO₂ −0.10, CaO/SiO₂ −0.015; page 9 +0.01 / −0.06 / −0.13 / −0.017. MAE Al₂O₃ 0.54 pt, MgO 0.35 pt,
  CaO/SiO₂ 0.041. Slag rate 338 kg/tHM, equal to the Al₂O₃-tracer estimate.
* **Top-gas dust** (page 9's row, used by the plan as well): the plant burden sheet's one stream, 530 kg per charge
  with CaO 5.63 % and MgO 3.57 %, held constant and spread over the blend's own charges per tHM (about 36 kg/tHM;
  user decision 11 Nov 2026, to match the client's burden sheets; the kg per charge and the analysis are editable on
  page 11 and in the SPA as operator inputs, shared with page 9). The DPR's measured streams (dust catcher and GCP,
  about 219 and 237 kg per charge, CaO about 2 %, MgO 0.5–0.8 %) remain configured but off; against the lab the sheet's
  row reads slag MgO 0.36 pt and CaO/SiO₂ 0.037 low (docs/slag_replay_vs_lab.md).
* **Flux** is page 9's catalogue with its saved prices (quartz, limestone, dolomite), chosen by the LP within its
  limits. Limestone brings CO₂ that the coke must calcine; the balance includes it.

## 6. Reading the results

* **Plan line** (Step 2): what to charge, ore + flux + fuel cost, coke, and the saving against today's blend in Rs/tHM
  and Rs lakh/day. The saving is a model difference at fixed controls and targets; it is real only if larger than the
  model's own error on the coke difference (a few kg/tHM of coke is Rs 100–150/tHM at Rs 32,000/t coke).
* **What limits the plan**: the LP's binding rows and their shadow prices (Rs/tHM per unit of extra room) at the
  final linearisation.
* **Value of limits** (Step 2): each limit relaxed by one step at the same production and re-optimised; the saving is
  what that limit costs today. Large values point at the limit worth questioning (for example a slag-rate cap or a
  share floor set by habit rather than by the furnace).
* **Value in use**: each material's cost per tonne of Fe including the flux to bring its own gangue to CaO/SiO₂ 1.10
  and the coke response at this plan. Negative flux or coke = a credit (sinter carries lime).
* **Frontier** (Step 1): below the cheapest output fixed heat losses spread over fewer tonnes; above it a limit forces
  dearer ore or controls. The marginal Rs per extra tonne is from the cost per day.

## 7. Validation against the case report (16 Oct 2026, UAT yard, PCI 190, nut coke 70, HMT 1,470 °C)

* Fixed-ω, UAT prices, no slag credit, calibration and plan at 15 g/Nm³ (the report's basis; reproduced by the tests
  on the report's calibration): fixed 2,270 t/d with fuel: coke 305.7 kg/tHM dry, slag 340, Rs 30,139/tHM; sinter 58 /
  Lloyds CLO 18.6 / Geomin 13.4 / pellet 10.0 %, limestone 13.7 kg/tHM; RAFT 2,214 °C. Maximum production 2,412 t/d
  (charging binds); cheapest level 2,290 t/d at Rs 29,935/tHM; blast ≤ 105,000 Nm³/h → 2,257 t/d. Page-9 LP and the
  engine on the same yard and objective agree within 0.3 pt of share.
* **Reference plan on the present basis** (recomputed 29 Nov 2026 with the STRATA 1.5 posterior refitted on dry-basis
  evidence: shipped calibration on the dry fuel basis, 81
  shifts at 17.8 g/Nm³, ω 0.787, Q_LZ 28.9, Q_UZ 14.7 GJ/h; reference yard at the plant prices of 23 Oct 2026 with the
  slag credit, DATA-14, ASM-20; page 9's slag basis; plan day 15 Oct 2026 at 15.2 g/Nm³; PCI 190 and nut coke 70 kg/tHM
  dry, the plant's rates; 2,270 t/d). Fixed-ω: Rs 29,757/tHM, coke 288.4 kg/tHM dry (295.4 as charged), fuel rate
  548.4 dry, sinter 62.5 / Geomin 17.1 / NMDC ROM 10.4 / pellet 10.0 %, quartz 0.3 kg/tHM. STRATA 1.5: Rs 29,733 ±
  11/tHM, coke 287.7 ± 0.4 kg/tHM dry, sinter 62.6 / Geomin 14.2 / Lloyds CLO 13.2 / pellet 10.0 %, quartz 3.7 kg/tHM
  (High certainty). STRATA takes Lloyds CLO in place of NMDC ROM: the ROM lump reduces slowest at its size. Binding in
  both: Al₂O₃ cap, CaO/SiO₂ floor, pellet floor, slag cap. Cheapest level 2,284 t/d at Rs 29,568/tHM (Fixed-ω) and
  2,276 t/d at Rs 29,531 ± 17 (STRATA, High), both at hot blast 1,230 °C; maximum 2,397 t/d (charging binds) at
  Rs 30,537 and Rs 30,374 ± 47 (STRATA Low: pellet 20 % and 99.8 t/h are outside what BF-02 ran). Value of limits at
  2,270 t/d, Fixed-ω / STRATA, Rs/tHM: hot blast +40 °C 176 / 190, slag cap +10 kg/tHM 51 / 46, CaO/SiO₂ floor −0.01
  3 / 2; pellet floor −2 pt 42 under Fixed-ω.
* Coke and cost figures in decks and documents dated before 25 Nov 2026 are on another fuel basis (the coke was
  taken heavier by its moisture) and another slag rule; they are not comparable with these.
* Pellet share at 2,270 t/d (pellet pinned, rest re-optimised, 10 % yard floor relaxed): STRATA-ω coke falls about
  1.2 kg/tHM per 2.5 pt of pellet (293.2 at 0 %, 281.1 at 25 %); its cost is flat within Rs 35/tHM between 0 and
  12.5 % pellet (Rs 29,709 at 0 %) and rises to Rs 29,839 at 25 %; tiers High to 15 %, Medium to 20 %, Low to 25 %,
  Investigate above. Fixed-ω coke is flat (288.4) and its cost rises by about Rs 53/tHM per 2.5 pt with the pellet
  price.

## 8. What the engine does not see

* With Fixed-ω, shaft efficiency does not respond to the blend. With STRATA-ω it does, but the charging matrix is held
  at the one in force over the calibration window (a matrix change is not an optimiser variable); coke quality (CSR,
  M40) and sinter strength act on omega only through the calibration; production acts through the balance only (no
  residence-time channel since STRATA 1.4); blast moisture acts through the balance only (no moisture term since
  STRATA 1.5); PCI and hot-blast temperature act through the balance and the network's
  other-operation channel; nut coke also through its data term (GAS-23).
* Process limits default to the Jun–Oct 2026 operating envelope, not equipment ratings. Oxygen and stove gas have no
  price.
* Not limited: phosphorus, alkalis, zinc, sulphur; the sinter plant's cost of a basicity change.
* Steady day average: no transition between blends (a burden change takes a descent time to reach the tuyeres and
  longer to settle the hearth); dust and heat losses (GJ/h) stay at the calibration.
* No maintenance, tuyere, stove or casthouse events; nothing the previous shift saw that is not in the data.

## 9. Operator practice the commentary should respect

* Lead with feasibility and the model check. A saving on a plan that breaks a limit, or from a model that is off
  track, is not a saving.
* Move the burden in steps (page 9's transition ladder), one descent time apart, and watch HMT, Si, ΔP and the stave
  heat loads before the next step.
* A saving inside the model's error band is not a reason to change the burden. Say so plainly.
