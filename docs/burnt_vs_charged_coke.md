# Burnt coke against charged coke: the same coke, a descent time apart

Question (19 Oct 2026): how do we show that burnt coke and charged coke are the same quantity, only shifted by the
time the coke takes from the stockline to the tuyeres?

Code: `src/utils/coke_energy/transit.py` · page 11, *Model check → Burnt against charged coke* ·
`python scripts/burnt_vs_charged_coke.py SHIFTS.csv` · tests `tests/test_burden_optimiser_transit_and_commentary.py`.
Admin view `/admin/burnt-vs-charged` (SV-4.4): windows from a shift to a month, the variance split, the lag scan, the
raw mass closure per month and a leak-water check (`services/burnt_vs_charged.py`, `utils/coke_energy/leak_check.py`).

## What "the same, delayed" implies

Coke tipped at the stockline at time t reaches the raceway at t + τ, τ being the burden descent time (6–7 h on BF-02:
the lag at which the thermal state answers a fuel change, `docs/bmo_fuel_slag_si_findings.md`). Write
burnt(t) = charged(t − τ) + e(t), e = measurement error. Over any window of length W the two totals then differ by
the change in coke in transit (bounded: at most a descent time's worth of coke) plus the error. Three things follow,
and each gives a number:

| If they are the same coke… | Test | Number |
|---|---|---|
| they agree on the 45° line, with no level or scale gap | Lin's concordance correlation coefficient CCC = 2s_xy / (s_x² + s_y² + (m_x − m_y)²) = r × C_b, with Bland–Altman bias and 95 % limits | CCC → 1, C_b ≈ 1, bias ≈ 0 |
| the gap averages out as the window grows | SD of the window difference against W; fit SD² = A/W² (transit) + B/W (random) + C (floor) | C small; A and B fall away |
| burnt follows charged by the descent time | cross-correlation of the shift-to-shift movements (deviations from a 7-day mean) by lag | peak at τ; burnt after charged, not before |

Pearson's r alone is not enough: two series can correlate perfectly and differ by 10 kg/tHM. CCC is 1 only when the
series are identical; C_b (≤ 1) is the level-and-scale part, r the scatter part.

## Update 30 Nov 2026: record to 29 Nov, and the fuel delivered as a forecast input

**Record extended.** Plant data exported on 30 Nov 2026 (hourly dataset to 30 Nov 12:00 IST, charges, laboratory
moisture and taps to 30 Nov, DPR to 26 Nov; 27–29 Nov on the carried-forward DPR). The pipeline gives 820 shifts,
663 stable (783 and 631 on the record of 29 Nov, which ended on 17 Nov).

| Quantity, dry basis | Record to 17 Nov (631 stable) | Record to 29 Nov (663 stable) |
|---|--:|--:|
| Charged / TRACE / FORGE, mean, kg/tHM | 304.3 / 303.9 / 300.5 | 303.9 / 303.6 / 300.4 |
| Charged − TRACE: SD shift / day, kg/tHM | 10.64 / 6.13 | 10.52 / 6.11 |
| Concordance charged, TRACE: shift / day / week | 0.873 / 0.916 / 0.955 | 0.872 / 0.913 / 0.951 |
| FORGE − TRACE: SD shift / day / week | 6.05 / 5.04 / 2.40 | 5.98 / 5.01 / 2.45 |
| Raw burnt − coke:ferrous of the charges 4 h earlier, SD | 8.40 | 8.22 |
| Charge record against the fuel-rate tag, median; SD | +0.7 %; 1.9 % | +0.6 %; 1.9 % |
| Heat loss the balance requires / measured on cooling water, GJ/h | 46.3 / 8.1 | 47.4 / 8.1 |
| Metered air above the oxygen balance; nitrogen-tie carbon against charged carbon | +4.6 %; −9.1 % | +4.4 %; −9.3 % |

No figure moves beyond the rounding of the fact register's values; register v1.10 stands. Charging against the
set-point, 11,873 charges (1 Sep – 30 Nov 2026): moisture added by the charging system 2.47 % for coke against
2.53 % from the laboratory (nut coke 7.5 % against 6.5 %); in November 2.27 % against 2.52 %, so the dry coke
delivered was 0.6 kg/tHM below the set-point on 13–30 Nov. Dry fuel delivered less set-point: SD 6.3 kg/tHM per
hour, 2.1 per day, lag-1 autocorrelation of the hourly value 0.56. The coke-rate set-point was lowered from 305 to
284 kg/tHM between 23 and 28 Nov and the coal set-point raised from 188 to 203 kg/tHM; charged and burnt coke
followed (23 → 29 Nov, stable shifts: charged 299 → 281, TRACE 307 → 277, FORGE 310 → 284 kg/tHM dry).

**Fuel delivered as an input of the tap forecasts** (`utils/coke_energy/fuel_input.py`, Live model). The earlier
figures (HMT −0.8 %, Si −3.8 %) were measured against a regression on the last tap. Against the tap filter of the
Live model, with the fuel of the charges 4–8 h before a tap as an input of the filter and each period scored on the
other's fit (60,065 charges, 4,929 taps, 5 Sep 2025 – 30 Nov 2026), RMSE with the input over RMSE without:

| Forecast | Period | 2 h | 4 h |
|---|---|---|---|
| Si, reference 168 h, 0.0040 % per kg/tHM | Jun – Nov 2026 | 0.936 (0.916–0.956) | 0.929 (0.904–0.952) |
| | Sep 2025 – May 2026 | 0.979 (0.961–0.994) | 0.982 (0.961–1.002) |
| | 13–30 Nov 2026, shipped values | 0.963 (0.928–0.984) | 0.958 (0.922–0.978) |
| HMT, reference 24 h, 0.125 °C per kg/tHM | Jun – Nov 2026 | 0.993 (0.986–1.003) | 0.994 (0.985–1.006) |
| | Sep 2025 – May 2026 | 0.996 (0.990–1.001) | 0.998 (0.991–1.005) |
| | 13–30 Nov 2026, shipped values | 0.994 (0.979–1.001) | 0.992 (0.975–1.001) |

The Si forecast gains 2–7 %; the HMT forecast gains less than 1 % and its intervals include 1. The gate of the
coke-tracking study (5 % at 2 h and 4 h on two periods) is met by the Si forecast on Jun – Nov 2026 only. The input
is in the Live model by the user's decision of 30 Nov 2026 (HMT and a new Si filter); each score is shown with and
without it. The Si gain comes from the level of the fuel charged against the week: with a 24-h reference it is
below 1 %, which is why the test of 13 Nov (4-h deviations) found none.

## Update 29 Nov 2026: missing moisture, restated facts and re-tests on dry coke

**Missing moisture.** An hour without a laboratory value takes the previous measured value, however long the gap (the
limit of 24 h is removed; before, a longer gap fell back to the dataset's inherent moisture, 0.45 %). A coke type
without a sample in the last 48 h takes the median of its last three samples; hours before the first value take the
first. Affected in the record: 6–9 Jan and 15–23 Feb 2026 and every hour after the last laboratory sample.

**The plant charges wet coke against a dry set-point.** The coke-rate, nut-coke-rate and fuel-rate tags are dry
set-points; the coke weighed into the furnace is wet, and the charging system sets the weight per charge at
set-point × hot metal per charge / (1 − moisture). The charge record holds that wet weight. From 9,169 charges (1 Sep – 12 Nov 2026) the moisture it
adds is 2.52 % for coke, the laboratory's mean 2.52 %, and 7.5 % against 6.4 % for nut coke. The dry fuel delivered
per charge differs from the set-point by 8.1 kg/tHM (SD per charge), 6.6 per hour and 2.2 per day; nut coke is
delivered 1.2 kg/tHM above its set-point.

**Re-tests on dry coke (631 stable shifts, Sep 2025 – Nov 2026).**

| Quantity | Earlier basis | Dry basis |
|---|--:|--:|
| Charged − TRACE: SD shift / day / 5 days, kg/tHM | 10.71 / 6.51 / 3.01 | 10.64 / 6.13 / 2.32 |
| Concordance charged, TRACE: shift / day / week | 0.871 / 0.908 / 0.956 | 0.873 / 0.916 / 0.955 |
| FORGE − TRACE: SD shift / day / week | 5.94 / 4.93 / 2.49 | 6.05 / 5.04 / 2.40 |
| Monthly SD of burnt / charged | 0.0199 | 0.0200 |
| Raw burnt − coke:ferrous of the charges 4 h earlier, SD (per-charge coke wet / dry) | 8.40 | 8.40 |
| Heat loss the balance requires, MJ/tHM (measured on cooling water: 87.5) | 696 | 497 |

The dry basis corrects the level (charged coke 310.5 → 304.3 kg/tHM; charge record against the fuel-rate tag +2.1 →
+0.7 %, median of the stable shifts; −0.3 to +0.3 % by month since Jun 2026, +1.6 to +3.2 % in Dec 2025 – Mar 2026) and leaves every scatter where it was: within a week the coke moisture varies by 0.28 points (SD), 0.9 kg/tHM
of coke, against 8–10 kg/tHM of charged − burnt scatter per shift. A median of the last three laboratory samples in
place of each sample changes nothing (FORGE − TRACE per shift 6.05 → 6.06). Thermal response to the fuel delivered over
the charges 2–8 h before a tap: HMT +0.27 ± 0.07 °C and Si +0.006 ± 0.002 % per kg/tHM (643 taps); out of sample the
HMT error falls by 0.8 % and the Si error by 3.8 %.

**Open on the gas side.** Metered air is 4.6 % above the air the oxygen balance needs at the dry charged coke; the
carbon in the top gas by the nitrogen tie is 9.1 % below the charged carbon (−12.5 to −2.7 % by month). The signs are
opposite, so a blast meter reading high cannot produce both: 8,300–11,800 Nm³/h of nitrogen is not accounted for
(coal conveying gas, hopper pressurising, purges are not in the balance), or the analyser's CO + CO₂ reads 7–13 % low.
The nitrogen flows and the analyser's calibration record decide it.

Fact register v1.10 carries every fact on this basis (DATA-17 with the rule and the evidence).

## Update 25–26 Nov 2026: the charged coke was wet, not dry

**Finding.** The charge record weighs coke and nut coke wet. The plant's own rate tags (coke rate, nut-coke rate, the
total fuel rate) are dry. The model converted with the hourly dataset's `COKE_MOIST%` and `NUTCOKE_MOIST%`, and since
7 Dec 2025 those columns hold the **inherent** moisture of the air-dried laboratory sample (about 0.45 %), not the
**total** moisture of the coke as charged. Both come from `offline_feed.fuel_chemistry`: `moisture` is the inherent
one, `tm` the total one. Up to 6 Dec 2025 the dataset carried the total moisture; the change came with the move of
the offline feed to the new tables.

| Month | Coke total moisture % | Nut coke total moisture % | Inherent % |
|---|---:|---:|---:|
| Dec 2025 | 3.6 | 7.0 | 0.41 |
| Mar 2026 | 2.1 | 6.1 | 0.39 |
| Jun 2026 | 2.0 | 5.5 | 0.38 |
| Sep 2026 | 2.5 | 8.1 | 0.44 |
| Nov 2026 | 2.6 | 5.7 | 0.45 |

Coke is two hoppers: online coke (`coke_1`, 2.2 %) and offline coke (`coke_2`, 3–9 %, about a quarter of the charge
when it is used); the hour's moisture is the tonnes-weighted latest sample of each. The offline coke has not been
sampled since 25 Sep 2026 and is still charged, so its 3.9 % is carried; a fresh sample is worth asking for.

**Effect.** The "dry" coke was 1.5–3.5 % too heavy and the dry nut coke 5–8 %. That is why the plant's fuel rate came
out below our coke rate + nut coke + PCI.

**The check.** On the corrected basis the charge record equals the plant's tags:

| Charge record against | As it was | On total moisture |
|---|---:|---:|
| Coke-rate tag, median over all shifts | +2.1 % | 0.0 % |
| Coke-rate tag, each month Jun–Nov 2026 | +1.8 to +2.5 % | −0.2 to +0.3 % |
| Fuel-rate tag (coke + nut coke + PCI), median | +2.9 % as charged | +0.5 % |

The fuel-rate tag is the coke rate + the nut-coke rate + the PCI rate, coke and nut coke dry: in Nov 2026 it reads
563.0 = 300.0 + 70.8 + 192.2 kg/tHM, and the wet record gives 309.7 + 75.1 + 193.8 = 578.6.

**PCI is not corrected: the plant's coal rate is already dry** (user, 26 Nov 2026). The model had deducted the
coal's inherent moisture (1.5 %) from it; that deduction is gone, so the dry PCI is the rate as recorded (+2.6 kg/tHM).
The inherent moisture stays in the balance as water injected with the coal. Of the charge, coke, nut coke, the ores
and pellet are wet (total moisture deducted); sinter is dry.

**What changed in the model** (same sources, 25 Nov 2026, before → after; "before" = the dataset's coke moisture and
PCI less 1.5 %):

| Over the 655 shifts stable on both, mean kg/tHM dry | Before | After | Change |
|---|---:|---:|---:|
| Charged coke | 309.8 | 303.5 | −6.2 |
| Burnt coke (TRACE) | 309.8 | 303.7 | −6.1 |
| Energy balance (FORGE) | 309.7 | 303.5 | −6.3 |
| Nut coke | | | −4.0 |
| PCI | | | +2.6 |
| Fuel rate (coke + nut coke + PCI) | | | −7.7 |

Model error against charged coke over all stable shifts (kg/tHM dry; 667 stable before, 664 after):

| | Bias | SD | Mean abs. error | RMSE | MAPE |
|---|---:|---:|---:|---:|---:|
| FORGE − charged, before | −0.1 | 10.6 | 8.3 | 10.6 | 2.70 % |
| FORGE − charged, after | −0.2 | 10.3 | 8.1 | 10.3 | 2.70 % |
| TRACE − charged, before | −0.1 | 10.6 | 8.4 | 10.6 | 2.70 % |
| TRACE − charged, after | 0.0 | 10.4 | 8.3 | 10.4 | 2.73 % |
| Oxygen-balance model − charged, before | +0.3 | 11.3 | 8.9 | 11.3 | 2.91 % |
| Oxygen-balance model − charged, after | 0.0 | 11.0 | 8.6 | 11.0 | 2.87 % |
| FORGE − TRACE, before | −0.2 | 5.8 | 4.3 | 5.8 | 1.40 % |
| FORGE − TRACE, after | −0.2 | 5.8 | 4.4 | 5.8 | 1.46 % |
| Raw burnt (no offset) − charged, before | +3.1 | 12.3 | 10.4 | 12.7 | 3.36 % |
| Raw burnt (no offset) − charged, after | +10.4 | 12.1 | 13.0 | 15.9 | 4.32 % |

Agreement of burnt with charged coke (CCC), all shifts, shift / day / week: 0.80 / 0.89 / 0.95 before, 0.80 / 0.88 /
0.94 after; stable shifts 0.87 / 0.91 / 0.96 and 0.87 / 0.92 / 0.96.

The calibrated models are as accurate as before, because both are calibrated to the charged coke of the stable shifts
and follow its level down. Two things are different in kind:

* **The raw oxygen balance no longer closes by itself.** The blast the meter reports burns 2.9 % more coke than was
  charged dry (raw closure 102.9 %; 100.4 % before: the wet coke had hidden it). The meter reads about 4 % above the
  blast the carbon balance needs. The offset TRACE carries is therefore about −11 kg/tHM through most of 2026 and
  close to zero since October 2026, when the metered air per tonne came down. The level agreement of TRACE with
  charged coke remains by construction; the closure figure is now the honest size of the meter question.
* **The calibrated heat losses are smaller.** Less coke in means less heat to account for (shipped Jul–Oct 2026
  calibration, 81 shifts: K 305.5 → 300.0, PCI 184.0 → 184.6, ω 0.801 → 0.787, Q_LZ 44.5 → 28.9, Q_UZ 21.5 → 14.7
  GJ/h). The measured stave cooling is about 8 GJ/h, so the new values are the more plausible ones.

**Checks that sit on the fuel basis.** The charge-record check now compares on the tag's basis (dry coke + dry nut
coke + PCI): the record runs 0.5 % above the tag (robust SD 2.4 %), band ±9 %.

The stable-shift filter's blast-meter band moved with the basis, from −9…+15 % to **−6…+18 %**. With less carbon
charged the reconciled blast is lower, so a shift's meter-against-reconciled figure rose by 2.9 points (median over
779 shifts). Left where it was, the +15 % edge cut into the distribution: on the coke correction alone 37 of 649
shifts left the calibration pool and 16 entered, and the plant-data scales of the shaft-efficiency model, refitted on
that pool, moved by more than one standard error (nut coke −1.7 se; day-ahead ω skill 0.15 → 0.07). With the band
moved the pool is the old one within 8 shifts each way, every scale stays within one standard error (pellet −0.07,
lump 0.00, other operation +0.94, nut coke −0.38 se; the old-basis control on today's data reads +0.87 on other
operation, so that is newer data, not the basis) and the day-ahead skill is unchanged (ω 0.144 against 0.154; coke
RMSE 6.36 → 5.94 against 6.40 → 5.97), so the STRATA 1.5 scales and their evidence stand as fitted.

**Where it is in the code.** `utils/coke_energy/fuel_moisture.py` (hourly total moisture from the laboratory and the
charge record), `data/coke_energy/sources.fetch_fuel_moisture`, `services.coke_energy.hourly_frame` (the frame the
page and the twin both build from). The dataset's `COKE_MOIST%` keeps its values: it is a feature of the data-driven
models; the dataset builder adds `COKE_TM%` and `NUTCOKE_TM%` beside it. Twin snapshots carry `versions.coke_basis`;
snapshots without it are evaluated again when they lie in the backfill period, so one series is on one basis.

## Update 21 Nov 2026: the charged − burnt step of 18–20 Nov

From about 12 Nov charged coke ran above TRACE and FORGE, by 35–45 kg/tHM raw (charged − raw burnt) on 18–20 Nov
against 5–10 on 8–11 Nov. TRACE (oxygen balance) and FORGE (energy balance) agreed with each other at ~290–300
throughout. Nearly every shift from 17 Nov C failed the stable filter's blast-meter test (the same gap seen from the
other side), so the TRACE offset stayed at ~14.7 kg/tHM and did not follow (by design; decision 21 Nov 2026: diagnose
before changing the calibration).

Attribution (one input group at a time set to its 8–12 Nov stable-shift mean, raw burnt coke re-solved with
`burnt.k_burnt`; 13 baseline and 9 recent shifts):

| | 8–12 Nov (stable) | 18–20 Nov | Step |
|---|---:|---:|---:|
| Charged coke, dry | 302.0 | 312.9 | +10.9 |
| Raw burnt coke | 295.8 | 278.7 | −17.1 |
| Gap | 6.2 | 34.2 | +28.0 |

Raw burnt coke, contribution of each input to the −17.1 (sum −16.8): metered blast air per tHM −8.9, nut coke rate
−3.5, PCI rate −1.9, DPR dust −1.7, coke analysis −1.5, hot metal −0.6, burden −0.4, O₂/air +0.4, ηH₂ +0.6, ηCO +0.8.
Charged coke: the coke-rate set point went 296.5 → 303.9 (+7.4) and the charge record ran a further +3.5 above it.

Two observations point at the measurements rather than the furnace:

* **The hot furnace that surplus coke makes did not happen.** On 14–16 Nov the record showed ~327 kg/tHM and Si
  went to 0.7–0.8 % (TRACE followed charged then). On 18–20 Nov hot metal stayed at 1,481–1,489 °C, Si 0.41–0.46 %.
* **Hot-blast volume per tHM fell by about the oxygen flow on 18–19 Nov** (1,188 → 1,127–1,134 Nm³/tHM while O₂ rose
  to 69–71 Nm³/tHM). The balance takes blast air = hot-blast volume − O₂ (plant confirmation of 14 Oct 2026 that the
  tag includes the enrichment oxygen). If the oxygen joined after the meter on those days, blast air was read ~6 %
  low, about the −8.9 kg/tHM above.

Checks for the plant: where the enrichment O₂ joins relative to the hot-blast flow meter since 18 Nov; the coke
batch weights against the 304 kg/tHM set point; the coke moisture (a flat ~0.45 % for a month reads like a default).
No leak: the leak check reads `gap_only` (H₂ step 0.0 against the ~1.9 pt a leak of that size would give).

## Update 20 Nov 2026: charge-record errors spoiled the all-shift comparison

The admin page showed CCC 0.32 / 0.29 / 0.25 / 0.04 (shift / day / week / month) over every balanced shift, a floor
of ±67 kg/tHM (95 %) that did not average out and a raw closure of 104 %, while the stable shifts gave 0.87 / 0.91 /
0.96. The cause is not the calibration and not the descent time. It is the charge record (the hourly dataset's
`*_CALC_MT`), which was wrong in three periods:

| Period | What the record says | What the plant's own tags say | Effect |
|---|---|---|---|
| 1 Nov - 5 Dec 2025 | coke about 165 kg/tHM | coke-rate tag about 315, fuel-rate tag 520-545 | charged coke half; raw closure −9,100 t |
| 6-16 Dec 2025 | PCI 200-250 kg/tHM | PCI tag 150-180 | burnt coke low by the extra PCI carbon |
| 16-21 Oct 2026 | PCI about 420 kg/tHM | DPR PCI 190-195, fuel-rate tag 555-563 | burnt coke 30-60 kg/tHM (the PCI takes the oxygen); raw closure +3,500 t |

None of these shifts was stable (they fail the carbon closure or the blast-meter test), so the calibrated offset
of TRACE, FORGE's ω and the optimiser's calibration never used them. They entered only what is computed over every
balanced shift: the agreement, the variance split, the raw closure and the twin windows of those days.

**Check.** The plant's fuel-rate tag (`ACT. FUEL RATE`, kg/tHM) is an independent record of the same fuel. On
normal shifts the charge record's coke + nut coke + PCI runs 3.0 % above the tag (robust SD 2.2 %, the same each
month from Jan to Nov 2026). The pipeline now treats a shift whose record lies outside −6 % to +12 % of the tag
(±4 SD) as a data error, as it already did for an impossible ore moisture: it is not balanced, the twin window
fails with the reason, and the admin page lists it under *Shifts left out*
(`pipeline.exclusion_reasons`, `coke_energy.yml → charge_record_check.fuel_rate_band_pct`). On the record to 14 Nov
2026, 133 of 930 valid shifts are left out (Nov 2025 77, Dec 2025 29, Oct 2026 18, nine others); no stable shift is
among them.

Every balanced shift, 6 Sep 2025 - 14 Nov 2026, before → after the check:

| Window | CCC before | CCC after | SD before, kg/tHM | SD after |
|---|---:|---:|---:|---:|
| Shift (8 h) | 0.315 | 0.811 | 42.4 | 13.9 |
| 1 day | 0.293 | 0.896 | 39.7 | 8.4 |
| 3 days | 0.383 | 0.944 | 33.0 | 6.2 |
| 1 week | 0.247 | 0.958 | 33.4 | 4.5 |
| 2 weeks | 0.516 | 0.973 | 21.6 | 3.9 |

Floor √C 34.3 → 4.0 kg/tHM, raw closure 104.2 % → 100.7 %, C_b 0.67-0.79 → 0.995-0.999. The stable basis does not
change (shift 0.870, day 0.907, week 0.957; floor 1.7 kg/tHM).

**Tried and not adopted.**

* *Robust calibration.* A weighted median, a 3-MAD trimmed mean and Huber means (c 1.0, 1.5) in place of the
  tracker's weighted mean: no better on either basis (stable week SD 3.1 → 3.2-3.3; FORGE − TRACE SD 5.89 → 5.90-6.37).
  The stable filter already keeps outliers out of the pool.
* *Charged coke moved earlier by the descent time.* Charged coke over the 8 h window τ hours earlier
  (τ = 0-12 h): the day SD is flat for τ = 0-3 h (8.4-8.7 kg/tHM) and grows beyond. With the coke content of the
  burden (coke / ferrous) instead, the stable shifts peak at τ = 2-3 h, but the gain is below 0.2 kg/tHM. Over a day
  or more the change of coke in transit is small against the measurement error. Shift-resolution data cannot
  show a 4-7 h delay; hourly charge times against an hourly burnt coke are still needed for that.

What remains on the all-shift basis is the blast meter against the carbon balance on unsteady shifts (blast-meter
test failed, burnt − charged −20 to −65 kg/tHM on single shifts), which averages out as it should (day SD 8.4,
week 4.5). In Nov 2026 the raw burnt coke runs 4 % below charged (closure 95.9 %, blast meter −4 % against the carbon
balance); the tracker's offset (+10 to +12 kg/tHM) follows it. That is worth checking against the leak-water check
and the meter's calibration.

## Update 24 Oct 2026: recomputed on the pipeline of that day (RH-scaled blast moisture)

The pipeline of 24 Oct took blast moisture from the RH-scaled weather record (DATA-11), which enters the oxygen
balance; since 25 Oct the default source is the Open-Meteo daily RH (STRATA 1.5), and the live figures are the ones
on the admin page `/admin/burnt-vs-charged` (`services/burnt_vs_charged.py`, rebuilt by the `twin.trace` job). The
table below is kept as the record of that recomputation.
Recomputed on 568 stable shifts, 2025-09-13 – 2026-10-07 (production-weighted, non-overlapping windows; a
window needs two thirds of its shifts):

| Window | Windows | Bias, kg/tHM | SD | 95 % band | r | CCC | C_b |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shift (8 h) | 568 | +0.5 | 11.2 | -21.5 to +22.5 | 0.862 | 0.861 | 0.998 |
| 1 day | 200 | +0.5 | 7.9 | -15.0 to +16.0 | 0.922 | 0.921 | 0.999 |
| 2 days | 87 | +0.7 | 6.4 | -11.8 to +13.2 | 0.933 | 0.929 | 0.996 |
| 3 days | 60 | +0.8 | 5.8 | -10.6 to +12.2 | 0.944 | 0.943 | 0.999 |
| 5 days | 34 | +0.6 | 5.2 | -9.6 to +10.8 | 0.927 | 0.920 | 0.993 |
| 1 week | 23 | +0.3 | 5.2 | -10.0 to +10.5 | 0.934 | 0.923 | 0.988 |

Shift-to-shift movements (deviations from a 7-day centred mean): burnt coke correlates 0.35 with the charged coke
one shift earlier, 0.59 in the same shift and 0.20 one shift later. Raw (uncalibrated) oxygen balance against
the pipeline's charged coke: 1.012 [1.007, 1.018] over the last 3 months, 1.012 over 6 months,
1.017 over all months (week-block bootstrap 95 %). The conclusions below are unchanged.

## Result: 610 shifts, Sep 2025 – Oct 2026 (validation export)

| Window | Windows | Bias, kg/tHM | SD | 95 % band | r | CCC | C_b |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shift (8 h) | 610 | +0.4 | 11.2 | −21.6 to +22.4 | 0.857 | 0.855 | 0.998 |
| 1 day | 155 | +1.2 | 7.6 | −13.6 to +16.0 | 0.887 | 0.881 | 0.993 |
| 2 days | 83 | +1.2 | 6.1 | −10.8 to +13.2 | 0.925 | 0.920 | 0.995 |
| 3 days | 55 | +0.9 | 5.4 | −9.5 to +11.4 | 0.936 | 0.926 | 0.990 |
| 5 days | 34 | +0.8 | 5.1 | −9.2 to +10.8 | 0.922 | 0.917 | 0.994 |
| 1 week | 25 | −0.1 | 4.8 | −9.5 to +9.3 | 0.941 | 0.933 | 0.991 |

* **No level or scale gap.** C_b is 0.99–1.00 in every window: the CCC is limited by scatter alone.
* **The scatter averages out.** The fit gives a random part of ±10.3 kg/tHM per shift (falls as 1/√shifts) and a
  floor of ±4.4 kg/tHM SD (±9 at 95 %) that does not average out over a week: instrument drift inside the 14-day
  offset window (blast meter, top-gas analyser), about 1.4 % of the coke rate. The transit part (1/W²) cannot be
  separated from the random part at shift resolution.
* **Burnt follows charged.** Shift-to-shift movements correlate 0.57 in the same shift, 0.33 with the charged coke one
  shift earlier and 0.17 with the charged coke one shift later. The asymmetry is the direction of the lag.

So the two figures are the same coke within about ±9 kg/tHM (95 %) over a week, ±15 over a day and ±22 over a shift,
and the difference behaves like coke in transit plus measurement error, not like a second quantity.

## What this evidence cannot show, and why

* **The level agreement is partly by construction.** The page's burnt coke carries the 14-day median of
  (charged − burnt), which carries the blast meter's scale error. The spread, its decay and the direction of the lag
  do not depend on the offset. The independent level test is the mass closure of the RAW burnt coke (`K_burnt_raw` in
  the pipeline's shift table; `closure()`): total burnt / total charged over months, with the gap read as the meter's
  scale error. It needs the live pipeline (UAT).
* **8-hour shifts cannot measure a 6–7 h delay.** The correlation peak sits inside the same shift (about 1 h by
  interpolation), partly because both per-tHM figures of a shift share one production figure, which adds a lag-0
  correlation of its own. Measuring τ needs hourly charge-dump times (Neon `charge_data`, one row per charge) against
  an hourly burnt coke from the oxygen balance.
* **Tonnes per hour cannot show the delay at all.** Charging follows the stockline: the furnace takes charges as fast
  as the blast burns. On the hourly dataset, charged t/h trails burnt t/h by about an hour (r 0.22 at −1 h). It is the
  coke CONTENT of the burden (kg per tHM, coke per charge) that travels down the shaft.
* **Operators react.** Coke is added when the furnace is consuming more (cold, slips); that puts correlation at lag 0
  and smears the delay. An event study on clean coke-rate steps would isolate it, but the hourly dataset holds only
  13 steps with 12 h quiet before and 24 h after, too few on the current `COKE_CALC_MT` (which correlates only +0.16
  with the actual charge dumps).

## Practical reading

Compare burnt and charged coke over a day or more, never shift by shift. A shift where they differ by 15 kg/tHM is
normal; a week where they differ by more than ±10 kg/tHM is a meter, analyser or data problem worth chasing.
