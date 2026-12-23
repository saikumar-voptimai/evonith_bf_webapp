/**
 * Builders of the Burden & Fuel Optimiser page against page 11 on a recorded run (#300): `fixtures/result.json` holds
 * the case report's Step 2 as the API serves it and the figures page 11 renders from the same engine result
 * (`scripts/export_chart_fixtures.py`, checked current by `tests/test_chart_fixtures.py`). Relative difference ≤ 1e-6.
 */
import { describe, expect, it } from 'vitest';
import openapi from '../api/openapi.json';
import { formatQuantity, formatRange } from '../format/number.ts';
import { inlineParts } from '../reports/reports.ts';
import fixture from './fixtures/result.json';
import {
	asCharged,
	assumptionEffect,
	blendTable,
	attainableText,
	cascadeNote,
	cascadeText,
	caseValue,
	certaintyStatus,
	controlHint,
	controlRows,
	chargingCells,
	comparisons,
	CONTROL_FIELDS,
	costCells,
	countSet,
	defaultForm,
	donutOf,
	dustInputRows,
	dustProblems,
	dustRowWithOverrides,
	dustSection,
	dustStreamsSet,
	feasibility,
	fieldHint,
	fluxInputRows,
	fluxSection,
	fluxTable,
	frontierView,
	fuelCells,
	fuelPrices,
	fuelSection,
	oreInputRows,
	oreSection,
	overviewTiles,
	PROCESS_LIMIT_FIELDS,
	PRODUCTION_FIELD,
	rowProblems,
	runParams,
	OXYGEN_FIELD,
	CHARGES_CEILING_FIELD,
	ceilingCaption,
	chargingTodayTitle,
	ceilingDefaultHint,
	oxygenFlow,
	oxygenHint,
	saving,
	SLAG_LIMIT_FIELDS,
	hasSlagBreakup,
	recentControl,
	slagCells,
	slagTodayTitle,
	slagComposition,
	sourceLines,
	THERMAL_FIELDS,
	valueOfLimits,
	type OperatorInputsDocument,
	type OptimiserResult,
	type PlanView,
	type Reference
} from './optimiser.ts';

const step2 = fixture.step2 as unknown as OptimiserResult;
const step1 = fixture.step1 as unknown as OptimiserResult;
const ref = fixture.reference as unknown as Reference;
const exp2 = fixture.expected.step2;
const exp1 = fixture.expected.step1;
const plan = step2.plan!;
const today = step2.today_plan!;

function close(actual: number | null | undefined, expected: number | null | undefined): void {
	expect(actual).not.toBeNull();
	expect(expected).not.toBeNull();
	const a = actual as number;
	const e = expected as number;
	expect(Math.abs(a - e)).toBeLessThanOrEqual(1e-6 * Math.max(1, Math.abs(e)));
}

describe('recorded run', () => {
	it('is the case report at 2,270 t/d with a charged blend to compare', () => {
		expect(step2.status).toBe('ok');
		expect(plan.production_t_d).toBe(2270);
		// on page 9's slag basis the ore + flux objective picks dolomite where the fuel objective picks less sinter
		expect(comparisons(step2).map((c) => c.label)).toEqual(['Today', 'Ore + flux only']);
	});
});

describe('overview strip and panels equal page 11', () => {
	it('overview: cost, production, Fe and the saving against today', () => {
		const tiles = overviewTiles(step2, plan);
		const t = exp2.tiles.overview;
		close(tiles[0]!.value, t.total);
		close(tiles[1]!.value, t.P_tday);
		close(tiles[2]!.value, t.fe_wet_pct);
		expect(tiles[0]!.label).toBe('Ore + flux + fuel'); // no slag credit at the UAT prices
		close(tiles[0]!.delta!.value, exp2.deltas.cost.total);
		expect(tiles[3]!.label).toBe('Plan coke, dry'); // the one coke of the plan panel (issue #336)
		close(tiles[3]!.value, plan.fuel.coke_dry_kg_thm);
		close(tiles[3]!.delta!.value, plan.fuel.coke_dry_kg_thm - today.fuel.coke_dry_kg_thm);
		expect(tiles[4]!.label).toBe('Against today’s blend');
		close(tiles[4]!.value, exp2.saving_lakh_rs_d);
		close(saving(plan, today)!.rsThm, step2.saving_rs_thm);
		close(saving(plan, today)!.lakhRsD, step2.saving_lakh_rs_d);
	});

	it('cost: ore, flux, fuel and total with their change from today', () => {
		const { cells, caption } = costCells(plan, today);
		const keys = ['ore', 'flux', 'fuel', 'total'] as const;
		cells.forEach((c, i) => {
			close(c.value, exp2.tiles.cost[keys[i]!]);
			const d = exp2.deltas.cost[keys[i]!];
			if (Math.abs(d) >= 0.5) close(c.delta!.value, d);
			else expect(c.delta).toBeUndefined();
		});
		expect(caption).toContain('coke 9,709 Rs/tHM');
	});

	it('fuel: the plant’s dry basis adds up to the fuel rate, as charged in the notes, against BAND-01', () => {
		const cells = fuelCells(plan, today, ref);
		const f = exp2.tiles.fuel;
		close(cells[0]!.value, f.coke_dry);
		close(cells[1]!.value, f.nut);
		close(cells[2]!.value, f.pci);
		close(cells[3]!.value, f.total);
		close(plan.fuel.coke_wet_kg_thm, f.coke_wet);
		close(plan.fuel.nut_coke_wet_kg_thm, f.nut_wet);
		close(plan.fuel.pci_wet_kg_thm, f.pci_wet);
		close(plan.fuel.fuel_charged_kg_thm, f.total_charged);
		close(cells[0]!.delta!.value, exp2.deltas.fuel.coke_dry);
		expect(cells.map((c) => c.label)).toEqual(['Coke rate, dry', 'Nut coke, dry', 'PCI, dry', 'Fuel rate']);
		expect(cells.map((c) => c.digits)).toEqual([2, 2, 2, 2]);
		// dry coke + dry nut coke + dry PCI = the fuel rate, and the as-charged three = the as-charged sum
		close(cells[0]!.value! + cells[1]!.value! + cells[2]!.value!, cells[3]!.value);
		close(f.coke_wet + f.nut_wet + f.pci_wet, plan.fuel.fuel_charged_kg_thm);
		expect(cells[0]!.note).toBe(`${f.coke_wet.toFixed(2)}\u00a0kg/tHM as charged (0.4\u00a0% moisture)`);
		expect(cells[1]!.note).toBe('Fixed input; 70.00\u00a0kg/tHM as charged (0.5\u00a0% moisture)');
		expect(cells[2]!.note).toBe('Fixed input; 190.00\u00a0kg/tHM as injected (1.5\u00a0% moisture)');
		expect(cells[3]!.note).toBe(
			`Coke dry + nut coke dry + PCI; ${f.total_charged.toFixed(2)}\u00a0kg/tHM as charged`
		);
		expect(cells[3]!.band).toMatchObject({ lo: 520, hi: 600, inside: true, label: 'BAND-01' });
	});

	it('a fuel as charged carries the moisture between its two rates', () => {
		expect(asCharged(300.82, 308.18)).toBe('308.18\u00a0kg/tHM as charged (2.4\u00a0% moisture)');
		expect(asCharged(70, 74.21)).toBe('74.21\u00a0kg/tHM as charged (5.7\u00a0% moisture)');
		expect(asCharged(null, 74.21)).toBe('74.21\u00a0kg/tHM as charged');
		expect(asCharged(184.55, 187.36, 'as injected')).toBe(
			'187.36\u00a0kg/tHM as injected (1.5\u00a0% moisture)'
		);
		expect(THERMAL_FIELDS.find((x) => x.key === 'pci_kg_thm')).toMatchObject({ label: 'PCI, dry', max: 260 });
		expect(THERMAL_FIELDS.find((x) => x.key === 'nut_coke_kg_thm')).toMatchObject({
			label: 'Nut coke, dry',
			emptyHint: 'Default: 70 kg/tHM dry'
		});
	});

	it('slag: chemistry, constraints and the plant bands', () => {
		const { chemistry, ratios } = slagCells(plan, today, ref);
		const s = exp2.tiles.slag;
		close(chemistry[0]!.value, s.rate);
		close(chemistry[1]!.value, s.t_day);
		close(chemistry[2]!.value, s.Al2O3_pct);
		close(chemistry[3]!.value, s.MgO_pct);
		expect(chemistry[0]!.note).toBe('Constrained ≤ 340 kg/tHM');
		expect(chemistry[2]!.note).toMatch(/^Constrained ≤ \d+\.\d\u00a0%$/);
		expect(chemistry[3]!.note).toMatch(/^Constrained ≥ \d+\.\d\u00a0%$/);
		const keys = ['b2', 't_basicity', 'ib4'] as const;
		keys.forEach((k, i) => {
			close(ratios[i]!.value, s[k]);
			const note = exp2.band_notes[k];
			expect(ratios[i]!.band!.inside).toBe(note.inside);
			// page 11: "✓ plant 1.005–1.155"
			const [lo, hi] = note.text
				.replace(/^. plant /, '')
				.split('–')
				.map(Number);
			expect([ratios[i]!.band!.lo, ratios[i]!.band!.hi]).toEqual([lo, hi]);
		});
		close(ratios[3]!.value, s.mgo_al2o3);
		expect(ratios[0]!.note).toBe(`Constrained ${formatRange(1.05, 1.15, 2)}`);
		expect(ratios[1]!.note).toBeUndefined(); // T-basicity and IB4: no constraint, no note
		expect(ratios.map((r) => r.band?.label)).toEqual(['Plant', 'Plant', 'Plant', 'Plant']);
		// without today's analyses no tile carries a today value
		expect([...chemistry, ...ratios].some((c) => c.today)).toBe(false);
	});

	it('slag: today’s analyses of the last 24 h at the right of each plant band (user decision 9 Dec 2026)', () => {
		const measured = {
			start: '2026-12-08T16:14:00Z',
			end: '2026-12-09T15:15:00Z',
			samples: 11,
			al2o3_pct: 20.23,
			mgo_pct: 7.53,
			cao_sio2: 1.101,
			t_basicity: 1.329,
			ib4: 0.823,
			mgo_al2o3: 0.372
		};
		const { chemistry, ratios } = slagCells(plan, today, ref, measured);
		const by = Object.fromEntries([...chemistry, ...ratios].map((c) => [c.key, c]));
		expect(by.al2o3!.today?.value).toBe(20.23);
		expect(by.mgo!.today?.value).toBe(7.53);
		expect(by.b2!.today?.value).toBe(1.101);
		expect(by.t_basicity!.today?.value).toBe(1.329);
		expect(by.ib4!.today?.value).toBe(0.823);
		expect(by.mgo_al2o3!.today?.value).toBe(0.372);
		expect(by.rate!.today).toBeUndefined(); // no measured slag rate
		expect(by.b2!.today?.title).toBe('Mean of 11 slag analyses, 24 h to 20:45 IST');
		expect(slagTodayTitle(null)).toBeUndefined();
		// the plant bands of Al₂O₃, MgO and MgO/Al₂O₃ come with the reference
		expect(by.al2o3!.band).toMatchObject({ lo: 16.38, hi: 20.57, label: 'Plant' });
		expect(by.mgo!.band).toMatchObject({ lo: 6.91, hi: 8.69 });
		expect(by.mgo_al2o3!.band).toMatchObject({ lo: 0.365, hi: 0.485 });
	});

	it('charging: tonnages, charges per hour and hot metal per charge', () => {
		const { cells, caption } = chargingCells(plan);
		const g = exp2.tiles.charging;
		close(cells[0]!.value, g.coke_t);
		close(cells[1]!.value, g.nut_t);
		close(cells[2]!.value, g.pci_t);
		close(cells[3]!.value, g.charges_per_h);
		close(cells[4]!.value, g.hm_per_charge);
		close(plan.charging.ferrous_t_d, g.ferrous_t);
		close(plan.charging.flux_kg_thm, g.flux_kg);
		expect(caption).toBe('Ferrous 3,938 t/d wet; flux 2.4 kg/tHM.');
		// held controls: no charging limit, the charges are a result (user decision 8 Dec 2026)
		const held = chargingCells({ ...plan, limits: { ...plan.limits!, charges_per_h: null } });
		expect(held.cells[3]!.note).toBe(`${formatQuantity(plan.limits!.charge_t, 2, 't')} non-coke per charge`);
		// held controls with a charges ceiling (user decision 9 Dec 2026)
		const ceiling = chargingCells({
			...plan,
			limits: { ...plan.limits!, hold_controls: true, charges_per_h: 7, charges_ceiling_per_h: 7 }
		});
		expect(ceiling.cells[3]!.note).toBe(
			`${formatQuantity(plan.limits!.charge_t, 2, 't')} non-coke per charge; ceiling ≤ 7.00`
		);
		// today's charging rate from the charge record beside the plan's
		const today = {
			start: '2026-12-08T15:15:00Z',
			end: '2026-12-09T15:15:00Z',
			charges: 150,
			charges_per_h: 6.25,
			non_coke_t_per_charge: 26.46
		};
		const withToday = chargingCells(plan, today);
		expect(withToday.cells[3]!.today).toEqual({
			value: 6.25,
			title: 'Charge record: 150 charges in the 24 h to 20:45 IST; 26.46 t non-coke per charge'
		});
		expect(chargingCells(plan).cells[3]!.today).toBeUndefined();
	});

	it('lead line: page 11 plan_sentence', () => {
		expect([step2.lead!.kind, step2.lead!.text]).toEqual(exp2.lead);
		expect(
			inlineParts(step2.lead!.text)
				.filter((p) => p.strong)
				.map((p) => p.text)
		).toEqual(['Charge', "Rs 182/tHM less than today's blend"]);
	});
});

describe('blend table and donut equal page 11', () => {
	it('ferrous rows: plan and today, wet % and kg/tHM, plan t/d and price', () => {
		const { columns, rows } = blendTable(step2);
		expect(columns).toEqual(['Plan', 'Today', 'Ore + flux only']);
		expect(rows.map((r) => r.name)).toEqual(exp2.blend_table.map((r) => r['Material']));
		rows.forEach((r, i) => {
			const e = exp2.blend_table[i] as unknown as Record<string, number>;
			close(r.share[0], e['Plan, wet %']);
			close(r.share[1], e['Today, wet %']);
			close(r.kg[0], e['Plan, kg/tHM']);
			close(r.kg[1], e['Today, kg/tHM']);
			if (e['Plan, wet %']! > 0.05) close(r.planTd, e['Plan, t/d']);
			close(r.priceRsT, e['Price, Rs/t']);
		});
	});

	it('flux rows: kg/tHM per plan', () => {
		const { rows } = fluxTable(step2);
		expect(rows.map((r) => r.name)).toEqual(exp2.flux_table.map((r) => r['Flux']));
		rows.forEach((r, i) => {
			const e = exp2.flux_table[i] as unknown as Record<string, number>;
			close(r.kg[0], e['Plan, kg/tHM']);
			expect(r.kg[1]).toBeCloseTo(e['Today, kg/tHM']!, 9);
		});
	});

	it('donut: shares of the ferrous charge and ferrous t/d', () => {
		const { segments, ferrousTd } = donutOf(plan);
		const expected = exp2.donut.segments.filter((s) => (s[1] as number) > 0.05);
		expect(segments.map((s) => s.id).sort()).toEqual(expected.map((s) => s[0]).sort());
		for (const s of segments) close(s.value, expected.find((e) => e[0] === s.id)![1] as number);
		close(ferrousTd, exp2.donut.ferrous_t_d);
	});
});

describe('slag breakup equals page 11', () => {
	type Rec = Record<string, number | string | null>;
	it('blend rows carry page 9’s Fe, slag, kg per charge and cost of the plan', () => {
		const { rows } = blendTable(step2);
		const exp = new Map((exp2.material_rows as Rec[]).map((m) => [m['id'] as string, m]));
		expect(hasSlagBreakup(plan)).toBe(true);
		for (const r of rows) {
			const e = exp.get(r.id);
			if (!e) {
				// a material of a compared plan only (today's blend): nothing charged in the plan
				expect([r.feKg, r.slagKg, r.kgPerCharge, r.costRsThm]).toEqual([null, null, null, null]);
				continue;
			}
			close(r.feKg, e['fe_kg'] as number);
			close(r.slagKg, e['slag_kg'] as number);
			close(r.kgPerCharge, e['kg_per_charge'] as number);
			close(r.costRsThm, e['cost_rs_thm'] as number);
		}
		for (const f of fluxTable(step2).rows) {
			const e = exp.get(f.id);
			if (!e) {
				expect([f.slagKg, f.kgPerCharge, f.costRsThm]).toEqual([null, null, null]);
				continue;
			}
			close(f.slagKg, e['slag_kg'] as number);
			close(f.kgPerCharge, e['kg_per_charge'] as number);
		}
	});

	it('composition: plan and today, kg/tHM and % in page 9’s order, the total last', () => {
		const { columns, rows } = slagComposition(plan, step2.today_plan);
		expect(columns).toEqual(['Plan', 'Today']);
		const exp = exp2.slag_components as Rec[];
		const today = exp2.slag_components_today as Rec[];
		expect(rows.map((r) => r.label)).toEqual(exp.map((e) => e['component']));
		rows.forEach((r, i) => {
			close(r.kg[0], exp[i]!['kg_per_thm'] as number);
			close(r.pct[0], exp[i]!['pct'] as number);
			close(r.kg[1], today[i]!['kg_per_thm'] as number);
		});
		expect(rows.at(-1)!.key).toBe('Slag');
		const parts = rows.slice(0, -1).reduce((s, r) => s + (r.kg[0] ?? 0), 0);
		close(parts, plan.slag.rate_kg_thm);
	});

	it('balance, rollup and removals are served as page 11 tabulates them', () => {
		const bal = exp2.slag_balance as Rec[];
		const balance = plan.slag.balance ?? [];
		expect(balance.map((b) => b.component)).toEqual(bal.map((b) => b['component']));
		balance.forEach((b, i) => {
			close(b.ore_kg_thm, bal[i]!['ore'] as number);
			close(b.dust_kg_thm, bal[i]!['dust'] as number);
			close(b.hot_metal_gas_kg_thm, bal[i]!['hot_metal_gas'] as number);
			close(b.slag_kg_thm, bal[i]!['slag'] as number);
		});
		const roll = exp2.slag_rollup as Rec[];
		const rollup = plan.slag.rollup ?? [];
		expect(rollup.map((r) => r.source)).toEqual(roll.map((r) => r['source']));
		const sum = rollup.slice(0, -1).reduce((s, r) => s + r.kg_thm, 0);
		close(sum, plan.slag.rate_kg_thm);
		expect((plan.slag.removals ?? []).map((r) => r.removal)).toEqual(
			(exp2.slag_removals as Rec[]).map((r) => r['removal'])
		);
		expect(plan.slag.basis).toMatch(/^Slag on the Blend Mix Optimiser/);
	});

	it('a plan without the breakup shows none', () => {
		const bare = { ...plan, slag: { ...plan.slag, components: [] } } as PlanView;
		expect(hasSlagBreakup(bare)).toBe(false);
		expect(slagComposition(bare, step2.today_plan)).toEqual({ columns: [], rows: [] });
		expect(slagComposition(plan, bare).columns).toEqual(['Plan']);
	});

	it('fuels and ash, and the dust streams, are page 11’s Slag-tab tables', () => {
		const ash = plan.slag.fuel_ash ?? [];
		const exp = exp2.fuel_ash as Rec[];
		expect(ash.map((f) => f.fuel)).toEqual(['Coke', 'Nut coke', 'PCI']);
		ash.forEach((f, i) => {
			close(f.wet_kg_thm, exp[i]!['wet_kg'] as number);
			close(f.ash_pct, exp[i]!['ash_pct'] as number);
			close(f.sio2_pct, exp[i]!['sio2_pct'] as number);
			close(f.alkali_pct, exp[i]!['alk_pct'] as number);
			close(f.slag_kg_thm, exp[i]!['slag_kg'] as number);
		});
		close(ash[0]!.wet_kg_thm, plan.fuel.coke_wet_kg_thm);
		close(ash[2]!.wet_kg_thm, plan.fuel.pci_wet_kg_thm); // the ash table weighs the coal as injected
		const dust = plan.slag.dust ?? [];
		const expDust = exp2.dust as Rec[];
		expect(dust.map((d) => [d.id, d.kg_per_charge])).toEqual(
			expDust.map((d) => [d['id'], d['kg_per_charge']])
		);
		dust.forEach((d, i) => {
			close(d.kg_thm, expDust[i]!['kg_per_thm'] as number);
			close(d.fe_kg_thm, expDust[i]!['fe_kg'] as number);
			close(d.slag_kg_thm, expDust[i]!['slag_kg'] as number);
		});
		close(
			dust.reduce((s, d) => s + d.kg_thm, 0),
			plan.slag.dust_kg_thm
		);
	});
});

describe('Step 1 frontier and value of limits equal page 11', () => {
	it('cheapest and highest output, the cost of each extra tonne and what limits them', () => {
		const v = frontierView(step1);
		close(v.best!.production, exp1.best.P_tday);
		close(v.best!.cost, exp1.best.cost);
		close(v.top!.production, exp1.top.P_tday);
		close(v.top!.cost, exp1.top.cost);
		close(v.extraRsPerT, exp1.extra_rs_per_t);
		expect(v.best!.limitedBy).toBe(exp1.best.limited_by);
		expect(v.top!.limitedBy).toBe(exp1.top.limited_by);
		expect(v.series.map((s) => s.id)).toEqual(['frontier', 'best', 'top']);
		expect(v.series[0]!.points).toHaveLength(3);
		close(overviewTiles(step1, step1.plan!)[0]!.value, exp1.tiles.overview.total);
		const step1Tiles = overviewTiles(step1, step1.plan!);
		const coke = step1Tiles[3]!;
		expect(coke.label).toBe('Plan coke, dry');
		close(coke.value, step1.plan!.fuel.coke_dry_kg_thm);
		expect(coke.note).toBe(
			`Required by the blend, two-zone energy balance; ${step1.plan!.fuel.coke_wet_kg_thm.toFixed(1)}\u00a0kg/tHM as charged`
		);
		expect(step1Tiles).toHaveLength(4); // no today's production on the shipped calibration
	});

	it('value of limits: useful changes and the rest', () => {
		const v = valueOfLimits(step2);
		expect(v.useful!.map((r) => r.change)).toEqual(exp2.value_of_limits.useful);
		expect(v.rest).toEqual(exp2.value_of_limits.rest);
		expect(v.useful![0]!.binds_after_label).toBe('Al₂O₃ cap, CaO/SiO₂ floor, slag rate cap');
	});
});

describe('statuses and labels', () => {
	it('certainty, feasibility and the assumption effects', () => {
		expect(certaintyStatus(plan.shaft_efficiency.certainty)).toEqual({
			kind: 'info',
			label: 'Held (Fixed-ω)'
		});
		expect(certaintyStatus('Investigate').kind).toBe('critical');
		expect(feasibility(plan)).toEqual({ kind: 'ok', label: 'Meets every limit' });
		expect(
			feasibility({
				...plan,
				feasible: false,
				violations: [{ limit: 'slag cap', label: 'slag rate cap', amount: 2 }]
			})
		).toEqual({ kind: 'critical', label: '1 limit broken' });
		const base = { assumption: 'a', value: 'v', alternative: 'x', basis: '' };
		expect(assumptionEffect({ ...base, coke_effect_kg_thm: 1.24, symmetric: true })).toBe('±1.2');
		expect(
			assumptionEffect({ ...base, coke_effect_lo_kg_thm: -1.1, coke_effect_hi_kg_thm: 1.3, symmetric: false })
		).toBe('−1.1 / +1.3');
	});

	it('sources: calibration, yard, target and today’s window', () => {
		const lines = sourceLines(step2);
		expect(lines[0]).toMatch(/^Calibration: shipped Jul–Oct 2026 \(reference\)/);
		expect(lines[1]).toMatch(/^Yard: reference\./);
		expect(lines[2]).toBe('Production target 2,270 t/d (requested).');
		expect(lines[3]).toBe('Today’s charged blend from 15 Oct 06:00 to 16 Oct 06:00 IST.');
	});
});

describe('run form', () => {
	it('sends only the values set; controls held and blast limits checked in every mode', () => {
		const form = defaultForm('step2');
		expect(runParams(form)).toEqual({
			mode: 'step2',
			omega_mode: 'strata', // the default since issue #336 (Fixed-ω from 11 Nov 2026)
			certainty: 'low', // all but Investigate
			risk_k: 0,
			auto: false,
			calibration: 'day',
			yard: 'live',
			controls: 'held' // user decision 1 Dec 2026
		});
		form.production_t_d = 2300;
		form.settings = { hmt_c: 1480, hbt_c: 1200, steam_t_h: 1.5, hm_si_pct: null };
		form.limits = { slag_max_kg_thm: 345, blast_max_nm3h: 118000 };
		expect(runParams(form)).toMatchObject({
			production_t_d: 2300,
			settings: { hmt_c: 1480, hbt_c: 1200, steam_t_h: 1.5 },
			limits: { slag_max_kg_thm: 345, blast_max_nm3h: 118000 }
		});
		const p1 = runParams({ ...form, mode: 'step1', omega_mode: 'fixed' });
		expect(p1.production_t_d).toBeUndefined();
		expect(p1.settings).toEqual({ hmt_c: 1480, hbt_c: 1200, steam_t_h: 1.5 });
		expect(p1.limits).toEqual({ slag_max_kg_thm: 345, blast_max_nm3h: 118000 });
		expect([p1.certainty, p1.risk_k, p1.controls]).toEqual(['any', 0, 'held']);
		expect(countSet(form.settings, THERMAL_FIELDS)).toBe(1);
		expect(countSet(form.settings, CONTROL_FIELDS)).toBe(2);
		// the hot-blast pressure is computed by the plan, not held
		expect(CONTROL_FIELDS.map((f) => f.key)).not.toContain('hot_blast_pressure_bar_g');
	});

	it('oxygen is one setting and the charges are not an entry (user decision 8 Dec 2026)', () => {
		const keys = [...CONTROL_FIELDS, ...SLAG_LIMIT_FIELDS, ...PROCESS_LIMIT_FIELDS].map((f) => f.key);
		for (const k of ['o2_per_air', 'o2_flow_max_nm3h', 'enrichment_max_pct', 'charges_per_h', 'charge_t'])
			expect(keys).not.toContain(k);
		expect(OXYGEN_FIELD.key).toBe('o2_per_air_max');
		const form = defaultForm('step2');
		form.limits = { o2_per_air_max: 0.065, charges_per_h: 6.5, o2_flow_max_nm3h: 6000 };
		expect(runParams(form).limits).toEqual({ o2_per_air_max: 0.065 });
		// the charges ceiling of the advanced settings is its own limit (user decision 9 Dec 2026)
		form.limits = { ...form.limits, [CHARGES_CEILING_FIELD.key]: 7 };
		expect(runParams(form).limits).toEqual({ o2_per_air_max: 0.065, charges_ceiling_per_h: 7 });
		// empty: the configured ceiling; the caption is today's rate, the charge size and the t/h at the ceiling,
		// read-only (user decision 9 Dec 2026: minimal text)
		const charging = { charge_t: 26.46, ceiling_per_h: 7.2, normal_per_h: 6.5 };
		expect(ceilingDefaultHint(charging)).toBe(
			`Oxygen sets furnace demand. Default ceiling: ${formatQuantity(7.2, 2, 'charges/h')}`
		);
		expect(ceilingDefaultHint(null)).toBe('Oxygen sets furnace demand. Default: the configured ceiling');
		const t = formatQuantity(26.46, 2, 't');
		expect(ceilingCaption(26.46, 7.2, 6.25)).toBe(
			`Today ${formatQuantity(6.25, 2, 'charges/h')} · ${t} per charge · total ${formatQuantity(190.512, 1, 't/h')} non-coke`
		);
		expect(ceilingCaption(26.46, null)).toBe(`${t} per charge · no ceiling`);
		expect(ceilingCaption(null, 7.2)).toBe('');
		expect(
			chargingTodayTitle({
				start: '2026-12-08T16:29:49Z',
				end: '2026-12-09T16:26:25Z',
				charges: 150,
				charges_per_h: 6.25,
				non_coke_t_per_charge: 26.34
			})
		).toBe(
			`Charge record: 150 charges in the 24 h to 21:56 IST; ${formatQuantity(26.34, 2, 't')} non-coke per charge`
		);
		expect(oxygenFlow(0.0557, 109000)).toBeCloseTo((109000 * 0.0557) / 1.0557, 6);
		const recent = {
			read_at: '2026-12-08T08:00:00Z',
			controls: {
				o2_per_air: {
					key: 'o2_per_air',
					label: 'O₂ per air',
					unit: 'Nm³ O₂/Nm³ air',
					held: true,
					value: 0.0557,
					source: 'last 1 h',
					window_start: '2026-12-08T07:00:00Z',
					window_end: '2026-12-08T08:00:00Z',
					levels: []
				},
				hot_blast_nm3h: { key: 'hot_blast_nm3h', held: false, value: 109000, source: 'last 1 h', levels: [] }
			}
		} as unknown as Parameters<typeof oxygenHint>[0];
		expect(oxygenHint(recent, null, null, false)).toBe('Now 0.0557 Nm³ O₂/Nm³ air, 5,751 Nm³/h (last 1 h)');
		expect(cascadeNote(recentControl(recent, 'o2_per_air'))).toBe('Recent value: last 1 h, 12:30–13:30 IST');
		expect(oxygenHint(recent, 0.065, 0.065, true)).toBe(
			'Now 0.0557 Nm³ O₂/Nm³ air, 5,751 Nm³/h (last 1 h); the maximum is ' +
				'6,653 Nm³/h at the recent blast; last run maximum 0.0650 Nm³ O₂/Nm³ air'
		);
		expect(oxygenHint(null, null, null, false)).toBe(OXYGEN_FIELD.emptyHint);
	});

	it('hints carry the shown run’s values and today’s medians', () => {
		const c = step2.case!;
		expect(caseValue(c, 'hmt_c')).toBe(1470);
		expect(caseValue(c, 'slag_max_kg_thm')).toBe(340);
		expect(fieldHint(THERMAL_FIELDS[0]!, 1470, true)).toBe('Last run set 1,470 °C');
		// user decision 9 Dec 2026: "Default: …", no "in the shown run"
		expect(fieldHint(THERMAL_FIELDS[0]!, 1470, false)).toBe('Default: 1,470 °C');
		const b2min = SLAG_LIMIT_FIELDS.find((f) => f.key === 'cao_sio2_min')!;
		expect(fieldHint(b2min, 1.05, false, 1.08)).toBe('Default: 1.05; today 1.08');
		expect(fieldHint(THERMAL_FIELDS[0]!, null, false)).toBe('Default: the configured value');
	});

	it('field bounds are the API’s', () => {
		const schemas = openapi.components.schemas as Record<
			string,
			{ properties: Record<string, { anyOf?: { minimum?: number; maximum?: number }[] }> }
		>;
		const bounds = (schema: string, key: string) => {
			const p = schemas[schema]!.properties[key]!;
			const n = (p.anyOf ?? []).find((x) => x.minimum !== undefined || x.maximum !== undefined) ?? {};
			return [n.minimum, n.maximum];
		};
		for (const f of [...THERMAL_FIELDS, ...CONTROL_FIELDS])
			expect([f.min, f.max]).toEqual(bounds('OptimiserSettings', f.key));
		for (const f of [OXYGEN_FIELD, CHARGES_CEILING_FIELD, ...SLAG_LIMIT_FIELDS, ...PROCESS_LIMIT_FIELDS])
			expect([f.min, f.max]).toEqual(bounds('OptimiserLimits', f.key));
		expect([PRODUCTION_FIELD.min, PRODUCTION_FIELD.max]).toEqual(
			bounds('OptimiserRunParams', 'production_t_d')
		);
	});
});

describe('controls used (user decision 1 Dec 2026)', () => {
	it('each held control with its max pushable value and source; computed blast against its limit', () => {
		const rows = controlRows(step2.controls);
		const by = Object.fromEntries(rows.map((r) => [r.key, r]));
		expect(rows.map((r) => r.kind)).toEqual([...Array(5).fill('held'), ...Array(4).fill('computed')]);
		expect(by.hbt_c!.used).toBe('1,188\u00a0°C (max 1,230\u00a0°C)');
		expect(by.hbt_c!.by).toBe('Hot-blast temperature max');
		expect(by.hbt_c!.source).toBe('set for this run');
		expect(by.hbt_c!.window).toBe('set for this run');
		expect(by.hbt_c!.cascade).toBe(''); // a value set for the run lists no spans
		expect(by.steam_t_h!.used).toBe('0.00\u00a0t/h (max 1.81\u00a0t/h)');
		expect(by.steam_t_h!.by).toBe('RAFT min');
		expect(by.steam_t_h!.cascade).toBe(
			'last 1 h, last 3 h, last 8 h: not read for the reference yard; 14-day median: not in the 14-day record'
		);
		expect(by.o2_per_air!.note).toMatch(/^enrichment tag 4\.16 %/);
		expect(by.raft_c!.used).toBe(`2,212\u00a0°C (band ${formatRange(2100, 2350)}\u00a0°C)`);
		expect(by.raft_c!.state).toBe('ok');
		// the case report's Step 2 (controls as given, no blast rows) needs more blast than the pressure allows
		expect(by.hot_blast_nm3h!.state).toBe('over');
		expect(by.hot_blast_pressure_bar_g!.source).toBe('computed by the plan');
		expect(by.hot_blast_pressure_bar_g!.window).toBe('');
		expect(step2.controls_mode).toBe('limits');
	});

	it('spans with one reason are listed together, only those before the span used', () => {
		const spans = [
			{ level: 'last 1 h', reason: 'not steady (PCI range 41 > 30 kg/tHM)' },
			{ level: 'last 3 h', reason: 'not steady (PCI range 41 > 30 kg/tHM)' },
			{ level: 'last 8 h', reason: null },
			{ level: '14-day median', reason: null }
		];
		expect(cascadeText(spans, 'last 8 h')).toBe('last 1 h, last 3 h: not steady (PCI range 41 > 30 kg/tHM)');
		expect(cascadeText(spans, 'last 1 h')).toBe('');
		expect(cascadeText(spans, 'set for this run')).toBe('');
	});

	it('the form hint gives the recent value and its span, then the shown run’s', () => {
		const spec = CONTROL_FIELDS[0]!;
		const recent = {
			read_at: '2026-12-01T15:40:00Z',
			controls: {
				hbt_c: {
					key: 'hbt_c',
					label: 'Hot-blast temperature',
					unit: '°C',
					held: true,
					value: 1182,
					source: 'last 1 h',
					window_start: '2026-12-01T14:40:00Z',
					window_end: '2026-12-01T15:40:00Z',
					levels: []
				}
			}
		} as unknown as Parameters<typeof controlHint>[1];
		expect(controlHint(spec, recent, 1188.4, true)).toBe(
			'Now 1,182\u00a0°C (last 1 h); last run set 1,188\u00a0°C'
		);
		expect(controlHint(spec, null, null, false)).toBe('Default: the recent value');
	});

	it('a fixed production beyond the blast limits gives the production they allow', () => {
		const r = {
			...step2,
			plan: null,
			status: 'infeasible',
			production_target_t_d: 2400,
			attainable: {
				production_t_d: 2365.4,
				breaks: ['Hot-blast pressure', 'Hot blast'],
				limited_by: ['blast pressure', 'blast volume', 'CaO/SiO₂ max'],
				cost_rs_thm: 30412.2,
				coke_dry_kg_thm: 296.81,
				blast_nm3h: 117800,
				hot_blast_pressure_needed_bar_g: 2.85
			}
		} as unknown as OptimiserResult;
		const t = attainableText(r)!;
		expect(t.title).toBe('2,400\u00a0t/d breaks the hot-blast pressure, hot blast limits');
		expect(t.lines[0]).toBe(
			'With the same controls the limits allow 2,365\u00a0t/d, limited by blast pressure, blast volume, CaO/SiO₂ max.'
		);
		expect(t.lines[1]).toMatch(/^There: cost 30,412\u00a0Rs\/tHM, coke 296\.8\u00a0kg\/tHM dry/);
		expect(attainableText(step2)).toBeNull();
	});
});

describe('operator inputs', () => {
	const doc: OperatorInputsDocument = {
		ore_editor: {
			selected_ore_ids: ['ore_1', 'sinter_3'],
			rows: {
				ore_1: { price_rs_per_mt: 4200, min_share_pct: 0, max_share_pct: 20 },
				sinter_3: { price_rs_per_mt: 8700, min_share_pct: 55, max_share_pct: 70 },
				ore_6: { price_rs_per_mt: 5100 }
			}
		},
		flux_editor: { rows: { limestone: { price_rs_per_mt: 1500, stock_mt: 800, max_qty_mt: 100 } } },
		fuel_ash_editor: {
			rows: { coke: { price_rs_per_mt: 31992, ash_pct: 13.2 }, pci: { price_rs_per_mt: 22120 } }
		}
	};

	it('rows: offered materials, prices and bounds', () => {
		const rows = oreInputRows(doc, step2);
		expect(rows.map((r) => [r.id, r.offered])).toEqual([
			['ore_1', true],
			['sinter_3', true],
			['ore_6', false]
		]);
		expect(fluxInputRows(doc, step2)[0]).toMatchObject({
			name: 'Limestone',
			price: 1500,
			stock: 800,
			max: 100
		});
		expect(fuelPrices(doc)).toEqual({ coke: 31992, nut_coke: null, pci: 22120 });
	});

	it('sections: the whole section with the edited row replaced, other fields kept', () => {
		const ore = oreSection(doc, {
			id: 'ore_6',
			name: 'x',
			offered: true,
			price: 5000,
			min: 0,
			max: 10,
			stock: null
		});
		expect(ore.selected_ore_ids).toEqual(['ore_1', 'sinter_3', 'ore_6']);
		expect(ore.rows!['ore_6']).toEqual({ price_rs_per_mt: 5000, min_share_pct: 0, max_share_pct: 10 });
		expect(ore.rows!['sinter_3']).toEqual(doc.ore_editor!.rows!['sinter_3']);
		const off = oreSection(doc, {
			id: 'ore_1',
			name: 'x',
			offered: false,
			price: 4200,
			min: 0,
			max: 20,
			stock: null
		});
		expect(off.selected_ore_ids).toEqual(['sinter_3']);
		const flux = fluxSection(doc, {
			id: 'limestone',
			name: 'L',
			offered: true,
			price: 1600,
			min: null,
			max: 90,
			stock: 700
		});
		expect(flux.rows!['limestone']).toEqual({
			price_rs_per_mt: 1600,
			stock_mt: 700,
			min_qty_mt: null,
			max_qty_mt: 90
		});
		const fuel = fuelSection(doc, { coke: 32000, nut_coke: 26000, pci: 22120 });
		expect(fuel.rows!['coke']).toEqual({ price_rs_per_mt: 32000, ash_pct: 13.2 });
		expect(fuel.rows!['nut_coke']).toEqual({ price_rs_per_mt: 26000 });
	});

	it('ore stock entered by hand: saved when given, removed when emptied, kept otherwise', () => {
		const base = { id: 'ore_6', name: 'x', offered: true, price: 5000, min: 0, max: 10, stock: 1700 };
		const entered = oreSection(doc, { ...base, stockEntry: 1700 });
		expect(entered.rows!['ore_6']).toMatchObject({ stock_mt: 1700 });
		const withEntry: OperatorInputsDocument = {
			...doc,
			ore_editor: {
				...doc.ore_editor!,
				rows: {
					...doc.ore_editor!.rows,
					ore_6: { price_rs_per_mt: 5000, stock_mt: 1700, stock_at: '2026-12-22T10:30:00+00:00' }
				}
			}
		};
		const priceOnly = oreSection(withEntry, { ...base, price: 5100 });
		expect(priceOnly.rows!['ore_6']).toMatchObject({
			price_rs_per_mt: 5100,
			stock_mt: 1700,
			stock_at: '2026-12-22T10:30:00+00:00'
		});
		const removed = oreSection(withEntry, { ...base, stockEntry: null });
		expect(removed.rows!['ore_6']).not.toHaveProperty('stock_mt');
		expect(removed.rows!['ore_6']).not.toHaveProperty('stock_at');
		expect(rowProblems({ ...base, stock: -1 }, 'ore')).toContain('The stock cannot be negative.');
	});

	it('dust entries of the run form go into the request, in force otherwise', () => {
		const form = defaultForm('step2');
		expect(dustStreamsSet(form)).toEqual([]);
		expect(runParams(form).dust).toBeUndefined();
		form.dust = { bf_gas_dust: { kg_per_charge: 480, cao_pct: null }, gcp_dust: {} };
		expect(dustStreamsSet(form)).toEqual(['bf_gas_dust']);
		expect(runParams(form).dust).toEqual({ bf_gas_dust: { kg_per_charge: 480 } });
		form.dust['dust_catcher'] = { enabled: true };
		expect(runParams(form).dust).toEqual({
			bf_gas_dust: { kg_per_charge: 480 },
			dust_catcher: { enabled: true }
		});
		const row = dustInputRows(doc, step2)[0]!;
		const merged = dustRowWithOverrides(row, { kg_per_charge: 480, cao_pct: 6, enabled: false });
		expect([merged.kgPerCharge, merged.cao, merged.mgo, merged.enabled]).toEqual([480, 6, 3.57, false]);
		expect(dustRowWithOverrides(row, undefined)).toBe(row);
	});

	it('dust rows: the run’s streams with the saved row on top; the section replaces one row', () => {
		const rows = dustInputRows(doc, step2);
		expect(rows.map((r) => [r.id, r.enabled, r.kgPerCharge, r.cao])).toEqual([
			['bf_gas_dust', true, 530, 5.63],
			['dust_catcher', false, 229, 2.04],
			['gcp_dust', false, 235, 2.11]
		]);
		expect(rows[0]!.source).toMatch(/burden sheet/);
		const saved: OperatorInputsDocument = {
			...doc,
			dust_editor: { rows: { bf_gas_dust: { quantity_kg_per_charge: 480, cao_pct: 6, source: 'manual' } } }
		};
		const inForce = dustInputRows(saved, step2)[0]!;
		expect([inForce.kgPerCharge, inForce.cao, inForce.mgo, inForce.source]).toEqual([
			480,
			6,
			3.57,
			'Saved operator inputs'
		]);
		const section = dustSection(saved, { ...inForce, kgPerCharge: 500, enabled: true });
		expect(section.rows!['bf_gas_dust']).toMatchObject({
			enabled: true,
			rate_basis: 'kg_per_charge',
			quantity_kg_per_charge: 500,
			cao_pct: 6,
			mgo_pct: 3.57,
			source: 'manual'
		});
		expect(dustProblems({ ...inForce, kgPerCharge: -1, cao: 120 })).toEqual([
			'The dust per charge cannot be negative.',
			'The CaO must be within 0–100 %.',
			'The analysis adds up to more than 100 % of the dry dust.'
		]);
		expect(dustProblems(inForce)).toEqual([]);
		expect(dustInputRows(null, null)).toEqual([]);
	});

	it('refuses what the optimisers cannot use', () => {
		const row = { id: 'a', name: 'a', offered: true, price: -1, min: 30, max: 20, stock: -5 };
		expect(rowProblems(row, 'ore')).toEqual([
			'The price cannot be negative.',
			'The stock cannot be negative.',
			'The lower bound is above the upper bound.'
		]);
		expect(rowProblems({ ...row, price: 1, min: 0, max: 120, stock: 0 }, 'ore')).toEqual([
			'The upper bound must be within 0–100 %.'
		]);
		expect(rowProblems(row, 'flux')).toContain('The stock cannot be negative.');
	});
});
