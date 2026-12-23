/**
 * Burden & Fuel Optimiser page (SV-3.3, #300): pure builders from the twin-api's typed result
 * (`GET /api/optimiser/runs/{id}/result`), the reference (`GET /api/optimiser/reference`) and the operator inputs
 * (`GET /api/operator-inputs`) to what the page shows, and from the form to the run request
 * (`POST /api/optimiser/runs`). The layout follows page 11 (`ui/burden_optimiser/sections.py`): overview strip, cost,
 * fuel, slag and charging panels with the plant bands, the blend table beside a donut, the Step 1 frontier, the value
 * of limits. `optimiser.test.ts` checks the builders against page 11's figures on a recorded run
 * (`fixtures/result.json`, `scripts/export_chart_fixtures.py`).
 */
import type { Schemas } from '../api/client.ts';
import type { StatusKind } from '../components/status.ts';
import type { DonutSegment, ScatterSeries } from '../charts/xy.ts';
import { formatNumber, formatQuantity, formatRange, isNumber } from '../format/number.ts';
import { istTime } from '../time/format.ts';

export type OptimiserResult = Schemas['OptimiserResult'];
export type PlanView = Schemas['PlanView'];
export type Reference = Schemas['OptimiserReference'];
export type RunParams = Schemas['OptimiserRunParams'];
export type RunSummary = Schemas['OptimiserRunSummary'];
export type RunLookup = Schemas['RunLookup'];
export type CommentaryView = Schemas['CommentaryView'];
export type OperatorInputsView = Schemas['OperatorInputsView'];
export type OperatorInputsDocument = Schemas['OperatorInputsDocument'];
export type RunCase = Schemas['RunCase'];
export type ControlUsed = Schemas['ControlUsed'];
export type Attainable = Schemas['Attainable'];
export type RecentControlsNow = Schemas['RecentControlsNow'];
/** The furnace's last 24 h: slag analyses and charging rate (`GET /api/optimiser/today`). */
export type PlantToday = Schemas['PlantToday'];
export type Mode = RunParams['mode'];
export type OmegaMode = RunParams['omega_mode'];

/** Rs/tHM changes below this are "the same" (page 11's tolerance on cost deltas). */
export const COST_TOL = 0.5;
/** Flux below this, kg/tHM, is left out of the comparison tables (`scenarios.TRACE_KG`). */
export const TRACE_KG = 0.5;
/** Shares at or below this, % wet, are not part of a blend (`scenarios.blend_compare_table`). */
export const SHARE_MIN = 0.05;

export const MODES: { id: Mode; label: string; short: string; note: string }[] = [
	{
		id: 'step2',
		label: 'Fixed production',
		short: 'Fixed',
		note: 'Cheapest blend at a production target with the recent controls, held to the blast limits; next to the ore + flux-only answer and today’s charged blend.'
	},
	{
		id: 'step1',
		label: 'Cheapest production level',
		short: 'Cheapest',
		note: 'Ore + flux + fuel cost against production at the recent controls under the day’s limits: the cheapest level and the ceiling.'
	},
	{
		id: 'max_production',
		label: 'Maximum production',
		short: 'Maximum',
		note: 'Blend at the production ceiling with the recent controls held; the result gives each control’s max pushable value.'
	}
];
export const MODE_LABEL: Record<Mode, string> = {
	step1: 'Cheapest production level',
	step2: 'Fixed production',
	max_production: 'Maximum production'
};
export const OMEGA_LABEL: Record<OmegaMode, string> = { strata: 'STRATA-ω', fixed: 'Fixed-ω' };

/** Typical run time, s (SV-1.8 measurements; Fixed-ω from the case report through the API). */
export function expectedSeconds(mode: Mode, omega: OmegaMode): number {
	if (omega === 'fixed') return mode === 'step2' ? 10 : mode === 'max_production' ? 120 : 180;
	return mode === 'step2' ? 75 : mode === 'max_production' ? 300 : 1200;
}

// ------------------------------------------------------------------------------------------------ form

export interface FieldSpec {
	key: string;
	label: string;
	unit: string;
	digits: number;
	step: number;
	min: number;
	max: number;
	/** Hint of an empty field before a run is shown (else the generic page-11 default). */
	emptyHint?: string;
}

/** Thermal target and fixed fuels (`OptimiserSettings`; bounds as the API's, checked in the tests). */
export const THERMAL_FIELDS: FieldSpec[] = [
	{ key: 'hmt_c', label: 'Hot-metal temperature', unit: '°C', digits: 0, step: 5, min: 1400, max: 1600 },
	{ key: 'hm_si_pct', label: 'Hot-metal Si', unit: '%', digits: 2, step: 0.01, min: 0.1, max: 1.5 },
	{
		key: 'pci_kg_thm',
		label: 'PCI, dry',
		unit: 'kg/tHM',
		digits: 0,
		step: 1,
		min: 0,
		max: 260,
		emptyHint: 'Default: the recent coal rate, dry'
	},
	{
		key: 'nut_coke_kg_thm',
		label: 'Nut coke, dry',
		unit: 'kg/tHM',
		digits: 0,
		step: 1,
		min: 0,
		max: 150,
		emptyHint: 'Default: 70 kg/tHM dry'
	},
	{
		key: 'blast_moisture_g_nm3',
		label: 'Blast moisture',
		unit: 'g/Nm³',
		digits: 1,
		step: 0.1,
		min: 0,
		max: 40
	}
];

/** Controls every mode holds (`OptimiserSettings`; user decision 1 Dec 2026): empty = the recent value (1 h, else
 * 3 h, 8 h, 14-day median). The hot-blast pressure is not held: the plan computes the pressure its blast needs and
 * keeps it within the hot-blast pressure and pressure-drop limits. PCI is a thermal field. Oxygen is its own field
 * (`OXYGEN_FIELD`). */
export const CONTROL_FIELDS: FieldSpec[] = [
	{ key: 'hbt_c', label: 'Hot-blast temperature', unit: '°C', digits: 0, step: 5, min: 900, max: 1300 },
	{
		key: 'top_pressure_bar_g',
		label: 'Top pressure',
		unit: 'bar g',
		digits: 2,
		step: 0.01,
		min: 0.5,
		max: 2.5
	},
	{
		key: 'steam_t_h',
		label: 'Steam injection',
		unit: 't/h',
		digits: 2,
		step: 0.1,
		min: 0,
		max: 20,
		emptyHint: 'Default: the recent steam tag'
	}
];

/** Oxygen, one setting (`OptimiserLimits.o2_per_air_max`; user decision 8 Dec 2026): empty = the recent O₂ per air,
 * held; a value = the most the plant may use, and the plan raises O₂ per air from the recent value up to it when the
 * production or the blast limits need it. The oxygen flow follows the air at that ratio. */
export const OXYGEN_FIELD: FieldSpec = {
	key: 'o2_per_air_max',
	label: 'Oxygen per air, max',
	unit: 'Nm³ O₂/Nm³ air',
	digits: 4,
	step: 0.001,
	min: 0,
	max: 0.12,
	emptyHint: 'Default: the recent value, held'
};

/** Ceiling on the charges per hour (`OptimiserLimits.charges_ceiling_per_h`; user decision 9 Dec 2026, advanced
 * settings): the charges are a result of the oxygen and the blast up to a ceiling above the normal rate (FLOW-12,
 * 6.5 charges/h) that binds only now and then. Empty = the configured ceiling (`burden_optimiser.yml`, 7.2). */
export const CHARGES_CEILING_FIELD: FieldSpec = {
	key: 'charges_ceiling_per_h',
	label: 'Charges per hour, ceiling',
	unit: 'charges/h',
	digits: 2,
	step: 0.05,
	min: 3,
	max: 12,
	emptyHint: 'Default: the configured ceiling'
};

/** Hint under the ceiling field (user decision 9 Dec 2026, minimal text): `Oxygen sets furnace demand. Default
 * ceiling: 7.20 charges/h`. */
export function ceilingDefaultHint(charging: Reference['charging'] | null | undefined): string {
	const c = charging?.ceiling_per_h;
	return `Oxygen sets furnace demand. ${isNumber(c) ? `Default ceiling: ${formatQuantity(c, 2, 'charges/h')}` : 'Default: the configured ceiling'}`;
}

/** The read-only caption under the ceiling: today's charging rate (charge record, last 24 h), the non-coke burden per
 * charge the run uses and the tonnes per hour the ceiling lets through (ceiling × charge size), recomputed as the
 * entry changes: `Today 6.25 charges/h · 26.46 t per charge · total 190.5 t/h non-coke`. Empty without a part. */
export function ceilingCaption(
	chargeT: number | null | undefined,
	ceiling: number | null | undefined,
	todayPerH?: number | null
): string {
	const parts: string[] = [];
	if (isNumber(todayPerH)) parts.push(`Today ${formatQuantity(todayPerH, 2, 'charges/h')}`);
	if (isNumber(chargeT)) {
		parts.push(`${formatQuantity(chargeT, 2, 't')} per charge`);
		parts.push(
			isNumber(ceiling) ? `total ${formatQuantity(ceiling * chargeT, 1, 't/h')} non-coke` : 'no ceiling'
		);
	}
	return parts.join(' · ');
}

/** Tooltip of today's charging rate: where it comes from. */
export function chargingTodayTitle(today: PlantToday['charging'] | null | undefined): string | undefined {
	if (!today) return undefined;
	const per = isNumber(today.non_coke_t_per_charge)
		? `; ${formatQuantity(today.non_coke_t_per_charge, 2, 't')} non-coke per charge`
		: '';
	return `Charge record: ${today.charges} charges in the 24 h to ${istTime(new Date(Date.parse(today.end)))} IST${per}`;
}

/** Form fields whose empty value is the recent-controls cascade (`GET /api/optimiser/recent-controls`). */
export const RECENT_KEYS: readonly string[] = ['hbt_c', 'top_pressure_bar_g', 'steam_t_h', 'pci_kg_thm'];

/** Slag limits, every mode (`OptimiserLimits`). The charges per hour are a result, not a limit (user decision
 * 8 Dec 2026): the furnace takes the charges its oxygen and blast smelt. */
export const SLAG_LIMIT_FIELDS: FieldSpec[] = [
	{ key: 'slag_max_kg_thm', label: 'Slag rate, max', unit: 'kg/tHM', digits: 0, step: 5, min: 200, max: 500 },
	{ key: 'top_gas_min_c', label: 'Top gas, min', unit: '°C', digits: 0, step: 5, min: 50, max: 250 },
	{ key: 'cao_sio2_min', label: 'CaO/SiO₂, min', unit: '', digits: 2, step: 0.01, min: 0.8, max: 1.5 },
	{ key: 'cao_sio2_max', label: 'CaO/SiO₂, max', unit: '', digits: 2, step: 0.01, min: 0.8, max: 1.5 },
	{ key: 'al2o3_max_pct', label: 'Al₂O₃, max', unit: '%', digits: 1, step: 0.5, min: 10, max: 30 },
	{ key: 'mgo_min_pct', label: 'MgO, min', unit: '%', digits: 1, step: 0.1, min: 3, max: 15 },
	{ key: 'mgo_al2o3_min', label: 'MgO/Al₂O₃, min', unit: '', digits: 3, step: 0.005, min: 0.1, max: 1 }
];

/** Blast and gas limits of every mode (`OptimiserLimits`), with the key of today's median: a fixed production is held
 * to the hot blast, hot-blast pressure and pressure-drop limits; the temperature and top-pressure limits set the max
 * pushable value of each held control. Oxygen is one setting (`OXYGEN_FIELD`), not a limit here. */
export const PROCESS_LIMIT_FIELDS: (FieldSpec & { today?: keyof Schemas['TodayPoint'] })[] = [
	{
		key: 'blast_max_nm3h',
		label: 'Hot blast, max',
		unit: 'Nm³/h',
		digits: 0,
		step: 500,
		min: 50000,
		max: 200000,
		today: 'hot_blast_nm3h'
	},
	{
		key: 'hbt_max_c',
		label: 'Hot-blast temperature, max',
		unit: '°C',
		digits: 0,
		step: 5,
		min: 900,
		max: 1350,
		today: 'hbt_c'
	},
	{
		key: 'hot_blast_pressure_max_bar_g',
		label: 'Hot-blast pressure, max',
		unit: 'bar g',
		digits: 2,
		step: 0.01,
		min: 1,
		max: 4,
		today: 'hot_blast_pressure_bar_g'
	},
	{
		key: 'dp_max_bar',
		label: 'Pressure drop, max',
		unit: 'bar',
		digits: 2,
		step: 0.01,
		min: 0.5,
		max: 2.5,
		today: 'dp_bar'
	},
	{
		key: 'top_pressure_min_bar_g',
		label: 'Top pressure, min',
		unit: 'bar g',
		digits: 2,
		step: 0.01,
		min: 0.5,
		max: 2.5,
		today: 'top_pressure_bar_g'
	},
	{
		key: 'top_pressure_max_bar_g',
		label: 'Top pressure, max',
		unit: 'bar g',
		digits: 2,
		step: 0.01,
		min: 0.5,
		max: 2.5,
		today: 'top_pressure_bar_g'
	},
	{
		key: 'raft_min_c',
		label: 'RAFT, min',
		unit: '°C',
		digits: 0,
		step: 10,
		min: 1800,
		max: 2600,
		today: 'raft_c'
	},
	{
		key: 'raft_max_c',
		label: 'RAFT, max',
		unit: '°C',
		digits: 0,
		step: 10,
		min: 1800,
		max: 2600,
		today: 'raft_c'
	}
];

export const PRODUCTION_FIELD: FieldSpec = {
	key: 'production_t_d',
	label: 'Hot-metal target',
	unit: 't/d',
	digits: 0,
	step: 10,
	min: 1500,
	max: 3000
};

/** What the operator sets on the page; null = page 11's default at run time. */
export interface RunForm {
	mode: Mode;
	omega_mode: OmegaMode;
	certainty: RunParams['certainty'];
	risk_k: number;
	calibration: RunParams['calibration'];
	yard: RunParams['yard'];
	production_t_d: number | null;
	settings: Record<string, number | null>;
	limits: Record<string, number | null>;
	/** Top-gas dust entries for this run by stream id (page 11's dust editor applied to the run); an empty field
	 * keeps the value in force. */
	dust: Record<string, DustOverride>;
}

export type DustOverride = Partial<Schemas['OptimiserDustStream']>;

/** The dust fields of the run form (API names of `OptimiserDustStream`), in the editor's order. */
export const DUST_FIELDS: FieldSpec[] = [
	{ key: 'kg_per_charge', label: 'Dust per charge, wet', unit: 'kg', min: 0, max: 5000, step: 10, digits: 0 },
	{ key: 'cao_pct', label: 'CaO of the dry dust', unit: '%', min: 0, max: 100, step: 0.1, digits: 2 },
	{ key: 'mgo_pct', label: 'MgO', unit: '%', min: 0, max: 100, step: 0.1, digits: 2 },
	{ key: 'sio2_pct', label: 'SiO₂', unit: '%', min: 0, max: 100, step: 0.1, digits: 2 },
	{ key: 'al2o3_pct', label: 'Al₂O₃', unit: '%', min: 0, max: 100, step: 0.1, digits: 2 },
	{ key: 'fe_pct', label: 'Fe', unit: '%', min: 0, max: 100, step: 0.1, digits: 2 }
];

/** The dust row's value in force for a form field (`DUST_FIELDS` key -> `DustRow` property). */
export const DUST_ROW_KEY: Record<string, keyof DustRow> = {
	kg_per_charge: 'kgPerCharge',
	cao_pct: 'cao',
	mgo_pct: 'mgo',
	sio2_pct: 'sio2',
	al2o3_pct: 'al2o3',
	fe_pct: 'fe',
	moisture_pct: 'moisture'
};

/** The dust streams the form sets anything for. */
export function dustStreamsSet(form: Pick<RunForm, 'dust'>): string[] {
	return Object.entries(form.dust ?? {})
		.filter(([, o]) => Object.values(o).some((v) => v !== null && v !== undefined))
		.map(([id]) => id);
}

/** A stream's row in force with the form's entries laid over (what the run would deduct; also what *Save as operator
 * inputs* writes). */
export function dustRowWithOverrides(row: DustRow, over: DustOverride | undefined): DustRow {
	if (!over) return row;
	const out = { ...row };
	if (typeof over.enabled === 'boolean') out.enabled = over.enabled;
	for (const [api, prop] of Object.entries(DUST_ROW_KEY)) {
		const v = over[api as keyof DustOverride];
		if (isNumber(v)) (out as Record<string, unknown>)[prop] = v;
	}
	return out;
}

export function defaultForm(mode: Mode = 'step2'): RunForm {
	return {
		mode,
		omega_mode: 'strata', // STRATA-ω is the default (issue #336; Fixed-ω from 11 Nov 2026), Fixed-ω for admins
		certainty: 'low',
		risk_k: 0,
		calibration: 'day',
		yard: 'live',
		production_t_d: null,
		settings: {},
		limits: {},
		dust: {}
	};
}

function setValues(values: Record<string, number | null>, specs: FieldSpec[]): Record<string, number> {
	const out: Record<string, number> = {};
	for (const s of specs) {
		const v = values[s.key];
		if (isNumber(v)) out[s.key] = v;
	}
	return out;
}

/**
 * The run request of the form: only the values the operator set (the rest stay the defaults: the recent controls, the
 * register's limits). Every mode holds the controls and checks the blast and gas limits (user decision 1 Dec 2026).
 */
export function runParams(form: RunForm): RunParams {
	const process = form.mode !== 'step2';
	const settings = setValues(form.settings, [...THERMAL_FIELDS, ...CONTROL_FIELDS]);
	const limits = setValues(form.limits, [
		OXYGEN_FIELD,
		CHARGES_CEILING_FIELD,
		...SLAG_LIMIT_FIELDS,
		...PROCESS_LIMIT_FIELDS
	]);
	const params: RunParams = {
		mode: form.mode,
		omega_mode: form.omega_mode,
		certainty: form.omega_mode === 'strata' ? form.certainty : 'any',
		risk_k: form.omega_mode === 'strata' ? form.risk_k : 0,
		auto: false,
		calibration: form.calibration,
		yard: form.yard,
		controls: 'held' // recent controls held in every mode (user decision 1 Dec 2026)
	};
	if (!process && isNumber(form.production_t_d)) params.production_t_d = form.production_t_d;
	if (Object.keys(settings).length) params.settings = settings;
	if (Object.keys(limits).length) params.limits = limits;
	const dust: Record<string, DustOverride> = {};
	for (const id of dustStreamsSet(form)) {
		const o = form.dust[id] ?? {};
		const entry: DustOverride = {};
		if (typeof o.enabled === 'boolean') entry.enabled = o.enabled;
		for (const f of DUST_FIELDS) {
			const v = o[f.key as keyof DustOverride];
			if (isNumber(v)) (entry as Record<string, unknown>)[f.key] = v;
		}
		if (Object.keys(entry).length) dust[id] = entry;
	}
	if (Object.keys(dust).length) params.dust = dust;
	return params;
}

/** Fields the operator set, for "n values set" next to each group. */
export function countSet(values: Record<string, number | null>, specs: FieldSpec[]): number {
	return specs.filter((s) => isNumber(values[s.key])).length;
}

/** A value with its unit, or the number alone for a ratio. */
export function quantity(value: number | null | undefined, digits: number, unit: string): string {
	return unit ? formatQuantity(value, digits, unit) : formatNumber(value, digits);
}

/** Hint under a form field (user decision 9 Dec 2026, minimal text): the default the shown run took (`Default:
 * 1,470 °C`) or the value its request set (`Last run set 1,470 °C`), and today's median. */
export function fieldHint(
	spec: FieldSpec,
	used: number | null | undefined,
	set: boolean,
	today?: number | null
): string {
	const parts: string[] = [];
	if (isNumber(used))
		parts.push(
			set
				? `Last run set ${quantity(used, spec.digits, spec.unit)}`
				: `Default: ${quantity(used, spec.digits, spec.unit)}`
		);
	if (isNumber(today)) parts.push(`today ${quantity(today, spec.digits, spec.unit)}`);
	return parts.length ? parts.join('; ') : (spec.emptyHint ?? 'Default: the configured value');
}

/** The run's value of a form field (settings, then limits). */
export function caseValue(c: RunCase | null | undefined, key: string): number | null {
	if (!c) return null;
	const v =
		(c.settings as Record<string, number | null | undefined>)[key] ??
		(c.limits as Record<string, unknown>)[key];
	return isNumber(v) ? v : null;
}

// ------------------------------------------------------------------------------------- recent controls

/** Decimals of each control in the form hints and the result's *Controls used* table. */
export const CONTROL_DIGITS: Record<string, number> = {
	hbt_c: 0,
	o2_per_air: 4,
	top_pressure_bar_g: 2,
	pci_kg_thm: 0,
	steam_t_h: 2,
	hot_blast_pressure_bar_g: 2,
	hot_blast_nm3h: 0,
	o2_nm3h: 0,
	raft_c: 0
};

function sentence(text: string): string {
	return text ? text.charAt(0).toUpperCase() + text.slice(1) : text;
}

/** The span a value came from: `last 1 h, 20:10–21:10 IST`, or the level alone (14-day median, set for this run). */
export function spanText(
	source: string,
	start: string | null | undefined,
	end: string | null | undefined
): string {
	if (!start || !end) return source;
	return `${source}, ${istTime(new Date(Date.parse(start)))}–${istTime(new Date(Date.parse(end)))} IST`;
}

/** The recent value of a control (the cascade a run started now would use), or null. */
export function recentControl(
	recent: RecentControlsNow | null | undefined,
	key: string
): Schemas['RecentControl'] | null {
	const c = recent?.controls?.[key];
	return c && isNumber(c.value) ? c : null;
}

/** Hint under a held control: its recent value with the span's name (what an empty field holds), then the shown
 * run's; the span's times are in the hint's title (`cascadeNote`). */
export function controlHint(
	spec: FieldSpec,
	recent: RecentControlsNow | null | undefined,
	used: number | null | undefined,
	set: boolean
): string {
	const parts: string[] = [];
	const c = recentControl(recent, spec.key);
	if (c) parts.push(`Now ${quantity(c.value, spec.digits, spec.unit)} (${c.source})`);
	if (isNumber(used))
		parts.push(`last run ${set ? 'set' : 'held'} ${quantity(used, spec.digits, spec.unit)}`);
	return parts.length ? parts.join('; ') : (spec.emptyHint ?? 'Default: the recent value');
}

/** Why the spans before the one used were not used, spans with the same reason together:
 * `last 1 h, last 3 h: not steady (PCI range 41 > 30 kg/tHM)`. Empty for a value set for the run. */
export function cascadeText(
	spans: readonly { level: string; reason?: string | null }[] | null | undefined,
	used: string
): string {
	if (used === 'set for this run') return '';
	const before: { level: string; reason?: string | null }[] = [];
	for (const s of spans ?? []) {
		if (s.level === used) break;
		before.push(s);
	}
	const groups: { reason: string; levels: string[] }[] = [];
	for (const s of before) {
		if (!s.reason) continue;
		const g = groups.find((x) => x.reason === s.reason);
		if (g) g.levels.push(s.level);
		else groups.push({ reason: s.reason, levels: [s.level] });
	}
	return groups.map((g) => `${g.levels.join(', ')}: ${g.reason}`).join('; ');
}

/** Oxygen at a ratio, Nm³/h: O₂ per air × air, the hot-blast meter including the oxygen (DATA-01). */
export function oxygenFlow(o2PerAir: number, hotBlastNm3h: number): number {
	return (hotBlastNm3h * o2PerAir) / (1 + o2PerAir);
}

/** Hint under the oxygen field (user decision 8 Dec 2026): the recent O₂ per air an empty field holds, with its span
 * and the oxygen flow at the recent hot blast; an entered maximum as oxygen flow at the same blast; the shown run's. */
export function oxygenHint(
	recent: RecentControlsNow | null | undefined,
	entered: number | null | undefined,
	used: number | null | undefined,
	set: boolean
): string {
	const parts: string[] = [];
	const unit = OXYGEN_FIELD.unit;
	const c = recentControl(recent, 'o2_per_air');
	const blast = recentControl(recent, 'hot_blast_nm3h')?.value ?? null;
	const flow = (r: number) =>
		isNumber(blast) ? `, ${formatQuantity(oxygenFlow(r, blast), 0, 'Nm³/h')}` : '';
	if (c && isNumber(c.value)) parts.push(`Now ${quantity(c.value, 4, unit)}${flow(c.value)} (${c.source})`);
	if (isNumber(entered) && isNumber(blast))
		parts.push(
			`the maximum is ${formatQuantity(oxygenFlow(entered, blast), 0, 'Nm³/h')} at the recent blast`
		);
	if (isNumber(used)) parts.push(`last run ${set ? 'maximum' : 'held'} ${quantity(used, 4, unit)}`);
	return parts.length ? parts.join('; ') : (OXYGEN_FIELD.emptyHint ?? '');
}

/** The hint's title: the span the recent value came from with its times, then the spans of the cascade that were
 * not used and why. */
export function cascadeNote(c: Schemas['RecentControl'] | null): string {
	if (!c) return '';
	const why = cascadeText(c.levels, c.source);
	return `Recent value: ${spanText(c.source, c.window_start, c.window_end)}${why ? `. Not used: ${why}` : ''}`;
}

export interface ControlRow {
	key: string;
	label: string;
	kind: 'held' | 'computed';
	/** The value the plan holds or needs, with the max pushable value or the limit in parentheses. */
	used: string;
	/** The limit that sets the max pushable value, or the limit's name. */
	by: string;
	/** Where a held value came from (the span's name); for a computed value, the furnace's recent value. */
	source: string;
	/** The span of a held value with its times (`last 1 h, 21:31–22:31 IST`), the source cell's title; else empty. */
	window: string;
	/** Room to the max pushable value or the limit, in the control's unit (null: none given; negative: above). */
	room: number | null;
	/** ok, at its limit (within 0.2 %), or beyond it (a run on the case report's controls without blast rows). */
	state: 'ok' | 'at' | 'over';
	/** Why spans of the cascade were not used. */
	cascade: string;
	note: string | null;
}

/** Relative room below which a control is at its limit. */
const AT_LIMIT = 0.002;

/** The *Controls used* table (user decision 1 Dec 2026: the values a run holds, each with its max pushable value). */
export function controlRows(controls: readonly ControlUsed[] | null | undefined): ControlRow[] {
	return (controls ?? []).map((c) => {
		const d = CONTROL_DIGITS[c.key] ?? 2;
		const q = (v: number | null | undefined) => quantity(v, d, c.unit);
		const room = isNumber(c.value) && isNumber(c.max_value) ? c.max_value - c.value : null;
		const lowRoom =
			isNumber(c.value) && isNumber(c.min_value) && c.kind === 'computed' ? c.value - c.min_value : null;
		const rel = (r: number | null, ref: number | null | undefined) =>
			r === null ? null : r / Math.max(Math.abs(ref ?? 0), 1e-9);
		const rooms = [rel(room, c.max_value), rel(lowRoom, c.min_value)].filter((x): x is number => x !== null);
		const state: ControlRow['state'] = rooms.some((x) => x < -AT_LIMIT)
			? 'over'
			: rooms.some((x) => x < AT_LIMIT)
				? 'at'
				: 'ok';
		let bracket = '';
		if (c.kind === 'held' && isNumber(c.max_value)) bracket = ` (max ${q(c.max_value)})`;
		else if (c.kind === 'computed' && isNumber(c.min_value) && isNumber(c.max_value))
			bracket = ` (band ${formatRange(c.min_value, c.max_value, d)}${c.unit ? `\u00a0${c.unit}` : ''})`;
		else if (c.kind === 'computed' && isNumber(c.max_value)) bracket = ` (limit ${q(c.max_value)})`;
		const source =
			c.kind === 'held'
				? c.source
				: isNumber(c.today)
					? `furnace ${q(c.today)} (${c.today_source ?? 'recent'})`
					: 'computed by the plan';
		return {
			key: c.key,
			label: c.label,
			kind: c.kind,
			used: `${q(c.value)}${bracket}`,
			by: c.max_by ? sentence(c.max_by) : '—',
			source,
			window: c.kind === 'held' ? spanText(c.source, c.window_start, c.window_end) : '',
			room,
			state,
			cascade: c.kind === 'held' ? cascadeText(c.spans, c.source) : '',
			note: c.note ?? null
		};
	});
}

/** The notice of a fixed production the blast limits do not allow, with the production they allow at the same
 * controls; null when the run has none. */
export function attainableText(result: OptimiserResult): { title: string; lines: string[] } | null {
	const a = result.attainable;
	if (!a) return null;
	const target = result.production_target_t_d;
	const breaks = a.breaks?.length ? a.breaks.join(', ').toLowerCase() : 'a blast limit';
	const title = `${isNumber(target) ? formatQuantity(target, 0, 't/d') : 'The target'} breaks the ${breaks} limit${(a.breaks?.length ?? 0) > 1 ? 's' : ''}`;
	const lines: string[] = [];
	if (isNumber(a.production_t_d)) {
		lines.push(
			`With the same controls the limits allow ${formatQuantity(a.production_t_d, 0, 't/d')}` +
				(a.limited_by?.length ? `, limited by ${a.limited_by.join(', ')}.` : '.')
		);
		const there = [
			isNumber(a.cost_rs_thm) ? `cost ${formatQuantity(a.cost_rs_thm, 0, 'Rs/tHM')}` : null,
			isNumber(a.coke_dry_kg_thm) ? `coke ${formatQuantity(a.coke_dry_kg_thm, 1, 'kg/tHM')} dry` : null,
			isNumber(a.blast_nm3h) ? `hot blast ${formatQuantity(a.blast_nm3h, 0, 'Nm³/h')}` : null,
			isNumber(a.hot_blast_pressure_needed_bar_g)
				? `hot-blast pressure ${formatQuantity(a.hot_blast_pressure_needed_bar_g, 2, 'bar g')}`
				: null
		].filter(Boolean);
		if (there.length) lines.push(`There: ${there.join(', ')}.`);
	} else {
		lines.push('No production is feasible with the same controls; relax a blast limit or change a control.');
	}
	return { title, lines };
}

// ------------------------------------------------------------------------------------------------ results

/** The plan a result reports and what it is compared with: today's charged blend (Step 2) and the ore + flux-only
 * plan when it differs (page 11's `render_plan_tabs`). */
export function comparisons(result: OptimiserResult): { label: string; plan: PlanView }[] {
	const out: { label: string; plan: PlanView }[] = [];
	const plan = result.plan;
	if (!plan) return out;
	if (result.today_plan) out.push({ label: 'Today', plan: result.today_plan });
	const other = result.ore_flux_plan;
	if (other && Math.abs(other.cost.total_rs_thm - plan.cost.total_rs_thm) >= COST_TOL)
		out.push({ label: 'Ore + flux only', plan: other });
	return out;
}

export interface Tile {
	label: string;
	value: number | null;
	unit: string;
	digits: number;
	note?: string;
	delta?: { value: number | null; label: string; better?: 'up' | 'down' };
	band?: { lo: number; hi: number };
	status?: StatusKind;
	statusLabel?: string;
	/** ± after the value (σ of a STRATA-ω coke). */
	spread?: number | null;
}

const delta = (a: number | null | undefined, b: number | null | undefined): number | null =>
	isNumber(a) && isNumber(b) ? a - b : null;

/** Change against today's blend, or none below the tolerance (page 11's `_delta`). */
function vsToday(value: number | null, tol: number): Tile['delta'] {
	if (value === null || Math.abs(value) < tol) return undefined;
	return { value, label: 'vs today', better: 'down' };
}

/** Today's charged blend minus the plan, Rs/tHM (positive: the plan saves) and lakh Rs/d at the plan's output. */
export function saving(
	plan: PlanView,
	today: PlanView | null | undefined
): { rsThm: number; lakhRsD: number } | null {
	if (!today) return null;
	const rsThm = today.cost.total_rs_thm - plan.cost.total_rs_thm;
	return { rsThm, lakhRsD: (rsThm * plan.production_t_d) / 1e5 };
}

/** Overview strip (page 11's four metrics over a plan). */
export function overviewTiles(result: OptimiserResult, plan: PlanView): Tile[] {
	const today = plan === result.plan ? result.today_plan : null;
	const credit = plan.cost.slag_credit_rs_thm !== 0;
	const tiles: Tile[] = [
		{
			label: credit ? 'Ore + flux + fuel − slag credit' : 'Ore + flux + fuel',
			value: plan.cost.total_rs_thm,
			unit: 'Rs/tHM',
			digits: 0,
			delta: vsToday(delta(plan.cost.total_rs_thm, today?.cost.total_rs_thm), COST_TOL),
			note: 'Ore, flux and fuel at the yard’s prices, less the slag sold (ASM-20).'
		},
		{
			label: 'Production',
			value: plan.production_t_d,
			unit: 't/d',
			digits: 0,
			note: `${formatQuantity(plan.production_t_h, 1, 't/h')} of hot metal`
		},
		{
			label: 'Burden Fe',
			value: plan.burden_fe_wet_pct ?? null,
			unit: '%',
			digits: 1,
			note: `Wet; ${formatQuantity(plan.ferrous_kg_thm, 0, 'kg/tHM')} ferrous`
		},
		// the coke the blend needs: the one coke of the plan panel (issue #336; charged, burnt and modelled coke are
		// on the Live model tab)
		{
			label: 'Plan coke, dry',
			value: plan.fuel.coke_dry_kg_thm,
			unit: 'kg/tHM',
			digits: 1,
			spread: plan.fuel.coke_sigma_kg_thm ?? null,
			delta: vsToday(delta(plan.fuel.coke_dry_kg_thm, today?.fuel.coke_dry_kg_thm), 0.005),
			note: `Required by the blend, two-zone energy balance; ${formatQuantity(plan.fuel.coke_wet_kg_thm, 1, 'kg/tHM')} as charged`
		}
	];
	const s = saving(plan, today);
	const todayT = result.case?.today?.production_t_d ?? null;
	if (s) {
		tiles.push({
			label: 'Against today’s blend',
			value: s.lakhRsD,
			unit: 'lakh Rs/d',
			digits: 1,
			note: `${formatSigned0(s.rsThm)} Rs/tHM at ${formatQuantity(plan.production_t_d, 0, 't/d')}; positive saves`
		});
	} else if (isNumber(todayT) && todayT > 0 && result.mode !== 'step2') {
		tiles.push({
			label: 'Production vs today',
			value: 100 * (plan.production_t_d / todayT - 1),
			unit: '%',
			digits: 1,
			note: `${formatSigned0(plan.production_t_d - todayT)} t/d (${formatNumber(todayT, 0)} to ${formatNumber(plan.production_t_d, 0)})`
		});
	}
	return tiles;
}

function formatSigned0(v: number): string {
	const t = formatNumber(v, 0);
	return v > 0 && t !== '0' ? `+${t}` : t;
}

export interface Cell {
	key: string;
	label: string;
	value: number | null;
	unit: string;
	digits: number;
	delta?: Tile['delta'];
	note?: string;
	/** Plant band of the quantity (slag) or the register band (fuel rate); `label` names it on the band line
	 * (`Plant`, `BAND-01`). */
	band?: { lo: number; hi: number; inside: boolean; label: string };
	/** Today's measured value (slag analyses of the last 24 h), at the right of the band line; `title` = its source. */
	today?: { value: number | null; title?: string };
	strong?: boolean;
}

/** Cost panel: ore, flux, fuel and total with their change from today, and the fuel and credit split. */
export function costCells(plan: PlanView, today?: PlanView | null): { cells: Cell[]; caption: string } {
	const c = plan.cost;
	const t = today?.cost;
	const cell = (key: keyof typeof c, label: string, strong = false): Cell => ({
		key,
		label,
		value: c[key] as number,
		unit: 'Rs/tHM',
		digits: 0,
		delta: vsToday(delta(c[key] as number, t ? (t[key] as number) : null), COST_TOL),
		strong
	});
	const cells = [
		cell('ore_rs_thm', 'Ore'),
		cell('flux_rs_thm', 'Flux'),
		cell('fuel_rs_thm', 'Fuel'),
		cell('total_rs_thm', 'Total', true)
	];
	let caption = `Fuel = coke ${formatQuantity(c.coke_rs_thm, 0, 'Rs/tHM')} + nut coke ${formatQuantity(c.nut_coke_rs_thm, 0, 'Rs/tHM')} + PCI ${formatQuantity(c.pci_rs_thm, 0, 'Rs/tHM')}.`;
	if (c.slag_credit_rs_thm)
		caption += ` Total = ore + flux + fuel ${formatQuantity(c.gross_rs_thm, 0, 'Rs/tHM')} − slag credit ${formatQuantity(c.slag_credit_rs_thm, 0, 'Rs/tHM')} (${formatQuantity(plan.slag.rate_kg_thm, 0, 'kg/tHM')} sold).`;
	return { cells, caption };
}

export function bandOf(
	value: number | null | undefined,
	lo: number,
	hi: number,
	label: string
): NonNullable<Cell['band']> {
	return { lo, hi, inside: !isNumber(value) || (lo <= value && value <= hi), label };
}

/** A fuel as charged (PCI: as injected), with the moisture between its dry and as-charged rates: "308.21 kg/tHM as
 * charged (2.4 % moisture)". */
export function asCharged(
	dry: number | null | undefined,
	wet: number | null | undefined,
	word = 'as charged'
): string {
	const moisture = isNumber(dry) && isNumber(wet) && wet > 0 ? 100 * (1 - dry / wet) : null;
	const text = `${formatQuantity(wet, 2, 'kg/tHM')} ${word}`;
	return isNumber(moisture) ? `${text} (${formatQuantity(moisture, 1, '%')} moisture)` : text;
}

/** Fuel panel on the plant's basis, as its rate tags: coke, nut coke and PCI dry (the last two fixed inputs), and their
 * sum, the fuel rate, against BAND-01; the as-charged figures in the notes. Two decimals throughout (user decision
 * 11 Nov 2026), so the three fuels add up to the fuel rate as shown. */
export function fuelCells(plan: PlanView, today: PlanView | null | undefined, ref: Reference | null): Cell[] {
	const f = plan.fuel;
	const band = ref?.bands.find((b) => b.key === 'fuel_rate');
	return [
		{
			key: 'coke_dry',
			label: 'Coke rate, dry',
			value: f.coke_dry_kg_thm,
			unit: 'kg/tHM',
			digits: 2,
			delta: vsToday(delta(f.coke_dry_kg_thm, today?.fuel.coke_dry_kg_thm), 0.005),
			note: `${asCharged(f.coke_dry_kg_thm, f.coke_wet_kg_thm)}${isNumber(f.coke_sigma_kg_thm) ? `; dry rate ±${formatQuantity(f.coke_sigma_kg_thm, 2, 'kg/tHM')}` : ''}`
		},
		{
			key: 'nut',
			label: 'Nut coke, dry',
			value: f.nut_coke_kg_thm,
			unit: 'kg/tHM',
			digits: 2,
			note: `Fixed input; ${asCharged(f.nut_coke_kg_thm, f.nut_coke_wet_kg_thm)}`
		},
		{
			key: 'pci',
			label: 'PCI, dry',
			value: f.pci_kg_thm,
			unit: 'kg/tHM',
			digits: 2,
			note: `Fixed input; ${asCharged(f.pci_kg_thm, f.pci_wet_kg_thm, 'as injected')}`
		},
		{
			key: 'fuel_rate',
			label: 'Fuel rate',
			value: f.fuel_rate_kg_thm,
			unit: 'kg/tHM',
			digits: 2,
			delta: vsToday(delta(f.fuel_rate_kg_thm, today?.fuel.fuel_rate_kg_thm), COST_TOL),
			note: `Coke dry + nut coke dry + PCI; ${formatQuantity(f.fuel_charged_kg_thm, 2, 'kg/tHM')} as charged`,
			strong: true,
			...(band
				? {
						band: bandOf(f.fuel_rate_kg_thm, band.lo, band.hi, band.fact_id)
					}
				: {})
		}
	];
}

/** Tooltip of today's slag values: the samples they are the mean of. */
export function slagTodayTitle(slag: PlantToday['slag'] | null | undefined): string | undefined {
	if (!slag) return undefined;
	return `Mean of ${slag.samples} slag analyses, 24 h to ${istTime(new Date(Date.parse(slag.end)))} IST`;
}

/** Slag panel (user decision 9 Dec 2026): each quantity with the case's constraint (if any), the plant's p5–p95 band
 * (`utils.slag_bands`) and today's measured value (slag analyses of the last 24 h) at the right of the band; the rate
 * with its change from today's blend. */
export function slagCells(
	plan: PlanView,
	today: PlanView | null | undefined,
	ref: Reference | null,
	measured?: PlantToday['slag'] | null
): { chemistry: Cell[]; ratios: Cell[] } {
	const s = plan.slag;
	const L = plan.limits;
	const bands = new Map((ref?.slag_bands ?? []).map((b) => [b.key, b]));
	const title = slagTodayTitle(measured);
	const constrained = (
		text: string,
		v: number | null | undefined,
		digits: number,
		unit = ''
	): string | undefined => (isNumber(v) ? `Constrained ${text} ${quantity(v, digits, unit)}` : undefined);
	/** A slag quantity with its plant band and today's value. */
	const cell = (
		key: string,
		label: string,
		value: number | null | undefined,
		unit: string,
		digits: number,
		measuredValue: number | null | undefined,
		note?: string
	): Cell => {
		const b = bands.get(key);
		const v = value ?? null;
		return {
			key,
			label,
			value: v,
			unit,
			digits,
			...(note ? { note } : {}),
			...(b ? { band: bandOf(v, b.lo, b.hi, 'Plant') } : {}),
			...(measured ? { today: { value: measuredValue ?? null, title } } : {})
		};
	};
	const ratioLabel = (key: string, fallback: string): string => {
		const b = bands.get(key);
		return b ? `${b.label} ${b.ratio}` : fallback;
	};
	const rateDelta = today ? delta(s.rate_kg_thm, today.slag.rate_kg_thm) : null;
	const chemistry: Cell[] = [
		{
			key: 'rate',
			label: 'Rate',
			value: s.rate_kg_thm,
			unit: 'kg/tHM',
			digits: 0,
			delta:
				rateDelta === null || Math.abs(rateDelta) < COST_TOL
					? undefined
					: { value: rateDelta, label: 'vs today' },
			note: constrained('≤', L?.slag_max_kg_thm, 0, 'kg/tHM')
		},
		{ key: 't_d', label: 'Quantity', value: s.t_d, unit: 't/d', digits: 0 },
		cell(
			'al2o3',
			'Al₂O₃',
			s.al2o3_pct,
			'%',
			2,
			measured?.al2o3_pct,
			constrained('≤', L?.al2o3_max_pct, 1, '%')
		),
		cell('mgo', 'MgO', s.mgo_pct, '%', 2, measured?.mgo_pct, constrained('≥', L?.mgo_min_pct, 1, '%'))
	];
	const ratios: Cell[] = [
		cell(
			'b2',
			ratioLabel('b2', 'B2 CaO/SiO₂'),
			s.cao_sio2,
			'',
			3,
			measured?.cao_sio2,
			L && isNumber(L.cao_sio2_min) && isNumber(L.cao_sio2_max)
				? `Constrained ${formatRange(L.cao_sio2_min, L.cao_sio2_max, 2)}`
				: undefined
		),
		cell(
			't_basicity',
			ratioLabel('t_basicity', 'T-basicity (CaO + MgO)/SiO₂'),
			s.t_basicity,
			'',
			3,
			measured?.t_basicity
		),
		cell('ib4', ratioLabel('ib4', 'IB4 (CaO + MgO)/(SiO₂ + Al₂O₃)'), s.ib4, '', 3, measured?.ib4),
		cell(
			'mgo_al2o3',
			'MgO/Al₂O₃',
			s.mgo_al2o3,
			'',
			3,
			measured?.mgo_al2o3,
			constrained('≥', L?.mgo_al2o3_min, 3)
		)
	];
	return { chemistry, ratios };
}

/** Charging panel (t/d as charged, charges/h against the limit with today's rate from the charge record, hot metal per
 * charge) and its caption. */
export function chargingCells(
	plan: PlanView,
	today?: PlantToday['charging'] | null
): { cells: Cell[]; caption: string } {
	const g = plan.charging;
	const L = plan.limits;
	const cells: Cell[] = [
		{
			key: 'coke',
			label: 'Coke',
			value: g.coke_t_d,
			unit: 't/d',
			digits: 1,
			note: 'Coke rate as charged × production'
		},
		{
			key: 'nut',
			label: 'Nut coke',
			value: g.nut_coke_t_d,
			unit: 't/d',
			digits: 1,
			note: 'Nut coke as charged × production'
		},
		{
			key: 'pci',
			label: 'PCI',
			value: g.pci_t_d,
			unit: 't/d',
			digits: 1,
			note: 'PCI as injected × production'
		},
		{
			key: 'charges',
			label: 'Charges',
			value: g.charges_per_h ?? null,
			unit: 'charges/h',
			digits: 2,
			...(L && isNumber(L.charge_t)
				? {
						note:
							`${formatQuantity(L.charge_t, 2, 't')} non-coke per charge` +
							(isNumber(L.charges_per_h)
								? `; ${L.hold_controls ? 'ceiling' : 'limit'} ≤ ${formatNumber(L.charges_per_h, 2)}`
								: '')
					}
				: {}),
			...(today && isNumber(today.charges_per_h)
				? { today: { value: today.charges_per_h, title: chargingTodayTitle(today) } }
				: {})
		},
		{
			key: 'hm_per_charge',
			label: 'Hot metal per charge',
			value: g.hm_per_charge_t ?? null,
			unit: 't',
			digits: 3
		}
	];
	const caption = `Ferrous ${formatQuantity(g.ferrous_t_d, 0, 't/d')} wet; flux ${formatQuantity(g.flux_kg_thm, 1, 'kg/tHM')}.`;
	return { cells, caption };
}

// ------------------------------------------------------------------------------------------------ blend

export interface BlendRowView {
	id: string;
	name: string;
	/** Wet % of the ferrous charge per plan, in the order of `columns`. */
	share: number[];
	/** kg/tHM wet per plan. */
	kg: number[];
	planTd: number | null;
	priceRsT: number | null;
	/** Page 9's blend-table columns of the plan: Fe and slag-forming oxides charged with the material (kg/tHM; null
	 * on the calibration's own slag rule), wet kg per charge and cost Rs/tHM. */
	feKg: number | null;
	slagKg: number | null;
	kgPerCharge: number | null;
	costRsThm: number | null;
}

/** Ferrous rows of the plan and the plans compared with it (page 11's `blend_compare_table`): materials used by any of
 * them, the plan's first, each plan's in the yard's order (the engine's). */
export function blendTable(result: OptimiserResult): { columns: string[]; rows: BlendRowView[] } {
	const plan = result.plan;
	if (!plan) return { columns: [], rows: [] };
	const plans = [{ label: 'Plan', plan }, ...comparisons(result)];
	const ids: string[] = [];
	const names = new Map<string, string>();
	const price = new Map<string, number | null>();
	const order = new Map((result.yard?.materials ?? []).map((m, i) => [m.id, i]));
	const rank = (id: string) => order.get(id) ?? order.size;
	for (const p of plans)
		for (const b of [...p.plan.blend].sort((x, y) => rank(x.id) - rank(y.id)))
			if (b.share_wet_pct > SHARE_MIN && !ids.includes(b.id)) {
				ids.push(b.id);
				names.set(b.id, b.name);
			}
	for (const p of plans)
		for (const b of p.plan.blend) if (!price.has(b.id)) price.set(b.id, b.price_rs_t ?? null);
	const yardPrice = new Map((result.yard?.materials ?? []).map((m) => [m.id, m.price_rs_t ?? null]));
	const rows = ids.map((id) => {
		const of = (p: PlanView) => p.blend.find((b) => b.id === id);
		const mine = of(plan);
		return {
			id,
			name: names.get(id) ?? id,
			share: plans.map((p) => of(p.plan)?.share_wet_pct ?? 0),
			kg: plans.map((p) => of(p.plan)?.wet_kg_thm ?? 0),
			planTd: mine?.t_d ?? 0,
			priceRsT: price.get(id) ?? yardPrice.get(id) ?? null,
			feKg: mine?.fe_kg_thm ?? null,
			slagKg: mine?.slag_kg_thm ?? null,
			kgPerCharge: mine?.kg_per_charge ?? null,
			costRsThm: mine?.cost_rs_thm ?? null
		};
	});
	return { columns: plans.map((p) => p.label), rows };
}

/** Whether the plan carries page 9's slag breakup (the Blend Mix Optimiser's basis); a plan on the calibration's own
 * slag rule has none. */
export function hasSlagBreakup(plan: PlanView | null | undefined): boolean {
	return (plan?.slag.components?.length ?? 0) > 0;
}

export interface SlagCompositionRow {
	key: string;
	label: string;
	/** kg/tHM per plan, in the order of `columns`. */
	kg: (number | null)[];
	/** % of the slag per plan. */
	pct: (number | null)[];
}

/** The slag's components of the plan and of today's blend modelled at the same output (page 11's Slag tab): page 9's
 * order, the total last. */
export function slagComposition(
	plan: PlanView,
	today?: PlanView | null
): { columns: string[]; rows: SlagCompositionRow[] } {
	const comps = plan.slag.components ?? [];
	if (!comps.length) return { columns: [], rows: [] };
	const plans = [
		{ label: 'Plan', plan },
		...(today && hasSlagBreakup(today) ? [{ label: 'Today', plan: today }] : [])
	];
	const rows = comps.map((c) => {
		const of = (p: PlanView) => (p.slag.components ?? []).find((x) => x.key === c.key);
		return {
			key: c.key,
			label: c.label,
			kg: plans.map((p) => of(p.plan)?.kg_thm ?? null),
			pct: plans.map((p) => of(p.plan)?.pct ?? null)
		};
	});
	return { columns: plans.map((p) => p.label), rows };
}

/** Fluxes used (≥ 0.5 kg/tHM in any plan), kg/tHM wet per plan (page 11's `flux_compare_table`). */
export function fluxTable(result: OptimiserResult): {
	columns: string[];
	rows: {
		id: string;
		name: string;
		kg: number[];
		slagKg: number | null;
		kgPerCharge: number | null;
		costRsThm: number | null;
	}[];
} {
	const plan = result.plan;
	if (!plan) return { columns: [], rows: [] };
	const plans = [{ label: 'Plan', plan }, ...comparisons(result)];
	const ids: string[] = [];
	const names = new Map<string, string>();
	for (const p of plans)
		for (const f of p.plan.flux)
			if (!ids.includes(f.id)) {
				ids.push(f.id);
				names.set(f.id, f.name);
			}
	const order = new Map((result.yard?.fluxes ?? []).map((f, i) => [f.id, i]));
	ids.sort((a, b) => (order.get(a) ?? 99) - (order.get(b) ?? 99));
	const rows = ids
		.map((id) => {
			const mine = plan.flux.find((f) => f.id === id);
			return {
				id,
				name: names.get(id) ?? id,
				kg: plans.map((p) => p.plan.flux.find((f) => f.id === id)?.wet_kg_thm ?? 0),
				slagKg: mine?.slag_kg_thm ?? null,
				kgPerCharge: mine?.kg_per_charge ?? null,
				costRsThm: mine?.cost_rs_thm ?? null
			};
		})
		.filter((r) => Math.max(...r.kg) >= TRACE_KG);
	return { columns: plans.map((p) => p.label), rows };
}

/** Donut of a plan's ferrous charge: wet share by material, the ferrous t/d in the centre. */
export function donutOf(plan: PlanView): { segments: DonutSegment[]; ferrousTd: number | null } {
	const segments = plan.blend
		.filter((b) => b.share_wet_pct > 0)
		.map((b) => ({ id: b.id, label: b.name, value: b.share_wet_pct }));
	const ferrousTd = isNumber(plan.ferrous_kg_thm) ? (plan.ferrous_kg_thm * plan.production_t_d) / 1000 : null;
	return { segments, ferrousTd };
}

// ------------------------------------------------------------------------------------------------ Step 1

export interface FrontierView {
	series: ScatterSeries[];
	best: { production: number; cost: number; limitedBy: string } | null;
	top: { production: number; cost: number; limitedBy: string } | null;
	/** Ore + flux + fuel per extra tonne between the cheapest and the highest output, Rs/t. */
	extraRsPerT: number | null;
}

/** The Step 1 frontier (page 11's `render_frontier`): cost against production, the cheapest and highest points. */
export function frontierView(result: OptimiserResult): FrontierView {
	const points = (result.frontier ?? []).map((p): [number, number] => [p.production_t_d, p.cost_rs_thm]);
	const best = result.mode === 'step1' ? (result.plan ?? null) : null;
	const top = result.highest_output_plan ?? null;
	const pt = (p: PlanView) => ({
		production: p.production_t_d,
		cost: p.cost.total_rs_thm,
		limitedBy: p.limited_by
	});
	const series: ScatterSeries[] = [];
	if (points.length)
		series.push({ id: 'frontier', label: 'Cheapest plan at each output', colour: 'cat-1', points });
	if (best)
		series.push({
			id: 'best',
			label: 'Cheapest output',
			colour: 'cat-2',
			points: [[best.production_t_d, best.cost.total_rs_thm]]
		});
	if (top)
		series.push({
			id: 'top',
			label: 'Highest output',
			colour: 'cat-3',
			points: [[top.production_t_d, top.cost.total_rs_thm]]
		});
	let extra: number | null = null;
	if (best && top) {
		const dp = top.production_t_d - best.production_t_d;
		if (dp > 1)
			extra =
				(top.cost.total_rs_thm * top.production_t_d - best.cost.total_rs_thm * best.production_t_d) / dp;
	}
	return { series, best: best ? pt(best) : null, top: top ? pt(top) : null, extraRsPerT: extra };
}

// ------------------------------------------------------------------------------------------------ limits

/** Value of limits (Step 2): the changes that save at least 0.5 Rs/tHM, and the names of the others. */
export function valueOfLimits(result: OptimiserResult): {
	useful: OptimiserResult['value_of_limits'];
	rest: string[];
} {
	const rows = result.value_of_limits ?? [];
	const useful = rows.filter((r) => Math.abs(r.saving_rs_thm ?? 0) >= COST_TOL);
	const rest = rows.filter((r) => Math.abs(r.saving_rs_thm ?? 0) < COST_TOL).map((r) => r.change);
	return { useful, rest };
}

/** Certainty tier of a plan as a status: High ok, Medium info, Low warning, Investigate critical; Fixed-ω holds. */
export function certaintyStatus(tier: string | null | undefined): { kind: StatusKind; label: string } {
	switch (tier) {
		case 'High':
			return { kind: 'ok', label: 'High certainty' };
		case 'Medium':
			return { kind: 'info', label: 'Medium certainty' };
		case 'Low':
			return { kind: 'warning', label: 'Low certainty' };
		case 'Investigate':
			return { kind: 'critical', label: 'Investigate' };
		default:
			return { kind: 'info', label: 'Held (Fixed-ω)' };
	}
}

/** Feasibility of a plan: meets every limit, or the limits it breaks. */
export function feasibility(plan: PlanView): { kind: StatusKind; label: string } {
	const broken = (plan.violations ?? []).length;
	if (plan.feasible && !broken) return { kind: 'ok', label: 'Meets every limit' };
	return { kind: 'critical', label: `${broken} limit${broken === 1 ? '' : 's'} broken` };
}

/** Status of a run in the history list. */
export function runStatus(status: RunSummary['status']): { kind: StatusKind; label: string } {
	if (status === 'ok') return { kind: 'ok', label: 'Plan' };
	if (status === 'infeasible') return { kind: 'warning', label: 'Infeasible' };
	return { kind: 'critical', label: 'Failed' };
}

/** Effect of a critical assumption on coke, kg/tHM: ±x when symmetric, lower / upper, else the one alternative. */
export function assumptionEffect(a: Schemas['CriticalAssumption']): string {
	const s = (v: number) => {
		const t = formatNumber(v, 1);
		return v > 0 && Number(t.replace(/,/g, '')) !== 0 ? `+${t}` : t;
	};
	if (a.symmetric && isNumber(a.coke_effect_kg_thm))
		return `±${formatNumber(Math.abs(a.coke_effect_kg_thm), 1)}`;
	if (isNumber(a.coke_effect_lo_kg_thm) && isNumber(a.coke_effect_hi_kg_thm))
		return `${s(a.coke_effect_lo_kg_thm)} / ${s(a.coke_effect_hi_kg_thm)}`;
	return isNumber(a.coke_effect_kg_thm) ? s(a.coke_effect_kg_thm) : '—';
}

/** Where the inputs came from, one line per source. */
export function sourceLines(result: OptimiserResult): string[] {
	const lines: string[] = [];
	const cal = result.calibration as Record<string, unknown>;
	const calSource = String(cal['source'] ?? '');
	const basis = String(cal['basis'] ?? '');
	const window = String(cal['window'] ?? '');
	const name = calSource === 'fallback' ? 'shipped Jul–Oct 2026' : calSource || '—';
	lines.push(
		`Calibration: ${name}${basis && basis !== calSource ? ` (${basis})` : ''}${window ? `, ${window}` : ''}${isNumber(cal['omega']) ? `, ω ${formatNumber(cal['omega'] as number, 3)}` : ''}.`
	);
	const oi = (result.case?.operator_inputs ?? {}) as Record<string, unknown>;
	const version = oi['version'];
	lines.push(
		`Yard: ${result.yard_source ?? '—'}${result.yard_source === 'live' && oi['source'] ? `, operator inputs ${oi['source'] === 'neon' ? `version ${String(version ?? '—')}` : 'from the YAML file'}` : ''}.${result.case?.yard_message ? ` ${result.case.yard_message}` : ''}`
	);
	if (result.mode === 'step2' && isNumber(result.production_target_t_d))
		lines.push(
			`Production target ${formatQuantity(result.production_target_t_d, 0, 't/d')}${result.case?.production_source ? ` (${result.case.production_source})` : ''}.`
		);
	if (result.case?.today_window) lines.push(`Today’s charged blend ${result.case.today_window}.`);
	return lines;
}

// ------------------------------------------------------------------------------------------------ yard and inputs

/** An edit of the operator inputs on the page: one ferrous or flux row, the three fuel prices, or one top-gas dust
 * stream (its kg per charge and analysis). */
export type InputEdit =
	| { kind: 'ore' | 'flux'; row: InputRow }
	| { kind: 'fuel'; prices: Record<string, number | null> }
	| { kind: 'dust'; row: DustRow };

/** A top-gas dust stream as the operator inputs hold it (page 9's dust editor, the fields the engine deducts with):
 * wet kg per charge, moisture and the analysis of the dry dust. */
export interface DustRow {
	id: string;
	name: string;
	enabled: boolean;
	kgPerCharge: number | null;
	moisture: number | null;
	sio2: number | null;
	al2o3: number | null;
	cao: number | null;
	mgo: number | null;
	fe: number | null;
	/** Where the figures in force came from: the saved operator inputs, else the configuration's source. */
	source: string | null;
}

/** Dust streams in force: every stream of the shown run's slag basis (the configured values with the saved rows laid
 * over, as the engine reads them) and every saved row, the saved value on top of the run's. */
export function dustInputRows(
	doc: OperatorInputsDocument | null | undefined,
	result: OptimiserResult | null
): DustRow[] {
	const saved = doc?.dust_editor?.rows ?? {};
	const yard = result?.yard?.dust ?? [];
	const byId = new Map(yard.map((d) => [d.id, d]));
	const ids = [...new Set([...yard.map((d) => d.id), ...Object.keys(saved)])];
	return ids.map((id) => {
		const y = byId.get(id);
		const s = saved[id] ?? {};
		return {
			id,
			name: y?.name ?? id,
			enabled: s.enabled ?? y?.enabled ?? true,
			kgPerCharge: s.quantity_kg_per_charge ?? y?.kg_per_charge ?? null,
			moisture: s.moisture_pct ?? y?.moisture_pct ?? null,
			sio2: s.sio2_pct ?? y?.sio2_pct ?? null,
			al2o3: s.al2o3_pct ?? y?.al2o3_pct ?? null,
			cao: s.cao_pct ?? y?.cao_pct ?? null,
			mgo: s.mgo_pct ?? y?.mgo_pct ?? null,
			fe: s.fe_pct ?? y?.fe_pct ?? null,
			source: s.source === 'manual' ? 'Saved operator inputs' : (y?.source ?? null)
		};
	});
}

/** `PUT /api/operator-inputs` section for an edited dust stream: the whole section with the row replaced, on the
 * kg-per-charge basis (what both pages deduct). */
export function dustSection(
	doc: OperatorInputsDocument,
	edit: DustRow
): NonNullable<OperatorInputsDocument['dust_editor']> {
	const rows = { ...(doc.dust_editor?.rows ?? {}) };
	rows[edit.id] = {
		...(rows[edit.id] ?? {}),
		enabled: edit.enabled,
		rate_basis: 'kg_per_charge',
		quantity_kg_per_charge: edit.kgPerCharge,
		moisture_pct: edit.moisture,
		sio2_pct: edit.sio2,
		al2o3_pct: edit.al2o3,
		cao_pct: edit.cao,
		mgo_pct: edit.mgo,
		fe_pct: edit.fe,
		source: 'manual'
	};
	return { rows };
}

/** Problems of an edited dust row before it is sent. */
export function dustProblems(row: DustRow): string[] {
	const out: string[] = [];
	if (isNumber(row.kgPerCharge) && row.kgPerCharge < 0) out.push('The dust per charge cannot be negative.');
	const parts: [string, number | null][] = [
		['moisture', row.moisture],
		['SiO₂', row.sio2],
		['Al₂O₃', row.al2o3],
		['CaO', row.cao],
		['MgO', row.mgo],
		['Fe', row.fe]
	];
	for (const [name, v] of parts)
		if (isNumber(v) && (v < 0 || v > 100)) out.push(`The ${name} must be within 0–100 %.`);
	const sum = parts.slice(1).reduce((s, [, v]) => s + (isNumber(v) ? v : 0), 0);
	if (sum > 100) out.push('The analysis adds up to more than 100 % of the dry dust.');
	return out;
}

export interface InputRow {
	id: string;
	name: string;
	offered: boolean;
	price: number | null;
	min: number | null;
	max: number | null;
	stock: number | null;
	/** An ore's stock to save as entered by hand (administrators): a number replaces the entry, null
	 * removes it (the stock table's reading stands), absent leaves the saved entry as it is. */
	stockEntry?: number | null;
	/** Where the shown stock comes from, with its time (`Entered by hand, 22 Dec 16:00 IST`). */
	stockNote?: string | null;
	/** An ore's composition entered by an administrator (API names, `fe_t_pct` …); absent: the lab's stands. */
	chem?: Record<string, number | null>;
}

/** Ferrous rows of the operator inputs in force: every material the inputs name, with the name the shown run's yard
 * gives it. */
export function oreInputRows(
	doc: OperatorInputsDocument | null | undefined,
	result: OptimiserResult | null
): InputRow[] {
	const ore = doc?.ore_editor;
	const rows = ore?.rows ?? {};
	const selected = ore?.selected_ore_ids ?? [];
	const yard = new Map((result?.yard?.materials ?? []).map((m) => [m.id, m]));
	const ids = [...new Set([...Object.keys(rows), ...selected])];
	return ids.map((id) => {
		const r = rows[id] ?? {};
		const m = yard.get(id);
		return {
			id,
			name: m?.name ?? id,
			offered: selected.length === 0 || selected.includes(id),
			price: r.price_rs_per_mt ?? null,
			min: r.min_share_pct ?? null,
			max: r.max_share_pct ?? null,
			stock: m?.stock_t ?? null
		};
	});
}

export function fluxInputRows(
	doc: OperatorInputsDocument | null | undefined,
	result: OptimiserResult | null
): InputRow[] {
	const rows = doc?.flux_editor?.rows ?? {};
	const yard = new Map((result?.yard?.fluxes ?? []).map((f) => [f.id, f]));
	return Object.entries(rows).map(([id, r]) => ({
		id,
		name: yard.get(id)?.name ?? id,
		offered: true,
		price: r.price_rs_per_mt ?? null,
		min: r.min_qty_mt ?? null,
		max: r.max_qty_mt ?? null,
		stock: r.stock_mt ?? null
	}));
}

export const FUEL_IDS = [
	{ id: 'coke', label: 'Coke' },
	{ id: 'nut_coke', label: 'Nut coke' },
	{ id: 'pci', label: 'PCI' }
] as const;

export function fuelPrices(doc: OperatorInputsDocument | null | undefined): Record<string, number | null> {
	const rows = doc?.fuel_ash_editor?.rows ?? {};
	return Object.fromEntries(FUEL_IDS.map((f) => [f.id, rows[f.id]?.price_rs_per_mt ?? null]));
}

/** `PUT /api/operator-inputs` sections for an edited ferrous row: the whole section with the row replaced. */
export function oreSection(
	doc: OperatorInputsDocument,
	edit: InputRow
): NonNullable<OperatorInputsDocument['ore_editor']> {
	const ore = doc.ore_editor ?? { selected_ore_ids: [], rows: {} };
	const rows = { ...(ore.rows ?? {}) };
	const row = {
		...(rows[edit.id] ?? {}),
		price_rs_per_mt: edit.price,
		min_share_pct: edit.min,
		max_share_pct: edit.max,
		...(edit.chem ?? {})
	};
	// The save stamps the time of a new or changed stock (`stock_at`); a removed entry leaves both out.
	if (edit.stockEntry === null) {
		delete row.stock_mt;
		delete row.stock_at;
	} else if (edit.stockEntry !== undefined) row.stock_mt = edit.stockEntry;
	rows[edit.id] = row;
	let selected = [...(ore.selected_ore_ids ?? [])];
	if (selected.length === 0) selected = Object.keys(rows);
	selected = edit.offered ? [...new Set([...selected, edit.id])] : selected.filter((id) => id !== edit.id);
	return { selected_ore_ids: selected, rows };
}

export function fluxSection(
	doc: OperatorInputsDocument,
	edit: InputRow
): NonNullable<OperatorInputsDocument['flux_editor']> {
	const rows = { ...(doc.flux_editor?.rows ?? {}) };
	rows[edit.id] = {
		...(rows[edit.id] ?? {}),
		price_rs_per_mt: edit.price,
		stock_mt: edit.stock,
		min_qty_mt: edit.min,
		max_qty_mt: edit.max
	};
	return { rows };
}

export function fuelSection(
	doc: OperatorInputsDocument,
	prices: Record<string, number | null>
): NonNullable<OperatorInputsDocument['fuel_ash_editor']> {
	const rows = { ...(doc.fuel_ash_editor?.rows ?? {}) };
	for (const f of FUEL_IDS) rows[f.id] = { ...(rows[f.id] ?? {}), price_rs_per_mt: prices[f.id] ?? null };
	return { rows };
}

/** Problems of an edited row before it is sent (the API's `operator_inputs.problems` repeats the check). */
export function rowProblems(row: InputRow, kind: 'ore' | 'flux'): string[] {
	const out: string[] = [];
	if (isNumber(row.price) && row.price < 0) out.push('The price cannot be negative.');
	if (isNumber(row.stock) && row.stock < 0) out.push('The stock cannot be negative.');
	for (const [name, v] of [
		['lower', row.min],
		['upper', row.max]
	] as const) {
		if (isNumber(v) && v < 0) out.push(`The ${name} bound cannot be negative.`);
		else if (kind === 'ore' && isNumber(v) && v > 100) out.push(`The ${name} bound must be within 0–100 %.`);
	}
	if (isNumber(row.min) && isNumber(row.max) && row.min > row.max)
		out.push('The lower bound is above the upper bound.');
	return out;
}
