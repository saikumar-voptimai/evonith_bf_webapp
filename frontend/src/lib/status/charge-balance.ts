/**
 * Hourly charge balance on the Furnace Status page (user decision 1 Dec 2026): pure builders from
 * `GET /api/status/charge-balance` to the tiles, the chart and the table. Each hour of the charge record goes through
 * the Blend Mix Optimiser's ledger (page 9's conventions, no DPR): burden Fe, Fe charged, model hot metal and slag per
 * hour and per charge, beside the production tag and the tap analyses. The record lumps the hour's 6-7 charges, so a
 * single hour scatters by about ±10 %; the running 3 h carries the comparison with the tag.
 */
import type { Schemas } from '../api/client.ts';
import type { TimeSeries } from '../charts/timeseries.ts';
import type { StatusKind } from '../components/status.ts';
import { formatNumber, formatQuantity, isNumber } from '../format/number.ts';
import { istTime } from '../time/format.ts';

export type ChargeBalanceView = Schemas['ChargeBalanceView'];
export type ChargeHour = Schemas['ChargeHour'];

/** Hours the panel offers. */
export const CHARGE_HOURS = [24, 48, 72] as const;

/** UTC ms of an IST wall time without offset (`2026-12-01T21:00:00`). */
export function istMs(t: string): number {
	return Date.parse(/[zZ]|[+-]\d\d:\d\d$/.test(t) ? t : `${t}+05:30`);
}

/** `20:00–21:00 IST` of the hour starting at `t`. */
export function hourText(t: string): string {
	const start = istMs(t);
	return `${istTime(new Date(start))}–${istTime(new Date(start + 3_600_000))} IST`;
}

export interface ChargeTile {
	key: string;
	label: string;
	value: number | null;
	unit: string;
	digits: number;
	note?: string;
	status?: StatusKind;
	statusLabel?: string;
}

/** Status of the running 3-h model hot metal against the tag. */
export function gapStatus(
	h: ChargeHour | null | undefined,
	flagPct: number
): { kind: StatusKind; label: string } {
	if (!h || !isNumber(h.gap_run_pct)) return { kind: 'stale', label: 'No comparison' };
	return Math.abs(h.gap_run_pct) > flagPct
		? { kind: 'warning', label: 'Check record' }
		: { kind: 'ok', label: 'Agrees' };
}

/** The tiles of the newest closed hour: per charge, then the hour and the running 3 h against the tag, then slag. */
export function chargeTiles(view: ChargeBalanceView | null | undefined): ChargeTile[] {
	const h = view?.latest;
	if (!h) return [];
	const pc = h.per_charge;
	const gap = gapStatus(h, view.gap_flag_pct);
	const lab = (v: number | null | undefined, d: number, unit = '') =>
		isNumber(v)
			? `Tap analysis ${unit ? formatQuantity(v, d, unit) : formatNumber(v, d)}`
			: 'No tap analysis';
	return [
		{
			key: 'charges',
			label: 'Charges in the hour',
			value: h.charges,
			unit: '',
			digits: 2,
			note: hourText(h.t)
		},
		{
			key: 'ferrous',
			label: 'Ferrous per charge, wet',
			value: pc?.ferrous_wet_t ?? null,
			unit: 't',
			digits: 2,
			note: shareText(h)
		},
		{
			key: 'fe_pct',
			label: 'Burden Fe, dry',
			value: h.burden_fe_pct ?? null,
			unit: '%',
			digits: 2,
			note: 'Sinter, ore and pellet at their latest analyses'
		},
		{
			key: 'fe',
			label: 'Fe per charge',
			value: pc?.fe_t ?? null,
			unit: 't',
			digits: 2,
			note: isNumber(h.fe_dust_t)
				? `${formatQuantity(h.fe_dust_t / Math.max(h.charges, 1e-9), 3, 't')} to the dust`
				: undefined
		},
		{
			key: 'hm_charge',
			label: 'Hot metal per charge, model',
			value: pc?.hm_t ?? null,
			unit: 't',
			digits: 2,
			note: isNumber(h.hm_model_t) ? `${formatQuantity(h.hm_model_t, 1, 't')} in the hour` : undefined
		},
		{
			key: 'hm_run',
			label: 'Hot metal, model, last 3 h',
			value: h.hm_model_run_t_h ?? null,
			unit: 't/h',
			digits: 1,
			note: isNumber(h.production_tag_run_t_h)
				? `Production tag ${formatQuantity(h.production_tag_run_t_h, 1, 't/h')}` +
					(isNumber(h.gap_run_pct) ? ` (${signed(h.gap_run_pct, 1)}\u00a0%)` : '')
				: 'No production tag',
			status: gap.kind,
			statusLabel: gap.label
		},
		{
			key: 'slag_rate',
			label: 'Slag rate, model',
			value: h.slag_kg_thm ?? null,
			unit: 'kg/tHM',
			digits: 0,
			note: isNumber(pc?.slag_t) ? `${formatQuantity(pc.slag_t, 2, 't')} per charge` : undefined
		},
		{
			key: 'cao_sio2',
			label: 'Slag CaO/SiO₂, model',
			value: h.slag_cao_sio2 ?? null,
			unit: '',
			digits: 2,
			note: lab(h.lab_cao_sio2, 2)
		},
		{
			key: 'al2o3',
			label: 'Slag Al₂O₃, model',
			value: h.slag_al2o3_pct ?? null,
			unit: '%',
			digits: 1,
			note: lab(h.lab_al2o3_pct, 1, '%')
		}
	];
}

function signed(v: number, d: number): string {
	return `${v > 0 ? '+' : v < 0 ? '−' : ''}${formatNumber(Math.abs(v), d)}`;
}

/** `Sinter 61 %, ore 26 %, pellet 13 %` of the hour's wet ferrous. */
export function shareText(h: ChargeHour): string {
	const names: Record<string, string> = { sinter: 'Sinter', ore: 'ore', pellet: 'pellet' };
	const parts = Object.entries(h.shares_pct ?? {})
		.filter(([, v]) => v > 0.05)
		.map(([k, v], i) => {
			const n = names[k] ?? k;
			return `${i === 0 ? n.charAt(0).toUpperCase() + n.slice(1) : n.toLowerCase()} ${formatNumber(v, 0)}\u00a0%`;
		});
	return parts.join(', ');
}

/** The chart: production tag per hour, model hot metal per hour (points) and its running 3 h (line), each at the
 * end of its hour; t/h. */
export function chargeSeries(view: ChargeBalanceView | null | undefined): TimeSeries[] {
	const hours = view?.hours ?? [];
	const at = (h: ChargeHour) => istMs(h.t) + 3_600_000;
	return [
		{
			id: 'tag',
			label: 'Production tag',
			short: 'Tag',
			colour: 'cat-1',
			points: hours.map((h) => [at(h), h.production_tag_t ?? null])
		},
		{
			id: 'model_hour',
			label: 'Hot metal, model, per hour',
			colour: 'cat-2',
			marksOnly: true,
			points: hours.map((h) => [at(h), h.valid ? (h.hm_model_t ?? null) : null])
		},
		{
			id: 'model_run',
			label: 'Hot metal, model, running 3 h',
			short: 'Model 3 h',
			colour: 'cat-2',
			points: hours.map((h) => [at(h), h.hm_model_run_t_h ?? null])
		}
	];
}

export interface ChargeRow {
	t: string;
	hour: string;
	valid: boolean;
	charges: number;
	ferrousPerCharge: number | null;
	fePct: number | null;
	hmPerCharge: number | null;
	hmModel: number | null;
	tag: number | null;
	gapRun: number | null;
	slagRate: number | null;
	slagPerCharge: number | null;
	basicity: string;
	al2o3: string;
	note: string;
}

/** Table rows, newest first; model against tap analysis as `model / tap`. */
export function chargeRows(view: ChargeBalanceView | null | undefined): ChargeRow[] {
	const pair = (m: number | null | undefined, l: number | null | undefined, d: number) =>
		`${isNumber(m) ? formatNumber(m, d) : '—'} / ${isNumber(l) ? formatNumber(l, d) : '—'}`;
	return [...(view?.hours ?? [])].reverse().map((h) => ({
		t: h.t,
		hour: hourText(h.t),
		valid: h.valid,
		charges: h.charges,
		ferrousPerCharge: h.per_charge?.ferrous_wet_t ?? null,
		fePct: h.burden_fe_pct ?? null,
		hmPerCharge: h.per_charge?.hm_t ?? null,
		hmModel: h.hm_model_t ?? null,
		tag: h.production_tag_t ?? null,
		gapRun: h.gap_run_pct ?? null,
		slagRate: h.slag_kg_thm ?? null,
		slagPerCharge: h.per_charge?.slag_t ?? null,
		basicity: h.valid ? pair(h.slag_cao_sio2, h.lab_cao_sio2, 2) : '—',
		al2o3: h.valid ? pair(h.slag_al2o3_pct, h.lab_al2o3_pct, 1) : '—',
		note: h.valid ? '' : (h.reason ?? 'not closed')
	}));
}

/** The window's sums in one line. */
export function windowText(view: ChargeBalanceView | null | undefined): string {
	const w = view?.window;
	if (!w) return '';
	return (
		`${w.hours} hours closed, ${formatNumber(w.charges, 0)} charges: model ${formatQuantity(w.hm_model_t, 0, 't')} ` +
		`against the tag’s ${formatQuantity(w.production_tag_t, 0, 't')}` +
		(isNumber(w.gap_pct) ? ` (${signed(w.gap_pct, 1)}\u00a0%)` : '') +
		(isNumber(w.slag_kg_thm) ? `; slag ${formatQuantity(w.slag_kg_thm, 0, 'kg/tHM')}` : '') +
		(isNumber(w.burden_fe_pct) ? `; burden Fe ${formatQuantity(w.burden_fe_pct, 2, '%')} dry` : '') +
		'.'
	);
}
