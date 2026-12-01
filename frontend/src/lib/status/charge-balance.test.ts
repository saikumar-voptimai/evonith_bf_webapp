/**
 * Charge balance on the Furnace Status page (user decision 1 Dec 2026): the tiles of the newest closed hour, the
 * running 3 h against the tag with its flag, the chart's series at the end of each IST hour, the table newest first.
 */
import { describe, expect, it } from 'vitest';
import {
	chargeRows,
	chargeSeries,
	chargeTiles,
	gapStatus,
	hourText,
	istMs,
	shareText,
	windowText,
	type ChargeBalanceView,
	type ChargeHour
} from './charge-balance.ts';

const closed = (t: string, hm: number, run: number | null, gapRun: number | null): ChargeHour => ({
	t,
	valid: true,
	reason: null,
	charges: 6.5,
	production_tag_t: 95,
	hm_model_t: hm,
	gap_pct: 100 * (hm / 95 - 1),
	run_hours: 3,
	hm_model_run_t_h: run,
	production_tag_run_t_h: 95,
	gap_run_pct: gapRun,
	ferrous_wet_t: 156,
	ferrous_dry_t: 154.4,
	shares_pct: { sinter: 60.9, ore: 25.6, pellet: 13.5 },
	flux_t: 0.4,
	burden_fe_pct: 56.84,
	fe_charged_t: 87.8,
	fe_dust_t: 1.15,
	slag_t: 30.1,
	slag_kg_thm: 326.4,
	slag_cao_sio2: 1.14,
	slag_al2o3_pct: 20.4,
	slag_mgo_pct: 7.6,
	hm_fe_lab_pct: 95.0,
	lab_cao_sio2: 1.08,
	lab_al2o3_pct: 19.9,
	lab_mgo_pct: 7.5,
	per_charge: { ferrous_wet_t: 24.0, fe_t: 13.51, hm_t: 14.18, slag_t: 4.63 }
});

const view: ChargeBalanceView = {
	hours: [
		closed('2026-12-01T19:00:00', 87.8, 93.5, -0.7),
		{
			t: '2026-12-01T20:00:00',
			valid: false,
			reason: 'no laboratory pellet Fe',
			charges: 6.5,
			production_tag_t: 96.7,
			run_hours: 1,
			shares_pct: {}
		},
		closed('2026-12-01T21:00:00', 89.8, 101.5, 6.8)
	],
	latest: closed('2026-12-01T21:00:00', 89.8, 101.5, 6.8),
	window: {
		hours: 2,
		charges: 13,
		hm_model_t: 177.6,
		production_tag_t: 190,
		gap_pct: -6.53,
		slag_kg_thm: 326.4,
		burden_fe_pct: 56.84
	},
	gap_flag_pct: 8,
	basis: 'Slag balance on the Blend Mix Optimiser’s basis.',
	data_end: '2026-12-01T22:00:00',
	read_at: '2026-12-01T16:40:00Z'
};

describe('charge balance', () => {
	it('reads IST wall times', () => {
		expect(istMs('2026-12-01T21:00:00')).toBe(Date.parse('2026-12-01T15:30:00Z'));
		expect(istMs('2026-12-01T21:00:00+05:30')).toBe(Date.parse('2026-12-01T15:30:00Z'));
		expect(hourText('2026-12-01T21:00:00')).toBe('21:00–22:00 IST');
	});

	it('tiles of the newest closed hour, per charge and against the tag', () => {
		const tiles = Object.fromEntries(chargeTiles(view).map((t) => [t.key, t]));
		expect(tiles.charges!.note).toBe('21:00–22:00 IST');
		expect(tiles.ferrous!.value).toBe(24.0);
		expect(tiles.ferrous!.note).toBe('Sinter 61 %, ore 26 %, pellet 14 %');
		expect(tiles.hm_charge!.value).toBe(14.18);
		expect(tiles.hm_run!.note).toBe('Production tag 95.0 t/h (+6.8 %)');
		expect([tiles.hm_run!.status, tiles.hm_run!.statusLabel]).toEqual(['ok', 'Agrees']);
		expect(tiles.cao_sio2!.note).toBe('Tap analysis 1.08');
		expect(tiles.al2o3!.note).toBe('Tap analysis 19.9 %');
		expect(tiles.fe!.note).toBe('0.177 t to the dust');
		expect(chargeTiles(null)).toEqual([]);
	});

	it('flags the running 3 h beyond the band', () => {
		expect(gapStatus(closed('t', 90, 104, 9.5), 8)).toEqual({ kind: 'warning', label: 'Check record' });
		expect(gapStatus(closed('t', 90, 94, -7.9), 8).kind).toBe('ok');
		expect(gapStatus(null, 8).kind).toBe('stale');
	});

	it('series at the end of each hour; an hour not closed leaves a gap in the model', () => {
		const [tag, hourly, run] = chargeSeries(view);
		const end = Date.parse('2026-12-01T14:30:00Z');
		expect(tag!.points[0]).toEqual([end, 95]);
		expect(hourly!.marksOnly).toBe(true);
		expect(hourly!.points.map((p) => p[1])).toEqual([87.8, null, 89.8]);
		expect(run!.points.at(-1)).toEqual([Date.parse('2026-12-01T16:30:00Z'), 101.5]);
		expect(hourly!.colour).toBe(run!.colour);
	});

	it('table newest first, model / tap pairs, the reason of an hour not closed', () => {
		const rows = chargeRows(view);
		expect(rows.map((r) => r.t)).toEqual([
			'2026-12-01T21:00:00',
			'2026-12-01T20:00:00',
			'2026-12-01T19:00:00'
		]);
		expect(rows[0]!.basicity).toBe('1.14 / 1.08');
		expect(rows[0]!.al2o3).toBe('20.4 / 19.9');
		expect([rows[1]!.valid, rows[1]!.note, rows[1]!.basicity]).toEqual([
			false,
			'no laboratory pellet Fe',
			'—'
		]);
	});

	it('window line', () => {
		expect(windowText(view)).toBe(
			'2 hours closed, 13 charges: model 178 t against the tag’s 190 t (−6.5 %); slag 326 kg/tHM; burden Fe 56.84 % dry.'
		);
		expect(shareText({ ...view.latest!, shares_pct: { sinter: 100 } })).toBe('Sinter 100 %');
	});
});
