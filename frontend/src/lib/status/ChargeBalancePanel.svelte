<!--
@component
Hourly charge balance (user decision 1 Dec 2026): the newest hour of the charge record through the Blend Mix
Optimiser's ledger (burden Fe, Fe, model hot metal and slag per charge; the running 3 h against the production tag;
the slag's CaO/SiO₂ and Al₂O₃ against the tap analyses), the hours of the window as a chart and a table. Reads
`GET /api/status/charge-balance` on start and every 5 min (the record is published once an hour).
-->
<script lang="ts">
	import Scale from '@lucide/svelte/icons/scale';
	import { untrack } from 'svelte';
	import { api } from '../api/client.ts';
	import TimeSeriesChart from '../charts/TimeSeriesChart.svelte';
	import DataTable from '../components/DataTable.svelte';
	import EmptyState from '../components/EmptyState.svelte';
	import ErrorState from '../components/ErrorState.svelte';
	import KpiStrip from '../components/KpiStrip.svelte';
	import KpiTile from '../components/KpiTile.svelte';
	import Panel from '../components/Panel.svelte';
	import type { Column } from '../components/table.ts';
	import { formatNumber } from '../format/number.ts';
	import { Resource } from '../strata/resource.svelte.ts';
	import {
		CHARGE_HOURS,
		chargeRows,
		chargeSeries,
		chargeTiles,
		hourText,
		windowText,
		type ChargeBalanceView,
		type ChargeRow
	} from './charge-balance.ts';

	/** The record is published once an hour; 5 min keeps the panel within minutes of it. */
	const REFRESH_MS = 5 * 60_000;

	interface Props {
		/** Replaces the API read (tests, the component catalogue). */
		load?: (hours: number) => Promise<ChargeBalanceView>;
	}

	let { load }: Props = $props();

	const view = new Resource<ChargeBalanceView>();
	let hours = $state<number>(24);

	async function read(h: number): Promise<ChargeBalanceView> {
		if (load) return load(h);
		return (await api.GET('/api/status/charge-balance', { params: { query: { hours: h } } })).data!;
	}

	function refresh(): Promise<void> {
		const h = hours;
		return view.load(() => read(h));
	}

	$effect(() => {
		void hours;
		untrack(() => void refresh());
	});
	$effect(() => {
		const timer = setInterval(() => void refresh(), REFRESH_MS);
		return () => clearInterval(timer);
	});

	const data = $derived(view.data);
	const tiles = $derived(chargeTiles(data));
	const series = $derived(chargeSeries(data));
	const rows = $derived(chargeRows(data));
	const summary = $derived(windowText(data));
	const latestEnd = $derived(
		data?.data_end ? new Date(Date.parse(`${data.data_end.replace(/([+-]\d\d:\d\d|Z)$/, '')}+05:30`)) : null
	);

	const num = (key: keyof ChargeRow, label: string, digits: number, unit?: string): Column<ChargeRow> => ({
		key,
		label,
		unit,
		numeric: true,
		digits,
		sortable: false
	});
	const columns: Column<ChargeRow>[] = [
		{ key: 'hour', label: 'Hour', sortable: false },
		num('charges', 'Charges', 2),
		num('ferrousPerCharge', 'Ferrous per charge', 2, 't'),
		num('fePct', 'Burden Fe, dry', 2, '%'),
		num('hmPerCharge', 'HM per charge', 2, 't'),
		num('hmModel', 'HM, model', 1, 't'),
		num('tag', 'Production tag', 1, 't'),
		{
			key: 'gapRun',
			label: 'Model − tag, 3 h',
			unit: '%',
			align: 'right',
			sortable: false,
			format: (r) => (r.gapRun === null ? '—' : `${r.gapRun > 0 ? '+' : ''}${formatNumber(r.gapRun, 1)}`)
		},
		num('slagRate', 'Slag rate', 0, 'kg/tHM'),
		num('slagPerCharge', 'Slag per charge', 2, 't'),
		{ key: 'basicity', label: 'CaO/SiO₂ model / tap', align: 'right', sortable: false },
		{ key: 'al2o3', label: 'Al₂O₃ model / tap', unit: '%', align: 'right', sortable: false },
		{ key: 'note', label: 'Not closed', sortable: false, wrap: true }
	];
</script>

<Panel
	title="Charge balance"
	icon={Scale}
	note={data?.latest
		? `Newest closed hour ${hourText(data.latest.t)}: the charge record through the Blend Mix Optimiser’s slag ledger.`
		: 'Each hour of the charge record through the Blend Mix Optimiser’s slag ledger.'}
	updatedAt={latestEnd}
	warnAfterMin={90}
	staleAfterMin={180}
	busy={view.loading && !data}
>
	{#snippet actions()}
		<div class="ranges" role="group" aria-label="Hours shown">
			{#each CHARGE_HOURS as h (h)}
				<button type="button" aria-pressed={hours === h} onclick={() => (hours = h)}>{h} h</button>
			{/each}
		</div>
	{/snippet}

	{#if view.error && !data}
		<ErrorState
			title="Charge balance not loaded"
			error={view.error}
			onretry={() => void refresh()}
			retrying={view.loading}
		/>
	{:else if data?.error}
		<EmptyState compact title="Charge record not read" message={data.error} />
	{:else if data && !data.latest}
		<EmptyState
			compact
			title="No hour closed in the window"
			message="An hour is closed when it has charges, ferrous burden and the laboratory’s Fe of each material."
		/>
	{:else if data}
		<KpiStrip min="11rem">
			{#each tiles as t (t.key)}
				<KpiTile
					label={t.label}
					value={t.value}
					unit={t.unit || undefined}
					digits={t.digits}
					note={t.note}
					status={t.status}
					statusLabel={t.statusLabel}
				/>
			{/each}
		</KpiStrip>
		<TimeSeriesChart
			title="Hot metal from the Fe balance against the production tag, last {hours} h"
			{series}
			unit="t/h"
			digits={1}
			height={240}
			endLabels
		/>
		<p class="caption">
			{summary} The charge record lumps the hour’s 6–7 charges, so a single hour scatters by about ±10 % against
			the tag; the running 3 h is compared, flagged beyond ±{formatNumber(data.gap_flag_pct, 0)} %. Hot metal =
			(Fe charged − Fe in the top-gas dust) × the Fe to hot metal, closed on the Blend Mix Optimiser’s held C, Si
			and S. {data.basis}
		</p>
		<details>
			<summary>Hours of the window</summary>
			<DataTable
				caption="Charge balance per hour, newest first"
				{rows}
				{columns}
				rowKey={(r) => r.t}
				rowClass={(r) => (r.valid ? undefined : 'muted')}
				dense
				maxHeight="24rem"
			/>
		</details>
	{:else}
		<p class="caption">Reading the charge record…</p>
	{/if}
</Panel>

<style>
	.ranges {
		display: inline-flex;
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-control);
		overflow: hidden;
	}
	.ranges button {
		min-height: 32px;
		padding: 0 var(--vo-space-3);
		border: 0;
		background: var(--vo-surface);
		font-size: var(--vo-fs-label);
		font-weight: 600;
	}
	.ranges button[aria-pressed='true'] {
		background: var(--vo-accent);
		color: var(--vo-text-on-accent);
	}
	.caption {
		margin: var(--vo-space-2) 0;
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	details summary {
		cursor: pointer;
		font-weight: 600;
		margin: var(--vo-space-2) 0;
	}
</style>
