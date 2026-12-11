<!--
@component
The controls of a run (user decision 1 Dec 2026): each held control (hot-blast temperature, O₂ per air, top pressure,
PCI, steam) with the value the plan holds and, in parentheses, the highest value it could be pushed to with every
other input as planned, the limit that sets it and where the value came from (last 1 h, 3 h, 8 h, 14-day median, set
for this run); then the blast quantities the plan computes (hot-blast pressure needed, hot blast, oxygen flow, RAFT)
against their limits with the furnace's recent value. A fixed production the blast limits do not allow is shown with
the production they allow at the same controls (`attainable`).
-->
<script lang="ts">
	import SlidersHorizontal from '@lucide/svelte/icons/sliders-horizontal';
	import Target from '@lucide/svelte/icons/target';
	import Button from '../components/Button.svelte';
	import DataTable from '../components/DataTable.svelte';
	import Panel from '../components/Panel.svelte';
	import StatusChip from '../components/StatusChip.svelte';
	import type { Column } from '../components/table.ts';
	import { attainableText, controlRows, type ControlRow, type OptimiserResult } from './optimiser.ts';

	interface Props {
		result: OptimiserResult;
		/** Finished time of the run. */
		updatedAt?: Date | null;
		/** Puts the attainable production into the run form (supervisors). */
		onuse?: (productionTD: number) => void;
	}

	let { result, updatedAt = null, onuse }: Props = $props();
	const attainableT = $derived(result.attainable?.production_t_d ?? null);

	const rows = $derived(controlRows(result.controls));
	const held = $derived(rows.filter((r) => r.kind === 'held'));
	const computed = $derived(rows.filter((r) => r.kind === 'computed'));
	const attainable = $derived(attainableText(result));
	const searched = $derived(result.controls_mode === 'limits');

	const heldColumns: Column<ControlRow>[] = [
		{ key: 'label', label: 'Control', sortable: false },
		{ key: 'used', label: 'Held (max pushable)', sortable: false, align: 'right' },
		{ key: 'by', label: 'Max set by', sortable: false },
		{ key: 'source', label: 'Value from', sortable: false, wrap: true }
	];
	const computedColumns: Column<ControlRow>[] = [
		{ key: 'label', label: 'Quantity', sortable: false },
		{ key: 'used', label: 'Plan (limit)', sortable: false, align: 'right' },
		{ key: 'by', label: 'Limit', sortable: false },
		{ key: 'source', label: 'Furnace now', sortable: false, wrap: true }
	];
</script>

{#snippet usedCell(row: ControlRow)}
	<span class="used">
		<span class="vo-num">{row.used}</span>
		{#if row.state === 'over'}<StatusChip kind="critical" size="sm" label="Beyond limit" />
		{:else if row.state === 'at'}<StatusChip kind="warning" size="sm" label="At limit" />{/if}
	</span>
{/snippet}

{#snippet sourceCell(row: ControlRow)}
	<span class="source">
		<span title={row.window || undefined}>{row.source}</span>
		{#if row.note}<span class="vo-muted">{row.note}</span>{/if}
		{#if row.cascade}<span class="vo-muted">Not used: {row.cascade}</span>{/if}
	</span>
{/snippet}

<Panel
	title="Controls used"
	icon={SlidersHorizontal}
	note={searched
		? 'Case-report search: the production modes pushed the controls to their limits and searched oxygen.'
		: 'Held at the furnace’s recent values unless set for this run; not pushed to their limits.'}
	updatedAt={updatedAt ?? undefined}
	flush
>
	{#if attainable}
		<div class="attainable" role="status">
			<StatusChip kind="warning" label="Blast limits" />
			<div>
				<strong>{attainable.title}</strong>
				{#each attainable.lines as line, i (i)}<p>{line}</p>{/each}
				{#if onuse && attainableT !== null}
					<Button size="sm" icon={Target} onclick={() => onuse(Math.floor(attainableT))}
						>Use {Math.floor(attainableT).toLocaleString('en-IN')} t/d as the target</Button
					>
				{/if}
			</div>
		</div>
	{/if}
	{#if rows.length === 0}
		<p class="pad vo-muted">This run was stored before the controls were recorded with it.</p>
	{:else}
		<DataTable
			caption="Controls the plan holds, each with the highest value it could be pushed to"
			rows={held}
			columns={heldColumns}
			rowKey={(r) => r.key}
			cells={{ used: usedCell, source: sourceCell }}
			dense
		/>
		{#if computed.length}
			<DataTable
				caption="Blast quantities the plan needs against their limits"
				rows={computed}
				columns={computedColumns}
				rowKey={(r) => r.key}
				cells={{ used: usedCell, source: sourceCell }}
				dense
			/>
		{/if}
	{/if}
</Panel>

<style>
	.used {
		display: inline-flex;
		align-items: center;
		gap: var(--vo-space-2);
		white-space: nowrap;
	}
	.source {
		display: grid;
		gap: 2px;
	}
	.attainable {
		display: flex;
		align-items: flex-start;
		gap: var(--vo-space-3);
		margin: 0 var(--vo-space-5) var(--vo-space-3);
		padding: var(--vo-space-3);
		border: 1px solid var(--vo-border);
		border-radius: var(--vo-radius-control);
		background: var(--vo-cream-raised);
	}
	.attainable p {
		margin: 2px 0 var(--vo-space-2);
	}
	.pad {
		padding: 0 var(--vo-space-5) var(--vo-space-4);
	}
</style>
