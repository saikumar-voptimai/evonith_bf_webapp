<!--
@component
Credits tab of the AI control page: the month's credits (left, used, the gauge, when they reset), use by kind and by
day, the recent AI work with each one's model calls and searches, what things cost, and the journal of grants and
changes. Administrators also see use by person and everyone's work, and set this month's credits.
-->
<script lang="ts">
	import ChevronDown from '@lucide/svelte/icons/chevron-down';
	import ChevronRight from '@lucide/svelte/icons/chevron-right';
	import Button from '#lib/components/Button.svelte';
	import DataTable from '#lib/components/DataTable.svelte';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import ErrorState from '#lib/components/ErrorState.svelte';
	import Panel from '#lib/components/Panel.svelte';
	import Skeleton from '#lib/components/Skeleton.svelte';
	import StatusChip from '#lib/components/StatusChip.svelte';
	import type { Column } from '#lib/components/table.ts';
	import { formatNumber } from '#lib/format/number.ts';
	import { istDateTime } from '#lib/time/format.ts';
	import {
		creditsText,
		monthLabel,
		operationCounts,
		operationTitle,
		rateLines,
		resetText,
		summaryStatus,
		usedPct,
		type BudgetEntry,
		type FeatureUse,
		type PersonUse
	} from './aicontrol.ts';
	import type { AiControl } from './aicontrol.svelte.ts';

	interface Props {
		board: AiControl;
		admin: boolean;
	}

	let { board, admin }: Props = $props();

	const view = $derived(board.credits);
	const summary = $derived(view?.summary ?? null);
	const standing = $derived(summaryStatus(summary));
	const pct = $derived(usedPct(summary));
	const maxDay = $derived(Math.max(1e-9, ...(view?.by_day ?? []).map((d) => d.credits)));

	const featureColumns: Column<FeatureUse>[] = [
		{ key: 'label', label: 'Kind of work' },
		{ key: 'times', label: 'Times', numeric: true },
		{ key: 'refused', label: 'Refused', numeric: true },
		{ key: 'credits', label: 'Credits', numeric: true, digits: 2 }
	];
	const personColumns: Column<PersonUse>[] = [
		{ key: 'person', label: 'Person' },
		{ key: 'times', label: 'Times', numeric: true },
		{ key: 'credits', label: 'Credits', numeric: true, digits: 2 }
	];
	const entryColumns: Column<BudgetEntry>[] = [
		{ key: 'at', label: 'When (IST)', format: (e) => istDateTime(new Date(e.at)) },
		{ key: 'kind', label: 'Kind', format: (e) => (e.kind === 'grant' ? 'Monthly credits' : 'Changed') },
		{ key: 'credits', label: 'Credits', numeric: true, digits: 2 },
		{
			key: 'note',
			label: 'Note',
			format: (e) => [e.note, e.actor ? `by ${e.actor}` : ''].filter(Boolean).join(' ')
		}
	];

	let total = $state('');
	let note = $state('');
	const totalValue = $derived(Number(total.replace(/,/g, '')));
	const totalValid = $derived(total.trim() !== '' && Number.isFinite(totalValue) && totalValue >= 0);

	async function saveTotal(): Promise<void> {
		if (!totalValid) return;
		if (await board.setBudget(totalValue, note.trim())) {
			total = '';
			note = '';
		}
	}
</script>

{#if board.creditsState.loading && !view}
	<Skeleton variant="block" height="12rem" label="Loading the credits" />
{:else if board.creditsState.error && !view}
	<ErrorState
		title="Credits not loaded"
		message={board.creditsState.error}
		onretry={() => void board.loadCredits()}
	/>
{:else if view && summary}
	<div class="grid">
		<Panel title="This month" eyebrow={monthLabel(summary.month)} note={resetText(summary) ?? undefined}>
			{#if !summary.configured}
				<EmptyState
					compact
					title="Credits are not counted"
					message="This installation has no credits ledger; AI work is not counted or limited."
				/>
			{:else}
				<div class="month">
					<div class="left">
						<span class="k">Left</span>
						<span class="big">{creditsText(Math.max(summary.left, 0), 0)}</span>
						<StatusChip kind={standing.kind} label={standing.label} />
					</div>
					<div
						class={['gauge', standing.kind]}
						role="meter"
						aria-label="Credits used this month"
						aria-valuemin={0}
						aria-valuemax={100}
						aria-valuenow={Math.round(pct)}
						aria-valuetext="{formatNumber(pct, 0)} % used"
					>
						<span style:width="{pct}%"></span>
					</div>
					<p class="muted">
						{creditsText(summary.used)} used of {creditsText(summary.total, 0)} ({formatNumber(pct, 0)} %).
						{#if summary.mode === 'shadow'}Counted only: no AI work is refused.{/if}
						{#if summary.waiting}{summary.waiting} charges wait to be written.{/if}
					</p>
				</div>
				{#if admin}
					<form
						class="budget"
						onsubmit={(e) => {
							e.preventDefault();
							void saveTotal();
						}}
					>
						<label>
							<span class="k">This month’s credits</span>
							<input
								inputmode="decimal"
								placeholder={formatNumber(summary.total, 0)}
								bind:value={total}
								aria-describedby="budget-help"
							/>
						</label>
						<label class="grow">
							<span class="k">Note</span>
							<input maxlength="500" placeholder="Why (kept in the journal)" bind:value={note} />
						</label>
						<Button type="submit" variant="primary" size="sm" disabled={!totalValid || board.busy}>
							{board.busy ? 'Saving…' : 'Set'}
						</Button>
						<p id="budget-help" class="muted help">
							The total for this month only; the 1st of next month brings the usual monthly credits.
						</p>
						{#if board.writeError}<p class="error" role="alert">{board.writeError}</p>{/if}
					</form>
				{/if}
			{/if}
		</Panel>

		<Panel title="Use by kind" note="This month, every person.">
			<DataTable
				rows={view.by_feature}
				columns={featureColumns}
				caption="Credits by kind of AI work"
				rowKey={(r) => r.feature}
				dense
				emptyTitle="No AI work this month"
			/>
			{#if view.by_day.length}
				<ul class="days" aria-label="Credits by day (IST)">
					{#each view.by_day as day (day.date)}
						<li>
							<span class="date">{day.date.slice(8, 10)}.{day.date.slice(5, 7)}</span>
							<span class="bar"><span style:width="{(day.credits / maxDay) * 100}%"></span></span>
							<span class="num">{formatNumber(day.credits, 2)}</span>
						</li>
					{/each}
				</ul>
			{/if}
		</Panel>

		{#if admin && view.by_person}
			<Panel title="Use by person" note="This month.">
				<DataTable
					rows={view.by_person}
					columns={personColumns}
					caption="Credits by person"
					rowKey={(r) => r.person}
					dense
					emptyTitle="No AI work this month"
				/>
			</Panel>
		{/if}
	</div>

	<Panel title="Recent AI work" note="Newest first; open one for its model calls and searches. Times in IST.">
		{#snippet actions()}
			{#if admin}
				<label class="toggle">
					<input
						type="checkbox"
						checked={board.everyone}
						onchange={(e) => void board.setEveryone(e.currentTarget.checked)}
					/>
					Everyone’s
				</label>
			{/if}
		{/snippet}
		{#if board.operationsState.error && !board.operations.length}
			<ErrorState
				compact
				title="Recent work not loaded"
				message={board.operationsState.error}
				onretry={() => void board.loadOperations()}
			/>
		{:else if !board.operations.length && !board.operationsState.loading}
			<EmptyState compact title="No AI work yet" message="Questions, job runs and reports show here." />
		{:else}
			<ul class="ops">
				{#each board.operations as op (op.key)}
					{@const open = board.openKey === op.key}
					<li class={['op', open && 'open']}>
						<button type="button" class="head" aria-expanded={open} onclick={() => void board.toggle(op.key)}>
							{#if open}<ChevronDown size={16} aria-hidden="true" />{:else}<ChevronRight
									size={16}
									aria-hidden="true"
								/>{/if}
							<span class="when">{istDateTime(new Date(op.at))}</span>
							<span class="title">{operationTitle(op)}</span>
							<span class="meta"
								>{op.label}{op.who && board.everyone ? ` · ${op.who}` : ''} · {operationCounts(op)}</span
							>
							{#if op.status === 'refused'}
								<StatusChip kind="critical" label="Refused" size="sm" />
							{/if}
							<span class="credits">{creditsText(op.credits)}</span>
						</button>
						{#if open}
							<div class="detail">
								{#if board.detailState.loading}
									<Skeleton variant="text" label="Loading the calls" />
								{:else if board.detailState.error}
									<p class="error" role="alert">{board.detailState.error}</p>
								{:else if board.detail}
									{#if op.href}
										<!-- eslint-disable-next-line svelte/no-navigation-without-resolve -- the ledger's own link -->
										<a class="open-link" href={op.href}>Open it</a>
									{/if}
									{#if board.detail.steps.length > 1}
										<ul class="steps">
											{#each board.detail.steps as step (step.step)}
												<li><span>{step.step}</span><span>{creditsText(step.credits)}</span></li>
											{/each}
										</ul>
									{/if}
									<table class="calls">
										<caption class="sr-only">Model calls and searches</caption>
										<thead>
											<tr>
												<th scope="col">#</th>
												<th scope="col">What</th>
												<th scope="col" class="n">Tokens read</th>
												<th scope="col" class="n">Tokens written</th>
												<th scope="col" class="n">Credits</th>
											</tr>
										</thead>
										<tbody>
											{#each board.detail.items as item (item.seq)}
												<tr>
													<td>{item.seq}</td>
													<td
														>{item.kind}{item.step ? ` · ${item.step}` : ''}{item.estimated
															? ' (estimated)'
															: ''}</td
													>
													<td class="n">{formatNumber(item.input_tokens, 0)}</td>
													<td class="n">{formatNumber(item.output_tokens, 0)}</td>
													<td class="n">{formatNumber(item.credits, 2)}</td>
												</tr>
											{/each}
										</tbody>
									</table>
								{/if}
							</div>
						{/if}
					</li>
				{/each}
			</ul>
			{#if board.nextBefore}
				<Button
					size="sm"
					disabled={board.operationsState.loading}
					onclick={() => void board.loadOperations(true)}
				>
					{board.operationsState.loading ? 'Loading…' : 'Show older'}
				</Button>
			{/if}
		{/if}
	</Panel>

	<div class="grid">
		<Panel
			title="What things cost"
			note="Credits per model call by reasoning profile; searches cost the same at every profile."
		>
			<ul class="rates">
				{#each rateLines(view.rates) as line (line)}<li>{line}</li>{/each}
			</ul>
			<p class="muted">
				A model call costs at least {creditsText(view.rates.levels[0]?.minimum ?? 0.02)}. A call that failed
				is not counted. One token is about four characters.
			</p>
		</Panel>
		<Panel title="Journal" note="The month’s credits and every change to them. Times in IST.">
			<DataTable
				rows={view.entries}
				columns={entryColumns}
				caption="Credits journal"
				rowKey={(r, i) => `${r.at}-${i}`}
				dense
				emptyTitle="No entries this month"
			/>
		</Panel>
	</div>
{/if}

<style>
	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 26rem), 1fr));
		gap: var(--vo-space-4);
		margin-bottom: var(--vo-space-4);
	}
	.k {
		display: block;
		font-size: var(--vo-fs-eyebrow);
		font-weight: 600;
		letter-spacing: var(--vo-tracking-eyebrow);
		text-transform: uppercase;
		color: var(--vo-text-muted);
	}
	.muted {
		color: var(--vo-text-muted);
		font-size: var(--vo-fs-label);
	}
	.error {
		color: var(--vo-critical);
		font-size: var(--vo-fs-label);
	}
	.month {
		display: grid;
		gap: var(--vo-space-2);
	}
	.left {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: var(--vo-space-3);
	}
	.left .k {
		flex-basis: 100%;
	}
	.big {
		font-size: 1.75rem;
		font-weight: 650;
		letter-spacing: -0.02em;
		font-variant-numeric: tabular-nums;
	}
	.gauge {
		height: 10px;
		border-radius: var(--vo-radius-pill);
		background: var(--vo-surface-raised);
		overflow: hidden;
	}
	.gauge span {
		display: block;
		height: 100%;
		background: var(--vo-ok);
	}
	.gauge.warning span {
		background: var(--vo-warning);
	}
	.gauge.critical span {
		background: var(--vo-critical);
	}
	.budget {
		display: flex;
		flex-wrap: wrap;
		align-items: flex-end;
		gap: var(--vo-space-2);
		margin-top: var(--vo-space-3);
		padding-top: var(--vo-space-3);
		border-top: 1px solid var(--vo-border);
	}
	.budget label {
		display: grid;
		gap: 4px;
	}
	.budget .grow {
		flex: 1 1 12rem;
	}
	.budget .help {
		flex-basis: 100%;
		margin: 0;
	}
	input:not([type='checkbox']) {
		min-height: var(--vo-target);
		padding: 0 10px;
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
		color: var(--vo-text);
		font: inherit;
	}
	.days {
		display: grid;
		gap: 2px;
		margin: var(--vo-space-3) 0 0;
		padding: 0;
		list-style: none;
		font-size: var(--vo-fs-label);
	}
	.days li {
		display: grid;
		grid-template-columns: 3.5rem 1fr 4.5rem;
		align-items: center;
		gap: var(--vo-space-2);
	}
	.days .bar {
		height: 8px;
		border-radius: var(--vo-radius-pill);
		background: var(--vo-surface-raised);
		overflow: hidden;
	}
	.days .bar span {
		display: block;
		height: 100%;
		background: var(--vo-cat-1);
	}
	.days .num,
	.n,
	.credits {
		text-align: right;
		font-variant-numeric: tabular-nums;
	}
	.date {
		color: var(--vo-text-muted);
	}
	.toggle {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		font-size: var(--vo-fs-label);
	}
	.ops {
		display: grid;
		gap: 2px;
		margin: 0 0 var(--vo-space-3);
		padding: 0;
		list-style: none;
	}
	.op {
		border-bottom: 1px solid var(--vo-border);
	}
	.head {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--vo-space-2);
		width: 100%;
		min-height: var(--vo-target);
		padding: var(--vo-space-1) var(--vo-space-2);
		border: 0;
		background: none;
		color: var(--vo-text);
		font: inherit;
		text-align: left;
		cursor: pointer;
	}
	.head:hover {
		background: var(--vo-surface-raised);
	}
	.when,
	.meta {
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	.title {
		flex: 1 1 14rem;
		min-width: 0;
		font-weight: 600;
		overflow-wrap: anywhere;
	}
	.credits {
		margin-left: auto;
		font-weight: 600;
		white-space: nowrap;
	}
	.detail {
		display: grid;
		gap: var(--vo-space-2);
		padding: 0 var(--vo-space-2) var(--vo-space-3) calc(var(--vo-space-2) + 24px);
		font-size: var(--vo-fs-label);
	}
	.open-link {
		font-weight: 600;
	}
	.steps {
		display: grid;
		gap: 2px;
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.steps li {
		display: flex;
		justify-content: space-between;
		gap: var(--vo-space-3);
	}
	.calls {
		width: 100%;
		border-collapse: collapse;
	}
	.calls th,
	.calls td {
		padding: 3px 6px;
		border-bottom: 1px solid var(--vo-border);
		text-align: left;
	}
	.calls th {
		font-weight: 600;
		color: var(--vo-text-muted);
	}
	.calls .n {
		text-align: right;
	}
	.rates {
		display: grid;
		gap: 4px;
		margin: 0 0 var(--vo-space-2);
		padding-left: 1.1rem;
	}
	@media (max-width: 639px) {
		.calls th:nth-child(3),
		.calls td:nth-child(3),
		.calls th:nth-child(4),
		.calls td:nth-child(4) {
			display: none;
		}
	}
</style>
