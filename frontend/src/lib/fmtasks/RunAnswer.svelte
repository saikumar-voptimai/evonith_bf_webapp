<!--
@component
The answer of one run of a scheduled job: its status, the skills (with the versions run), model and tools, the steps
(each skill, then the composed answer) with their state, the conversation the worker wrote (questions, answers, tool
trace), and the charts and datasets it made below. A finished run links to the conversation in FurnaceMind, where its
owner can ask a follow-up and rates the run's answer (the job's next run reads the rating).
-->
<script lang="ts">
	import ExternalLink from '@lucide/svelte/icons/external-link';
	import { resolve } from '$app/paths';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import ErrorState from '#lib/components/ErrorState.svelte';
	import Skeleton from '#lib/components/Skeleton.svelte';
	import StatusChip from '#lib/components/StatusChip.svelte';
	import DatasetPanel from '#lib/furnacemind/DatasetPanel.svelte';
	import FigurePanel from '#lib/furnacemind/FigurePanel.svelte';
	import {
		latestArtifacts,
		messageArtifacts,
		reasoningLabel,
		type ArtifactRef
	} from '#lib/furnacemind/furnacemind.ts';
	import type { FeedbackState } from '#lib/furnacemind/chat.svelte.ts';
	import MessageItem from '#lib/furnacemind/MessageItem.svelte';
	import {
		isActive,
		runFacts,
		runLabel,
		runStatus,
		stepFacts,
		stepStatus,
		type TaskRunDetail,
		type ToolOption
	} from './tasks.ts';

	interface Props {
		detail: TaskRunDetail | null;
		loading: boolean;
		error: string | null;
		/** The worker's last progress text of the run. */
		progress?: string;
		/** Labels of the tools, by name. */
		tools: readonly ToolOption[];
		onretry: () => void;
		/** Saving state of the ratings, by answer seq. */
		feedback?: Record<number, FeedbackState>;
		/** Rate the run's answer (the job's owner: `detail.can_continue`). */
		onrate?: (seq: number, rating: 'up' | 'down', comment: string) => Promise<boolean>;
		onundo?: (seq: number, preferenceId: number) => Promise<boolean>;
	}

	let { detail, loading, error, progress, tools, onretry, feedback = {}, onrate, onundo }: Props = $props();

	const run = $derived(detail?.run ?? null);
	const status = $derived(run ? runStatus(run) : null);
	const messages = $derived(detail?.conversation?.messages ?? []);
	const refs = $derived(messages.flatMap((m) => (m.role === 'assistant' ? messageArtifacts(m) : [])));
	let picked = $state<{ figure: string | null; dataset: string | null }>({ figure: null, dataset: null });
	const figure = $derived(refs.find((r) => r.key === picked.figure) ?? latestArtifacts(refs).figure);
	const dataset = $derived(refs.find((r) => r.key === picked.dataset) ?? latestArtifacts(refs).dataset);
	const shown = $derived([figure?.key ?? null, dataset?.key ?? null]);
	const toolLabels = $derived(
		(detail?.tools ?? []).map((name) => tools.find((t) => t.name === name)?.label ?? name)
	);
	const skillLabels = $derived(
		(detail?.skills ?? []).map((s) => (s.version ? `${s.name} v${s.version}` : s.name))
	);
	const model = $derived(detail?.reasoning_level ? reasoningLabel(detail.reasoning_level) : null);
	const steps = $derived(run?.steps ?? []);
	/** The answer its owner rates: the run's final answer, once the run has ended. */
	const rated = $derived(
		run && detail?.can_continue && onrate && !isActive(run) ? (run.answer_seq ?? null) : null
	);

	function pick(ref: ArtifactRef): void {
		if (ref.part.type === 'plotly') picked = { ...picked, figure: ref.key };
		else picked = { ...picked, dataset: ref.key };
	}
</script>

{#if loading && !detail}
	<Skeleton variant="block" height="14rem" label="Loading the answer" />
{:else if error && !detail}
	<ErrorState title="Answer not loaded" message={error} {onretry} compact />
{:else if !detail || !run || !status}
	<EmptyState title="No run chosen" message="Choose a run above to read its answer." compact />
{:else}
	<div class="answer">
		<header>
			<StatusChip kind={status.kind} label={status.label} title={run.error ?? undefined} />
			<span class="when">{runLabel(run)} IST</span>
			{#each runFacts(run) as fact (fact)}<span class="fact">{fact}</span>{/each}
			{#if detail.conversation && detail.can_continue && !isActive(run)}
				<a class="continue" href="{resolve('/furnacemind')}?c={encodeURIComponent(detail.conversation.id)}">
					<ExternalLink size={14} strokeWidth={2} aria-hidden="true" /> Continue in FurnaceMind
				</a>
			{/if}
		</header>

		{#if skillLabels.length || model || toolLabels.length}
			<dl class="tools">
				{#if skillLabels.length}<div>
						<dt class="k">Skills</dt>
						<dd>{skillLabels.join(' → ')}</dd>
					</div>{/if}
				{#if model}<div>
						<dt class="k">Model</dt>
						<dd>{model}</dd>
					</div>{/if}
				{#if toolLabels.length}<div>
						<dt class="k">Tools</dt>
						<dd>{toolLabels.join(' · ')}</dd>
					</div>{/if}
			</dl>
		{/if}

		{#if steps.length}
			<ol class="steps" aria-label="Steps of the run">
				{#each steps as step, i (i)}
					{@const st = stepStatus(step)}
					<li class="step">
						<StatusChip kind={st.kind} label={st.label} title={step.error ?? undefined} />
						<span class="name">{step.kind === 'compose' ? 'Composed answer' : step.name}</span>
						{#each stepFacts(step) as fact (fact)}<span class="fact">{fact}</span>{/each}
						{#if step.error}<span class="err">{step.error}</span>{/if}
					</li>
				{/each}
			</ol>
		{/if}

		{#if run.status === 'skipped'}
			<p class="note">{run.error || 'This slot was not run.'}</p>
		{:else if isActive(run)}
			<p class="note" role="status">
				{run.status === 'queued' ? 'Waiting for the worker…' : progress || 'FurnaceMind is working on it…'}
			</p>
		{:else if run.status === 'failed' && run.error}
			<p class="note bad">{run.error}</p>
		{:else if run.status === 'partial' && run.error}
			<p class="note warn">{run.error}</p>
		{/if}

		{#if messages.length}
			<div class="log">
				{#each messages as message (message.seq)}
					<MessageItem
						{message}
						{shown}
						feedback={feedback[message.seq]}
						readonly={message.seq !== rated}
						onpick={pick}
						onrate={onrate ?? (async () => false)}
						{onundo}
					/>
				{/each}
			</div>
		{/if}

		{#if figure || dataset}
			<div class="artifacts">
				{#if figure}<FigurePanel artifact={figure} />{/if}
				{#if dataset}<DatasetPanel artifact={dataset} fullCsv={async () => null} />{/if}
			</div>
		{/if}
	</div>
{/if}

<style>
	.answer {
		display: grid;
		gap: var(--vo-space-3);
		min-width: 0;
	}
	header {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--vo-space-2);
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	.fact::before {
		content: '· ';
	}
	.continue {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		margin-left: auto;
		min-height: var(--vo-target);
		padding: 0 var(--vo-space-2);
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
		color: var(--vo-text);
		font-weight: 600;
		text-decoration: none;
	}
	.continue:hover {
		background: var(--vo-bg);
	}
	.tools {
		display: grid;
		gap: 2px;
		margin: 0;
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	.tools div {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
	}
	.tools dd {
		margin: 0;
		min-width: 0;
		overflow-wrap: anywhere;
	}
	.steps {
		display: grid;
		gap: var(--vo-space-1);
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.step {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--vo-space-2);
		padding: var(--vo-space-1) var(--vo-space-2);
		border-left: 3px solid var(--vo-border);
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	.step .name {
		font-size: var(--vo-fs-body);
		font-weight: 600;
		color: var(--vo-text);
	}
	.step .err {
		flex-basis: 100%;
		color: var(--vo-critical);
	}
	.k {
		font-size: var(--vo-fs-eyebrow);
		font-weight: 600;
		letter-spacing: var(--vo-tracking-eyebrow);
		text-transform: uppercase;
		margin-right: var(--vo-space-1);
	}
	.note {
		margin: 0;
		padding: var(--vo-space-2) var(--vo-space-3);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface-raised);
		font-size: var(--vo-fs-body);
	}
	.note.bad {
		background: var(--vo-critical-bg);
	}
	.note.warn {
		background: var(--vo-warning-bg);
	}
	.log {
		display: grid;
		gap: var(--vo-space-3);
		min-width: 0;
	}
	.artifacts {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 26rem), 1fr));
		gap: var(--vo-space-3);
		min-width: 0;
	}
</style>
