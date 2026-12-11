<!--
@component
Every version of a skill, newest first, with its change note, author and time (IST). Opening one shows what it
changes against the published version (header fields and a line diff of the body); an editor restores it as the
draft, and anyone downloads its file.
-->
<script lang="ts">
	import Download from '@lucide/svelte/icons/download';
	import RotateCcw from '@lucide/svelte/icons/rotate-ccw';
	import Button from '#lib/components/Button.svelte';
	import ErrorState from '#lib/components/ErrorState.svelte';
	import StatusChip from '#lib/components/StatusChip.svelte';
	import { istDateTime } from '#lib/time/format.ts';
	import {
		docOf,
		headerChanges,
		lineDiff,
		type SkillHistory,
		type SkillVersion,
		type VersionSummary
	} from './skills.ts';

	interface Props {
		history: SkillHistory | null;
		error: string | null;
		shown: SkillVersion | null;
		editable: boolean;
		busy: boolean;
		onopen: (n: number) => void;
		onrestore: (n: number) => void;
		ondownload: (n: number) => void;
		onretry: () => void;
	}

	let { history, error, shown, editable, busy, onopen, onrestore, ondownload, onretry }: Props = $props();

	const STATUS = {
		published: { kind: 'ok', label: 'Published' },
		draft: { kind: 'info', label: 'Draft' },
		superseded: { kind: 'stale', label: 'Superseded' }
	} as const;

	const published = $derived(history?.skill.published ?? null);
	const base = $derived(shown && published && shown.version !== published.version ? published : null);
	const changes = $derived(shown && base ? headerChanges(docOf(base), docOf(shown)) : []);
	const diff = $derived(shown && base ? lineDiff(base.body, shown.body) : []);
	const changed = $derived(diff.some((l) => l.kind !== 'same'));

	function when(v: VersionSummary): string {
		const at = v.published_at ?? v.created_at;
		const by = v.published_by ?? v.created_by;
		return `${istDateTime(new Date(at))} IST · ${by}`;
	}
</script>

{#if error}
	<ErrorState title="History not loaded" message={error} {onretry} compact />
{:else if !history}
	<p class="muted">Reading the versions…</p>
{:else}
	<ol class="versions" aria-label="Versions">
		{#each history.versions as v (v.version)}
			<li>
				<button
					type="button"
					class={['version', shown?.version === v.version && 'on']}
					aria-pressed={shown?.version === v.version}
					onclick={() => onopen(v.version)}
				>
					<span class="v">v{v.version}</span>
					<StatusChip size="sm" kind={STATUS[v.status].kind} label={STATUS[v.status].label} />
					<span class="muted">{when(v)}</span>
					{#if v.change_note}<span class="note">{v.change_note}</span>{/if}
				</button>
			</li>
		{/each}
	</ol>

	{#if shown}
		<section class="shown" aria-label="Version {shown.version}">
			<div class="head">
				<h4>Version {shown.version}{base ? ` against the published v${base.version}` : ''}</h4>
				<div class="acts">
					<Button size="sm" variant="ghost" icon={Download} onclick={() => ondownload(shown.version)}
						>Download .md</Button
					>
					{#if editable && shown.status !== 'draft' && shown.version !== published?.version}
						<Button size="sm" icon={RotateCcw} disabled={busy} onclick={() => onrestore(shown.version)}
							>Restore as draft</Button
						>
					{/if}
				</div>
			</div>
			{#if changes.length}
				<ul class="changes">
					{#each changes as c (c)}<li>{c}</li>{/each}
				</ul>
			{/if}
			{#if base}
				{#if changed}
					<pre class="diff" aria-label="Changes of the body">{#each diff as line, i (i)}<span
								class={['line', line.kind]}
								><span class="mark" aria-hidden="true"
									>{line.kind === 'add' ? '+' : line.kind === 'del' ? '−' : ' '}</span
								>{#if line.kind !== 'same'}<span class="sr-only"
										>{line.kind === 'add' ? 'Added: ' : 'Removed: '}</span
									>{/if}{line.text || ' '}</span
							>{/each}</pre>
				{:else}
					<p class="muted">The body is the same as the published version’s.</p>
				{/if}
			{:else}
				<pre class="diff">{shown.body}</pre>
			{/if}
		</section>
	{/if}
{/if}

<style>
	.versions {
		display: grid;
		gap: var(--vo-space-1);
		margin: 0;
		padding: 0;
		list-style: none;
		max-height: 16rem;
		overflow-y: auto;
	}
	.version {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 4px var(--vo-space-2);
		width: 100%;
		padding: 6px var(--vo-space-2);
		border: 1px solid var(--vo-border);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
		text-align: left;
		color: var(--vo-text);
	}
	.version:hover {
		background: var(--vo-bg);
	}
	.version.on {
		background: var(--vo-cream);
		border-color: var(--vo-cream-line-strong);
	}
	.v {
		font-weight: 600;
		font-size: var(--vo-fs-body);
	}
	.note {
		flex-basis: 100%;
		font-size: var(--vo-fs-label);
		color: var(--vo-text);
	}
	.muted {
		margin: 0;
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	.shown {
		display: grid;
		gap: var(--vo-space-2);
		margin-top: var(--vo-space-3);
	}
	.head {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--vo-space-2);
	}
	.acts {
		display: flex;
		flex-wrap: wrap;
		gap: var(--vo-space-1);
	}
	h4 {
		margin: 0;
		font-size: var(--vo-fs-body);
	}
	.changes {
		margin: 0;
		padding-left: var(--vo-space-5);
		font-size: var(--vo-fs-label);
	}
	.diff {
		margin: 0;
		max-height: 24rem;
		overflow: auto;
		padding: var(--vo-space-2);
		border: 1px solid var(--vo-border);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface-raised);
		font-size: var(--vo-fs-label);
		line-height: var(--vo-lh-body);
		white-space: pre-wrap;
		overflow-wrap: anywhere;
	}
	.line {
		display: block;
	}
	.line.add {
		background: var(--vo-ok-bg);
	}
	.line.del {
		background: var(--vo-critical-bg);
		text-decoration: line-through;
	}
	.mark {
		display: inline-block;
		width: 1.2em;
		font-weight: 700;
	}
</style>
