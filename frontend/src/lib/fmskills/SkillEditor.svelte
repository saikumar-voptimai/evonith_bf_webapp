<!--
@component
Editor of one FurnaceMind skill (12 Dec 2026): its header (name, description, button text, folder of a library
skill, plant analysis, tools) and its body (the instruction, or with an analysis the note's layout) with the
variables it may use and a preview. Supervisors and administrators save the draft, publish, discard the draft, try
it in the chat and download its file; other roles read the published version. Mount it per skill and revision (a
`{#key}`), so it starts again from what is stored after every write.
-->
<script lang="ts">
	import { untrack } from 'svelte';
	import Archive from '@lucide/svelte/icons/archive';
	import ArchiveRestore from '@lucide/svelte/icons/archive-restore';
	import Copy from '@lucide/svelte/icons/copy';
	import Download from '@lucide/svelte/icons/download';
	import Eye from '@lucide/svelte/icons/eye';
	import FlaskConical from '@lucide/svelte/icons/flask-conical';
	import Pencil from '@lucide/svelte/icons/pencil';
	import Save from '@lucide/svelte/icons/save';
	import Send from '@lucide/svelte/icons/send';
	import Undo2 from '@lucide/svelte/icons/undo-2';
	import { resolve } from '$app/paths';
	import Button from '#lib/components/Button.svelte';
	import StatusChip from '#lib/components/StatusChip.svelte';
	import { toolGroups } from '#lib/fmtasks/tasks.ts';
	import MarkdownText from '#lib/furnacemind/MarkdownText.svelte';
	import {
		allowedVariables,
		docOf,
		docProblems,
		editorDoc,
		emptyDoc,
		fillVariables,
		SAMPLE_VALUES,
		sameDoc,
		toolAllowed,
		tryQuery,
		versionBadge,
		type Collection,
		type Skill,
		type SkillDoc,
		type SkillOptions
	} from './skills.ts';

	interface Props {
		/** The skill; null: the form of a new skill. */
		skill: Skill | null;
		collection: Collection;
		options: SkillOptions;
		/** Library folders to offer. */
		folders: string[];
		editable: boolean;
		busy: boolean;
		oncreate: (doc: SkillDoc, folder: string, note: string, publish: boolean) => void;
		onsave: (doc: SkillDoc, note: string) => void;
		/** Publish: `doc` when the form holds unsaved changes (saved as the draft first). */
		onpublish: (doc: SkillDoc | null, note: string) => void;
		ondiscard: () => void;
		ondownload: () => void;
		onarchive: () => void;
		onunarchive: () => void;
		onmove: (folder: string) => void;
		oncopy: () => void;
	}

	let {
		skill,
		collection,
		options,
		folders,
		editable,
		busy,
		oncreate,
		onsave,
		onpublish,
		ondiscard,
		ondownload,
		onarchive,
		onunarchive,
		onmove,
		oncopy
	}: Props = $props();

	const uid = $props.id();
	const archived = $derived(!!skill?.archived_at);
	const canWrite = $derived(editable && !archived);
	const stored = $derived<SkillDoc>(
		skill
			? canWrite
				? editorDoc(skill)
				: skill.published
					? docOf(skill.published)
					: editorDoc(skill)
			: emptyDoc()
	);
	let doc = $state<SkillDoc>(untrack(() => structuredClone($state.snapshot(stored))));
	let folder = $state(untrack(() => skill?.folder ?? (collection === 'library' ? (folders[0] ?? '') : '')));
	let note = $state(untrack(() => skill?.draft?.change_note ?? ''));
	let preview = $state(false);
	let tried = $state(false);
	let area = $state<HTMLTextAreaElement>();

	const dirty = $derived(!sameDoc(doc, stored));
	const problems = $derived(docProblems(doc, collection, options));
	const groups = $derived(toolGroups(options.tools));
	const variables = $derived(allowedVariables(options, doc.analysis));
	const analysis = $derived(options.analyses.find((a) => a.key === doc.analysis) ?? null);
	const badge = $derived(skill ? versionBadge(skill) : null);
	const folderChoices = $derived([...new Set([...folders, ...options.default_folders])]);
	const tryVersion = $derived(skill?.draft && !dirty ? skill.draft.version : null);

	function toggleTool(name: string, on: boolean): void {
		const tools = doc.tools ?? [];
		doc.tools = on ? [...new Set([...tools, name])] : tools.filter((t) => t !== name);
	}

	function setAnalysis(key: string): void {
		const next = options.analyses.find((a) => a.key === key) ?? null;
		const was = options.analyses.find((a) => a.key === doc.analysis) ?? null;
		doc.analysis = next?.key ?? null;
		// A new layout when the body was empty or still the previous analysis's as shipped.
		if (next && (!doc.body.trim() || doc.body.trim() === was?.default_layout.trim()))
			doc.body = next.default_layout;
		if (next) doc.tools = (doc.tools ?? []).filter((t) => options.plant_tools.includes(t));
	}

	function insertVariable(name: string): void {
		const text = `{${name}}`;
		const el = area;
		if (!el) {
			doc.body += text;
			return;
		}
		const start = el.selectionStart ?? doc.body.length;
		const end = el.selectionEnd ?? start;
		doc.body = doc.body.slice(0, start) + text + doc.body.slice(end);
		requestAnimationFrame(() => {
			el.focus();
			el.setSelectionRange(start + text.length, start + text.length);
		});
	}

	function check(): boolean {
		tried = true;
		return !problems.length && !busy;
	}

	function save(event: SubmitEvent): void {
		event.preventDefault();
		if (!check()) return;
		if (skill) onsave($state.snapshot(doc), note.trim());
		else oncreate($state.snapshot(doc), folder, note.trim(), false);
	}

	function publish(): void {
		if (!check()) return;
		if (skill) onpublish(dirty ? $state.snapshot(doc) : null, note.trim());
		else oncreate($state.snapshot(doc), folder, note.trim(), true);
	}
</script>

<form id="{uid}-form" class="editor" onsubmit={save} novalidate>
	{#if skill}
		<div class="state">
			{#if badge}<StatusChip size="sm" kind={badge.kind} label={badge.text} />{/if}
			<span class="muted"><code>{skill.slug}</code></span>
			{#if archived}<StatusChip size="sm" kind="stale" label="Archived" />{/if}
			{#if skill.used_by.length}
				<span class="muted"
					>Run by {skill.used_by.length === 1 ? 'job' : 'jobs'}: {skill.used_by.join(', ')}</span
				>
			{/if}
			{#if dirty && canWrite}<span class="unsaved">Unsaved changes</span>{/if}
		</div>
	{/if}
	{#if !canWrite && skill && !archived}
		<p class="hint">
			{editable ? '' : 'Read only: a supervisor or an administrator edits skills. '}Shown: the published
			version.
		</p>
	{/if}

	<div class="grid">
		<label class="field">
			<span class="k">Name</span>
			<input
				type="text"
				maxlength="60"
				bind:value={doc.name}
				disabled={!canWrite}
				placeholder="e.g. Coke check"
			/>
		</label>
		{#if collection === 'library'}
			<label class="field">
				<span class="k">Folder</span>
				<input
					type="text"
					maxlength="40"
					list="{uid}-folders"
					bind:value={folder}
					disabled={!canWrite}
					placeholder="e.g. Reports"
				/>
				<datalist id="{uid}-folders">
					{#each folderChoices as f (f)}<option value={f}></option>{/each}
				</datalist>
				{#if skill && canWrite && folder.trim() !== skill.folder}
					<Button size="sm" variant="ghost" disabled={busy} onclick={() => onmove(folder.trim())}
						>Move to “{folder.trim() || 'no folder'}”</Button
					>
				{/if}
			</label>
		{/if}
	</div>

	<label class="field">
		<span class="k">Description</span>
		<input
			type="text"
			maxlength="300"
			bind:value={doc.description}
			disabled={!canWrite}
			placeholder="One line: what the skill gives."
		/>
	</label>

	<label class="field">
		<span class="k">{collection === 'quick' ? 'What the chat shows on a click' : 'Title of a run'}</span>
		<input
			type="text"
			maxlength="120"
			bind:value={doc.button_text}
			disabled={!canWrite}
			placeholder={'e.g. Coke check: {shift_date}, shift {shift_label}'}
		/>
		<span class="hint">Empty: the name. Variables are filled when it runs.</span>
	</label>

	<label class="field">
		<span class="k">Plant analysis</span>
		<select
			value={doc.analysis ?? ''}
			disabled={!canWrite}
			onchange={(e) => setAnalysis(e.currentTarget.value)}
		>
			<option value="">None: the body is the question</option>
			{#each options.analyses as a (a.key)}<option value={a.key}>{a.title}</option>{/each}
		</select>
		<span class="hint">
			{analysis
				? `${analysis.title} computes its numbers and chart from the plant’s records; the body is the note’s layout.`
				: 'FurnaceMind answers the body with the tools ticked below.'}
		</span>
	</label>

	<fieldset>
		<legend>Tools</legend>
		{#each groups as group (group.label)}
			<div class="group">
				<span class="k">{group.label}</span>
				{#each group.tools as tool (tool.name)}
					{@const allowed = toolAllowed(tool, collection, doc)}
					<label class={['tool', !allowed && 'off']}>
						<input
							type="checkbox"
							checked={(doc.tools ?? []).includes(tool.name)}
							disabled={!canWrite || (!allowed && !(doc.tools ?? []).includes(tool.name))}
							onchange={(e) => toggleTool(tool.name, e.currentTarget.checked)}
						/>
						<span>
							<span class="name">{tool.label}</span>
							<span class="hint"
								>{allowed
									? tool.description
									: collection === 'quick'
										? 'Not for a quick button: plant data only.'
										: 'Not with a plant analysis: plant data only.'}</span
							>
						</span>
					</label>
				{/each}
			</div>
		{/each}
		{#if doc.analysis}<p class="hint">The analysis also shows its chart (always offered).</p>{/if}
	</fieldset>

	<div class="field">
		<div class="body-head">
			<label class="k" for="{uid}-body">{doc.analysis ? 'Note layout' : 'Instruction'}</label>
			<Button
				size="sm"
				variant="ghost"
				icon={preview ? Pencil : Eye}
				aria-pressed={preview}
				onclick={() => (preview = !preview)}>{preview ? 'Edit' : 'Preview'}</Button
			>
		</div>
		{#if preview}
			<div class="preview" aria-label="Preview with sample values">
				<MarkdownText text={fillVariables(doc.body, SAMPLE_VALUES) || '_(empty)_'} />
			</div>
		{:else}
			<textarea
				id="{uid}-body"
				rows="12"
				maxlength={options.body_chars}
				bind:this={area}
				bind:value={doc.body}
				disabled={!canWrite}
				placeholder={doc.analysis
					? 'How the note is laid out: headings, what each line says.'
					: 'What FurnaceMind is asked: what to look at, over which period, what to show.'}></textarea>
		{/if}
		<div class="vars" role="group" aria-label="Variables">
			<span class="hint">Variables:</span>
			{#each Object.entries(variables) as [name, meaning] (name)}
				<button
					type="button"
					class="chip"
					title={meaning}
					disabled={!canWrite || preview}
					onclick={() => insertVariable(name)}>{`{${name}}`}</button
				>
			{/each}
		</div>
	</div>

	{#if canWrite}
		<label class="field">
			<span class="k">Change note</span>
			<input
				type="text"
				maxlength="300"
				bind:value={note}
				placeholder="What changed and why (kept with the version)"
			/>
		</label>
	{/if}

	{#if tried && problems.length && canWrite}
		<ul class="problems" role="alert">
			{#each problems as p (p)}<li>{p}</li>{/each}
		</ul>
	{/if}

	<div class="actions">
		{#if canWrite}
			<Button type="submit" variant="secondary" icon={Save} disabled={busy || (!!skill && !dirty)}
				>{skill ? 'Save draft' : 'Create as draft'}</Button
			>
			<Button
				variant="primary"
				icon={Send}
				disabled={busy || (!!skill && !dirty && !skill.draft)}
				onclick={publish}>{skill ? 'Publish' : 'Create and publish'}</Button
			>
			{#if skill?.draft}
				<Button variant="ghost" icon={Undo2} disabled={busy} onclick={ondiscard}>Discard draft</Button>
			{/if}
		{/if}
		{#if skill && !archived && (skill.published || skill.draft)}
			{#if editable && tryVersion !== null}
				<a class="link" href="{resolve('/furnacemind')}?{tryQuery(skill, tryVersion)}">
					<FlaskConical size={15} strokeWidth={2} aria-hidden="true" /> Try draft v{tryVersion}
				</a>
			{:else if editable && skill.collection === 'library' && skill.published}
				<a class="link" href="{resolve('/furnacemind')}?{tryQuery(skill, null)}">
					<FlaskConical size={15} strokeWidth={2} aria-hidden="true" /> Try it
				</a>
			{/if}
			<Button size="sm" variant="ghost" icon={Download} onclick={ondownload}>Download .md</Button>
			{#if editable}
				<Button size="sm" variant="ghost" icon={Copy} disabled={busy} onclick={oncopy}
					>Copy to {skill.collection === 'quick' ? 'the library' : 'the quick buttons'}</Button
				>
				<Button size="sm" variant="ghost" icon={Archive} disabled={busy} onclick={onarchive}>Archive</Button>
			{/if}
		{/if}
		{#if skill && archived && editable}
			<Button variant="primary" icon={ArchiveRestore} disabled={busy} onclick={onunarchive}>Bring back</Button
			>
		{/if}
	</div>
</form>

<style>
	.editor {
		display: grid;
		gap: var(--vo-space-3);
		min-width: 0;
	}
	.state {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--vo-space-2);
	}
	.unsaved {
		font-size: var(--vo-fs-label);
		font-weight: 600;
		color: var(--vo-warning);
	}
	.grid {
		display: grid;
		gap: var(--vo-space-3);
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr));
	}
	.field {
		display: grid;
		gap: 4px;
		min-width: 0;
	}
	.k {
		font-size: var(--vo-fs-label);
		font-weight: 600;
		color: var(--vo-text-muted);
	}
	.hint,
	.muted {
		margin: 0;
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	input[type='text'],
	select,
	textarea {
		min-height: var(--vo-target);
		padding: 0 8px;
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
		font: inherit;
		font-size: var(--vo-fs-body);
		color: var(--vo-text);
		min-width: 0;
	}
	textarea {
		padding: 8px;
		resize: vertical;
		line-height: var(--vo-lh-body);
		font-size: var(--vo-fs-body);
	}
	input:disabled,
	select:disabled,
	textarea:disabled {
		background: var(--vo-bg);
		color: var(--vo-text);
	}
	fieldset {
		display: grid;
		gap: var(--vo-space-2);
		margin: 0;
		padding: var(--vo-space-3);
		border: 1px solid var(--vo-border);
		border-radius: var(--vo-radius-control);
		min-width: 0;
	}
	legend {
		padding: 0 var(--vo-space-1);
		font-size: var(--vo-fs-eyebrow);
		font-weight: 600;
		letter-spacing: var(--vo-tracking-eyebrow);
		text-transform: uppercase;
		color: var(--vo-text-muted);
	}
	.group {
		display: grid;
		gap: 2px;
	}
	.tool {
		display: grid;
		grid-template-columns: auto 1fr;
		gap: var(--vo-space-2);
		align-items: start;
		padding: 3px 0;
	}
	.tool.off .name {
		color: var(--vo-text-muted);
	}
	.tool input {
		margin-top: 3px;
	}
	.tool .name {
		display: block;
		font-size: var(--vo-fs-body);
		font-weight: 600;
	}
	.tool .hint {
		display: block;
	}
	.body-head {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--vo-space-2);
	}
	.preview {
		min-height: 12rem;
		padding: var(--vo-space-3);
		border: 1px solid var(--vo-border);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface-raised);
	}
	.vars {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--vo-space-1);
	}
	.chip {
		min-height: 26px;
		padding: 0 8px;
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-pill);
		background: var(--vo-surface);
		font-size: var(--vo-fs-label);
		color: var(--vo-text);
	}
	.chip:hover:not(:disabled) {
		background: var(--vo-cream);
	}
	.problems {
		margin: 0;
		padding: var(--vo-space-2) var(--vo-space-3) var(--vo-space-2) var(--vo-space-5);
		border-radius: var(--vo-radius-control);
		background: var(--vo-critical-bg);
		color: var(--vo-critical);
		font-size: var(--vo-fs-body);
	}
	.actions {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--vo-space-2);
	}
	.link {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		min-height: 32px;
		padding: 0 10px;
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
		color: var(--vo-text);
		font-size: var(--vo-fs-label);
		font-weight: 600;
		text-decoration: none;
	}
	.link:hover {
		background: var(--vo-bg);
	}
	code {
		font-size: var(--vo-fs-label);
	}
</style>
