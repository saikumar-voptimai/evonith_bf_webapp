<!--
@component
Form of a scheduled task in a drawer: a template to start from (new tasks), the name, what FurnaceMind is asked, an
optional quick skill, the tools the agent may use, when it runs (times on chosen weekdays, every N hours, or on
request only), the reasoning level and whether the schedule is on. Mount it when the form opens; it starts from
`task` (a change) or an empty draft (a new task).
-->
<script lang="ts">
	import { untrack } from 'svelte';
	import Plus from '@lucide/svelte/icons/plus';
	import X from '@lucide/svelte/icons/x';
	import Button from '#lib/components/Button.svelte';
	import Dialog from '#lib/components/Dialog.svelte';
	import type { SkillList } from '#lib/furnacemind/furnacemind.ts';
	import {
		draftFrom,
		draftProblems,
		emptyDraft,
		normaliseTime,
		skillIgnores,
		toolGroups,
		toSave,
		WEEKDAYS,
		withSchedule,
		type Draft,
		type Task,
		type TaskOptions,
		type TaskSave
	} from './tasks.ts';

	interface Props {
		/** The task changed; null: a new task. */
		task: Task | null;
		options: TaskOptions;
		skills: SkillList | null;
		saving: boolean;
		error: string | null;
		onsave: (body: TaskSave) => void;
		onclose: () => void;
	}

	let { task, options, skills, saving, error, onsave, onclose }: Props = $props();

	const uid = $props.id();
	const KINDS = [
		['times', 'At set times'],
		['interval', 'Every few hours'],
		['manual', 'On request only']
	] as const;
	let draft = $state<Draft>(untrack(() => (task ? draftFrom(task, options) : emptyDraft(options))));
	let template = $state('');
	let newTime = $state('');
	let timeError = $state<string | null>(null);
	let tried = $state(false);

	const problems = $derived(draftProblems(draft));
	const groups = $derived(toolGroups(options.tools));
	const ignored = $derived(skillIgnores(draft, options.tools));
	const skillList = $derived(skills?.skills ?? []);
	const chosenSkill = $derived(skillList.find((s) => s.slug === draft.skill) ?? null);
	const templateNote = $derived(options.templates.find((t) => t.id === template)?.note ?? '');

	function useTemplate(id: string): void {
		template = id;
		const t = options.templates.find((x) => x.id === id);
		if (t) draft = draftFrom(t, options);
	}

	function usePreset(id: string): void {
		const p = options.presets.find((x) => x.id === id);
		if (!p) return;
		draft = withSchedule(draft, p.schedule);
	}

	function addTime(): void {
		const t = normaliseTime(newTime);
		if (!t) {
			timeError = 'Type a time of day, e.g. 06:15.';
			return;
		}
		timeError = null;
		newTime = '';
		if (!draft.times.includes(t)) draft.times = [...draft.times, t].sort();
	}

	function toggleDay(day: number): void {
		draft.days = draft.days.includes(day)
			? draft.days.filter((d) => d !== day)
			: [...draft.days, day].sort((a, b) => a - b);
	}

	function toggleTool(name: string, on: boolean): void {
		draft.tools = on ? [...new Set([...draft.tools, name])] : draft.tools.filter((t) => t !== name);
	}

	function submit(event: SubmitEvent): void {
		event.preventDefault();
		tried = true;
		if (problems.length || saving) return;
		onsave(toSave(draft));
	}
</script>

<Dialog
	open
	variant="drawer"
	side="right"
	size="lg"
	title={task ? `Change “${task.name}”` : 'New scheduled task'}
	description="FurnaceMind runs the task at the times you set, with the tools you allow, and keeps every answer."
	{onclose}
>
	<form id="{uid}-form" class="form" onsubmit={submit} novalidate>
		{#if !task && options.templates.length}
			<fieldset>
				<legend>Start from a template</legend>
				<div class="chips">
					{#each options.templates as t (t.id)}
						<button
							type="button"
							class={['chip', template === t.id && 'on']}
							aria-pressed={template === t.id}
							onclick={() => useTemplate(t.id)}>{t.name}</button
						>
					{/each}
				</div>
				{#if templateNote}<p class="hint">{templateNote}</p>{/if}
			</fieldset>
		{/if}

		<label class="field">
			<span class="k">Name</span>
			<input type="text" maxlength="80" bind:value={draft.name} placeholder="e.g. Shift handover brief" />
		</label>

		<label class="field">
			<span class="k">Quick skill (optional)</span>
			<select bind:value={draft.skill}>
				<option value="">None: answer the instruction only</option>
				{#each skillList as s (s.slug)}
					<option value={s.slug}>{s.name}</option>
				{/each}
				{#if draft.skill && !chosenSkill}
					<option value={draft.skill}>{draft.skill} (not offered now)</option>
				{/if}
			</select>
			{#if chosenSkill}<span class="hint">{chosenSkill.description}</span>{/if}
		</label>

		<label class="field">
			<span class="k">{draft.skill ? 'Then ask (optional)' : 'What FurnaceMind is asked'}</span>
			<textarea
				rows="5"
				maxlength="4000"
				bind:value={draft.instruction}
				placeholder={draft.skill
					? 'A follow-up on the skill’s note, e.g. “List the three actions for the next shift.”'
					: 'e.g. “Compare the fuel rate, ETA CO and production of the last shift with the week before, and plot them.”'}
			></textarea>
			<span class="hint"
				>The run has no one to answer questions: say what to look at, over which period, and what to show.</span
			>
		</label>

		<fieldset>
			<legend>When it runs</legend>
			<div class="chips" role="group" aria-label="Common schedules">
				{#each options.presets as p (p.id)}
					<button type="button" class="chip" onclick={() => usePreset(p.id)}>{p.label}</button>
				{/each}
			</div>
			<div class="segmented" role="radiogroup" aria-label="Kind of schedule">
				{#each KINDS as [kind, label] (kind)}
					<label class={['seg', draft.kind === kind && 'on']}>
						<input type="radio" name="{uid}-kind" value={kind} bind:group={draft.kind} />
						{label}
					</label>
				{/each}
			</div>

			{#if draft.kind === 'times'}
				<div class="row">
					<span class="k">Times (IST)</span>
					<ul class="chips times" aria-label="Times of day">
						{#each draft.times as t (t)}
							<li class="chip on">
								{t}
								<button
									type="button"
									class="x"
									aria-label="Remove {t}"
									onclick={() => (draft.times = draft.times.filter((x) => x !== t))}
								>
									<X size={12} strokeWidth={2.5} aria-hidden="true" />
								</button>
							</li>
						{/each}
					</ul>
					<div class="add">
						<input
							type="text"
							inputmode="numeric"
							placeholder="HH:MM"
							aria-label="Time to add"
							bind:value={newTime}
							onkeydown={(e) => {
								if (e.key === 'Enter') {
									e.preventDefault();
									addTime();
								}
							}}
						/>
						<Button size="sm" icon={Plus} onclick={addTime}>Add</Button>
					</div>
					{#if timeError}<span class="hint bad">{timeError}</span>{/if}
				</div>
				<div class="row">
					<span class="k">Days</span>
					<div class="chips" role="group" aria-label="Weekdays">
						{#each WEEKDAYS as day, i (day)}
							<button
								type="button"
								class={['chip', draft.days.includes(i) && 'on']}
								aria-pressed={draft.days.includes(i)}
								onclick={() => toggleDay(i)}>{day}</button
							>
						{/each}
					</div>
				</div>
			{:else if draft.kind === 'interval'}
				<div class="inline">
					<label class="field">
						<span class="k">Every</span>
						<select bind:value={draft.everyHours}>
							{#each options.interval_hours as h (h)}
								<option value={h}>{h} h</option>
							{/each}
						</select>
					</label>
					<label class="field">
						<span class="k">At minute</span>
						<input type="number" min="0" max="59" step="1" bind:value={draft.minute} />
					</label>
				</div>
				<p class="hint">
					Counted from midnight IST: every {draft.everyHours} h at :{String(draft.minute).padStart(2, '0')}.
				</p>
			{:else}
				<p class="hint">The task runs only when someone presses Run now.</p>
			{/if}
		</fieldset>

		<fieldset>
			<legend>Tools FurnaceMind may use</legend>
			{#each groups as group (group.label)}
				<div class="group">
					<span class="k">{group.label}</span>
					{#each group.tools as tool (tool.name)}
						<label class="tool">
							<input
								type="checkbox"
								checked={draft.tools.includes(tool.name)}
								onchange={(e) => toggleTool(tool.name, e.currentTarget.checked)}
							/>
							<span>
								<span class="name">{tool.label}</span>
								<span class="hint">{tool.description}</span>
							</span>
						</label>
					{/each}
				</div>
			{/each}
			{#if ignored.length}
				<p class="hint">
					The quick skill reads plant data only: {ignored.map((t) => t.label).join(', ')}
					{ignored.length === 1 ? 'is' : 'are'} used by the follow-up instruction, not by the skill.
				</p>
			{/if}
			{#if !draft.tools.length}
				<p class="hint">No tools: FurnaceMind answers from what it knows, without reading plant data.</p>
			{/if}
		</fieldset>

		<div class="inline">
			<label class="field">
				<span class="k">Reasoning</span>
				<select bind:value={draft.reasoning}>
					{#each options.reasoning_levels as level (level)}
						<option value={level}>{level}</option>
					{/each}
				</select>
			</label>
			<label class="check">
				<input type="checkbox" bind:checked={draft.enabled} />
				Schedule on (off: runs only on request)
			</label>
		</div>

		{#if tried && problems.length}
			<ul class="problems" role="alert">
				{#each problems as p (p)}<li>{p}</li>{/each}
			</ul>
		{/if}
		{#if error}<p class="problems" role="alert">{error}</p>{/if}
	</form>

	{#snippet footer()}
		<Button variant="ghost" onclick={onclose}>Cancel</Button>
		<Button variant="primary" type="submit" form="{uid}-form" disabled={saving}
			>{saving ? 'Saving…' : task ? 'Save changes' : 'Create task'}</Button
		>
	{/snippet}
</Dialog>

<style>
	.form {
		display: grid;
		gap: var(--vo-space-4);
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
	input[type='text'],
	input[type='number'],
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
	}
	.hint {
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
		margin: 0;
	}
	.hint.bad,
	.problems {
		color: var(--vo-critical);
	}
	.problems {
		margin: 0;
		padding: var(--vo-space-2) var(--vo-space-3);
		padding-left: var(--vo-space-5);
		border-radius: var(--vo-radius-control);
		background: var(--vo-critical-bg);
		font-size: var(--vo-fs-body);
	}
	p.problems {
		padding-left: var(--vo-space-3);
	}
	.chips {
		display: flex;
		flex-wrap: wrap;
		gap: var(--vo-space-1);
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.chip {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		min-height: 30px;
		padding: 0 10px;
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-pill);
		background: var(--vo-surface);
		font-size: var(--vo-fs-label);
		color: var(--vo-text);
	}
	button.chip:hover {
		background: var(--vo-bg);
	}
	.chip.on {
		background: var(--vo-cream);
		border-color: var(--vo-cream-line-strong);
		font-weight: 600;
	}
	.x {
		display: inline-grid;
		place-items: center;
		width: 20px;
		height: 20px;
		padding: 0;
		border: 0;
		border-radius: var(--vo-radius-pill);
		background: none;
		color: var(--vo-text-muted);
	}
	.x:hover {
		background: var(--vo-cream-raised);
		color: var(--vo-text);
	}
	.segmented {
		display: flex;
		flex-wrap: wrap;
		gap: 0;
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-control);
		overflow: hidden;
		width: fit-content;
		max-width: 100%;
	}
	.seg {
		display: inline-flex;
		align-items: center;
		min-height: var(--vo-target);
		padding: 0 var(--vo-space-3);
		font-size: var(--vo-fs-label);
		cursor: pointer;
		background: var(--vo-surface);
	}
	.seg + .seg {
		border-left: 1px solid var(--vo-border-input);
	}
	.seg.on {
		background: var(--vo-cream);
		font-weight: 600;
	}
	.seg input {
		position: absolute;
		opacity: 0;
		pointer-events: none;
	}
	.seg:has(input:focus-visible) {
		outline: 2px solid var(--vo-focus);
		outline-offset: -2px;
	}
	.row {
		display: grid;
		gap: 4px;
	}
	.add {
		display: flex;
		gap: var(--vo-space-1);
		align-items: center;
	}
	.add input {
		width: 7rem;
	}
	.inline {
		display: flex;
		flex-wrap: wrap;
		gap: var(--vo-space-3);
		align-items: end;
	}
	.inline .field {
		min-width: 8rem;
	}
	.group {
		display: grid;
		gap: 2px;
	}
	.group + .group {
		margin-top: var(--vo-space-2);
	}
	.tool {
		display: grid;
		grid-template-columns: auto 1fr;
		gap: var(--vo-space-2);
		align-items: start;
		padding: 4px 0;
		cursor: pointer;
	}
	.tool input {
		margin-top: 3px;
	}
	.tool .name {
		display: block;
		font-size: var(--vo-fs-body);
		font-weight: 600;
	}
	.check {
		display: inline-flex;
		align-items: center;
		gap: var(--vo-space-2);
		min-height: var(--vo-target);
		font-size: var(--vo-fs-body);
	}
</style>
