<!--
@component
Form of a scheduled job in a drawer: a template to start from (new jobs), the name, the library skills it runs in
order (each the latest published version or a pinned one), what FurnaceMind is then asked, the tools the agent may
use, when it runs (times on chosen weekdays, every 15 min to 1 day, or on request only), the model and whether the
schedule is on. Mount it when the form opens; it starts from `task` (a change) or an empty draft (a new job).
-->
<script lang="ts">
	import { untrack } from 'svelte';
	import { resolve } from '$app/paths';
	import ArrowDown from '@lucide/svelte/icons/arrow-down';
	import ArrowUp from '@lucide/svelte/icons/arrow-up';
	import Plus from '@lucide/svelte/icons/plus';
	import X from '@lucide/svelte/icons/x';
	import Button from '#lib/components/Button.svelte';
	import Dialog from '#lib/components/Dialog.svelte';
	import {
		draftFrom,
		draftProblems,
		emptyDraft,
		intervalText,
		libraryFolders,
		modelLabel,
		moveSkill,
		normaliseTime,
		runsPerDay,
		runsText,
		spanText,
		toolGaps,
		toolGroups,
		toSave,
		WEEKDAYS,
		withSchedule,
		withSkillTools,
		type Draft,
		type Task,
		type TaskOptions,
		type TaskSave
	} from './tasks.ts';

	interface Props {
		/** The job changed; null: a new job. */
		task: Task | null;
		options: TaskOptions;
		saving: boolean;
		error: string | null;
		onsave: (body: TaskSave) => void;
		onclose: () => void;
	}

	let { task, options, saving, error, onsave, onclose }: Props = $props();

	const uid = $props.id();
	const KINDS = [
		['times', 'At set times'],
		['interval', 'At an interval'],
		['manual', 'On request only']
	] as const;
	let draft = $state<Draft>(untrack(() => (task ? draftFrom(task, options) : emptyDraft(options))));
	let template = $state('');
	let newTime = $state('');
	let timeError = $state<string | null>(null);
	let pick = $state('');
	let tried = $state(false);

	const problems = $derived(draftProblems(draft, options.max_skills));
	const groups = $derived(toolGroups(options.tools));
	const folders = $derived(libraryFolders(options.library));
	const gaps = $derived(toolGaps(draft, options.library, options.tools));
	const perDay = $derived(runsPerDay(draft));
	const templateNote = $derived(options.templates.find((t) => t.id === template)?.note ?? '');
	const fallback = $derived(options.fallback_models.find((m) => m !== draft.reasoning) ?? null);
	const chosenModel = $derived(options.models.find((m) => m.key === draft.reasoning) ?? null);
	const lastMinute = $derived(Math.min(59, draft.everyMinutes - 1));

	function librarySkill(slug: string) {
		return options.library.find((s) => s.slug === slug) ?? null;
	}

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

	/** Add the picked skill at the end, with the tools it names (the job may untick them). */
	function addSkill(): void {
		if (!pick || draft.skills.some((s) => s.slug === pick)) return;
		const skills = [...draft.skills, { slug: pick, version: null }];
		draft = { ...draft, skills, tools: withSkillTools({ skills, tools: draft.tools }, options.library) };
		pick = '';
	}

	function setVersion(index: number, value: string): void {
		draft.skills = draft.skills.map((s, i) =>
			i === index ? { ...s, version: value ? Number(value) : null } : s
		);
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
	title={task ? `Change “${task.name}”` : 'New scheduled job'}
	description="FurnaceMind runs the job’s skills in order at the times you set, then answers its instruction, with the tools you allow. Every answer is kept."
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

		<fieldset>
			<legend>Skills, in the order they run</legend>
			{#if draft.skills.length}
				<ol class="steps">
					{#each draft.skills as item, i (item.slug)}
						{@const skill = librarySkill(item.slug)}
						<li class="step">
							<span class="n" aria-hidden="true">{i + 1}</span>
							<span class="what">
								<span class="name">{skill?.name ?? item.slug}</span>
								<span class="hint">
									{#if skill}
										{skill.folder || 'No folder'}{skill.analysis ? ' · plant analysis' : ''}
									{:else}
										No published version in the library
									{/if}
								</span>
							</span>
							<select
								aria-label="Version of {skill?.name ?? item.slug}"
								value={item.version === null ? '' : String(item.version)}
								onchange={(e) => setVersion(i, e.currentTarget.value)}
							>
								<option value="">Latest{skill ? ` (v${skill.version} now)` : ''}</option>
								{#if skill && skill.version !== item.version}
									<option value={String(skill.version)}>Pin v{skill.version}</option>
								{/if}
								{#if item.version !== null}
									<option value={String(item.version)}>v{item.version} pinned</option>
								{/if}
							</select>
							<span class="moves">
								<Button
									size="sm"
									variant="ghost"
									iconOnly
									label="Run earlier"
									icon={ArrowUp}
									disabled={i === 0}
									onclick={() => (draft.skills = moveSkill(draft.skills, i, -1))}
								/>
								<Button
									size="sm"
									variant="ghost"
									iconOnly
									label="Run later"
									icon={ArrowDown}
									disabled={i === draft.skills.length - 1}
									onclick={() => (draft.skills = moveSkill(draft.skills, i, 1))}
								/>
								<Button
									size="sm"
									variant="ghost"
									iconOnly
									label="Remove {skill?.name ?? item.slug}"
									icon={X}
									onclick={() => (draft.skills = draft.skills.filter((_, j) => j !== i))}
								/>
							</span>
						</li>
					{/each}
				</ol>
			{/if}
			{#if draft.skills.length < options.max_skills}
				<div class="add">
					<select aria-label="Skill to add" bind:value={pick}>
						<option value="">Add a skill from the library…</option>
						{#each folders as f (f.folder)}
							<optgroup label={f.folder || 'No folder'}>
								{#each f.skills as s (s.slug)}
									<option value={s.slug} disabled={draft.skills.some((x) => x.slug === s.slug)}
										>{s.name}</option
									>
								{/each}
							</optgroup>
						{/each}
					</select>
					<Button size="sm" icon={Plus} disabled={!pick} onclick={addSkill}>Add</Button>
				</div>
			{:else}
				<p class="hint">A job runs at most {options.max_skills} skills.</p>
			{/if}
			<p class="hint">
				Each skill is one step and writes its own note; a failed step does not stop the others. Write and
				version skills in the <a href="{resolve('/furnacemind/skills')}?in=library">skill library</a>.
			</p>
		</fieldset>

		<label class="field">
			<span class="k">{draft.skills.length ? 'Then ask (optional)' : 'What FurnaceMind is asked'}</span>
			<textarea
				rows="5"
				maxlength="4000"
				bind:value={draft.instruction}
				placeholder={draft.skills.length
					? 'How to combine the skills’ notes, e.g. “Write one handover note: the three actions for the next shift first.”'
					: 'e.g. “Compare the fuel rate, ETA CO and production of the last shift with the week before, and plot them.”'}
			></textarea>
			<span class="hint">
				{#if draft.skills.length > 1 && !draft.instruction.trim()}
					Left empty, FurnaceMind combines the notes into one answer.
				{:else}
					The run has no one to answer questions: say what to look at, over which period, and what to show.
				{/if}
			</span>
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
				<p class="hint">{runsText(perDay)}.</p>
			{:else if draft.kind === 'interval'}
				<div class="inline">
					<label class="field">
						<span class="k">Every</span>
						<select bind:value={draft.everyMinutes}>
							{#each options.interval_minutes as m (m)}
								<option value={m}>{spanText(m)}</option>
							{/each}
						</select>
					</label>
					<label class="field">
						<span class="k">First at minute</span>
						<input type="number" min="0" max={lastMinute} step="1" bind:value={draft.minute} />
					</label>
				</div>
				<p class="hint">
					{intervalText(draft)}: {runsText(perDay)}.{#if draft.everyMinutes < 60}
						A run that is still going when the next is due makes that one skip.{/if}
				</p>
			{:else}
				<p class="hint">The job runs only when someone presses Run now.</p>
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
			{#if gaps.length}
				<div class="gaps" role="status">
					<ul>
						{#each gaps as gap (gap.skill)}
							<li>
								<strong>{gap.skill}</strong> uses {gap.tools.map((t) => t.label).join(', ')}, which this job
								does not allow: the step runs without {gap.tools.length === 1 ? 'it' : 'them'}.
							</li>
						{/each}
					</ul>
					<Button size="sm" onclick={() => (draft.tools = withSkillTools(draft, options.library))}
						>Allow them</Button
					>
				</div>
			{/if}
			{#if !draft.tools.length}
				<p class="hint">No tools: FurnaceMind answers from what it knows, without reading plant data.</p>
			{/if}
		</fieldset>

		<div class="inline">
			<label class="field model">
				<span class="k">Model</span>
				<select bind:value={draft.reasoning}>
					{#each options.models as m (m.key)}
						<option value={m.key}>{modelLabel(m)}</option>
					{/each}
				</select>
				<span class="hint">
					{#if chosenModel?.effort}Reasoning {chosenModel.effort}.
					{/if}A busy or failing model is tried again{fallback ? `; then the ${fallback} model answers` : ''}.
				</span>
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
			>{saving ? 'Saving…' : task ? 'Save changes' : 'Create job'}</Button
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
	.add select {
		flex: 1 1 auto;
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
	.steps {
		display: grid;
		gap: var(--vo-space-1);
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.step {
		display: grid;
		grid-template-columns: auto minmax(0, 1fr) auto auto;
		gap: var(--vo-space-2);
		align-items: center;
		padding: var(--vo-space-1) var(--vo-space-2);
		border: 1px solid var(--vo-border);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
	}
	.step .n {
		display: inline-grid;
		place-items: center;
		width: 22px;
		height: 22px;
		border-radius: var(--vo-radius-pill);
		background: var(--vo-cream);
		font-size: var(--vo-fs-label);
		font-weight: 600;
	}
	.step .what {
		display: grid;
		min-width: 0;
	}
	.step .name {
		font-size: var(--vo-fs-body);
		font-weight: 600;
		overflow-wrap: anywhere;
	}
	.moves {
		display: inline-flex;
	}
	.gaps {
		display: grid;
		gap: var(--vo-space-2);
		justify-items: start;
		padding: var(--vo-space-2) var(--vo-space-3);
		border-radius: var(--vo-radius-control);
		background: var(--vo-warning-bg);
		font-size: var(--vo-fs-label);
	}
	.gaps ul {
		margin: 0;
		padding-left: var(--vo-space-4);
	}
	.model {
		flex: 1 1 18rem;
	}
	@media (max-width: 520px) {
		.step {
			grid-template-columns: auto minmax(0, 1fr);
		}
		.step select,
		.step .moves {
			grid-column: 2;
		}
	}
</style>
