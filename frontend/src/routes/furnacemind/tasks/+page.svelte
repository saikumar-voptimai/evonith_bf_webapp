<script lang="ts">
	import { untrack } from 'svelte';
	/**
	 * Scheduled jobs (11-12 Dec 2026): FurnaceMind runs library skills in order and then an instruction, or either
	 * alone, at set times (or every 15 min to 1 day) by the worker, on the job's model with the tools it allows; every
	 * run's answer is kept as a conversation of the job's owner and read here, with its steps. Supervisors and
	 * administrators create jobs; everyone signed in reads them. `?task=<id>` opens a job (the code says task).
	 *
	 * Layouts: the job list beside the job from 1100 px, one column below.
	 */
	import CalendarClock from '@lucide/svelte/icons/calendar-clock';
	import Pencil from '@lucide/svelte/icons/pencil';
	import Play from '@lucide/svelte/icons/play';
	import Plus from '@lucide/svelte/icons/plus';
	import Trash2 from '@lucide/svelte/icons/trash-2';
	import { page } from '$app/state';
	import Button from '#lib/components/Button.svelte';
	import Dialog from '#lib/components/Dialog.svelte';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import ErrorState from '#lib/components/ErrorState.svelte';
	import Panel from '#lib/components/Panel.svelte';
	import Skeleton from '#lib/components/Skeleton.svelte';
	import StatusChip from '#lib/components/StatusChip.svelte';
	import RunAnswer from '#lib/fmtasks/RunAnswer.svelte';
	import TaskEditor from '#lib/fmtasks/TaskEditor.svelte';
	import { reasoningLabel } from '#lib/furnacemind/furnacemind.ts';
	import { FmTasksPage } from '#lib/fmtasks/tasks.svelte.ts';
	import {
		canChange,
		isActive,
		nextText,
		plainSummary,
		runLabel,
		runsText,
		runStatus,
		skillLine,
		type Task,
		type TaskSave
	} from '#lib/fmtasks/tasks.ts';
	import { hasRole, session } from '#lib/session/session.svelte.ts';

	const board = new FmTasksPage();
	$effect(() =>
		untrack(() => {
			const run = Number(page.url.searchParams.get('run'));
			return board.start(page.url.searchParams.get('task'), Number.isInteger(run) && run > 0 ? run : null);
		})
	);

	const canCreate = $derived(hasRole(session.user?.role, 'supervisor'));
	const task = $derived(board.selected);
	const mayChange = $derived(!!task && canChange(task, session.user));
	const tools = $derived(board.options?.tools ?? []);
	const full = $derived(!!board.options && board.tasks.length >= board.options.max_tasks);

	/** The form: 'new', the job changed, or closed. */
	let editing = $state<'new' | Task | null>(null);
	let deleting = $state<Task | null>(null);

	async function save(body: TaskSave): Promise<void> {
		const target = editing === 'new' || editing === null ? null : editing.id;
		if (await board.save(body, target)) editing = null;
	}

	async function confirmDelete(): Promise<void> {
		if (deleting && (await board.remove(deleting.id))) deleting = null;
	}
</script>

<div class="page">
	<section class="list" aria-label="Jobs">
		<Panel
			title="Jobs"
			icon={CalendarClock}
			note="FurnaceMind runs each job at its times (IST) and keeps every answer."
		>
			{#snippet actions()}
				{#if canCreate}
					<Button
						size="sm"
						variant="primary"
						icon={Plus}
						disabled={!board.options || full}
						title={full ? `At most ${board.options?.max_tasks} jobs` : undefined}
						onclick={() => {
							board.actionError = null;
							editing = 'new';
						}}>New job</Button
					>
				{/if}
			{/snippet}
			{#if board.loading && !board.tasks.length}
				<div class="pad"><Skeleton lines={4} label="Loading the jobs" /></div>
			{:else if board.error && !board.tasks.length}
				<div class="pad">
					<ErrorState
						title="Jobs not loaded"
						message={board.error}
						onretry={() => void board.loadTasks()}
						compact
					/>
				</div>
			{:else if !board.tasks.length}
				<div class="pad">
					<EmptyState
						title="No scheduled jobs yet"
						message={canCreate
							? 'Create one from a template: a shift handover brief, a morning thermal check, a weekly trial review.'
							: 'A supervisor creates jobs; their answers appear here.'}
						compact
					/>
				</div>
			{:else}
				<ul class="tasks">
					{#each board.tasks as t (t.id)}
						{@const last = t.last_run}
						<li>
							<button
								type="button"
								class={['task', t.id === board.selectedId && 'on']}
								aria-current={t.id === board.selectedId ? 'true' : undefined}
								onclick={() => void board.select(t.id)}
							>
								<span class="t">{t.name}</span>
								<span class="s">{t.schedule_text}</span>
								<span class="s row">
									{#if last}
										<StatusChip size="sm" {...runStatus(last)} />
									{/if}
									{#if t.next_run_at}<span>{nextText(t)}</span>{/if}
								</span>
							</button>
						</li>
					{/each}
				</ul>
			{/if}
		</Panel>
	</section>

	<section class="detail" aria-label="Job">
		{#if !task}
			<Panel title="Job" icon={CalendarClock}>
				<EmptyState
					title={board.tasks.length ? 'Choose a job' : 'Nothing scheduled'}
					message={board.tasks.length
						? 'Choose a job on the left to read its answers.'
						: 'Jobs run library skills and an instruction at the times you set, on the model and with the tools you choose.'}
				/>
			</Panel>
		{:else}
			<Panel
				title={task.name}
				icon={CalendarClock}
				note={task.next_run_at ? `${task.schedule_text} · ${nextText(task)}` : task.schedule_text}
			>
				{#snippet actions()}
					{#if canCreate}
						<Button
							size="sm"
							variant="primary"
							icon={Play}
							disabled={board.starting || isActive(task.last_run)}
							onclick={() => void board.runNow(task.id)}
							>{board.starting ? 'Starting…' : isActive(task.last_run) ? 'Running…' : 'Run now'}</Button
						>
					{/if}
					{#if mayChange}
						<Button
							size="sm"
							icon={Pencil}
							onclick={() => {
								board.actionError = null;
								editing = task;
							}}>Change</Button
						>
						<Button size="sm" variant="ghost" icon={Trash2} onclick={() => (deleting = task)}>Delete</Button>
					{/if}
				{/snippet}

				<div class="body">
					{#if board.actionError && !editing && !deleting}
						<p class="error" role="alert">{board.actionError}</p>
					{/if}
					<dl class="facts">
						{#if task.skills.length}
							<div class="wide">
								<dt>Skills, in order</dt>
								<dd>
									<ol class="skills">
										{#each task.skills as s (s.slug)}
											<li class={[s.missing && 'missing']}>{skillLine(s)}</li>
										{/each}
									</ol>
								</dd>
							</div>
						{/if}
						{#if task.instruction}
							<div class="wide">
								<dt>{task.skills.length ? 'Then asks' : 'Asks'}</dt>
								<dd class="q">{task.instruction}</dd>
							</div>
						{/if}
						<div>
							<dt>Tools</dt>
							<dd>
								{task.tools.length
									? task.tools.map((n) => tools.find((x) => x.name === n)?.label ?? n).join(' · ')
									: 'None'}
							</dd>
						</div>
						<div>
							<dt>Owner</dt>
							<dd>{task.owner}</dd>
						</div>
						<div>
							<dt>Model</dt>
							<dd>{reasoningLabel(task.reasoning_level)}</dd>
						</div>
						<div>
							<dt>Runs</dt>
							<dd>{runsText(task.runs_per_day)}</dd>
						</div>
					</dl>

					<div class="runs-head">
						<h3>Runs</h3>
						{#if board.runsLoading}<span class="s">Reading…</span>{/if}
					</div>
					{#if board.runsError}
						<ErrorState
							title="Runs not loaded"
							message={board.runsError}
							onretry={() => void board.loadRuns()}
							compact
						/>
					{:else if !board.runs.length && !board.runsLoading}
						<p class="s">
							No runs yet. {task.next_run_at
								? `The first is ${nextText(task).replace('Next ', '')}.`
								: canCreate
									? 'Press Run now to run it.'
									: ''}
						</p>
					{:else}
						<ul class="runs" aria-label="Runs of {task.name}">
							{#each board.runs as run (run.id)}
								{@const st = runStatus(run)}
								<li>
									<button
										type="button"
										class={['run', run.id === board.runId && 'on']}
										aria-pressed={run.id === board.runId}
										onclick={() => void board.openRun(run.id)}
									>
										<StatusChip size="sm" kind={st.kind} label={st.label} />
										<span class="s">{runLabel(run)}</span>
										{#if run.summary}<span class="sum">{plainSummary(run.summary)}</span>{/if}
									</button>
								</li>
							{/each}
						</ul>
					{/if}
				</div>
			</Panel>

			{#if board.runId !== null}
				<Panel title="Answer" level={3} note="The conversation the run wrote. Times in IST.">
					<div class="body">
						<RunAnswer
							detail={board.detail}
							loading={board.detailLoading}
							error={board.detailError}
							progress={board.progress[board.runId]}
							{tools}
							onretry={() => board.runId !== null && void board.openRun(board.runId)}
							feedback={board.feedback}
							onrate={(seq, rating, comment) => board.rate(seq, rating, comment)}
							onundo={(seq, id) => board.undoPreference(seq, id)}
						/>
					</div>
				</Panel>
			{/if}
		{/if}
	</section>
</div>

{#if editing && board.options}
	<TaskEditor
		task={editing === 'new' ? null : editing}
		options={board.options}
		saving={board.saving}
		error={board.actionError}
		onsave={(body) => void save(body)}
		onclose={() => (editing = null)}
	/>
{/if}

<Dialog
	open={!!deleting}
	variant="modal"
	size="sm"
	title="Delete this job?"
	description="“{deleting?.name ??
		''}” stops running. Its answers stay in the owner’s FurnaceMind conversations."
	onclose={() => (deleting = null)}
>
	{#if board.actionError}<p class="error" role="alert">{board.actionError}</p>{/if}
	{#snippet footer()}
		<Button variant="ghost" onclick={() => (deleting = null)}>Keep it</Button>
		<Button variant="danger" icon={Trash2} disabled={board.saving} onclick={() => void confirmDelete()}
			>Delete</Button
		>
	{/snippet}
</Dialog>

<style>
	.page {
		display: grid;
		gap: var(--vo-gutter);
		grid-template-columns: minmax(0, 1fr);
		align-items: start;
	}
	@media (min-width: 1100px) {
		.page {
			grid-template-columns: minmax(18rem, 24rem) minmax(0, 1fr);
		}
		.list {
			position: sticky;
			top: var(--vo-space-3);
		}
	}
	.detail {
		display: grid;
		gap: var(--vo-gutter);
		min-width: 0;
	}
	.pad,
	.body {
		padding: var(--vo-space-3);
	}
	.body {
		display: grid;
		gap: var(--vo-space-3);
		min-width: 0;
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.task {
		display: grid;
		gap: 2px;
		width: 100%;
		padding: 10px var(--vo-space-3);
		border: 0;
		border-bottom: 1px solid var(--vo-border);
		background: none;
		text-align: left;
		color: var(--vo-text);
	}
	.task:hover {
		background: var(--vo-bg);
	}
	.task.on {
		background: var(--vo-cream);
		box-shadow: inset 3px 0 0 var(--vo-accent);
	}
	.t {
		font-size: var(--vo-fs-body);
		font-weight: 600;
		overflow-wrap: anywhere;
	}
	.s {
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	.row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--vo-space-2);
		margin-top: 2px;
	}
	.facts {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 12rem), 1fr));
		gap: var(--vo-space-2) var(--vo-space-4);
		margin: 0;
	}
	.facts .wide {
		grid-column: 1 / -1;
	}
	dt {
		font-size: var(--vo-fs-eyebrow);
		font-weight: 600;
		letter-spacing: var(--vo-tracking-eyebrow);
		text-transform: uppercase;
		color: var(--vo-text-muted);
	}
	dd {
		margin: 2px 0 0;
		font-size: var(--vo-fs-body);
		overflow-wrap: anywhere;
	}
	.skills {
		margin: 0;
		padding-left: var(--vo-space-4);
	}
	.skills .missing {
		color: var(--vo-critical);
	}
	dd.q {
		white-space: pre-wrap;
		padding: var(--vo-space-2) var(--vo-space-3);
		border-left: 3px solid var(--vo-cream-line-strong);
		background: var(--vo-surface-raised);
	}
	.runs-head {
		display: flex;
		align-items: baseline;
		gap: var(--vo-space-2);
	}
	h3 {
		margin: 0;
		font-size: var(--vo-fs-eyebrow);
		font-weight: 600;
		letter-spacing: var(--vo-tracking-eyebrow);
		text-transform: uppercase;
		color: var(--vo-text-muted);
	}
	.runs {
		display: grid;
		gap: var(--vo-space-1);
		max-height: 18rem;
		overflow-y: auto;
	}
	.run {
		display: grid;
		grid-template-columns: auto minmax(0, 1fr);
		gap: 2px var(--vo-space-2);
		align-items: center;
		width: 100%;
		padding: 6px var(--vo-space-2);
		border: 1px solid var(--vo-border);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
		text-align: left;
		color: var(--vo-text);
	}
	.run:hover {
		background: var(--vo-bg);
	}
	.run.on {
		background: var(--vo-cream);
		border-color: var(--vo-cream-line-strong);
	}
	.sum {
		grid-column: 1 / -1;
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.error {
		margin: 0;
		padding: var(--vo-space-2) var(--vo-space-3);
		border-radius: var(--vo-radius-control);
		background: var(--vo-critical-bg);
		color: var(--vo-critical);
		font-size: var(--vo-fs-body);
	}
</style>
