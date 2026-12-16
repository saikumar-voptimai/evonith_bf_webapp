import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { REVIEW_POLL_MS } from '../furnacemind/chat.svelte.ts';
import type { Conversation, Feedback } from '../furnacemind/furnacemind.ts';
import { FmTasksPage, POLL_MS, type TasksApi } from './tasks.svelte.ts';
import {
	canChange,
	draftFrom,
	draftProblems,
	emptyDraft,
	intervalText,
	isActive,
	libraryFolders,
	modelLabel,
	moveSkill,
	nextText,
	normaliseTime,
	plainSummary,
	runFacts,
	runLabel,
	runsPerDay,
	runsText,
	runStatus,
	scheduleOf,
	skillLine,
	spanText,
	stepFacts,
	stepStatus,
	toolGaps,
	toolGroups,
	toSave,
	withSchedule,
	withSkillTools,
	type Task,
	type TaskOptions,
	type TaskRun,
	type TaskRunDetail,
	type TaskSave
} from './tasks.ts';

const OPTIONS: TaskOptions = {
	tools: [
		{
			name: 'fetch_ml_data',
			label: 'Hourly plant data',
			group: 'Plant data',
			description: 'd',
			skill_turn: true
		},
		{ name: 'execute_python_plot', label: 'Charts', group: 'Charts', description: 'd', skill_turn: true },
		{
			name: 'get_twin_snapshot',
			label: 'Twin now',
			group: 'Digital twin',
			description: 'd',
			skill_turn: false
		},
		{
			name: 'get_transit',
			label: 'Burden in transit',
			group: 'Digital twin',
			description: 'd',
			skill_turn: false
		}
	],
	default_tools: ['fetch_ml_data', 'execute_python_plot'],
	presets: [
		{
			id: 'every_4h',
			label: 'Every 4 h',
			schedule: { kind: 'interval', every_minutes: 240, minute: 5, times: [], days: [] }
		},
		{ id: 'manual', label: 'On request', schedule: { kind: 'manual', times: [], days: [], minute: 0 } }
	],
	templates: [
		{
			id: 'thermal_morning',
			name: 'Morning thermal check',
			skills: [{ slug: 'thermal_watch', version: null }],
			instruction: '',
			tools: ['fetch_ml_data'],
			schedule: { kind: 'times', times: ['07:00'], days: [0, 1, 2, 3, 4], minute: 0 },
			reasoning_level: 'Low',
			enabled: true,
			note: 'n'
		}
	],
	models: [
		{ key: 'Low', label: 'Fast', recommended: false },
		{ key: 'Medium', label: 'Medium', recommended: true },
		{ key: 'High', label: 'High reasoning', recommended: false }
	],
	fallback_models: ['Medium', 'Low'],
	interval_minutes: [15, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1440],
	library: [
		{
			slug: 'thermal_watch',
			name: 'Thermal Watch',
			description: 'd',
			folder: 'Plant checks',
			analysis: 'thermal_watch',
			tools: ['show_skill_chart'],
			version: 2
		},
		{
			slug: 'twin_brief',
			name: 'Twin brief',
			description: 'd',
			folder: '',
			analysis: null,
			tools: ['get_twin_snapshot', 'get_transit'],
			version: 1
		},
		{
			slug: 'gas_flow_lens',
			name: 'Gas Flow Lens',
			description: 'd',
			folder: 'Plant checks',
			analysis: 'gas_flow_lens',
			tools: ['show_skill_chart', 'fetch_ml_data'],
			version: 3
		}
	],
	max_skills: 5,
	max_tasks: 50
};

const T = '2026-12-11T08:45:00Z'; // 14:15 IST
const [TEMPLATE] = OPTIONS.templates as [TaskOptions['templates'][number]];
const [EVERY_4H, MANUAL] = OPTIONS.presets as [
	TaskOptions['presets'][number],
	TaskOptions['presets'][number]
];

function run(id: number, status: TaskRun['status'], extra: Partial<TaskRun> = {}): TaskRun {
	return {
		id,
		task_id: 'a',
		trigger: 'schedule',
		requested_by: 'scheduler',
		created_at: T,
		scheduled_for: T,
		status,
		summary: '',
		conversation_id: status === 'complete' ? `c${id}` : null,
		...extra
	} as TaskRun;
}

function task(id: string, extra: Partial<Task> = {}): Task {
	return {
		id,
		owner: 'sup',
		name: `Task ${id}`,
		instruction: 'Compare the shift with the week.',
		skills: [],
		revision: 1,
		tools: ['fetch_ml_data'],
		schedule: { kind: 'times', times: ['06:15'], days: [0, 1, 2, 3, 4, 5, 6], minute: 0 },
		schedule_text: 'Every day at 06:15 IST',
		reasoning_level: 'Medium',
		enabled: true,
		created_at: T,
		updated_at: T,
		next_run_at: '2026-12-12T00:45:00Z',
		last_run: null,
		...extra
	} as Task;
}

describe('the form draft', () => {
	it('starts with the default tools and the shift-end times', () => {
		const d = emptyDraft(OPTIONS);
		expect(d.tools).toEqual(['fetch_ml_data', 'execute_python_plot']);
		expect(scheduleOf(d)).toEqual({
			kind: 'times',
			times: ['06:05', '14:05', '22:05'],
			days: [0, 1, 2, 3, 4, 5, 6],
			minute: 0
		});
	});

	it('fills from a template and saves what the API takes', () => {
		const d = draftFrom(TEMPLATE, OPTIONS);
		expect(d).toMatchObject({
			name: 'Morning thermal check',
			skills: [{ slug: 'thermal_watch', version: null }],
			reasoning: 'Low'
		});
		expect(toSave(d)).toEqual({
			name: 'Morning thermal check',
			instruction: '',
			skills: [{ slug: 'thermal_watch', version: null }],
			tools: ['fetch_ml_data'],
			schedule: { kind: 'times', times: ['07:00'], days: [0, 1, 2, 3, 4], minute: 0 },
			reasoning_level: 'Low',
			enabled: true
		} satisfies TaskSave);
	});

	it('keeps the typed times when a preset switches to an interval', () => {
		const d = { ...emptyDraft(OPTIONS), times: ['05:00'] };
		const next = withSchedule(d, EVERY_4H.schedule);
		expect(next).toMatchObject({ kind: 'interval', everyMinutes: 240, minute: 5, times: ['05:00'] });
		expect(scheduleOf(next)).toEqual({ kind: 'interval', every_minutes: 240, minute: 5 });
		expect(scheduleOf(withSchedule(next, MANUAL.schedule))).toEqual({ kind: 'manual', minute: 0 });
	});

	it('sorts and de-duplicates times and days', () => {
		const d = { ...emptyDraft(OPTIONS), times: ['22:15', '06:15', '22:15'], days: [4, 0, 4] };
		expect(scheduleOf(d)).toEqual({ kind: 'times', times: ['06:15', '22:15'], days: [0, 4], minute: 0 });
	});

	it('says what keeps a draft from being saved', () => {
		const d = { ...emptyDraft(OPTIONS), times: [], days: [] };
		expect(draftProblems(d)).toEqual([
			'Give the job a name.',
			'Choose a skill, write an instruction, or both.',
			'Add at least one time.',
			'Choose at least one weekday.'
		]);
		const one = { slug: 'shift_pulse', version: null };
		expect(draftProblems({ ...emptyDraft(OPTIONS), name: 'x', skills: [one] })).toEqual([]);
		expect(
			draftProblems(
				{
					...emptyDraft(OPTIONS),
					name: 'x',
					skills: [1, 2, 3].map((i) => ({ slug: `s${i}`, version: null }))
				},
				2
			)
		).toEqual(['A job runs at most 2 skills.']);
		expect(draftProblems({ ...emptyDraft(OPTIONS), name: 'x', instruction: 'q', times: ['6:15'] })).toEqual([
			'Times are HH:MM, 00:00 to 23:59.'
		]);
	});

	it('starts on the recommended model', () => {
		expect(emptyDraft(OPTIONS).reasoning).toBe('Medium');
		expect(emptyDraft(null).reasoning).toBe('Medium');
		expect(modelLabel(OPTIONS.models[1]!)).toBe('Medium (recommended)');
		expect(modelLabel(OPTIONS.models[0]!)).toBe('Fast');
		expect(modelLabel(OPTIONS.models[2]!)).toBe('High reasoning');
	});

	it('holds the first run of an interval inside the interval', () => {
		const d = {
			...withSchedule(emptyDraft(OPTIONS), { kind: 'interval', every_minutes: 15, minute: 0 }),
			name: 'x',
			instruction: 'q'
		};
		expect(draftProblems({ ...d, minute: 14 })).toEqual([]);
		expect(draftProblems({ ...d, minute: 15 })).toEqual(['The first run is at minute 0 to 14.']);
		expect(draftProblems({ ...d, everyMinutes: 240, minute: 60 })).toEqual([
			'The first run is at minute 0 to 59.'
		]);
	});

	it('says how often a job runs', () => {
		const d = emptyDraft(OPTIONS);
		expect(runsPerDay(d)).toBe(3);
		expect(runsPerDay({ ...d, days: [0, 1, 2, 3, 4] })).toBe(2.1);
		expect(runsPerDay({ ...d, kind: 'interval', everyMinutes: 15 })).toBe(96);
		expect(runsPerDay({ ...d, kind: 'manual' })).toBeNull();
		expect(runsText(96)).toBe('96 runs a day');
		expect(runsText(1)).toBe('1 run a day');
		expect(runsText(null)).toBe('On request only');
		expect(spanText(15)).toBe('15 min');
		expect(spanText(90)).toBe('1.5 h');
		expect(spanText(240)).toBe('4 h');
		expect(spanText(1440)).toBe('1 day');
		expect(intervalText({ everyMinutes: 15, minute: 5 })).toBe('Every 15 min from 00:05 IST');
		expect(intervalText({ everyMinutes: 1440, minute: 30 })).toBe('Every day at 00:30 IST');
	});

	it('reads typed times', () => {
		expect(normaliseTime('615')).toBe('06:15');
		expect(normaliseTime('6:15')).toBe('06:15');
		expect(normaliseTime(' 22:05 ')).toBe('22:05');
		expect(normaliseTime('24:00')).toBeNull();
		expect(normaliseTime('7')).toBeNull();
	});
});

describe('tools', () => {
	it('groups the tools in their order', () => {
		expect(toolGroups(OPTIONS.tools).map((g) => [g.label, g.tools.length])).toEqual([
			['Plant data', 1],
			['Charts', 1],
			['Digital twin', 2]
		]);
	});

	it('names the tools a skill uses that the job does not allow, the chart aside', () => {
		const d = {
			skills: [
				{ slug: 'thermal_watch', version: null },
				{ slug: 'twin_brief', version: 1 }
			],
			tools: ['fetch_ml_data', 'get_transit']
		};
		const gaps = toolGaps(d, OPTIONS.library, OPTIONS.tools);
		expect(gaps.map((g) => [g.skill, g.tools.map((t) => t.label)])).toEqual([['Twin brief', ['Twin now']]]);
		expect(withSkillTools(d, OPTIONS.library)).toEqual(['fetch_ml_data', 'get_transit', 'get_twin_snapshot']);
		expect(
			toolGaps({ ...d, tools: withSkillTools(d, OPTIONS.library) }, OPTIONS.library, OPTIONS.tools)
		).toEqual([]);
	});

	it('lists the library by folder, unfiled last', () => {
		expect(libraryFolders(OPTIONS.library).map((f) => [f.folder, f.skills.map((s) => s.slug)])).toEqual([
			['Plant checks', ['thermal_watch', 'gas_flow_lens']],
			['', ['twin_brief']]
		]);
	});

	it('moves a skill within the order', () => {
		const skills = ['a', 'b', 'c'].map((slug) => ({ slug, version: null }));
		expect(moveSkill(skills, 2, -1).map((s) => s.slug)).toEqual(['a', 'c', 'b']);
		expect(moveSkill(skills, 0, 1).map((s) => s.slug)).toEqual(['b', 'a', 'c']);
		expect(moveSkill(skills, 0, -1).map((s) => s.slug)).toEqual(['a', 'b', 'c']);
	});

	it('names a job’s skill with its version', () => {
		const base = { name: 'Shift Pulse', missing: false, published: 3 };
		expect(skillLine({ ...base, version: null })).toBe('Shift Pulse · latest (v3)');
		expect(skillLine({ ...base, version: 1 })).toBe('Shift Pulse · v1 pinned');
		expect(skillLine({ ...base, version: null, missing: true })).toBe('Shift Pulse · not in the library');
	});
});

describe('runs', () => {
	it('shows every state with an icon word', () => {
		expect(runStatus(run(1, 'complete'))).toEqual({ kind: 'ok', label: 'Answered' });
		expect(runStatus(run(1, 'failed')).kind).toBe('critical');
		expect(runStatus(run(1, 'skipped')).kind).toBe('stale');
		expect(runStatus(run(1, 'partial'))).toEqual({ kind: 'warning', label: 'Partial' });
		expect(isActive(run(1, 'queued'))).toBe(true);
		expect(isActive(run(1, 'running'))).toBe(true);
		expect(isActive(run(1, 'complete'))).toBe(false);
		expect(isActive(null)).toBe(false);
	});

	it('labels a run by its slot and who asked', () => {
		expect(runLabel(run(1, 'complete'))).toBe('11 Dec 14:15 · schedule');
		expect(
			runLabel(run(2, 'queued', { trigger: 'user', requested_by: 'sup', scheduled_for: null, created_at: T }))
		).toBe('11 Dec 14:15 · on request by sup');
	});

	it('lists a finished run’s facts', () => {
		expect(runFacts(run(1, 'complete', { duration_s: 42, tool_calls: 3, figures: 1, datasets: 0 }))).toEqual([
			'42 s',
			'3 tool calls',
			'1 chart'
		]);
		expect(runFacts(run(1, 'complete', { duration_s: 42, credits: 1.84 }))).toEqual([
			'42 s',
			'1.84\u00a0credits'
		]);
	});

	it('lists a run’s tries and the profile that answered, never a model name', () => {
		expect(runFacts(run(1, 'complete', { duration_s: 90, retries: 2, fallback_used: 'Low' }))).toEqual([
			'1 min 30 s',
			'2 retries',
			'answered by Fast'
		]);
	});

	it('shows each step with its state and facts', () => {
		const step = {
			kind: 'skill' as const,
			slug: 'thermal_watch',
			name: 'Thermal Watch',
			version: 2,
			status: 'complete' as const,
			duration_s: 12,
			tool_calls: 1,
			figures: 1,
			retries: 1,
			fallback_used: null,
			error: null
		};
		expect(stepStatus(step)).toEqual({ kind: 'ok', label: 'Done' });
		expect(stepStatus({ ...step, status: 'failed' }).kind).toBe('critical');
		expect(stepFacts(step)).toEqual(['v2', '12 s', '1 tool call', '1 chart', '1 retry']);
		expect(stepFacts({ ...step, credits: 0.81 }).at(-1)).toBe('0.81\u00a0credits');
	});

	it('says when a task runs next', () => {
		expect(nextText(task('a'))).toBe('Next 12 Dec 06:15 IST');
		expect(
			nextText(task('a', { next_run_at: null, schedule: { kind: 'manual', times: [], days: [], minute: 0 } }))
		).toBe('On request');
		expect(nextText(task('a', { next_run_at: null, enabled: false }))).toBe('Paused');
	});

	it('lets the owner (supervisor) and administrators change a task', () => {
		expect(canChange(task('a'), { username: 'sup', role: 'supervisor' })).toBe(true);
		expect(canChange(task('a'), { username: 'sup2', role: 'supervisor' })).toBe(false);
		expect(canChange(task('a'), { username: 'boss', role: 'admin' })).toBe(true);
		expect(canChange(task('a'), { username: 'sup', role: 'user' })).toBe(false);
		expect(canChange(task('a'), null)).toBe(false);
	});
});

class FakeApi implements TasksApi {
	tasks: Task[] = [task('a'), task('b')];
	runsOf: Record<string, TaskRun[]> = { a: [run(2, 'failed'), run(1, 'complete')], b: [] };
	calls: string[] = [];
	/** The run's conversation, and whether the reader owns the job. */
	conversation: Conversation | null = null;
	owner = false;
	/** What the next rating returns. */
	saved: Feedback | null = null;
	deleted: number[] = [];
	async options() {
		return OPTIONS;
	}
	async list() {
		this.calls.push('list');
		return this.tasks.map((t) => ({ ...t }));
	}
	async runs(taskId: string) {
		this.calls.push(`runs ${taskId}`);
		return [...(this.runsOf[taskId] ?? [])];
	}
	async run(runId: number): Promise<TaskRunDetail> {
		this.calls.push(`run ${runId}`);
		const r = Object.values(this.runsOf)
			.flat()
			.find((x) => x.id === runId)!;
		return {
			run: r,
			task_name: 'x',
			instruction: '',
			skills: [],
			tools: [],
			conversation: this.conversation ? structuredClone(this.conversation) : null,
			can_continue: this.owner
		};
	}
	async rate(_conversationId: string, _seq: number, rating: 'up' | 'down', comment: string) {
		return (
			this.saved ?? { rating, comment, author: 'sup', updated_at: T, review: null, review_pending: false }
		);
	}
	async deletePreference(id: number) {
		this.deleted.push(id);
	}
	async create(body: TaskSave) {
		const t = task('c', { name: body.name });
		this.tasks = [t, ...this.tasks];
		this.runsOf.c = [];
		return t;
	}
	async update(taskId: string, body: TaskSave) {
		const t = { ...this.tasks.find((x) => x.id === taskId)!, name: body.name };
		this.tasks = this.tasks.map((x) => (x.id === taskId ? t : x));
		return t;
	}
	async remove(taskId: string) {
		this.tasks = this.tasks.filter((x) => x.id !== taskId);
	}
	async runNow(taskId: string) {
		const r = run(9, 'queued', { task_id: taskId, trigger: 'user', requested_by: 'sup' });
		this.runsOf[taskId] = [r, ...(this.runsOf[taskId] ?? [])];
		this.tasks = this.tasks.map((x) => (x.id === taskId ? { ...x, last_run: r } : x));
		return r;
	}
}

describe('the page state', () => {
	beforeEach(() => vi.useFakeTimers());
	afterEach(() => vi.useRealTimers());

	it('opens a task on its newest run with an answer', async () => {
		const api = new FakeApi();
		const page = new FmTasksPage(api);
		await page.loadTasks();
		await page.select('a');
		expect(page.selected?.name).toBe('Task a');
		expect(page.runs.map((r) => r.id)).toEqual([2, 1]);
		expect(page.runId).toBe(1);
		expect(page.detail?.run.id).toBe(1);
	});

	it('saves a new task and opens it', async () => {
		const api = new FakeApi();
		const page = new FmTasksPage(api);
		await page.loadTasks();
		const saved = await page.save(toSave({ ...emptyDraft(OPTIONS), name: 'New', instruction: 'q' }), null);
		expect(saved?.id).toBe('c');
		expect(page.selectedId).toBe('c');
		expect(page.tasks.map((t) => t.id)).toEqual(['c', 'a', 'b']);
	});

	it('reports a refused save and keeps the form', async () => {
		const api = new FakeApi();
		api.create = async () => {
			throw new Error('Unknown quick skill');
		};
		const page = new FmTasksPage(api);
		expect(await page.save(toSave({ ...emptyDraft(OPTIONS), name: 'x', instruction: 'q' }), null)).toBeNull();
		expect(page.actionError).toBeTruthy();
	});

	it('runs a task now, shows the queued run and reads again while it goes', async () => {
		const api = new FakeApi();
		const page = new FmTasksPage(api);
		await page.loadTasks();
		await page.select('b');
		await page.runNow('b');
		expect(page.runId).toBe(9);
		expect(page.detail?.run.status).toBe('queued');
		const done = run(9, 'complete', { task_id: 'b' });
		api.runsOf.b = [done];
		api.tasks = api.tasks.map((x) => (x.id === 'b' ? { ...x, last_run: done } : x));
		api.calls = [];
		await vi.advanceTimersByTimeAsync(POLL_MS);
		expect(api.calls).toContain('runs b');
		expect(page.detail?.run.status).toBe('complete');
		api.calls = [];
		await vi.advanceTimersByTimeAsync(POLL_MS * 3);
		expect(api.calls).toEqual([]); // nothing going: no more reads
	});

	it('opens the run a link names', async () => {
		vi.stubGlobal(
			'EventSource',
			class {
				readyState = 0;
				onopen: (() => void) | null = null;
				onerror: (() => void) | null = null;
				addEventListener() {}
				close() {}
			}
		);
		const api = new FakeApi();
		const page = new FmTasksPage(api);
		const stop = page.start('a', 2);
		await vi.advanceTimersByTimeAsync(0);
		expect(page.selectedId).toBe('a');
		expect(page.runId).toBe(2);
		stop();
		vi.unstubAllGlobals();
	});

	it('lets the job’s owner rate the run’s answer and reads the AI check of the note', async () => {
		const api = new FakeApi();
		const answer = {
			seq: 2,
			role: 'assistant' as const,
			content: 'Shift B was steady.',
			parts: [],
			status: 'complete' as const,
			created_at: T,
			meta: {}
		};
		api.conversation = {
			id: 'c1',
			title: 'Job: x',
			reasoning_level: 'Medium',
			owner: 'sup',
			created_at: T,
			updated_at: T,
			message_count: 2,
			messages: [{ ...answer, seq: 1, role: 'user', content: 'q' }, answer],
			running: false
		};
		api.owner = true;
		const note = 'Always kg/tHM.';
		api.saved = {
			rating: 'down',
			comment: note,
			author: 'sup',
			updated_at: T,
			review: null,
			review_pending: true
		};
		const page = new FmTasksPage(api);
		await page.loadTasks();
		await page.select('a');
		expect(await page.rate(2, 'down', note)).toBe(true);
		expect(page.detail?.conversation?.messages?.[1]?.feedback?.review_pending).toBe(true);
		const review = {
			decision: 'preference' as const,
			reason: '',
			preference_id: 4,
			preference_text: 'Give rates in kg/tHM.'
		};
		api.conversation.messages![1] = {
			...answer,
			feedback: { rating: 'down', comment: note, author: 'sup', updated_at: T, review, review_pending: false }
		};
		await vi.advanceTimersByTimeAsync(REVIEW_POLL_MS);
		expect(page.detail?.conversation?.messages?.[1]?.feedback?.review?.preference_id).toBe(4);
		expect(await page.undoPreference(2, 4)).toBe(true);
		expect(api.deleted).toEqual([4]);
		expect(page.feedback[2]?.undone).toBe(true);
	});

	it('opens the next task after a delete', async () => {
		const api = new FakeApi();
		const page = new FmTasksPage(api);
		await page.loadTasks();
		await page.select('a');
		expect(await page.remove('a')).toBe(true);
		expect(page.selectedId).toBe('b');
	});
});

describe('run summaries', () => {
	it('drop the Markdown marks and keep names with underscores', () => {
		expect(
			plainSummary('**Shift handover: 11 Dec A**  \n- **Fuel rate:** 553.6 kg/tHM\n# Plan\n`k_forge` 331')
		).toBe('Shift handover: 11 Dec A Fuel rate: 553.6 kg/tHM Plan k_forge 331');
	});
});
