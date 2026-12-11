import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { SkillList } from '../furnacemind/furnacemind.ts';
import { FmTasksPage, POLL_MS, type TasksApi } from './tasks.svelte.ts';
import {
	canChange,
	draftFrom,
	draftProblems,
	emptyDraft,
	isActive,
	nextText,
	normaliseTime,
	plainSummary,
	runFacts,
	runLabel,
	runStatus,
	scheduleOf,
	skillIgnores,
	toolGroups,
	toSave,
	withSchedule,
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
			schedule: { kind: 'interval', every_hours: 4, minute: 5, times: [], days: [] }
		},
		{ id: 'manual', label: 'On request', schedule: { kind: 'manual', times: [], days: [], minute: 0 } }
	],
	templates: [
		{
			id: 'thermal_morning',
			name: 'Morning thermal check',
			skill: 'thermal_watch',
			instruction: '',
			tools: ['fetch_ml_data'],
			schedule: { kind: 'times', times: ['07:00'], days: [0, 1, 2, 3, 4], minute: 0 },
			reasoning_level: 'Low',
			enabled: true,
			note: 'n'
		}
	],
	reasoning_levels: ['Low', 'Medium', 'High'],
	interval_hours: [1, 2, 3, 4, 6, 8, 12, 24],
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
		skill: null,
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
			times: ['06:15', '14:15', '22:15'],
			days: [0, 1, 2, 3, 4, 5, 6],
			minute: 0
		});
	});

	it('fills from a template and saves what the API takes', () => {
		const d = draftFrom(TEMPLATE, OPTIONS);
		expect(d).toMatchObject({ name: 'Morning thermal check', skill: 'thermal_watch', reasoning: 'Low' });
		expect(toSave(d)).toEqual({
			name: 'Morning thermal check',
			instruction: '',
			skill: 'thermal_watch',
			tools: ['fetch_ml_data'],
			schedule: { kind: 'times', times: ['07:00'], days: [0, 1, 2, 3, 4], minute: 0 },
			reasoning_level: 'Low',
			enabled: true
		} satisfies TaskSave);
	});

	it('keeps the typed times when a preset switches to an interval', () => {
		const d = { ...emptyDraft(OPTIONS), times: ['05:00'] };
		const next = withSchedule(d, EVERY_4H.schedule);
		expect(next).toMatchObject({ kind: 'interval', everyHours: 4, minute: 5, times: ['05:00'] });
		expect(scheduleOf(next)).toEqual({ kind: 'interval', every_hours: 4, minute: 5 });
		expect(scheduleOf(withSchedule(next, MANUAL.schedule))).toEqual({ kind: 'manual', minute: 0 });
	});

	it('sorts and de-duplicates times and days', () => {
		const d = { ...emptyDraft(OPTIONS), times: ['22:15', '06:15', '22:15'], days: [4, 0, 4] };
		expect(scheduleOf(d)).toEqual({ kind: 'times', times: ['06:15', '22:15'], days: [0, 4], minute: 0 });
	});

	it('says what keeps a draft from being saved', () => {
		const d = { ...emptyDraft(OPTIONS), times: [], days: [] };
		expect(draftProblems(d)).toEqual([
			'Give the task a name.',
			'Write an instruction, choose a quick skill, or both.',
			'Add at least one time.',
			'Choose at least one weekday.'
		]);
		expect(draftProblems({ ...emptyDraft(OPTIONS), name: 'x', skill: 'shift_pulse' })).toEqual([]);
		expect(draftProblems({ ...emptyDraft(OPTIONS), name: 'x', instruction: 'q', times: ['6:15'] })).toEqual([
			'Times are HH:MM, 00:00 to 23:59.'
		]);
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

	it('names the chosen tools a quick skill does not use', () => {
		const d = { ...emptyDraft(OPTIONS), tools: ['fetch_ml_data', 'get_transit'] };
		expect(skillIgnores(d, OPTIONS.tools)).toEqual([]);
		expect(skillIgnores({ ...d, skill: 'gas_flow_lens' }, OPTIONS.tools).map((t) => t.name)).toEqual([
			'get_transit'
		]);
	});
});

describe('runs', () => {
	it('shows every state with an icon word', () => {
		expect(runStatus(run(1, 'complete'))).toEqual({ kind: 'ok', label: 'Answered' });
		expect(runStatus(run(1, 'failed')).kind).toBe('critical');
		expect(runStatus(run(1, 'skipped')).kind).toBe('stale');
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
	async options() {
		return OPTIONS;
	}
	async skills(): Promise<SkillList> {
		return { skills: [], shift_label: '', shift_date: '', source: '' } as unknown as SkillList;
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
			skill: null,
			tools: [],
			conversation: null,
			can_continue: false
		};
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
