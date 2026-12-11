/**
 * State of the Scheduled tasks page (11 Dec 2026): the tasks, the run form's options and the quick skills, the
 * selected task's runs and the selected run's answer. `start()` loads the page and follows the worker: a `job.progress`
 * or `job.done` event of kind `fm.task` reloads the tasks and the open task's runs (and the open answer when it is the
 * run that moved); while a run is queued or running and no event comes, the page reads again every 10 s.
 */
import { api } from '../api/client.ts';
import { describeError } from '../api/describe.ts';
import type { SkillList } from '../furnacemind/furnacemind.ts';
import { live } from '../live/stream.svelte.ts';
import {
	isActive,
	JOB_KIND,
	type Task,
	type TaskOptions,
	type TaskRun,
	type TaskRunDetail,
	type TaskSave
} from './tasks.ts';

export interface TasksApi {
	options(): Promise<TaskOptions>;
	skills(): Promise<SkillList>;
	list(): Promise<Task[]>;
	runs(taskId: string): Promise<TaskRun[]>;
	run(runId: number): Promise<TaskRunDetail>;
	create(body: TaskSave): Promise<Task>;
	update(taskId: string, body: TaskSave): Promise<Task>;
	remove(taskId: string): Promise<void>;
	runNow(taskId: string): Promise<TaskRun>;
}

export const tasksApi: TasksApi = {
	async options() {
		return (await api.GET('/api/fm/tasks/options')).data!;
	},
	async skills() {
		return (await api.GET('/api/fm/skills')).data!;
	},
	async list() {
		return (await api.GET('/api/fm/tasks')).data!;
	},
	async runs(taskId) {
		return (await api.GET('/api/fm/tasks/{task_id}/runs', { params: { path: { task_id: taskId } } })).data!;
	},
	async run(runId) {
		return (await api.GET('/api/fm/tasks/runs/{run_id}', { params: { path: { run_id: runId } } })).data!;
	},
	async create(body) {
		return (await api.POST('/api/fm/tasks', { body })).data!;
	},
	async update(taskId, body) {
		return (await api.PUT('/api/fm/tasks/{task_id}', { params: { path: { task_id: taskId } }, body })).data!;
	},
	async remove(taskId) {
		await api.DELETE('/api/fm/tasks/{task_id}', { params: { path: { task_id: taskId } } });
	},
	async runNow(taskId) {
		return (await api.POST('/api/fm/tasks/{task_id}/runs', { params: { path: { task_id: taskId } } })).data!
			.run;
	}
};

/** Read again while a run is going and no event has come for this long. */
export const POLL_MS = 10_000;

export class FmTasksPage {
	tasks = $state<Task[]>([]);
	options = $state<TaskOptions | null>(null);
	skills = $state<SkillList | null>(null);
	loading = $state(false);
	error = $state<string | null>(null);
	/** Selected task id; null: none (or the form for a new task). */
	selectedId = $state<string | null>(null);
	runs = $state<TaskRun[]>([]);
	runsLoading = $state(false);
	runsError = $state<string | null>(null);
	/** Selected run id of the open task. */
	runId = $state<number | null>(null);
	detail = $state<TaskRunDetail | null>(null);
	detailLoading = $state(false);
	detailError = $state<string | null>(null);
	/** Progress text of the worker's job per run id (from `job.progress`). */
	progress = $state<Record<number, string>>({});
	saving = $state(false);
	starting = $state(false);
	actionError = $state<string | null>(null);

	#client: TasksApi;
	#timer: ReturnType<typeof setTimeout> | null = null;
	#disposed = false;

	constructor(client: TasksApi = tasksApi) {
		this.#client = client;
	}

	get selected(): Task | null {
		return this.tasks.find((t) => t.id === this.selectedId) ?? null;
	}

	/** Load the page, open `taskId` (else the first task) and follow the worker's jobs; returns the dispose. */
	start(taskId: string | null = null): () => void {
		this.#disposed = false;
		void this.#loadOptions();
		void this.loadTasks().then(() => {
			const first = taskId && this.tasks.some((t) => t.id === taskId) ? taskId : (this.tasks[0]?.id ?? null);
			if (first && this.selectedId === null) void this.select(first);
		});
		const release = live.start();
		const offProgress = live.on('job.progress', (e) => {
			if (e.data.kind !== JOB_KIND) return;
			const run = this.runs.find((r) => r.job_id === e.data.job_id);
			if (run && e.data.message) this.progress = { ...this.progress, [run.id]: e.data.message };
			if (run?.status === 'queued') void this.refresh();
		});
		const offDone = live.on('job.done', (e) => {
			if (e.data.kind === JOB_KIND) void this.refresh();
		});
		return () => {
			this.#disposed = true;
			offProgress();
			offDone();
			release();
			this.#stopPoll();
		};
	}

	/** The run form's options and the quick skills, each as it arrives (the skills start the agent stack: slower). */
	async #loadOptions(): Promise<void> {
		void this.#client
			.skills()
			.then((skills) => (this.skills = skills))
			.catch(() => null);
		try {
			this.options = await this.#client.options();
		} catch (error) {
			this.error = describeError(error).message;
		}
	}

	async loadTasks(): Promise<void> {
		this.loading = true;
		try {
			this.tasks = await this.#client.list();
			this.error = null;
		} catch (error) {
			this.error = describeError(error).message;
		} finally {
			this.loading = false;
			this.#schedulePoll();
		}
	}

	/** Open a task: its runs, and the newest run that has an answer (else the newest). */
	async select(taskId: string | null): Promise<void> {
		this.selectedId = taskId;
		this.runs = [];
		this.runId = null;
		this.detail = null;
		this.actionError = null;
		if (taskId) await this.loadRuns(true);
	}

	async loadRuns(pickNewest = false): Promise<void> {
		const taskId = this.selectedId;
		if (!taskId) return;
		this.runsLoading = true;
		try {
			const runs = await this.#client.runs(taskId);
			if (this.selectedId !== taskId) return;
			this.runs = runs;
			this.runsError = null;
			if (pickNewest || (this.runId !== null && !runs.some((r) => r.id === this.runId))) {
				const pick = runs.find((r) => r.conversation_id) ?? runs[0];
				if (pick) await this.openRun(pick.id);
			}
		} catch (error) {
			this.runsError = describeError(error).message;
		} finally {
			this.runsLoading = false;
			this.#schedulePoll();
		}
	}

	async openRun(runId: number): Promise<void> {
		this.runId = runId;
		this.detailLoading = true;
		try {
			const detail = await this.#client.run(runId);
			if (this.runId !== runId) return;
			this.detail = detail;
			this.detailError = null;
		} catch (error) {
			this.detailError = describeError(error).message;
		} finally {
			this.detailLoading = false;
		}
	}

	/** Read the tasks, the open task's runs and the open answer again (an event, the poll, a run started). */
	async refresh(): Promise<void> {
		if (this.#disposed) return;
		await this.loadTasks();
		if (this.selectedId) await this.loadRuns();
		const open = this.runs.find((r) => r.id === this.runId);
		if (open && (isActive(open) || this.detail?.run.status !== open.status)) await this.openRun(open.id);
	}

	/** Save the form: a new task (`taskId` null) or a change; returns the saved task, or null (`actionError`). */
	async save(body: TaskSave, taskId: string | null): Promise<Task | null> {
		this.saving = true;
		this.actionError = null;
		try {
			const saved = taskId ? await this.#client.update(taskId, body) : await this.#client.create(body);
			await this.loadTasks();
			if (saved.id !== this.selectedId) await this.select(saved.id);
			return saved;
		} catch (error) {
			this.actionError = describeError(error).message;
			return null;
		} finally {
			this.saving = false;
		}
	}

	async remove(taskId: string): Promise<boolean> {
		this.saving = true;
		this.actionError = null;
		try {
			await this.#client.remove(taskId);
			await this.loadTasks();
			await this.select(this.tasks[0]?.id ?? null);
			return true;
		} catch (error) {
			this.actionError = describeError(error).message;
			return false;
		} finally {
			this.saving = false;
		}
	}

	async runNow(taskId: string): Promise<void> {
		this.starting = true;
		this.actionError = null;
		try {
			const run = await this.#client.runNow(taskId);
			if (this.selectedId !== taskId) await this.select(taskId);
			await this.loadTasks();
			await this.loadRuns();
			await this.openRun(run.id);
		} catch (error) {
			this.actionError = describeError(error).message;
		} finally {
			this.starting = false;
		}
	}

	#busy(): boolean {
		return this.tasks.some((t) => isActive(t.last_run)) || this.runs.some((r) => isActive(r));
	}

	#schedulePoll(): void {
		this.#stopPoll();
		if (this.#disposed || !this.#busy()) return;
		this.#timer = setTimeout(() => void this.refresh(), POLL_MS);
	}

	#stopPoll(): void {
		if (this.#timer !== null) clearTimeout(this.#timer);
		this.#timer = null;
	}
}
