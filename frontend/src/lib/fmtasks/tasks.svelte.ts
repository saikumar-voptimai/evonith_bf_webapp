/**
 * State of the Scheduled jobs page (11-12 Dec 2026): the jobs, the form's options (tools, models, the skill library),
 * the selected job's runs and the selected run's answer. `start()` loads the page and follows the worker: a `job.progress`
 * or `job.done` event of kind `fm.task` reloads the tasks and the open task's runs (and the open answer when it is the
 * run that moved); while a run is queued or running and no event comes, the page reads again every 10 s. The job's
 * owner rates the run's answer as in FurnaceMind (the next run reads the rating): a thumbs-down note is checked by the
 * AI, and the answer is read again until the check answers (`REVIEW_POLL_MS`, at most `REVIEW_POLLS` times).
 */
import { api } from '../api/client.ts';
import { describeError } from '../api/describe.ts';
import { fmApi, REVIEW_POLL_MS, REVIEW_POLLS, type FeedbackState } from '../furnacemind/chat.svelte.ts';
import type { Feedback } from '../furnacemind/furnacemind.ts';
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
	list(): Promise<Task[]>;
	runs(taskId: string): Promise<TaskRun[]>;
	run(runId: number): Promise<TaskRunDetail>;
	create(body: TaskSave): Promise<Task>;
	update(taskId: string, body: TaskSave): Promise<Task>;
	remove(taskId: string): Promise<void>;
	runNow(taskId: string): Promise<TaskRun>;
	/** Rate an answer of the run's conversation (its owner). */
	rate(conversationId: string, seq: number, rating: 'up' | 'down', comment: string): Promise<Feedback>;
	deletePreference(id: number): Promise<void>;
}

export const tasksApi: TasksApi = {
	async options() {
		return (await api.GET('/api/fm/tasks/options')).data!;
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
	},
	rate: (conversationId, seq, rating, comment) => fmApi.rate(conversationId, seq, rating, comment),
	deletePreference: (id) => fmApi.deletePreference(id)
};

/** Read again while a run is going and no event has come for this long. */
export const POLL_MS = 10_000;

export class FmTasksPage {
	tasks = $state<Task[]>([]);
	options = $state<TaskOptions | null>(null);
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
	/** The rating of the open run's answer being saved, by answer seq. */
	feedback = $state<Record<number, FeedbackState>>({});

	#client: TasksApi;
	#timer: ReturnType<typeof setTimeout> | null = null;
	#review: ReturnType<typeof setTimeout> | null = null;
	#disposed = false;

	constructor(client: TasksApi = tasksApi) {
		this.#client = client;
	}

	get selected(): Task | null {
		return this.tasks.find((t) => t.id === this.selectedId) ?? null;
	}

	/** Load the page, open `taskId` (else the first task) and its run `runId` (a link from the AI control page; else
	 * the newest with an answer), and follow the worker's jobs; returns the dispose. */
	start(taskId: string | null = null, runId: number | null = null): () => void {
		this.#disposed = false;
		void this.#loadOptions();
		void this.loadTasks().then(async () => {
			const first = taskId && this.tasks.some((t) => t.id === taskId) ? taskId : (this.tasks[0]?.id ?? null);
			if (!first || this.selectedId !== null) return;
			await this.select(first);
			if (first === taskId && runId !== null && this.runs.some((r) => r.id === runId))
				await this.openRun(runId);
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
			this.#stopReview();
		};
	}

	/** The form's options: tools, presets, templates, models and the library's published skills. */
	async #loadOptions(): Promise<void> {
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
		if (this.runId !== runId) {
			this.feedback = {};
			this.#stopReview();
		}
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

	/** Rate answer `seq` of the open run's conversation (the job's owner); a note is then checked by the AI. */
	async rate(seq: number, rating: 'up' | 'down', comment: string): Promise<boolean> {
		const conversation = this.detail?.conversation;
		const runId = this.runId;
		if (!conversation || runId === null) return false;
		this.feedback = { ...this.feedback, [seq]: { saving: true, error: null } };
		try {
			const saved = await this.#client.rate(conversation.id, seq, rating, comment);
			this.#setFeedback(runId, seq, saved);
			this.feedback = { ...this.feedback, [seq]: { saving: false, error: null } };
			this.#stopReview();
			if (saved.review_pending) this.#watchReview(runId, seq, REVIEW_POLLS);
			return true;
		} catch (error) {
			this.feedback = { ...this.feedback, [seq]: { saving: false, error: describeError(error).message } };
			return false;
		}
	}

	/** Undo: delete the preference the AI check saved from the note on answer `seq`. */
	async undoPreference(seq: number, preferenceId: number): Promise<boolean> {
		this.feedback = { ...this.feedback, [seq]: { saving: true, error: null } };
		try {
			await this.#client.deletePreference(preferenceId);
			this.feedback = { ...this.feedback, [seq]: { saving: false, error: null, undone: true } };
			return true;
		} catch (error) {
			this.feedback = { ...this.feedback, [seq]: { saving: false, error: describeError(error).message } };
			return false;
		}
	}

	#setFeedback(runId: number, seq: number, saved: Feedback): void {
		const conversation = this.detail?.conversation;
		if (this.runId !== runId || !conversation) return;
		conversation.messages = (conversation.messages ?? []).map((m) =>
			m.seq === seq ? { ...m, feedback: saved } : m
		);
	}

	#watchReview(runId: number, seq: number, left: number): void {
		if (this.#disposed || left <= 0) return;
		this.#review = setTimeout(async () => {
			this.#review = null;
			let feedback: Feedback | null | undefined;
			try {
				const read = await this.#client.run(runId);
				feedback = read.conversation?.messages?.find((m) => m.seq === seq)?.feedback;
			} catch {
				feedback = undefined;
			}
			if (this.#disposed || this.runId !== runId) return;
			if (feedback && (feedback.review || !feedback.review_pending)) this.#setFeedback(runId, seq, feedback);
			else if (left > 1) this.#watchReview(runId, seq, left - 1);
			else {
				const current = this.detail?.conversation?.messages?.find((m) => m.seq === seq)?.feedback;
				if (current) this.#setFeedback(runId, seq, { ...current, review_pending: false });
			}
		}, REVIEW_POLL_MS);
	}

	#stopReview(): void {
		if (this.#review !== null) clearTimeout(this.#review);
		this.#review = null;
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
