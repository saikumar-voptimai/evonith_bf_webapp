/**
 * Scheduled FurnaceMind tasks (11 Dec 2026): types of `/api/fm/tasks` and pure helpers for the page: the form's
 * draft and what it saves, the run states as chips, the run list's labels and the answer's artifacts.
 */
import type { Schemas } from '../api/client.ts';
import type { StatusKind } from '../components/status.ts';
import { formatDuration, istDateTime } from '../time/format.ts';
import type { ReasoningLevel } from '../furnacemind/furnacemind.ts';

export type Task = Schemas['TaskView'];
export type TaskRun = Schemas['TaskRunView'];
export type TaskRunDetail = Schemas['TaskRunDetail'];
export type TaskOptions = Schemas['TaskOptions'];
export type TaskSave = Schemas['TaskSave'];
export type TaskSchedule = Schemas['TaskSchedule'];
export type TaskTemplate = Schemas['TaskTemplate'];
export type ToolOption = Schemas['ToolOption'];

export const JOB_KIND = 'fm.task';
export const WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'] as const;
const ALL_DAYS = [0, 1, 2, 3, 4, 5, 6];
const HHMM = /^([01]\d|2[0-3]):[0-5]\d$/;

/** The form's state: the schedule's three kinds side by side, so switching kind keeps what was typed. */
export interface Draft {
	name: string;
	instruction: string;
	/** Quick-skill slug; '' for none. */
	skill: string;
	tools: string[];
	kind: 'times' | 'interval' | 'manual';
	times: string[];
	days: number[];
	everyHours: number;
	minute: number;
	reasoning: ReasoningLevel;
	enabled: boolean;
}

export function emptyDraft(options: TaskOptions | null): Draft {
	return {
		name: '',
		instruction: '',
		skill: '',
		tools: [...(options?.default_tools ?? [])],
		kind: 'times',
		times: ['06:15', '14:15', '22:15'],
		days: [...ALL_DAYS],
		everyHours: 4,
		minute: 0,
		reasoning: 'Medium',
		enabled: true
	};
}

/** The draft with `schedule` in its schedule fields (a preset, a saved task); the other kinds keep what was typed. */
export function withSchedule(draft: Draft, schedule: TaskSchedule | undefined): Draft {
	const s: TaskSchedule = schedule ?? { kind: 'manual', minute: 0 };
	const kind = s.kind ?? 'times';
	return {
		...draft,
		kind,
		times: kind === 'times' && s.times?.length ? [...s.times] : draft.times,
		days: kind === 'times' && s.days?.length ? [...s.days] : draft.days,
		everyHours: kind === 'interval' && s.every_hours ? s.every_hours : draft.everyHours,
		minute: kind === 'interval' ? (s.minute ?? 0) : draft.minute
	};
}

/** The form filled from a saved task, a template, or anything shaped like `TaskSave`. */
export function draftFrom(source: TaskSave | Task | TaskTemplate, options: TaskOptions | null): Draft {
	const base = emptyDraft(options);
	return withSchedule(
		{
			...base,
			name: source.name,
			instruction: source.instruction ?? '',
			skill: source.skill ?? '',
			tools: [...(source.tools ?? base.tools)],
			reasoning: (source.reasoning_level as ReasoningLevel | undefined) ?? 'Medium',
			enabled: source.enabled ?? true
		},
		source.schedule
	);
}

export function scheduleOf(draft: Draft): TaskSchedule {
	if (draft.kind === 'manual') return { kind: 'manual', minute: 0 };
	if (draft.kind === 'interval')
		return { kind: 'interval', every_hours: draft.everyHours, minute: draft.minute };
	return {
		kind: 'times',
		times: [...new Set(draft.times)].sort(),
		days: [...new Set(draft.days)].sort((a, b) => a - b),
		minute: 0
	};
}

export function toSave(draft: Draft): TaskSave {
	return {
		name: draft.name.trim(),
		instruction: draft.instruction.trim(),
		skill: draft.skill || null,
		tools: [...draft.tools],
		schedule: scheduleOf(draft),
		reasoning_level: draft.reasoning,
		enabled: draft.enabled
	};
}

/** What keeps the draft from being saved, in the order the form shows the fields; empty when it can be saved. */
export function draftProblems(draft: Draft): string[] {
	const out: string[] = [];
	if (!draft.name.trim()) out.push('Give the task a name.');
	if (!draft.instruction.trim() && !draft.skill)
		out.push('Write an instruction, choose a quick skill, or both.');
	if (draft.kind === 'times') {
		if (!draft.times.length) out.push('Add at least one time.');
		if (draft.times.some((t) => !HHMM.test(t))) out.push('Times are HH:MM, 00:00 to 23:59.');
		if (!draft.days.length) out.push('Choose at least one weekday.');
	}
	return out;
}

/** A time typed as `615`, `6:15` or `06:15` as `06:15`; null when it is not a time of day. */
export function normaliseTime(text: string): string | null {
	const digits = text.trim().replace(/[^\d:]/g, '');
	const [, hours, minutes] = /^(\d{1,2}):?(\d{2})$/.exec(digits) ?? [];
	if (!hours || !minutes) return null;
	const out = `${hours.padStart(2, '0')}:${minutes}`;
	return HHMM.test(out) ? out : null;
}

export interface ToolGroup {
	label: string;
	tools: ToolOption[];
}

/** The tools in the run form's groups, in their order. */
export function toolGroups(tools: readonly ToolOption[]): ToolGroup[] {
	const groups: ToolGroup[] = [];
	for (const tool of tools) {
		const group = groups.find((g) => g.label === tool.group);
		if (group) group.tools.push(tool);
		else groups.push({ label: tool.group, tools: [tool] });
	}
	return groups;
}

/** Tools the draft offers that a quick skill's turn does not use (it reads plant data only). */
export function skillIgnores(draft: Draft, tools: readonly ToolOption[]): ToolOption[] {
	if (!draft.skill) return [];
	return tools.filter((t) => draft.tools.includes(t.name) && !t.skill_turn);
}

const RUN_STATUS: Record<TaskRun['status'], { kind: StatusKind; label: string }> = {
	queued: { kind: 'info', label: 'Queued' },
	running: { kind: 'info', label: 'Running' },
	complete: { kind: 'ok', label: 'Answered' },
	failed: { kind: 'critical', label: 'Failed' },
	skipped: { kind: 'stale', label: 'Skipped' }
};

export function runStatus(run: Pick<TaskRun, 'status'>): { kind: StatusKind; label: string } {
	return RUN_STATUS[run.status];
}

export function isActive(run: Pick<TaskRun, 'status'> | null | undefined): boolean {
	return run?.status === 'queued' || run?.status === 'running';
}

/** When a run was for: its slot, else when it was asked for. */
export function runTime(run: TaskRun): Date {
	return new Date(run.scheduled_for ?? run.created_at);
}

/** `11 Dec 14:15 · schedule` / `11 Dec 09:02 · on request by sup`. */
export function runLabel(run: TaskRun): string {
	const by = run.trigger === 'schedule' ? 'schedule' : `on request by ${run.requested_by}`;
	return `${istDateTime(runTime(run))} · ${by}`;
}

/** A run's summary as one line of plain text (the answer's Markdown marks dropped). */
export function plainSummary(text: string): string {
	return text
		.replace(/\*+|`+/g, '')
		.replace(/^\s*(#+|>|[-•])\s+/gm, '')
		.replace(/\s+/g, ' ')
		.trim();
}

/** Duration, tool calls, charts and datasets of a finished run, as short facts. */
export function runFacts(run: TaskRun): string[] {
	const out: string[] = [];
	if (typeof run.duration_s === 'number') out.push(formatDuration(run.duration_s, 'seconds'));
	if (run.tool_calls) out.push(`${run.tool_calls} tool call${run.tool_calls === 1 ? '' : 's'}`);
	if (run.figures) out.push(`${run.figures} chart${run.figures === 1 ? '' : 's'}`);
	if (run.datasets) out.push(`${run.datasets} dataset${run.datasets === 1 ? '' : 's'}`);
	return out;
}

/** `Next 11 Dec 14:15 IST`, `Paused`, `On request`. */
export function nextText(task: Task): string {
	if (task.next_run_at) return `Next ${istDateTime(new Date(task.next_run_at))} IST`;
	if (task.schedule.kind === 'manual') return 'On request';
	return 'Paused';
}

/** Whether `user` may change the task: its owner or an administrator (supervisors and up create). */
export function canChange(
	task: Pick<Task, 'owner'>,
	user: { username: string; role: string } | null
): boolean {
	if (!user) return false;
	return user.role === 'admin' || (user.role === 'supervisor' && task.owner === user.username);
}
