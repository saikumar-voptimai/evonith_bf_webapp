/**
 * Scheduled FurnaceMind jobs (11-12 Dec 2026): types of `/api/fm/tasks` and pure helpers for the page: the form's
 * draft and what it saves (library skills in order, the instruction, tools, model, schedule), the warnings of a draft,
 * the run and step states as chips, the run list's labels and facts. The code says *task*, the page says *job*.
 */
import { creditsText } from '../aicontrol/aicontrol.ts';
import type { Schemas } from '../api/client.ts';
import type { StatusKind } from '../components/status.ts';
import { formatDuration, istDateTime } from '../time/format.ts';
import { reasoningLabel, type ReasoningLevel } from '../furnacemind/furnacemind.ts';

export type Task = Schemas['TaskView'];
export type TaskRun = Schemas['TaskRunView'];
export type TaskRunDetail = Schemas['TaskRunDetail'];
export type TaskOptions = Schemas['TaskOptions'];
export type TaskSave = Schemas['TaskSave'];
export type TaskSchedule = Schemas['TaskSchedule'];
export type TaskTemplate = Schemas['TaskTemplate'];
export type ToolOption = Schemas['ToolOption'];
export type JobSkillView = Schemas['JobSkillView'];
export type RunStep = Schemas['RunStep'];
export type ModelOption = Schemas['ModelOption'];
export type LibrarySkill = Schemas['LibrarySkillOption'];

export const JOB_KIND = 'fm.task';
export const WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'] as const;
const ALL_DAYS = [0, 1, 2, 3, 4, 5, 6];
const HHMM = /^([01]\d|2[0-3]):[0-5]\d$/;

/** A skill of the draft: its slug and a pinned version, or null for the version published at each run. */
export interface DraftSkill {
	slug: string;
	version: number | null;
}

/** The form's state: the schedule's three kinds side by side, so switching kind keeps what was typed. */
export interface Draft {
	name: string;
	instruction: string;
	skills: DraftSkill[];
	tools: string[];
	kind: 'times' | 'interval' | 'manual';
	times: string[];
	days: number[];
	everyMinutes: number;
	minute: number;
	reasoning: ReasoningLevel;
	enabled: boolean;
}

function recommended(options: TaskOptions | null): ReasoningLevel {
	return (options?.models.find((m) => m.recommended)?.key ?? 'Medium') as ReasoningLevel;
}

export function emptyDraft(options: TaskOptions | null): Draft {
	return {
		name: '',
		instruction: '',
		skills: [],
		tools: [...(options?.default_tools ?? [])],
		kind: 'times',
		times: ['06:05', '14:05', '22:05'],
		days: [...ALL_DAYS],
		everyMinutes: 240,
		minute: 0,
		reasoning: recommended(options),
		enabled: true
	};
}

/** The draft with `schedule` in its schedule fields (a preset, a saved job); the other kinds keep what was typed. */
export function withSchedule(draft: Draft, schedule: TaskSchedule | undefined): Draft {
	const s: TaskSchedule = schedule ?? { kind: 'manual', minute: 0 };
	const kind = s.kind ?? 'times';
	return {
		...draft,
		kind,
		times: kind === 'times' && s.times?.length ? [...s.times] : draft.times,
		days: kind === 'times' && s.days?.length ? [...s.days] : draft.days,
		everyMinutes: kind === 'interval' && s.every_minutes ? s.every_minutes : draft.everyMinutes,
		minute: kind === 'interval' ? (s.minute ?? 0) : draft.minute
	};
}

/** The form filled from a saved job, a template, or anything shaped like `TaskSave`. */
export function draftFrom(source: TaskSave | Task | TaskTemplate, options: TaskOptions | null): Draft {
	const base = emptyDraft(options);
	return withSchedule(
		{
			...base,
			name: source.name,
			instruction: source.instruction ?? '',
			skills: (source.skills ?? []).map((s) => ({ slug: s.slug, version: s.version ?? null })),
			tools: [...(source.tools ?? base.tools)],
			reasoning: (source.reasoning_level as ReasoningLevel | undefined) ?? base.reasoning,
			enabled: source.enabled ?? true
		},
		source.schedule
	);
}

export function scheduleOf(draft: Draft): TaskSchedule {
	if (draft.kind === 'manual') return { kind: 'manual', minute: 0 };
	if (draft.kind === 'interval')
		return { kind: 'interval', every_minutes: draft.everyMinutes, minute: draft.minute };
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
		skills: draft.skills.map((s) => ({ slug: s.slug, version: s.version })),
		tools: [...draft.tools],
		schedule: scheduleOf(draft),
		reasoning_level: draft.reasoning,
		enabled: draft.enabled
	};
}

/** What keeps the draft from being saved, in the order the form shows the fields; empty when it can be saved. */
export function draftProblems(draft: Draft, maxSkills = 5): string[] {
	const out: string[] = [];
	if (!draft.name.trim()) out.push('Give the job a name.');
	if (!draft.instruction.trim() && !draft.skills.length)
		out.push('Choose a skill, write an instruction, or both.');
	if (draft.skills.length > maxSkills) out.push(`A job runs at most ${maxSkills} skills.`);
	if (draft.kind === 'times') {
		if (!draft.times.length) out.push('Add at least one time.');
		if (draft.times.some((t) => !HHMM.test(t))) out.push('Times are HH:MM, 00:00 to 23:59.');
		if (!draft.days.length) out.push('Choose at least one weekday.');
	}
	if (draft.kind === 'interval') {
		const last = Math.min(59, draft.everyMinutes - 1);
		if (!Number.isInteger(draft.minute) || draft.minute < 0 || draft.minute > last)
			out.push(`The first run is at minute 0 to ${last}.`);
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

/** `15 min`, `1.5 h`, `4 h`, `1 day`. */
export function spanText(minutes: number): string {
	if (minutes >= 1440) return '1 day';
	if (minutes < 60) return `${minutes} min`;
	return `${Number((minutes / 60).toFixed(2))} h`;
}

/** Runs on an average day; null on request only. */
export function runsPerDay(draft: Draft): number | null {
	if (draft.kind === 'manual') return null;
	if (draft.kind === 'interval') return Math.round((1440 / draft.everyMinutes) * 10) / 10;
	return Math.round(((draft.times.length * draft.days.length) / 7) * 10) / 10;
}

/** `96 runs a day`, `1 run a day`, `0.1 runs a day`. */
export function runsText(perDay: number | null | undefined): string {
	if (perDay === null || perDay === undefined) return 'On request only';
	return `${perDay} run${perDay === 1 ? '' : 's'} a day`;
}

/** `Every 15 min from 00:05 IST`. */
export function intervalText(draft: Pick<Draft, 'everyMinutes' | 'minute'>): string {
	const first = `00:${String(draft.minute).padStart(2, '0')}`;
	return draft.everyMinutes >= 1440
		? `Every day at ${first} IST`
		: `Every ${spanText(draft.everyMinutes)} from ${first} IST`;
}

export interface ToolGroup {
	label: string;
	tools: ToolOption[];
}

/** The tools in the form's groups, in their order. */
export function toolGroups(tools: readonly ToolOption[]): ToolGroup[] {
	const groups: ToolGroup[] = [];
	for (const tool of tools) {
		const group = groups.find((g) => g.label === tool.group);
		if (group) group.tools.push(tool);
		else groups.push({ label: tool.group, tools: [tool] });
	}
	return groups;
}

export interface LibraryFolder {
	folder: string;
	skills: LibrarySkill[];
}

/** The library by folder (folders in order of appearance, unfiled last). */
export function libraryFolders(library: readonly LibrarySkill[]): LibraryFolder[] {
	const out: LibraryFolder[] = [];
	for (const skill of library) {
		const folder = out.find((f) => f.folder === skill.folder);
		if (folder) folder.skills.push(skill);
		else out.push({ folder: skill.folder, skills: [skill] });
	}
	return [...out.filter((f) => f.folder), ...out.filter((f) => !f.folder)];
}

/** The draft's skills moved: `index` by `delta` places (a no-op at either end). */
export function moveSkill(skills: readonly DraftSkill[], index: number, delta: number): DraftSkill[] {
	const target = index + delta;
	if (index < 0 || index >= skills.length || target < 0 || target >= skills.length) return [...skills];
	const out = [...skills];
	const [item] = out.splice(index, 1);
	out.splice(target, 0, item!);
	return out;
}

export interface ToolGap {
	skill: string;
	tools: ToolOption[];
}

/** For each skill of the draft, the tools it names that the job does not allow (a step is offered both lists' common
 *  tools only). A plant analysis' chart is always offered, so it is not listed. */
export function toolGaps(
	draft: Pick<Draft, 'skills' | 'tools'>,
	library: readonly LibrarySkill[],
	tools: readonly ToolOption[]
): ToolGap[] {
	const out: ToolGap[] = [];
	for (const item of draft.skills) {
		const skill = library.find((s) => s.slug === item.slug);
		if (!skill) continue;
		const missing = skill.tools
			.filter((name) => name !== 'show_skill_chart' && !draft.tools.includes(name))
			.map(
				(name) =>
					tools.find((t) => t.name === name) ?? {
						name,
						label: name,
						group: '',
						description: '',
						skill_turn: false
					}
			);
		if (missing.length) out.push({ skill: skill.name, tools: missing });
	}
	return out;
}

/** The draft's tools plus those its skills name. */
export function withSkillTools(
	draft: Pick<Draft, 'skills' | 'tools'>,
	library: readonly LibrarySkill[]
): string[] {
	const names = new Set(draft.tools);
	for (const item of draft.skills)
		for (const name of library.find((s) => s.slug === item.slug)?.tools ?? [])
			if (name !== 'show_skill_chart') names.add(name);
	return [...names];
}

/** `Medium (recommended)`, `Fast`, `High reasoning`: the profile, never a model name. */
export function modelLabel(option: ModelOption): string {
	return (option.label || reasoningLabel(option.key)) + (option.recommended ? ' (recommended)' : '');
}

/** `Shift Pulse · latest (v3)` / `Shift Pulse · v1 pinned`. */
export function skillLine(skill: Pick<JobSkillView, 'name' | 'version' | 'published' | 'missing'>): string {
	if (skill.missing) return `${skill.name} · not in the library`;
	return skill.version
		? `${skill.name} · v${skill.version} pinned`
		: `${skill.name} · latest${skill.published ? ` (v${skill.published})` : ''}`;
}

const RUN_STATUS: Record<TaskRun['status'], { kind: StatusKind; label: string }> = {
	queued: { kind: 'info', label: 'Queued' },
	running: { kind: 'info', label: 'Running' },
	complete: { kind: 'ok', label: 'Answered' },
	partial: { kind: 'warning', label: 'Partial' },
	failed: { kind: 'critical', label: 'Failed' },
	skipped: { kind: 'stale', label: 'Skipped' }
};

export function runStatus(run: Pick<TaskRun, 'status'>): { kind: StatusKind; label: string } {
	return RUN_STATUS[run.status];
}

const STEP_STATUS: Record<RunStep['status'], { kind: StatusKind; label: string }> = {
	complete: { kind: 'ok', label: 'Done' },
	failed: { kind: 'critical', label: 'Failed' },
	skipped: { kind: 'stale', label: 'Skipped' }
};

export function stepStatus(step: Pick<RunStep, 'status'>): { kind: StatusKind; label: string } {
	return STEP_STATUS[step.status];
}

/** Version, duration, tool calls, charts, tries and the fallback of one step, as short facts. */
export function stepFacts(step: RunStep): string[] {
	const out: string[] = [];
	if (step.version) out.push(`v${step.version}`);
	if (typeof step.duration_s === 'number') out.push(formatDuration(step.duration_s, 'seconds'));
	if (step.tool_calls) out.push(`${step.tool_calls} tool call${step.tool_calls === 1 ? '' : 's'}`);
	if (step.figures) out.push(`${step.figures} chart${step.figures === 1 ? '' : 's'}`);
	if (step.retries) out.push(`${step.retries} retr${step.retries === 1 ? 'y' : 'ies'}`);
	if (step.fallback_used) out.push(`answered by ${reasoningLabel(step.fallback_used)}`);
	if (typeof step.credits === 'number') out.push(creditsText(step.credits));
	return out;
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

/** Duration, tool calls, charts, datasets, tries and the fallback of a finished run, as short facts. */
export function runFacts(run: TaskRun): string[] {
	const out: string[] = [];
	if (typeof run.duration_s === 'number') out.push(formatDuration(run.duration_s, 'seconds'));
	if (run.tool_calls) out.push(`${run.tool_calls} tool call${run.tool_calls === 1 ? '' : 's'}`);
	if (run.figures) out.push(`${run.figures} chart${run.figures === 1 ? '' : 's'}`);
	if (run.datasets) out.push(`${run.datasets} dataset${run.datasets === 1 ? '' : 's'}`);
	if (run.retries) out.push(`${run.retries} retr${run.retries === 1 ? 'y' : 'ies'}`);
	if (run.fallback_used) out.push(`answered by ${reasoningLabel(run.fallback_used)}`);
	if (typeof run.credits === 'number') out.push(creditsText(run.credits));
	return out;
}

/** `Next 11 Dec 14:15 IST`, `Paused`, `On request`. */
export function nextText(task: Task): string {
	if (task.next_run_at) return `Next ${istDateTime(new Date(task.next_run_at))} IST`;
	if (task.schedule.kind === 'manual') return 'On request';
	return 'Paused';
}

/** Whether `user` may change the job: its owner or an administrator (supervisors and up create). */
export function canChange(
	task: Pick<Task, 'owner'>,
	user: { username: string; role: string } | null
): boolean {
	if (!user) return false;
	return user.role === 'admin' || (user.role === 'supervisor' && task.owner === user.username);
}
