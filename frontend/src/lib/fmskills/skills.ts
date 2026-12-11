/**
 * FurnaceMind skills (12 Dec 2026): types of `/api/fm/skill-files` and pure helpers for the Skills page: who may
 * edit, the version bar, the editor's document and its checks (mirrors of the server's), the variables a text uses,
 * the library by folder, the order of the quick buttons and a line diff between two versions.
 */
import type { Schemas } from '../api/client.ts';
import type { Role } from '../session/session.svelte.ts';

export type Collection = 'quick' | 'library';
/** A skill as the API sends it (its lists always present). */
export type Skill = Schemas['SkillView'] & { used_by: string[] };
export type SkillList = Omit<Schemas['SkillList'], 'skills' | 'archived' | 'folders'> & {
	skills: Skill[];
	archived: Skill[];
	folders: string[];
};
export type SkillVersion = Schemas['VersionView'];
export type VersionSummary = Schemas['VersionSummary'];
export type SkillHistory = Omit<Schemas['SkillHistory'], 'skill'> & { skill: Skill };
export type SkillOptions = Schemas['SkillOptions'];
export type SkillDoc = Schemas['SkillDoc'];
export type ToolOption = Schemas['ToolOption'];

export const COLLECTIONS: readonly { id: Collection; label: string }[] = [
	{ id: 'quick', label: 'Quick buttons' },
	{ id: 'library', label: 'Skill library' }
];

/** Supervisors and administrators write skills; everyone signed in reads them. */
export function canEdit(role: Role | string | null | undefined): boolean {
	return role === 'supervisor' || role === 'admin';
}

export function emptyDoc(): SkillDoc {
	return { name: '', description: '', button_text: '', analysis: null, tools: [], body: '' };
}

/** The editable part of a version. */
export function docOf(version: SkillVersion): SkillDoc {
	return {
		name: version.name,
		description: version.description,
		button_text: version.button_text,
		analysis: version.analysis ?? null,
		tools: [...version.tools],
		body: version.body
	};
}

/** What the editor opens on: the draft, else the published version, else an empty document. */
export function editorDoc(skill: Skill | null): SkillDoc {
	const version = skill?.draft ?? skill?.published;
	return version ? docOf(version) : emptyDoc();
}

/** Two documents say the same (trailing blanks and the order of the tools aside). */
export function sameDoc(a: SkillDoc, b: SkillDoc): boolean {
	const norm = (d: SkillDoc) =>
		JSON.stringify([
			d.name.trim(),
			d.description.trim(),
			d.button_text.trim(),
			d.analysis ?? null,
			[...(d.tools ?? [])].sort(),
			d.body.replace(/\r\n/g, '\n').trim()
		]);
	return norm(a) === norm(b);
}

export interface VersionBadge {
	text: string;
	kind: 'ok' | 'info' | 'stale';
}

/** `Published v3 · draft v4`, `Draft v1, not published`, `Published v2`. */
export function versionBadge(skill: Skill): VersionBadge {
	const { published, draft } = skill;
	if (published && draft)
		return { text: `Published v${published.version} · draft v${draft.version}`, kind: 'info' };
	if (published) return { text: `Published v${published.version}`, kind: 'ok' };
	if (draft) return { text: `Draft v${draft.version}, not published`, kind: 'stale' };
	return { text: 'No version', kind: 'stale' };
}

/** The name a skill shows: its draft's for an editor (what they work on), else the published one's. */
export function skillName(skill: Skill, editing = false): string {
	return (
		(editing ? (skill.draft ?? skill.published) : (skill.published ?? skill.draft))?.name ?? skill.slug
	).trim();
}

/** `7 of 10`. */
export function limitText(list: Pick<SkillList, 'skills' | 'limit'>): string {
	return `${list.skills.length} of ${list.limit}`;
}

export function isFull(list: Pick<SkillList, 'skills' | 'limit'> | null): boolean {
	return !!list && list.skills.length >= list.limit;
}

const VARIABLE = /\{([a-z_][a-z0-9_]*)\}/g;

/** Variable names a text uses, in their first order. */
export function variablesIn(text: string): string[] {
	const out: string[] = [];
	for (const match of text.matchAll(VARIABLE)) if (!out.includes(match[1]!)) out.push(match[1]!);
	return out;
}

/** The variables a skill may use: every skill's, plus its analysis's. */
export function allowedVariables(
	options: SkillOptions,
	analysis: string | null | undefined
): Record<string, string> {
	const extra = options.analyses.find((a) => a.key === analysis)?.variables ?? {};
	return { ...options.variables, ...extra };
}

/** `text` with its known variables filled from `values`; unknown ones stay as written. */
export function fillVariables(text: string, values: Record<string, string>): string {
	return text.replace(VARIABLE, (whole, name: string) => values[name] ?? whole);
}

/** What keeps the document from being saved (the server checks the same and more: method words, lengths). */
export function docProblems(doc: SkillDoc, collection: Collection, options: SkillOptions): string[] {
	const out: string[] = [];
	if (!doc.name.trim()) out.push('Give the skill a name.');
	if (!doc.analysis && !doc.body.trim()) out.push('Write the instruction (the body).');
	if (doc.body.length > options.body_chars)
		out.push(`The body is longer than ${options.body_chars} characters.`);
	const plantOnly = collection === 'quick' || !!doc.analysis;
	const outside = (doc.tools ?? []).filter((t) => !options.plant_tools.includes(t));
	if (plantOnly && outside.length) {
		const where = collection === 'quick' ? 'A quick button' : 'A skill with a plant analysis';
		out.push(`${where} uses plant-data tools only: remove ${outside.join(', ')}.`);
	}
	const allowed = allowedVariables(options, doc.analysis);
	const unknown = [doc.body, doc.button_text].flatMap(variablesIn).filter((v) => !(v in allowed));
	if (unknown.length)
		out.push(`Unknown variables: ${[...new Set(unknown)].map((v) => `{${v}}`).join(', ')}.`);
	return out;
}

/** Whether a tool can be ticked for this document (quick buttons and analyses: plant data only). */
export function toolAllowed(tool: ToolOption, collection: Collection, doc: SkillDoc): boolean {
	return tool.skill_turn || (collection === 'library' && !doc.analysis);
}

export interface FolderGroup {
	folder: string;
	skills: Skill[];
}

/** The library in its folders, in the order the list gives them ('' last, as *Unfiled*). */
export function byFolder(skills: readonly Skill[]): FolderGroup[] {
	const groups: FolderGroup[] = [];
	for (const skill of skills) {
		const group = groups.find((g) => g.folder === skill.folder);
		if (group) group.skills.push(skill);
		else groups.push({ folder: skill.folder, skills: [skill] });
	}
	return [...groups.filter((g) => g.folder), ...groups.filter((g) => !g.folder)];
}

/** `ids` with `id` moved by `delta` places (kept inside the list). */
export function moved(ids: readonly string[], id: string, delta: number): string[] {
	const from = ids.indexOf(id);
	if (from < 0) return [...ids];
	const to = Math.max(0, Math.min(ids.length - 1, from + delta));
	const out = [...ids];
	out.splice(from, 1);
	out.splice(to, 0, id);
	return out;
}

export interface DiffLine {
	kind: 'same' | 'add' | 'del';
	text: string;
}

/** Line diff from `before` to `after` (longest common subsequence; texts of a skill are short). */
export function lineDiff(before: string, after: string): DiffLine[] {
	const a = before.replace(/\r\n/g, '\n').split('\n');
	const b = after.replace(/\r\n/g, '\n').split('\n');
	const n = a.length;
	const m = b.length;
	const lcs: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0));
	for (let i = n - 1; i >= 0; i--)
		for (let j = m - 1; j >= 0; j--)
			lcs[i]![j] = a[i] === b[j] ? lcs[i + 1]![j + 1]! + 1 : Math.max(lcs[i + 1]![j]!, lcs[i]![j + 1]!);
	const out: DiffLine[] = [];
	let i = 0;
	let j = 0;
	while (i < n && j < m) {
		if (a[i] === b[j]) {
			out.push({ kind: 'same', text: a[i]! });
			i++;
			j++;
		} else if (lcs[i + 1]![j]! >= lcs[i]![j + 1]!) out.push({ kind: 'del', text: a[i++]! });
		else out.push({ kind: 'add', text: b[j++]! });
	}
	while (i < n) out.push({ kind: 'del', text: a[i++]! });
	while (j < m) out.push({ kind: 'add', text: b[j++]! });
	return out;
}

/** The header fields of two versions that differ, as `field: before → after` lines. */
export function headerChanges(before: SkillDoc, after: SkillDoc): string[] {
	const out: string[] = [];
	const fields: [keyof SkillDoc, string][] = [
		['name', 'Name'],
		['description', 'Description'],
		['button_text', 'Button text'],
		['analysis', 'Analysis']
	];
	for (const [key, label] of fields) {
		const x = String(before[key] ?? '');
		const y = String(after[key] ?? '');
		if (x !== y) out.push(`${label}: ${x || '(none)'} → ${y || '(none)'}`);
	}
	const removed = (before.tools ?? []).filter((t) => !(after.tools ?? []).includes(t));
	const added = (after.tools ?? []).filter((t) => !(before.tools ?? []).includes(t));
	if (added.length) out.push(`Tools added: ${added.join(', ')}`);
	if (removed.length) out.push(`Tools removed: ${removed.join(', ')}`);
	return out;
}

/** The chat's query that tries a version: `try=<slug>&in=<collection>&v=<n>` (read by `parseTrial`). */
export function tryQuery(skill: Pick<Skill, 'slug' | 'collection'>, version: number | null): string {
	const params = new URLSearchParams({ try: skill.slug });
	if (skill.collection !== 'quick') params.set('in', skill.collection);
	if (version !== null) params.set('v', String(version));
	return params.toString();
}

/** Sample values for the preview of a text's variables. */
export const SAMPLE_VALUES: Record<string, string> = {
	shift_date: '2026-12-11',
	shift_label: 'A',
	date: '2026-12-11',
	time: '14:15',
	shift: '11 Dec A',
	status: 'completed'
};
