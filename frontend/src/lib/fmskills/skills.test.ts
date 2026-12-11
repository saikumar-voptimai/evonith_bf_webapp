import { describe, expect, it } from 'vitest';
import {
	byFolder,
	canEdit,
	docProblems,
	editorDoc,
	fillVariables,
	headerChanges,
	lineDiff,
	moved,
	sameDoc,
	toolAllowed,
	tryQuery,
	variablesIn,
	versionBadge,
	type Skill,
	type SkillDoc,
	type SkillOptions,
	type SkillVersion,
	type ToolOption
} from './skills.ts';

const T = '2026-12-12T00:30:00Z';

function version(n: number, status: SkillVersion['status'], doc: Partial<SkillDoc> = {}): SkillVersion {
	return {
		version: n,
		status,
		name: 'Shift Pulse',
		description: 'The shift against the week.',
		button_text: 'Shift Pulse: {shift_date}',
		analysis: 'shift_pulse',
		tools: ['fetch_ml_data'],
		body: '**Shift {shift}** ({status})',
		content_hash: 'h',
		change_note: '',
		created_by: 'sup',
		created_at: T,
		...doc
	};
}

function skill(over: Partial<Skill> = {}): Skill {
	return {
		id: 'id-1',
		collection: 'quick',
		slug: 'shift_pulse',
		folder: '',
		position: 10,
		revision: 1,
		created_by: 'system',
		created_at: T,
		updated_at: T,
		published: version(1, 'published'),
		draft: null,
		used_by: [],
		...over
	};
}

const tool = (name: string, skill_turn: boolean): ToolOption => ({
	name,
	label: name,
	group: skill_turn ? 'Plant data' : 'Digital twin',
	description: '',
	skill_turn
});

const OPTIONS: SkillOptions = {
	analyses: [
		{
			key: 'shift_pulse',
			title: 'Shift Pulse',
			variables: { shift: 'The shift', status: 'Its state' },
			default_layout: ''
		}
	],
	variables: { shift_date: 'Shift day', shift_label: 'A, B or C', date: 'Day', time: 'Time' },
	tools: [tool('fetch_ml_data', true), tool('get_twin_snapshot', false)],
	plant_tools: ['fetch_ml_data'],
	limits: { quick: 10, library: 20 },
	body_chars: 12000,
	file_chars: 60000,
	default_folders: ['Plant checks', 'Reports', 'Digital twin']
};

describe('who edits', () => {
	it('is a supervisor or an administrator', () => {
		expect([canEdit('user'), canEdit('supervisor'), canEdit('admin'), canEdit(null)]).toEqual([
			false,
			true,
			true,
			false
		]);
	});
});

describe('versions', () => {
	it('shows the published and the draft version', () => {
		expect(versionBadge(skill())).toEqual({ text: 'Published v1', kind: 'ok' });
		expect(versionBadge(skill({ draft: version(2, 'draft') })).text).toBe('Published v1 · draft v2');
		expect(versionBadge(skill({ published: null, draft: version(1, 'draft') }))).toEqual({
			text: 'Draft v1, not published',
			kind: 'stale'
		});
	});

	it('opens the editor on the draft, else the published version', () => {
		expect(editorDoc(skill({ draft: version(2, 'draft', { body: 'new' }) })).body).toBe('new');
		expect(editorDoc(skill()).body).toBe('**Shift {shift}** ({status})');
		expect(editorDoc(null).name).toBe('');
	});

	it('compares documents without trailing blanks or tool order', () => {
		const a = editorDoc(skill({ published: version(1, 'published', { tools: ['a', 'b'] }) }));
		expect(sameDoc(a, { ...a, body: `${a.body}\r\n`, tools: ['b', 'a'] })).toBe(true);
		expect(sameDoc(a, { ...a, name: 'Other' })).toBe(false);
	});
});

describe('the checks of the editor', () => {
	it('mirrors the server: a name, a body without an analysis, plant tools, known variables', () => {
		const doc = editorDoc(skill());
		expect(docProblems(doc, 'quick', OPTIONS)).toEqual([]);
		expect(docProblems({ ...doc, name: ' ', analysis: null, body: '' }, 'quick', OPTIONS)).toEqual([
			'Give the skill a name.',
			'Write the instruction (the body).'
		]);
		expect(docProblems({ ...doc, tools: ['get_twin_snapshot'] }, 'quick', OPTIONS)).toEqual([
			'A quick button uses plant-data tools only: remove get_twin_snapshot.'
		]);
		expect(docProblems({ ...doc, tools: ['get_twin_snapshot'] }, 'library', OPTIONS)[0]).toMatch(
			/^A skill with a plant analysis/
		);
		expect(docProblems({ ...doc, analysis: null, tools: ['get_twin_snapshot'] }, 'library', OPTIONS)).toEqual(
			['Unknown variables: {shift}, {status}.']
		);
	});

	it('offers the twin tools to a library question skill only', () => {
		const twin = tool('get_twin_snapshot', false);
		const question = { ...editorDoc(null), body: 'x' };
		expect(toolAllowed(twin, 'library', question)).toBe(true);
		expect(toolAllowed(twin, 'quick', question)).toBe(false);
		expect(toolAllowed(twin, 'library', { ...question, analysis: 'shift_pulse' })).toBe(false);
	});
});

describe('variables', () => {
	it('lists and fills them; unknown names stay', () => {
		expect(variablesIn('{a} and {b_1} and {a} and {Not} {x-y}')).toEqual(['a', 'b_1']);
		expect(
			fillVariables('Shift {shift_label} on {shift_date}, {other}', { shift_label: 'B', shift_date: 'd' })
		).toBe('Shift B on d, {other}');
	});
});

describe('lists', () => {
	it('groups the library by folder, unfiled last', () => {
		const groups = byFolder([
			skill({ id: '1', folder: 'Reports' }),
			skill({ id: '2', folder: '' }),
			skill({ id: '3', folder: 'Plant checks' }),
			skill({ id: '4', folder: 'Reports' })
		]);
		expect(groups.map((g) => [g.folder, g.skills.map((s) => s.id)])).toEqual([
			['Reports', ['1', '4']],
			['Plant checks', ['3']],
			['', ['2']]
		]);
	});

	it('moves a quick button within the list', () => {
		expect(moved(['a', 'b', 'c'], 'c', -1)).toEqual(['a', 'c', 'b']);
		expect(moved(['a', 'b', 'c'], 'a', -1)).toEqual(['a', 'b', 'c']);
		expect(moved(['a', 'b', 'c'], 'a', 5)).toEqual(['b', 'c', 'a']);
	});
});

describe('the diff of two versions', () => {
	it('keeps the common lines and marks the changed ones', () => {
		expect(lineDiff('a\nb\nc', 'a\nB\nc\nd')).toEqual([
			{ kind: 'same', text: 'a' },
			{ kind: 'del', text: 'b' },
			{ kind: 'add', text: 'B' },
			{ kind: 'same', text: 'c' },
			{ kind: 'add', text: 'd' }
		]);
		expect(lineDiff('x\r\ny', 'x\ny').every((l) => l.kind === 'same')).toBe(true);
	});

	it('names the header fields that changed', () => {
		const a = editorDoc(skill());
		expect(headerChanges(a, { ...a, name: 'Pulse', tools: ['fetch_ml_data', 'lookup_plant_facts'] })).toEqual(
			['Name: Shift Pulse → Pulse', 'Tools added: lookup_plant_facts']
		);
	});
});

describe('trying a version in the chat', () => {
	it('links the chat with the skill, its collection and the version', () => {
		expect(tryQuery({ slug: 'shift_pulse', collection: 'quick' }, 2)).toBe('try=shift_pulse&v=2');
		expect(tryQuery({ slug: 'twin_brief', collection: 'library' }, null)).toBe('try=twin_brief&in=library');
	});
});
