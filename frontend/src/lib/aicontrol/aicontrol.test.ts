import { describe, expect, it } from 'vitest';
import {
	aiTab,
	badgeText,
	creditsText,
	monthLabel,
	operationCounts,
	operationTitle,
	preferenceSource,
	rateLines,
	reviewNote,
	roomFor,
	summaryStatus,
	usedPct,
	type CreditsSummary,
	type PreferenceList,
	type PreferenceView
} from './aicontrol.ts';
import { AiControl, type AiApi } from './aicontrol.svelte.ts';

const NB = ' ';

function summary(extra: Partial<CreditsSummary> = {}): CreditsSummary {
	return {
		configured: true,
		mode: 'enforce',
		account: 'plant',
		month: '2026-12',
		total: 10_000,
		used: 1_588.4,
		left: 8_411.6,
		pct_used: 15.9,
		status: 'ok',
		resets_at: '2026-12-31T18:30:00Z',
		waiting: 0,
		...extra
	};
}

function pref(id: number, extra: Partial<PreferenceView> = {}): PreferenceView {
	return {
		id,
		scope: 'personal',
		owner: 'op',
		text: `Preference ${id}`,
		active: true,
		source: 'manual',
		source_note: '',
		created_by: 'op',
		created_at: '2026-12-16T04:30:00Z',
		updated_by: 'op',
		updated_at: '2026-12-16T04:30:00Z',
		editable: true,
		...extra
	};
}

describe('credits', () => {
	it('words credits without money, with two decimals below 100', () => {
		expect(creditsText(1.18)).toBe(`1.18${NB}credits`);
		expect(creditsText(8411.6)).toBe(`8,412${NB}credits`);
		expect(creditsText(1)).toBe(`1.00${NB}credits`);
		expect(creditsText(1, 0)).toBe(`1${NB}credit`);
		expect(creditsText(null)).toBe('—');
	});

	it('states the month with a word beside the colour', () => {
		expect(summaryStatus(summary())).toEqual({ kind: 'ok', label: 'In hand' });
		expect(summaryStatus(summary({ status: 'warning' }))).toEqual({ kind: 'warning', label: 'Running low' });
		expect(summaryStatus(summary({ status: 'used_up' }))).toEqual({ kind: 'critical', label: 'Used up' });
		expect(summaryStatus(summary({ status: 'used_up', mode: 'shadow' })).label).toBe(
			'Used up (counted only)'
		);
		expect(summaryStatus(summary({ configured: false }))).toEqual({ kind: 'info', label: 'Not counted' });
		expect(summaryStatus(null).label).toBe('Not counted');
	});

	it('gives the badge the credits left, and none when not counted', () => {
		expect(badgeText(summary())).toBe(`8,412${NB}credits left`);
		expect(badgeText(summary({ status: 'used_up', left: -2.4 }))).toBe('Credits used up');
		expect(badgeText(summary({ mode: 'off' }))).toBeNull();
		expect(badgeText(summary({ configured: false }))).toBeNull();
		expect(badgeText(null)).toBeNull();
	});

	it('fills the gauge by the share used, within 0-100', () => {
		expect(usedPct(summary())).toBeCloseTo(15.884, 3);
		expect(usedPct(summary({ used: 12_000 }))).toBe(100);
		expect(usedPct(summary({ total: 0 }))).toBe(0);
	});

	it('names the month and a piece of work', () => {
		expect(monthLabel('2026-12')).toBe('December 2026');
		expect(monthLabel('bad')).toBe('bad');
		expect(operationTitle({ title: 'Job: Shift handover', label: 'Scheduled job' })).toBe(
			'Job: Shift handover'
		);
		expect(operationTitle({ title: '  ', label: 'Question' })).toBe('Question');
		expect(operationCounts({ calls: 3, searches: 1 })).toBe('3 model calls · 1 search');
		expect(operationCounts({ calls: 1, searches: 0 })).toBe('1 model call');
	});

	it('lists what things cost per profile, never a model name', () => {
		const lines = rateLines({
			version: 1,
			search_per_unit: 0.1,
			levels: [
				{
					level: 'Medium',
					label: 'Medium',
					per_1k_input: 0.025,
					per_1k_output: 0.15,
					minimum: 0.02,
					typical_question: 1.08
				}
			]
		});
		expect(lines).toEqual([
			`Medium: 0.025 per 1,000 tokens read, 0.15 per 1,000 written; about 1.1${NB}credits a question`,
			`Document or shift-history search: 0.10${NB}credits each`
		]);
		expect(rateLines(null)).toEqual([]);
	});

	it('opens the Credits tab for an unknown tab', () => {
		expect(aiTab('preferences')).toBe('preferences');
		expect(aiTab('feedback')).toBe('feedback');
		expect(aiTab('money')).toBe('credits');
		expect(aiTab(null)).toBe('credits');
	});
});

describe('feedback and preferences', () => {
	const T = '2026-12-16T04:30:00Z';

	it('says what became of a thumbs-down note', () => {
		const base = { rating: 'down' as const, comment: 'Always kg/tHM.', review: null };
		expect(reviewNote({ rating: 'up', comment: '', review: null, review_pending: false })).toBeNull();
		expect(reviewNote({ ...base, review_pending: true })?.label).toBe('Checking');
		expect(reviewNote({ ...base, review_pending: false })?.label).toBe('Noted');
		const saved = reviewNote({
			...base,
			review_pending: false,
			review: {
				decision: 'preference',
				reason: '',
				preference_id: 4,
				preference_text: 'Give rates in kg/tHM.',
				at: T
			}
		});
		expect(saved).toMatchObject({ kind: 'ok', preference: { id: 4, text: 'Give rates in kg/tHM.' } });
		const specific = reviewNote({
			...base,
			review_pending: false,
			review: { decision: 'conversation', reason: 'About that chart.', at: T }
		});
		expect(specific?.text).toBe('Used in this conversation’s next answers.');
		const skipped = reviewNote({
			...base,
			review_pending: false,
			review: { decision: 'skipped', reason: 'Not checked: this month’s credits are used up.', at: T }
		});
		expect(skipped?.text).toContain('credits are used up');
	});

	it('says where a preference came from', () => {
		expect(preferenceSource(pref(1, { source_note: 'From your feedback on 16 Dec 2026' }))).toBe(
			'From your feedback on 16 Dec 2026'
		);
		expect(preferenceSource(pref(1))).toBe('Written by you');
		expect(preferenceSource(pref(1, { scope: 'plant', owner: null, created_by: 'sup' }))).toBe(
			'Plant-wide, written by sup'
		);
	});

	it('counts only the preferences in force against the limit', () => {
		const list: PreferenceList = {
			personal: [pref(1), pref(2, { active: false })],
			plant: [],
			max_personal: 2,
			max_plant: 30,
			text_chars: 300,
			can_edit_plant: false
		};
		expect(roomFor(list, 'personal')).toBe(true);
		expect(roomFor({ ...list, personal: [pref(1), pref(2)] }, 'personal')).toBe(false);
		expect(roomFor(list, 'plant')).toBe(true);
		expect(roomFor(null, 'personal')).toBe(false);
	});
});

class FakeAi implements AiApi {
	calls: string[] = [];
	list: PreferenceList = {
		personal: [pref(1)],
		plant: [],
		max_personal: 20,
		max_plant: 30,
		text_chars: 300,
		can_edit_plant: false
	};
	async summary() {
		return summary();
	}
	async credits() {
		this.calls.push('credits');
		return {
			summary: summary(),
			by_feature: [],
			by_day: [],
			by_person: [],
			entries: [],
			rates: null
		} as never;
	}
	async operations(mine: boolean, before?: number | null) {
		this.calls.push(`operations ${mine ? 'mine' : 'all'}${before ? ` before ${before}` : ''}`);
		return { operations: [], next_before: null };
	}
	async operation(key: string) {
		this.calls.push(`operation ${key}`);
		return { key } as never;
	}
	async setBudget(total: number) {
		this.calls.push(`budget ${total}`);
		return summary({ total });
	}
	async preferences() {
		this.calls.push('preferences');
		return structuredClone(this.list);
	}
	async addPreference(text: string) {
		if (text === 'refused') throw new Error('At most 20 preferences in force.');
		const p = pref(9, { text });
		this.list.personal.push(p);
		return p;
	}
	async changePreference(id: number, change: { text?: string; active?: boolean }) {
		this.calls.push(`change ${id} ${JSON.stringify(change)}`);
		return pref(id);
	}
	async deletePreference(id: number) {
		this.list.personal = this.list.personal.filter((p) => p.id !== id);
	}
	async makePlant(id: number) {
		this.calls.push(`plant ${id}`);
		return pref(id, { scope: 'plant' });
	}
	async feedback(everyone: boolean) {
		this.calls.push(`feedback ${everyone ? 'all' : 'mine'}`);
		return [];
	}
}

describe('the page state', () => {
	it('loads each tab once, on first view', async () => {
		const api = new FakeAi();
		const board = new AiControl(api);
		await board.show('credits');
		await board.show('credits');
		await board.show('feedback');
		expect(api.calls).toEqual(['credits', 'operations mine', 'feedback mine']);
		await board.setEveryone(true);
		await board.setFeedbackEveryone(true);
		expect(api.calls.slice(-2)).toEqual(['operations all', 'feedback all']);
	});

	it('reads the preferences again after a write and keeps a refused write’s message', async () => {
		const api = new FakeAi();
		const board = new AiControl(api);
		await board.show('preferences');
		expect(await board.addPreference('Rates in kg/tHM.', 'personal')).toBe(true);
		expect(board.preferences?.personal.map((p) => p.text)).toEqual(['Preference 1', 'Rates in kg/tHM.']);
		expect(await board.deletePreference(1)).toBe(true);
		expect(board.preferences?.personal.map((p) => p.id)).toEqual([9]);
		expect(await board.addPreference('refused', 'personal')).toBe(false);
		expect(board.writeError).toContain('At most 20');
		expect(board.busy).toBe(false);
	});

	it('opens one operation’s calls and closes it again', async () => {
		const api = new FakeAi();
		const board = new AiControl(api);
		await board.toggle('chat:c1:2');
		expect(board.detail).toEqual({ key: 'chat:c1:2' });
		await board.toggle('chat:c1:2');
		expect(board.openKey).toBeNull();
		expect(board.detail).toBeNull();
	});
});
