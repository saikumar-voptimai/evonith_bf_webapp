/**
 * AI control page (`/ai-control`, user decisions 16 Dec 2026): the month's AI credits, the preferences every AI answer
 * follows, and the ratings of FurnaceMind's answers. Pure helpers; the page state is `aicontrol.svelte.ts`.
 *
 * Credits are counted per piece of AI work (a question, a job's run, a report narrative, a commentary, a feedback
 * check): the model calls at the reasoning profile's rate and each document or shift-history search. No money and no
 * model name is ever shown. A preference is personal (its owner's) or plant-wide (everyone's and the shift reports');
 * a thumbs-down note the AI check finds general becomes a preference of its author.
 */
import type { Schemas } from '../api/client.ts';
import type { StatusKind } from '../components/status.ts';
import { formatNumber, formatQuantity, isNumber, NO_VALUE } from '../format/number.ts';
import { istDateTime } from '../time/format.ts';

export type CreditsSummary = Schemas['CreditsSummary'];
export type CreditsView = Schemas['CreditsView'];
export type FeatureUse = Schemas['FeatureUse'];
export type PersonUse = Schemas['PersonUse'];
export type BudgetEntry = Schemas['BudgetEntry'];
export type RatesView = Schemas['RatesView'];
export type LevelRate = Schemas['LevelRate'];
export type OperationPage = Schemas['OperationPage'];
export type OperationView = Schemas['OperationView'];
export type OperationDetail = Schemas['OperationDetail'];
export type PreferenceList = Schemas['PreferenceList'];
export type PreferenceView = Schemas['PreferenceView'];
export type FeedbackItem = Schemas['FeedbackItem'];
export type FeedbackReview = Schemas['FeedbackReview'];
export type FmFeedback = Schemas['FmFeedback'];

export const AI_TABS = [
	{ id: 'credits', label: 'Credits' },
	{ id: 'preferences', label: 'Preferences' },
	{ id: 'feedback', label: 'Feedback' }
] as const;
export type AiTab = (typeof AI_TABS)[number]['id'];

/** The tab of a `?tab=` value; anything else is the Credits tab. */
export function aiTab(value: string | null | undefined): AiTab {
	return AI_TABS.some((t) => t.id === value) ? (value as AiTab) : 'credits';
}

/** `1.18 credits`, `8,412 credits`, `1 credit`: two decimals below 100, none from 100; `—` when not counted. */
export function creditsText(value: number | null | undefined, digits?: number): string {
	if (!isNumber(value)) return NO_VALUE;
	const d = digits ?? (Math.abs(value) >= 100 ? 0 : 2);
	return formatQuantity(value, d, formatNumber(value, d) === '1' ? 'credit' : 'credits');
}

/** How the month stands, with a word beside the colour. */
export function summaryStatus(summary: CreditsSummary | null | undefined): {
	kind: StatusKind;
	label: string;
} {
	if (!summary || !summary.configured) return { kind: 'info', label: 'Not counted' };
	const shadow = summary.mode === 'shadow' ? ' (counted only)' : '';
	if (summary.status === 'used_up') return { kind: 'critical', label: `Used up${shadow}` };
	if (summary.status === 'warning') return { kind: 'warning', label: `Running low${shadow}` };
	return { kind: 'ok', label: `In hand${shadow}` };
}

/** The top bar's badge: `8,412 credits left`, `Credits used up`; null when credits are not counted. */
export function badgeText(summary: CreditsSummary | null | undefined): string | null {
	if (!summary || !summary.configured || summary.mode === 'off') return null;
	if (summary.status === 'used_up') return 'Credits used up';
	return `${creditsText(Math.max(summary.left, 0), 0)} left`;
}

/** `December 2026` from `2026-12`. */
export function monthLabel(month: string | null | undefined): string {
	const m = /^(\d{4})-(\d{2})$/.exec(month ?? '');
	if (!m) return month ?? NO_VALUE;
	const names = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September',
		'October', 'November', 'December']; // prettier-ignore
	return `${names[Number(m[2]) - 1]} ${m[1]}`;
}

/** `Resets 1 Jan 00:00 IST`. */
export function resetText(summary: CreditsSummary | null | undefined): string | null {
	return summary?.resets_at ? `Resets ${istDateTime(new Date(summary.resets_at))} IST` : null;
}

/** A row of recent use: the operation's title, else its kind. */
export function operationTitle(op: Pick<OperationView, 'title' | 'label'>): string {
	return op.title?.trim() || op.label;
}

/** `3 model calls · 1 search`. */
export function operationCounts(op: Pick<OperationView, 'calls' | 'searches'>): string {
	const parts = [`${op.calls} model ${op.calls === 1 ? 'call' : 'calls'}`];
	if (op.searches) parts.push(`${op.searches} ${op.searches === 1 ? 'search' : 'searches'}`);
	return parts.join(' · ');
}

/** What a typical question costs at each profile: `Medium: about 1.1 credits a question`. */
export function rateLines(rates: RatesView | null | undefined): string[] {
	if (!rates) return [];
	const lines = rates.levels.map((r) => {
		const per = `${formatNumber(r.per_1k_input, 3)} per 1,000 tokens read, ${formatNumber(r.per_1k_output, 2)} per 1,000 written`;
		const typical = isNumber(r.typical_question)
			? `; about ${creditsText(r.typical_question, 1)} a question`
			: '';
		return `${r.label}: ${per}${typical}`;
	});
	lines.push(`Document or shift-history search: ${creditsText(rates.search_per_unit)} each`);
	return lines;
}

/** Share of the month used, 0–100, for the gauge. */
export function usedPct(summary: CreditsSummary | null | undefined): number {
	if (!summary || !summary.configured || summary.total <= 0) return 0;
	return Math.min(100, Math.max(0, (summary.used / summary.total) * 100));
}

// ---------------------------------------------------------------------------------------------------- feedback

export interface ReviewNote {
	kind: StatusKind;
	label: string;
	text: string;
	/** The preference the note became (Edit / Undo). */
	preference?: { id: number; text: string };
}

/** What became of a rating: the AI check's decision on a thumbs-down note, in words; null for a thumbs-up. */
export function reviewNote(
	feedback: Pick<FmFeedback, 'rating' | 'comment' | 'review' | 'review_pending'> | null | undefined
): ReviewNote | null {
	if (!feedback || feedback.rating !== 'down') return null;
	const used = 'Used in this conversation’s next answers.';
	const review = feedback.review;
	if (!review) {
		if (feedback.review_pending)
			return {
				kind: 'info',
				label: 'Checking',
				text: `${used} FurnaceMind is checking whether it applies to all your answers.`
			};
		return { kind: 'info', label: 'Noted', text: used };
	}
	if (review.decision === 'preference' && review.preference_id && review.preference_text)
		return {
			kind: 'ok',
			label: 'Preference',
			text: 'Saved as your preference:',
			preference: { id: review.preference_id, text: review.preference_text }
		};
	if (review.decision === 'conversation') return { kind: 'info', label: 'Noted', text: used };
	return { kind: 'info', label: 'Noted', text: [used, review.reason].filter(Boolean).join(' ') };
}

/** `From your feedback on 16 Dec 2026, …` / `Written by sup`. */
export function preferenceSource(p: PreferenceView): string {
	if (p.source_note) return p.source_note;
	return p.scope === 'plant' ? `Plant-wide, written by ${p.created_by}` : 'Written by you';
}

/** Whether the person may add another active preference of `scope`. */
export function roomFor(list: PreferenceList | null | undefined, scope: 'personal' | 'plant'): boolean {
	if (!list) return false;
	const items = scope === 'plant' ? list.plant : list.personal;
	const limit = (scope === 'plant' ? list.max_plant : list.max_personal) ?? 20;
	return items.filter((p) => p.active).length < limit;
}
