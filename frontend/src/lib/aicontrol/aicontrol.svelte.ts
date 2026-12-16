/**
 * State of the AI control page (`/ai-control`): the month's credits (summary, use by kind, by day and, for
 * administrators, by person; the journal), the recent AI work (the user's own; administrators everyone's) with one
 * operation's calls, the preferences (yours and the plant's) and the ratings. Each tab loads on first view; writes
 * read the list again. `credits` also feeds the top bar's badge (`creditsBadge`).
 */
import { api } from '../api/client.ts';
import { describeError } from '../api/describe.ts';
import type {
	CreditsSummary,
	CreditsView,
	FeedbackItem,
	OperationDetail,
	OperationView,
	PreferenceList,
	PreferenceView
} from './aicontrol.ts';

export interface AiApi {
	summary(): Promise<CreditsSummary>;
	credits(): Promise<CreditsView>;
	operations(
		mine: boolean,
		before?: number | null
	): Promise<{ operations: OperationView[]; next_before?: number | null }>;
	operation(key: string): Promise<OperationDetail>;
	setBudget(total: number, note: string): Promise<CreditsSummary>;
	preferences(): Promise<PreferenceList>;
	addPreference(text: string, scope: 'personal' | 'plant'): Promise<PreferenceView>;
	changePreference(id: number, change: { text?: string; active?: boolean }): Promise<PreferenceView>;
	deletePreference(id: number): Promise<void>;
	makePlant(id: number): Promise<PreferenceView>;
	feedback(everyone: boolean): Promise<FeedbackItem[]>;
}

export const aiApi: AiApi = {
	async summary() {
		return (await api.GET('/api/credits/summary')).data!;
	},
	async credits() {
		return (await api.GET('/api/credits')).data!;
	},
	async operations(mine, before) {
		const query: { mine: boolean; limit: number; before?: number } = { mine, limit: 50 };
		if (before) query.before = before;
		return (await api.GET('/api/credits/operations', { params: { query } })).data!;
	},
	async operation(key) {
		return (await api.GET('/api/credits/operations/{key}', { params: { path: { key } } })).data!;
	},
	async setBudget(total, note) {
		return (await api.PUT('/api/credits/budget', { body: { total, note } })).data!;
	},
	async preferences() {
		return (await api.GET('/api/fm/preferences')).data!;
	},
	async addPreference(text, scope) {
		return (await api.POST('/api/fm/preferences', { body: { text, scope } })).data!;
	},
	async changePreference(id, change) {
		return (
			await api.PATCH('/api/fm/preferences/{pref_id}', { params: { path: { pref_id: id } }, body: change })
		).data!;
	},
	async deletePreference(id) {
		await api.DELETE('/api/fm/preferences/{pref_id}', { params: { path: { pref_id: id } } });
	},
	async makePlant(id) {
		return (await api.POST('/api/fm/preferences/{pref_id}/plant', { params: { path: { pref_id: id } } }))
			.data!;
	},
	async feedback(everyone) {
		return (await api.GET('/api/fm/feedback', { params: { query: { everyone, limit: 100 } } })).data!;
	}
};

interface Load {
	loading: boolean;
	error: string | null;
}

const idle = (): Load => ({ loading: false, error: null });

export class AiControl {
	credits = $state<CreditsView | null>(null);
	creditsState = $state<Load>(idle());
	operations = $state<OperationView[]>([]);
	nextBefore = $state<number | null>(null);
	operationsState = $state<Load>(idle());
	/** Everyone's work (administrators); else the user's own. */
	everyone = $state(false);
	/** The operation opened in the recent-use list, by key. */
	openKey = $state<string | null>(null);
	detail = $state<OperationDetail | null>(null);
	detailState = $state<Load>(idle());
	preferences = $state<PreferenceList | null>(null);
	preferencesState = $state<Load>(idle());
	feedback = $state<FeedbackItem[]>([]);
	feedbackState = $state<Load>(idle());
	feedbackEveryone = $state(false);
	/** The error of the last write, shown beside the form that made it. */
	writeError = $state<string | null>(null);
	busy = $state(false);

	#client: AiApi;
	// eslint-disable-next-line svelte/prefer-svelte-reactivity -- which tabs were loaded, never shown
	#loaded = new Set<string>();

	constructor(client: AiApi = aiApi) {
		this.#client = client;
	}

	/** Load a tab the first time it is shown. */
	async show(tab: 'credits' | 'preferences' | 'feedback'): Promise<void> {
		if (this.#loaded.has(tab)) return;
		this.#loaded.add(tab);
		if (tab === 'credits') await Promise.all([this.loadCredits(), this.loadOperations()]);
		else if (tab === 'preferences') await this.loadPreferences();
		else await this.loadFeedback();
	}

	async loadCredits(): Promise<void> {
		this.creditsState = { loading: true, error: null };
		try {
			this.credits = await this.#client.credits();
			this.creditsState = idle();
		} catch (error) {
			this.creditsState = { loading: false, error: describeError(error).message };
		}
	}

	async loadOperations(more = false): Promise<void> {
		this.operationsState = { loading: true, error: null };
		try {
			const page = await this.#client.operations(!this.everyone, more ? this.nextBefore : null);
			this.operations = more ? [...this.operations, ...page.operations] : page.operations;
			this.nextBefore = page.next_before ?? null;
			this.operationsState = idle();
		} catch (error) {
			this.operationsState = { loading: false, error: describeError(error).message };
		}
	}

	async setEveryone(value: boolean): Promise<void> {
		this.everyone = value;
		this.openKey = null;
		this.detail = null;
		await this.loadOperations();
	}

	/** Open or close one operation's calls. */
	async toggle(key: string): Promise<void> {
		if (this.openKey === key) {
			this.openKey = null;
			this.detail = null;
			return;
		}
		this.openKey = key;
		this.detail = null;
		this.detailState = { loading: true, error: null };
		try {
			const detail = await this.#client.operation(key);
			if (this.openKey !== key) return;
			this.detail = detail;
			this.detailState = idle();
		} catch (error) {
			if (this.openKey === key) this.detailState = { loading: false, error: describeError(error).message };
		}
	}

	/** Set this month's credits (administrators). */
	async setBudget(total: number, note: string): Promise<boolean> {
		return this.#write(async () => {
			await this.#client.setBudget(total, note);
			await this.loadCredits();
		});
	}

	async loadPreferences(): Promise<void> {
		this.preferencesState = { loading: true, error: null };
		try {
			this.preferences = await this.#client.preferences();
			this.preferencesState = idle();
		} catch (error) {
			this.preferencesState = { loading: false, error: describeError(error).message };
		}
	}

	addPreference(text: string, scope: 'personal' | 'plant'): Promise<boolean> {
		return this.#write(async () => {
			await this.#client.addPreference(text, scope);
			await this.loadPreferences();
		});
	}

	changePreference(id: number, change: { text?: string; active?: boolean }): Promise<boolean> {
		return this.#write(async () => {
			await this.#client.changePreference(id, change);
			await this.loadPreferences();
		});
	}

	deletePreference(id: number): Promise<boolean> {
		return this.#write(async () => {
			await this.#client.deletePreference(id);
			await this.loadPreferences();
		});
	}

	makePlant(id: number): Promise<boolean> {
		return this.#write(async () => {
			await this.#client.makePlant(id);
			await this.loadPreferences();
		});
	}

	async loadFeedback(): Promise<void> {
		this.feedbackState = { loading: true, error: null };
		try {
			this.feedback = await this.#client.feedback(this.feedbackEveryone);
			this.feedbackState = idle();
		} catch (error) {
			this.feedbackState = { loading: false, error: describeError(error).message };
		}
	}

	async setFeedbackEveryone(value: boolean): Promise<void> {
		this.feedbackEveryone = value;
		await this.loadFeedback();
	}

	async #write(fn: () => Promise<void>): Promise<boolean> {
		this.busy = true;
		this.writeError = null;
		try {
			await fn();
			return true;
		} catch (error) {
			this.writeError = describeError(error).message;
			return false;
		} finally {
			this.busy = false;
		}
	}
}

/** The top bar's badge: the month's summary, read at start and every 2 minutes (shared by every page). */
export const BADGE_REFRESH_MS = 120_000;

class CreditsBadgeState {
	summary = $state<CreditsSummary | null>(null);
	#timer: ReturnType<typeof setInterval> | null = null;
	#users = 0;

	async refresh(client: Pick<AiApi, 'summary'> = aiApi): Promise<void> {
		try {
			this.summary = await client.summary();
		} catch {
			this.summary = null; // the badge is left out
		}
	}

	/** Start following (the shell, while mounted); returns the release. */
	start(): () => void {
		this.#users += 1;
		if (this.#users === 1) {
			void this.refresh();
			this.#timer = setInterval(() => void this.refresh(), BADGE_REFRESH_MS);
		}
		return () => {
			this.#users -= 1;
			if (this.#users === 0 && this.#timer !== null) {
				clearInterval(this.#timer);
				this.#timer = null;
			}
		};
	}
}

export const creditsBadge = new CreditsBadgeState();
