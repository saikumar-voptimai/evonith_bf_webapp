/**
 * State of the Skills page (12 Dec 2026): both collections (quick buttons, skill library), the editor's options,
 * the selected skill and its history, and every write (create, draft, publish, discard, restore, archive, move,
 * order, copy, upload) with its error. A write answers the skill as it now is, which replaces it in its list; a 409
 * (someone changed it first) reloads the list, so the editor opens on what is stored.
 */
import { ApiError, api, type Schemas } from '../api/client.ts';
import { describeError } from '../api/describe.ts';
import { saveText } from '../furnacemind/furnacemind.ts';
import type {
	Collection,
	Skill,
	SkillDoc,
	SkillHistory,
	SkillList,
	SkillOptions,
	SkillVersion
} from './skills.ts';

type SkillCreate = Schemas['SkillCreate'];

export interface SkillsApi {
	options(): Promise<SkillOptions>;
	list(collection: Collection): Promise<SkillList>;
	history(id: string): Promise<SkillHistory>;
	version(id: string, n: number): Promise<SkillVersion>;
	create(body: SkillCreate): Promise<Skill>;
	saveDraft(id: string, doc: SkillDoc, baseRevision: number, note: string): Promise<Skill>;
	discard(id: string, baseRevision: number): Promise<Skill>;
	publish(id: string, baseRevision: number, note: string): Promise<Skill>;
	restore(id: string, n: number, baseRevision: number): Promise<Skill>;
	archive(id: string, baseRevision: number): Promise<Skill>;
	unarchive(id: string, baseRevision: number): Promise<Skill>;
	move(id: string, folder: string, baseRevision: number): Promise<Skill>;
	reorder(ids: string[]): Promise<SkillList>;
	copy(id: string, collection: Collection, folder: string): Promise<Skill>;
	upload(text: string, collection: Collection, folder: string | null): Promise<Skill>;
	file(id: string, version: number | null): Promise<string>;
	template(): Promise<string>;
	zip(collection: Collection, folder: string | null): Promise<Blob>;
}

const path = (id: string) => ({ params: { path: { skill_id: id } } });

export const skillsApi: SkillsApi = {
	async options() {
		return (await api.GET('/api/fm/skill-files/options')).data!;
	},
	async list(collection) {
		return (await api.GET('/api/fm/skill-files', { params: { query: { collection } } })).data! as SkillList;
	},
	async history(id) {
		return (await api.GET('/api/fm/skill-files/{skill_id}/history', path(id))).data! as SkillHistory;
	},
	async version(id, n) {
		const params = { path: { skill_id: id, number: n } };
		return (await api.GET('/api/fm/skill-files/{skill_id}/versions/{number}', { params })).data!;
	},
	async create(body) {
		return (await api.POST('/api/fm/skill-files', { body })).data! as Skill;
	},
	async saveDraft(id, doc, baseRevision, note) {
		const body = { doc, base_revision: baseRevision, change_note: note };
		return (await api.PUT('/api/fm/skill-files/{skill_id}/draft', { ...path(id), body })).data! as Skill;
	},
	async discard(id, baseRevision) {
		const params = { path: { skill_id: id }, query: { base_revision: baseRevision } };
		return (await api.DELETE('/api/fm/skill-files/{skill_id}/draft', { params })).data! as Skill;
	},
	async publish(id, baseRevision, note) {
		const body = { base_revision: baseRevision, change_note: note };
		return (await api.POST('/api/fm/skill-files/{skill_id}/publish', { ...path(id), body })).data! as Skill;
	},
	async restore(id, n, baseRevision) {
		const params = { path: { skill_id: id, number: n } };
		const body = { base_revision: baseRevision, change_note: '' };
		return (await api.POST('/api/fm/skill-files/{skill_id}/restore/{number}', { params, body }))
			.data! as Skill;
	},
	async archive(id, baseRevision) {
		const body = { base_revision: baseRevision, change_note: '' };
		return (await api.POST('/api/fm/skill-files/{skill_id}/archive', { ...path(id), body })).data! as Skill;
	},
	async unarchive(id, baseRevision) {
		const body = { base_revision: baseRevision, change_note: '' };
		return (await api.POST('/api/fm/skill-files/{skill_id}/unarchive', { ...path(id), body })).data! as Skill;
	},
	async move(id, folder, baseRevision) {
		const body = { folder, base_revision: baseRevision };
		return (await api.PATCH('/api/fm/skill-files/{skill_id}', { ...path(id), body })).data! as Skill;
	},
	async reorder(ids) {
		return (await api.PUT('/api/fm/skill-files/order', { body: { ids } })).data! as SkillList;
	},
	async copy(id, collection, folder) {
		const body = { collection, folder };
		return (await api.POST('/api/fm/skill-files/{skill_id}/copy', { ...path(id), body })).data! as Skill;
	},
	async upload(text, collection, folder) {
		return (await api.POST('/api/fm/skill-files/import', { body: { text, collection, folder } }))
			.data! as Skill;
	},
	async file(id, version) {
		const { data } = await api.GET('/api/fm/skill-files/{skill_id}/export', {
			params: { path: { skill_id: id }, query: version ? { version } : {} },
			parseAs: 'text'
		});
		return data as unknown as string;
	},
	async template() {
		const { data } = await api.GET('/api/fm/skill-files/template', { parseAs: 'text' });
		return data as unknown as string;
	},
	async zip(collection, folder) {
		const query = folder ? { collection, folder } : { collection };
		const { data } = await api.GET('/api/fm/skill-files/export.zip', { params: { query }, parseAs: 'blob' });
		return data as unknown as Blob;
	}
};

/** Save a blob as a file in the browser. */
function saveBlob(blob: Blob, filename: string): void {
	const url = URL.createObjectURL(blob);
	const a = document.createElement('a');
	a.href = url;
	a.download = filename;
	a.click();
	URL.revokeObjectURL(url);
}

const MARKDOWN = 'text/markdown;charset=utf-8';

export class FmSkillsPage {
	collection = $state<Collection>('quick');
	lists = $state<Record<Collection, SkillList | null>>({ quick: null, library: null });
	options = $state<SkillOptions | null>(null);
	loading = $state(false);
	error = $state<string | null>(null);
	/** The selected skill's id; null with `creating` for the form of a new skill. */
	selectedId = $state<string | null>(null);
	creating = $state(false);
	history = $state<SkillHistory | null>(null);
	historyError = $state<string | null>(null);
	/** A version opened in the history (its text and the diff against the published one). */
	shown = $state<SkillVersion | null>(null);
	saving = $state(false);
	actionError = $state<string | null>(null);
	/** One line on what the last write did. */
	notice = $state<string | null>(null);

	#client: SkillsApi;

	constructor(client: SkillsApi = skillsApi) {
		this.#client = client;
	}

	get list(): SkillList | null {
		return this.lists[this.collection];
	}

	get selected(): Skill | null {
		const list = this.list;
		if (!list || !this.selectedId) return null;
		return [...list.skills, ...list.archived].find((s) => s.id === this.selectedId) ?? null;
	}

	/** Load the options and `collection`, and open `skillId` (else the collection's first skill). */
	async start(collection: Collection = 'quick', skillId: string | null = null): Promise<void> {
		this.collection = collection;
		void this.#client
			.options()
			.then((options) => (this.options = options))
			.catch((error) => (this.error = describeError(error).message));
		await this.load(collection);
		const list = this.lists[collection];
		const first =
			skillId && list?.skills.some((s) => s.id === skillId) ? skillId : (list?.skills[0]?.id ?? null);
		if (first) await this.select(first);
	}

	async load(collection: Collection = this.collection): Promise<void> {
		this.loading = true;
		try {
			this.lists = { ...this.lists, [collection]: await this.#client.list(collection) };
			this.error = null;
		} catch (error) {
			this.error = describeError(error).message;
		} finally {
			this.loading = false;
		}
	}

	async show(collection: Collection): Promise<void> {
		if (collection === this.collection && this.lists[collection]) return;
		this.collection = collection;
		this.creating = false;
		this.selectedId = null;
		this.history = null;
		this.shown = null;
		this.actionError = null;
		this.notice = null;
		if (!this.lists[collection]) await this.load(collection);
		const first = this.lists[collection]?.skills[0];
		if (first) await this.select(first.id);
	}

	async select(id: string | null): Promise<void> {
		this.selectedId = id;
		this.creating = false;
		this.shown = null;
		this.actionError = null;
		this.history = null;
		if (id) await this.loadHistory();
	}

	newSkill(): void {
		this.selectedId = null;
		this.creating = true;
		this.history = null;
		this.shown = null;
		this.actionError = null;
		this.notice = null;
	}

	async loadHistory(): Promise<void> {
		const id = this.selectedId;
		if (!id) return;
		try {
			const history = await this.#client.history(id);
			if (this.selectedId === id) {
				this.history = history;
				this.historyError = null;
			}
		} catch (error) {
			if (this.selectedId === id) this.historyError = describeError(error).message;
		}
	}

	async openVersion(n: number): Promise<void> {
		const id = this.selectedId;
		if (!id) return;
		try {
			const version = await this.#client.version(id, n);
			if (this.selectedId === id) this.shown = version;
		} catch (error) {
			this.historyError = describeError(error).message;
		}
	}

	/** The skill as a write answered it, in its list (moved to the archived ones, or back). */
	#put(skill: Skill): void {
		const list = this.lists[skill.collection];
		if (!list) return;
		const live = list.skills.filter((s) => s.id !== skill.id);
		const archived = list.archived.filter((s) => s.id !== skill.id);
		if (skill.archived_at) archived.unshift(skill);
		else {
			const at = list.skills.findIndex((s) => s.id === skill.id);
			live.splice(at < 0 ? live.length : at, 0, skill);
		}
		this.lists = { ...this.lists, [skill.collection]: { ...list, skills: live, archived } };
	}

	/** Run a write; on success put the skill in its list, reload its history and say `done`. */
	async #write(run: () => Promise<Skill>, done: string): Promise<Skill | null> {
		this.saving = true;
		this.actionError = null;
		this.notice = null;
		try {
			const skill = await run();
			this.#put(skill);
			if (skill.collection !== this.collection) await this.load(skill.collection);
			if (skill.collection === this.collection) {
				this.selectedId = skill.id;
				this.creating = false;
				await this.loadHistory();
			}
			this.notice = done;
			return skill;
		} catch (error) {
			this.actionError = describeError(error).message;
			if (error instanceof ApiError && error.status === 409) await this.load();
			return null;
		} finally {
			this.saving = false;
		}
	}

	async create(doc: SkillDoc, folder: string, note: string, publish: boolean): Promise<Skill | null> {
		const collection = this.collection;
		const body: SkillCreate = { collection, folder, doc, change_note: note, publish };
		const created = await this.#write(
			() => this.#client.create(body),
			publish ? 'Created and published.' : 'Created as a draft.'
		);
		if (created && collection === 'library') await this.load('library'); // folders
		return created;
	}

	saveDraft(skill: Skill, doc: SkillDoc, note: string): Promise<Skill | null> {
		return this.#write(() => this.#client.saveDraft(skill.id, doc, skill.revision, note), 'Draft saved.');
	}

	publish(skill: Skill, note: string): Promise<Skill | null> {
		return this.#write(() => this.#client.publish(skill.id, skill.revision, note), 'Published.');
	}

	discard(skill: Skill): Promise<Skill | null> {
		return this.#write(() => this.#client.discard(skill.id, skill.revision), 'Draft discarded.');
	}

	restore(skill: Skill, n: number): Promise<Skill | null> {
		return this.#write(
			() => this.#client.restore(skill.id, n, skill.revision),
			`Version ${n} is the draft now: check it and publish.`
		);
	}

	archive(skill: Skill): Promise<Skill | null> {
		return this.#write(() => this.#client.archive(skill.id, skill.revision), 'Archived.');
	}

	unarchive(skill: Skill): Promise<Skill | null> {
		return this.#write(() => this.#client.unarchive(skill.id, skill.revision), 'Back in the collection.');
	}

	async move(skill: Skill, folder: string): Promise<Skill | null> {
		const moved = await this.#write(() => this.#client.move(skill.id, folder, skill.revision), 'Moved.');
		if (moved) await this.load('library'); // the folders and the order by folder
		return moved;
	}

	copy(skill: Skill, collection: Collection, folder: string): Promise<Skill | null> {
		const where = collection === 'quick' ? 'the quick buttons' : 'the library';
		return this.#write(
			() => this.#client.copy(skill.id, collection, folder),
			`Copied to ${where} as a draft: open it there to publish.`
		);
	}

	async reorder(ids: string[]): Promise<void> {
		this.saving = true;
		this.actionError = null;
		try {
			this.lists = { ...this.lists, quick: await this.#client.reorder(ids) };
		} catch (error) {
			this.actionError = describeError(error).message;
		} finally {
			this.saving = false;
		}
	}

	async upload(file: File, folder: string | null): Promise<Skill | null> {
		const text = await file.text();
		if (this.options && text.length > this.options.file_chars) {
			this.actionError = `${file.name} is larger than ${Math.round(this.options.file_chars / 1000)} kB.`;
			return null;
		}
		const skill = await this.#write(
			() => this.#client.upload(text, this.collection, folder),
			`${file.name} uploaded as a draft: check it and publish.`
		);
		if (skill) await this.load(skill.collection);
		return skill;
	}

	async download(skill: Skill, version: number | null = null): Promise<void> {
		try {
			const text = await this.#client.file(skill.id, version);
			const status = version === null ? '' : `-v${version}`;
			saveText(text, `${skill.slug}${status}.md`, MARKDOWN);
		} catch (error) {
			this.actionError = describeError(error).message;
		}
	}

	async downloadTemplate(): Promise<void> {
		try {
			saveText(await this.#client.template(), 'furnacemind-skill-template.md', MARKDOWN);
		} catch (error) {
			this.actionError = describeError(error).message;
		}
	}

	async downloadZip(folder: string | null = null): Promise<void> {
		try {
			const blob = await this.#client.zip(this.collection, folder);
			const part = folder ? `-${folder.replace(/[^A-Za-z0-9]+/g, '-')}` : '';
			saveBlob(blob, `furnacemind-${this.collection}${part}.zip`);
		} catch (error) {
			this.actionError = describeError(error).message;
		}
	}
}
