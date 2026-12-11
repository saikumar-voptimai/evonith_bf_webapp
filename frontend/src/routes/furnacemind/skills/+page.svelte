<script lang="ts">
	import { untrack } from 'svelte';
	/**
	 * FurnaceMind skills (12 Dec 2026): the quick buttons above the chat (at most 10, in their order) and the skill
	 * library the scheduled jobs run (at most 20, in folders). Each skill keeps its versions: an editor saves a draft,
	 * tries it in the chat, publishes it, and can bring an old version back. Files download and upload as Markdown
	 * with a header. Supervisors and administrators edit; everyone signed in reads.
	 * `?in=library` opens the library, `&skill=<id>` a skill.
	 *
	 * Layouts: the list beside the editor from 1100 px, one column below.
	 */
	import ArrowDown from '@lucide/svelte/icons/arrow-down';
	import ArrowUp from '@lucide/svelte/icons/arrow-up';
	import Archive from '@lucide/svelte/icons/archive';
	import BookOpen from '@lucide/svelte/icons/book-open';
	import Download from '@lucide/svelte/icons/download';
	import FileDown from '@lucide/svelte/icons/file-down';
	import History from '@lucide/svelte/icons/history';
	import Plus from '@lucide/svelte/icons/plus';
	import Upload from '@lucide/svelte/icons/upload';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import Button from '#lib/components/Button.svelte';
	import Dialog from '#lib/components/Dialog.svelte';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import ErrorState from '#lib/components/ErrorState.svelte';
	import Panel from '#lib/components/Panel.svelte';
	import Skeleton from '#lib/components/Skeleton.svelte';
	import StatusChip from '#lib/components/StatusChip.svelte';
	import Tabs from '#lib/components/Tabs.svelte';
	import SkillEditor from '#lib/fmskills/SkillEditor.svelte';
	import SkillHistory from '#lib/fmskills/SkillHistory.svelte';
	import { FmSkillsPage } from '#lib/fmskills/skills.svelte.ts';
	import {
		byFolder,
		canEdit,
		COLLECTIONS,
		isFull,
		limitText,
		moved,
		skillName,
		versionBadge,
		type Collection,
		type Skill,
		type SkillDoc
	} from '#lib/fmskills/skills.ts';
	import { session } from '#lib/session/session.svelte.ts';

	const board = new FmSkillsPage();
	$effect(() =>
		untrack(() => {
			const start: Collection = page.url.searchParams.get('in') === 'library' ? 'library' : 'quick';
			void board.start(start, page.url.searchParams.get('skill'));
		})
	);

	const editable = $derived(canEdit(session.user?.role));
	const list = $derived(board.list);
	const skill = $derived(board.selected);
	const tabs = $derived(
		COLLECTIONS.map((c) => ({ id: c.id, label: c.label, count: board.lists[c.id]?.skills.length }))
	);
	const quickIds = $derived(board.lists.quick?.skills.map((s) => s.id) ?? []);

	let fileInput = $state<HTMLInputElement>();
	let archiving = $state<Skill | null>(null);
	let copying = $state<Skill | null>(null);
	let copyFolder = $state('');
	let showArchived = $state(false);

	async function publish(doc: SkillDoc | null, note: string): Promise<void> {
		let target = board.selected;
		if (!target) return;
		if (doc) target = await board.saveDraft(target, doc, note);
		if (target) await board.publish(target, note);
	}

	async function upload(event: Event): Promise<void> {
		const input = event.currentTarget as HTMLInputElement;
		const file = input.files?.[0];
		input.value = '';
		if (file) await board.upload(file, null);
	}

	function startCopy(target: Skill): void {
		if (target.collection === 'library') void board.copy(target, 'quick', '');
		else {
			copyFolder = board.lists.library?.folders[0] ?? 'Plant checks';
			copying = target;
		}
	}

	async function confirmCopy(): Promise<void> {
		if (copying && (await board.copy(copying, 'library', copyFolder.trim()))) copying = null;
	}

	async function confirmArchive(): Promise<void> {
		if (archiving && (await board.archive(archiving))) archiving = null;
	}
</script>

{#snippet item(s: Skill, index: number)}
	{@const badge = versionBadge(s)}
	<li class="item">
		<button
			type="button"
			class={['skill', s.id === board.selectedId && 'on']}
			aria-current={s.id === board.selectedId ? 'true' : undefined}
			onclick={() => void board.select(s.id)}
		>
			<span class="t">{skillName(s, editable)}</span>
			<span class="s row">
				<StatusChip size="sm" kind={badge.kind} label={badge.text} />
				{#if s.used_by.length}<span>{s.used_by.length} job{s.used_by.length === 1 ? '' : 's'}</span>{/if}
			</span>
		</button>
		{#if editable && s.collection === 'quick'}
			<span class="order">
				<Button
					size="sm"
					variant="ghost"
					icon={ArrowUp}
					iconOnly
					label="Move {skillName(s)} up"
					disabled={board.saving || index === 0}
					onclick={() => void board.reorder(moved(quickIds, s.id, -1))}
				/>
				<Button
					size="sm"
					variant="ghost"
					icon={ArrowDown}
					iconOnly
					label="Move {skillName(s)} down"
					disabled={board.saving || index === quickIds.length - 1}
					onclick={() => void board.reorder(moved(quickIds, s.id, 1))}
				/>
			</span>
		{/if}
	</li>
{/snippet}

<Tabs
	label="Skill collections"
	{tabs}
	bind:value={() => board.collection, (v) => void board.show(v as Collection)}
>
	{#snippet panel(id)}
		<div class="page">
			<section class="list" aria-label={id === 'quick' ? 'Quick buttons' : 'Skill library'}>
				<Panel
					title={id === 'quick' ? 'Quick buttons' : 'Skill library'}
					icon={BookOpen}
					note={list
						? `${limitText(list)} · ${id === 'quick' ? 'shown above the chat in this order' : 'run by scheduled jobs'}`
						: undefined}
				>
					{#snippet actions()}
						{#if editable}
							<Button
								size="sm"
								variant="primary"
								icon={Plus}
								disabled={!board.options || isFull(list)}
								title={isFull(list) ? `At most ${list?.limit}: archive one first` : undefined}
								onclick={() => board.newSkill()}>New</Button
							>
							<Button
								size="sm"
								icon={Upload}
								disabled={board.saving}
								title="Upload a skill file (.md): a new skill, or the draft of the skill with its slug"
								onclick={() => fileInput?.click()}>Upload</Button
							>
						{/if}
					{/snippet}
					{#if board.loading && !list}
						<div class="pad"><Skeleton lines={5} label="Loading the skills" /></div>
					{:else if board.error && !list}
						<div class="pad">
							<ErrorState
								title="Skills not loaded"
								message={board.error}
								onretry={() => void board.load()}
								compact
							/>
						</div>
					{:else if list && !list.skills.length}
						<div class="pad">
							<EmptyState
								title="No skills"
								message={editable ? 'Create one, or upload a skill file.' : 'A supervisor adds skills.'}
								compact
							/>
						</div>
					{:else if list}
						{#if id === 'quick'}
							<ul class="skills">
								{#each list.skills as s, i (s.id)}{@render item(s, i)}{/each}
							</ul>
						{:else}
							{#each byFolder(list.skills) as group (group.folder)}
								<div class="folder">
									<div class="folder-head">
										<h3>{group.folder || 'No folder'}</h3>
										<Button
											size="sm"
											variant="ghost"
											icon={Download}
											iconOnly
											label="Download the folder {group.folder || 'No folder'} (.zip)"
											onclick={() => void board.downloadZip(group.folder || null)}
										/>
									</div>
									<ul class="skills">
										{#each group.skills as s, i (s.id)}{@render item(s, i)}{/each}
									</ul>
								</div>
							{/each}
						{/if}
						{#if list.archived.length}
							<div class="archived">
								<button
									type="button"
									class="fold"
									aria-expanded={showArchived}
									onclick={() => (showArchived = !showArchived)}
								>
									<Archive size={14} strokeWidth={2} aria-hidden="true" /> Archived ({list.archived.length})
								</button>
								{#if showArchived}
									<ul class="skills">
										{#each list.archived as s, i (s.id)}{@render item(s, i)}{/each}
									</ul>
								{/if}
							</div>
						{/if}
					{/if}
					<div class="files">
						<Button size="sm" variant="ghost" icon={FileDown} onclick={() => void board.downloadTemplate()}
							>Template (.md)</Button
						>
						<Button size="sm" variant="ghost" icon={Download} onclick={() => void board.downloadZip()}
							>All files (.zip)</Button
						>
					</div>
				</Panel>
			</section>

			<section class="detail" aria-label="Skill">
				{#if board.notice}<p class="notice" role="status">{board.notice}</p>{/if}
				{#if board.actionError}<p class="error" role="alert">{board.actionError}</p>{/if}
				{#if board.options && (skill || board.creating)}
					<Panel
						title={skill ? skillName(skill, editable) : 'New skill'}
						icon={BookOpen}
						note={skill?.published?.description || skill?.draft?.description || undefined}
					>
						{#key `${skill?.id ?? 'new'}:${skill?.revision ?? 0}`}
							<div class="pad">
								<SkillEditor
									{skill}
									collection={board.collection}
									options={board.options}
									folders={board.lists.library?.folders ?? []}
									{editable}
									busy={board.saving}
									oncreate={(doc, folder, note, pub) => void board.create(doc, folder, note, pub)}
									onsave={(doc, note) => skill && void board.saveDraft(skill, doc, note)}
									onpublish={(doc, note) => void publish(doc, note)}
									ondiscard={() => skill && void board.discard(skill)}
									ondownload={() => skill && void board.download(skill)}
									onarchive={() => (archiving = skill)}
									onunarchive={() => skill && void board.unarchive(skill)}
									onmove={(folder) => skill && void board.move(skill, folder)}
									oncopy={() => skill && startCopy(skill)}
								/>
							</div>
						{/key}
					</Panel>
					{#if skill}
						<Panel title="History" icon={History} level={3} note="Every version, newest first. Times in IST.">
							<div class="pad">
								<SkillHistory
									history={board.history}
									error={board.historyError}
									shown={board.shown}
									{editable}
									busy={board.saving}
									onopen={(n) => void board.openVersion(n)}
									onrestore={(n) => void board.restore(skill, n)}
									ondownload={(n) => void board.download(skill, n)}
									onretry={() => void board.loadHistory()}
								/>
							</div>
						</Panel>
					{/if}
				{:else}
					<Panel title="Skill" icon={BookOpen}>
						<EmptyState
							title="Choose a skill"
							message={id === 'quick'
								? 'Quick buttons run a plant check or a question with one click in the chat.'
								: 'Library skills are the steps of the scheduled jobs.'}
						/>
					</Panel>
				{/if}
				<p class="muted">
					Quick buttons appear in <a href={resolve('/furnacemind')}>FurnaceMind</a>; library skills run in
					<a href={resolve('/furnacemind/tasks')}>scheduled jobs</a>.
				</p>
			</section>
		</div>
	{/snippet}
</Tabs>

<input
	bind:this={fileInput}
	type="file"
	accept=".md,text/markdown,text/plain"
	class="sr-only"
	tabindex="-1"
	aria-hidden="true"
	onchange={(e) => void upload(e)}
/>

<Dialog
	open={!!archiving}
	variant="modal"
	size="sm"
	title="Archive this skill?"
	description="“{archiving ? skillName(archiving) : ''}” leaves the {archiving?.collection === 'quick'
		? 'chat'
		: 'library'} and frees its place. Its versions are kept; bring it back from Archived."
	onclose={() => (archiving = null)}
>
	{#if board.actionError}<p class="error" role="alert">{board.actionError}</p>{/if}
	{#snippet footer()}
		<Button variant="ghost" onclick={() => (archiving = null)}>Keep it</Button>
		<Button variant="danger" icon={Archive} disabled={board.saving} onclick={() => void confirmArchive()}
			>Archive</Button
		>
	{/snippet}
</Dialog>

<Dialog
	open={!!copying}
	variant="modal"
	size="sm"
	title="Copy to the skill library"
	description="The copy is a draft in the library; publish it there for scheduled jobs to use."
	onclose={() => (copying = null)}
>
	<label class="field">
		<span class="k">Folder</span>
		<input type="text" maxlength="40" bind:value={copyFolder} list="copy-folders" />
		<datalist id="copy-folders">
			{#each board.lists.library?.folders ?? board.options?.default_folders ?? [] as f (f)}<option value={f}
				></option>{/each}
		</datalist>
	</label>
	{#if board.actionError}<p class="error" role="alert">{board.actionError}</p>{/if}
	{#snippet footer()}
		<Button variant="ghost" onclick={() => (copying = null)}>Cancel</Button>
		<Button variant="primary" disabled={board.saving} onclick={() => void confirmCopy()}>Copy</Button>
	{/snippet}
</Dialog>

<style>
	.page {
		display: grid;
		gap: var(--vo-gutter);
		grid-template-columns: minmax(0, 1fr);
		align-items: start;
	}
	@media (min-width: 1100px) {
		.page {
			grid-template-columns: minmax(18rem, 24rem) minmax(0, 1fr);
		}
		.list {
			position: sticky;
			top: var(--vo-space-3);
		}
	}
	.detail {
		display: grid;
		gap: var(--vo-gutter);
		min-width: 0;
	}
	.pad {
		padding: var(--vo-space-3);
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.item {
		display: flex;
		align-items: center;
		border-bottom: 1px solid var(--vo-border);
	}
	.skill {
		display: grid;
		gap: 2px;
		flex: 1;
		min-width: 0;
		padding: 10px var(--vo-space-3);
		border: 0;
		background: none;
		text-align: left;
		color: var(--vo-text);
	}
	.skill:hover {
		background: var(--vo-bg);
	}
	.skill.on {
		background: var(--vo-cream);
		box-shadow: inset 3px 0 0 var(--vo-accent);
	}
	.order {
		display: flex;
		padding-right: var(--vo-space-1);
	}
	.t {
		font-size: var(--vo-fs-body);
		font-weight: 600;
		overflow-wrap: anywhere;
	}
	.s,
	.muted {
		margin: 0;
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	.row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--vo-space-2);
	}
	.folder-head {
		display: flex;
		align-items: center;
		justify-content: space-between;
		padding: var(--vo-space-2) var(--vo-space-3) 0;
	}
	h3 {
		margin: 0;
		font-size: var(--vo-fs-eyebrow);
		font-weight: 600;
		letter-spacing: var(--vo-tracking-eyebrow);
		text-transform: uppercase;
		color: var(--vo-text-muted);
	}
	.archived {
		padding: var(--vo-space-2) 0 0;
	}
	.fold {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		min-height: 32px;
		padding: 0 var(--vo-space-3);
		border: 0;
		background: none;
		font-size: var(--vo-fs-label);
		font-weight: 600;
		color: var(--vo-text-muted);
	}
	.files {
		display: flex;
		flex-wrap: wrap;
		gap: var(--vo-space-1);
		padding: var(--vo-space-2) var(--vo-space-2) var(--vo-space-3);
	}
	.notice,
	.error {
		margin: 0;
		padding: var(--vo-space-2) var(--vo-space-3);
		border-radius: var(--vo-radius-control);
		font-size: var(--vo-fs-body);
	}
	.notice {
		background: var(--vo-ok-bg);
		color: var(--vo-text);
	}
	.error {
		background: var(--vo-critical-bg);
		color: var(--vo-critical);
	}
	.field {
		display: grid;
		gap: 4px;
	}
	.k {
		font-size: var(--vo-fs-label);
		font-weight: 600;
		color: var(--vo-text-muted);
	}
	.field input {
		min-height: var(--vo-target);
		padding: 0 8px;
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-control);
		font: inherit;
		font-size: var(--vo-fs-body);
	}
</style>
