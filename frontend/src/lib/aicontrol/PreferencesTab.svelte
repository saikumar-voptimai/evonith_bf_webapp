<!--
@component
Preferences tab of the AI control page: how you, and the whole plant, want the AI answers. Every chat answer, quick
skill and scheduled job follows the plant's and its person's preferences in force; an optimiser commentary the plant's
and the requester's; a shift report's narrative the plant's. Add, edit, turn off and delete your own; supervisors and
administrators also write the plant's and make a personal one plant-wide.
-->
<script lang="ts">
	import Building2 from '@lucide/svelte/icons/building-2';
	import Pencil from '@lucide/svelte/icons/pencil';
	import Trash2 from '@lucide/svelte/icons/trash-2';
	import User from '@lucide/svelte/icons/user';
	import Button from '#lib/components/Button.svelte';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import ErrorState from '#lib/components/ErrorState.svelte';
	import Panel from '#lib/components/Panel.svelte';
	import Skeleton from '#lib/components/Skeleton.svelte';
	import StatusChip from '#lib/components/StatusChip.svelte';
	import { istDateTime } from '#lib/time/format.ts';
	import { preferenceSource, roomFor, type PreferenceView } from './aicontrol.ts';
	import type { AiControl } from './aicontrol.svelte.ts';

	interface Props {
		board: AiControl;
	}

	let { board }: Props = $props();

	const list = $derived(board.preferences);
	const chars = $derived(list?.text_chars ?? 300);
	let draft = $state<{ personal: string; plant: string }>({ personal: '', plant: '' });
	let editing = $state<number | null>(null);
	let editText = $state('');

	async function add(scope: 'personal' | 'plant'): Promise<void> {
		const text = draft[scope].trim();
		if (!text) return;
		if (await board.addPreference(text, scope)) draft = { ...draft, [scope]: '' };
	}

	function edit(p: PreferenceView): void {
		editing = p.id;
		editText = p.text;
	}

	async function saveEdit(p: PreferenceView): Promise<void> {
		const text = editText.trim();
		if (!text || text === p.text) {
			editing = null;
			return;
		}
		if (await board.changePreference(p.id, { text })) editing = null;
	}
</script>

{#snippet item(p: PreferenceView)}
	<li class={['pref', !p.active && 'off']}>
		{#if editing === p.id}
			<form
				class="edit"
				onsubmit={(e) => {
					e.preventDefault();
					void saveEdit(p);
				}}
			>
				<label class="sr-only" for="pref-{p.id}">Preference text</label>
				<textarea id="pref-{p.id}" rows="2" maxlength={chars} bind:value={editText}></textarea>
				<div class="buttons">
					<Button type="submit" size="sm" variant="primary" disabled={board.busy || !editText.trim()}
						>Save</Button
					>
					<Button size="sm" variant="ghost" onclick={() => (editing = null)}>Cancel</Button>
				</div>
			</form>
		{:else}
			<p class="text">{p.text}</p>
			<p class="source">
				{preferenceSource(p)} · changed {istDateTime(new Date(p.updated_at))} IST{p.updated_by !==
				p.created_by
					? ` by ${p.updated_by}`
					: ''}
			</p>
			<div class="row">
				{#if !p.active}<StatusChip kind="stale" label="Turned off" size="sm" />{/if}
				{#if p.editable}
					<label class="toggle">
						<input
							type="checkbox"
							checked={p.active}
							disabled={board.busy}
							onchange={(e) => void board.changePreference(p.id, { active: e.currentTarget.checked })}
						/>
						In force
					</label>
					<Button size="sm" variant="ghost" icon={Pencil} onclick={() => edit(p)}>Edit</Button>
					{#if p.scope === 'personal' && list?.can_edit_plant}
						<Button
							size="sm"
							variant="ghost"
							icon={Building2}
							disabled={board.busy}
							onclick={() => void board.makePlant(p.id)}
						>
							Make plant-wide
						</Button>
					{/if}
					<Button
						size="sm"
						variant="ghost"
						icon={Trash2}
						disabled={board.busy}
						onclick={() => void board.deletePreference(p.id)}
					>
						Delete
					</Button>
				{/if}
			</div>
		{/if}
	</li>
{/snippet}

{#snippet adder(scope: 'personal' | 'plant')}
	<form
		class="add"
		onsubmit={(e) => {
			e.preventDefault();
			void add(scope);
		}}
	>
		<label for="add-{scope}" class="k"
			>{scope === 'plant' ? 'Add a plant-wide preference' : 'Add a preference'}</label
		>
		<textarea
			id="add-{scope}"
			rows="2"
			maxlength={chars}
			placeholder={scope === 'plant'
				? 'e.g. Write times in IST on the 24-hour clock.'
				: 'e.g. Give fuel and coke rates in kg/tHM, rounded to one decimal.'}
			bind:value={draft[scope]}></textarea>
		<div class="buttons">
			<span class="count">{draft[scope].length} / {chars}</span>
			<Button
				type="submit"
				size="sm"
				variant="primary"
				disabled={board.busy || !draft[scope].trim() || !roomFor(list, scope)}
			>
				Add
			</Button>
		</div>
		{#if !roomFor(list, scope)}
			<p class="muted">
				{scope === 'plant' ? 'The plant has' : 'You have'} the most preferences in force: turn one off or delete
				one first.
			</p>
		{/if}
	</form>
{/snippet}

{#if board.preferencesState.loading && !list}
	<Skeleton variant="block" height="10rem" label="Loading the preferences" />
{:else if board.preferencesState.error && !list}
	<ErrorState
		title="Preferences not loaded"
		message={board.preferencesState.error}
		onretry={() => void board.loadPreferences()}
	/>
{:else if list}
	{#if board.writeError}<p class="error" role="alert">Not saved: {board.writeError}</p>{/if}
	<div class="grid">
		<Panel
			title="Yours"
			icon={User}
			note="Your questions, quick skills and your scheduled jobs follow these, and the commentaries you ask for. At most {list.max_personal} in force."
		>
			{#if list.personal.length}
				<ul class="list">
					{#each list.personal as p (p.id)}{@render item(p)}{/each}
				</ul>
			{:else}
				<EmptyState
					compact
					title="No preferences yet"
					message="Add one here, or rate an answer “Needs work” with a note: a general wish is saved here."
				/>
			{/if}
			{@render adder('personal')}
		</Panel>
		<Panel
			title="Plant-wide"
			icon={Building2}
			note="Every person’s AI answers and the shift reports follow these. At most {list.max_plant} in force."
		>
			{#if list.plant.length}
				<ul class="list">
					{#each list.plant as p (p.id)}{@render item(p)}{/each}
				</ul>
			{:else}
				<EmptyState compact title="No plant-wide preferences" />
			{/if}
			{#if list.can_edit_plant}
				{@render adder('plant')}
			{:else}
				<p class="muted">Supervisors and administrators write the plant-wide preferences.</p>
			{/if}
		</Panel>
	</div>
{/if}

<style>
	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 26rem), 1fr));
		gap: var(--vo-space-4);
	}
	.list {
		display: grid;
		gap: var(--vo-space-2);
		margin: 0 0 var(--vo-space-3);
		padding: 0;
		list-style: none;
	}
	.pref {
		display: grid;
		gap: 4px;
		padding: var(--vo-space-2) var(--vo-space-3);
		border: 1px solid var(--vo-border);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
	}
	.pref.off .text {
		color: var(--vo-text-muted);
		text-decoration: line-through;
	}
	.text {
		margin: 0;
		font-weight: 550;
		overflow-wrap: anywhere;
	}
	.source,
	.muted,
	.count {
		margin: 0;
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	.row,
	.buttons {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--vo-space-2);
	}
	.buttons {
		justify-content: flex-end;
	}
	.toggle {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		font-size: var(--vo-fs-label);
	}
	.add,
	.edit {
		display: grid;
		gap: var(--vo-space-2);
	}
	.k {
		font-size: var(--vo-fs-eyebrow);
		font-weight: 600;
		letter-spacing: var(--vo-tracking-eyebrow);
		text-transform: uppercase;
		color: var(--vo-text-muted);
	}
	textarea {
		width: 100%;
		min-height: 52px;
		padding: 6px 10px;
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
		color: var(--vo-text);
		font: inherit;
		resize: vertical;
	}
	textarea::placeholder {
		color: var(--vo-text-placeholder);
	}
	.error {
		margin: 0 0 var(--vo-space-3);
		color: var(--vo-critical);
	}
</style>
