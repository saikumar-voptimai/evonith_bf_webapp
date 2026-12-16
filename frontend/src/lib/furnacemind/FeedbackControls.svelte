<!--
@component
Feedback on one answer (user decision 16 Dec 2026): Useful saves at once; Needs work opens a short note, "What was
wrong or missing?", saved with or without text. The rating goes into the conversation's next answers. A note is then
checked by the AI: a general wish is saved as the author's preference (shown with Edit and Undo), anything else is used
in this conversation only. A saved rating shows its time; changing it saves again.
-->
<script lang="ts">
	import ThumbsDown from '@lucide/svelte/icons/thumbs-down';
	import ThumbsUp from '@lucide/svelte/icons/thumbs-up';
	import { resolve } from '$app/paths';
	import { reviewNote } from '#lib/aicontrol/aicontrol.ts';
	import Button from '#lib/components/Button.svelte';
	import StatusChip from '#lib/components/StatusChip.svelte';
	import { istDateTime } from '#lib/time/format.ts';
	import type { Feedback } from './furnacemind.ts';
	import type { FeedbackState } from './chat.svelte.ts';

	interface Props {
		seq: number;
		saved: Feedback | null | undefined;
		status: FeedbackState | undefined;
		/** Only the owner rates; others see the saved rating. */
		readonly?: boolean;
		onsave: (rating: 'up' | 'down', comment: string) => Promise<boolean>;
		/** Undo the preference the AI check saved from the note. */
		onundo?: (preferenceId: number) => Promise<boolean>;
	}

	let { seq, saved, status, readonly = false, onsave, onundo }: Props = $props();

	const uid = $props.id();
	/** The note box is open (thumbs down chosen, or the saved note being changed). */
	let noting = $state(false);
	let comment = $state('');

	const note = $derived(reviewNote(saved));
	const down = $derived(noting || saved?.rating === 'down');
	const up = $derived(!noting && saved?.rating === 'up');

	async function rateUp(): Promise<void> {
		if (status?.saving) return;
		noting = false;
		if (saved?.rating === 'up') return;
		await onsave('up', '');
	}

	function rateDown(): void {
		comment = saved?.rating === 'down' ? (saved.comment ?? '') : '';
		noting = true;
	}

	async function saveNote(): Promise<void> {
		if (await onsave('down', comment.trim())) noting = false;
	}
</script>

<div class="feedback" role="group" aria-label="Feedback on answer {seq}">
	{#if readonly}
		{#if saved}
			<StatusChip
				kind={saved.rating === 'up' ? 'ok' : 'warning'}
				label={saved.rating === 'up' ? 'Rated useful' : 'Rated needs work'}
				size="sm"
			/>
			{#if saved.comment}<span class="muted">“{saved.comment}”</span>{/if}
		{/if}
	{:else}
		<div class="row">
			<span class="k">Was this useful?</span>
			<button
				type="button"
				class={['thumb', up && 'on']}
				aria-pressed={up}
				disabled={status?.saving}
				onclick={rateUp}
			>
				<ThumbsUp size={15} strokeWidth={2} aria-hidden="true" /> Useful
			</button>
			<button
				type="button"
				class={['thumb', down && 'on']}
				aria-pressed={down}
				aria-expanded={noting}
				aria-controls="{uid}-note"
				disabled={status?.saving}
				onclick={rateDown}
			>
				<ThumbsDown size={15} strokeWidth={2} aria-hidden="true" /> Needs work
			</button>
			{#if status?.saving}
				<span class="muted" role="status">Saving…</span>
			{:else if saved && !noting}
				<StatusChip
					kind="ok"
					label="Saved"
					size="sm"
					title="Saved {istDateTime(new Date(saved.updated_at))} IST"
				/>
			{/if}
		</div>
		{#if noting}
			<form
				class="note"
				id="{uid}-note"
				onsubmit={(e) => {
					e.preventDefault();
					void saveNote();
				}}
			>
				<label for="{uid}-c" class="k">What was wrong or missing?</label>
				<textarea
					id="{uid}-c"
					rows="2"
					maxlength="2000"
					placeholder="Optional, e.g. “I asked for shift B only” or “Always give rates in kg/tHM”"
					bind:value={comment}></textarea>
				<div class="buttons">
					<Button type="submit" size="sm" variant="primary" disabled={status?.saving}>Save</Button>
					<Button size="sm" variant="ghost" onclick={() => (noting = false)}>Cancel</Button>
				</div>
			</form>
		{:else if saved?.rating === 'down'}
			{#if saved.comment}
				<p class="muted">
					“{saved.comment}”
					<button type="button" class="link" onclick={rateDown}>Change the note</button>
				</p>
			{:else}
				<p class="muted">
					<button type="button" class="link" onclick={rateDown}>Add a note</button>: what was wrong or missing
					helps the next answers.
				</p>
			{/if}
			{#if note}
				<div class="review" role="status">
					{#if status?.undone && note.preference}
						<StatusChip kind="info" label="Removed" size="sm" />
						<span>Preference removed. The note is still used in this conversation.</span>
					{:else}
						<StatusChip kind={note.kind} label={note.label} size="sm" />
						<span>
							{note.text}
							{#if note.preference}
								<q>{note.preference.text}</q>
								<a href={resolve('/ai-control?tab=preferences')}>Edit</a>
								{#if onundo}
									<button
										type="button"
										class="link"
										disabled={status?.saving}
										onclick={() => note.preference && void onundo(note.preference.id)}>Undo</button
									>
								{/if}
							{/if}
						</span>
					{/if}
				</div>
			{/if}
		{/if}
		{#if status?.error}
			<p class="error" role="alert">Feedback not saved: {status.error}</p>
		{/if}
	{/if}
</div>

<style>
	.feedback {
		display: grid;
		gap: var(--vo-space-2);
		font-size: var(--vo-fs-label);
	}
	.row,
	.buttons,
	.review {
		display: flex;
		align-items: center;
		flex-wrap: wrap;
		gap: var(--vo-space-2);
	}
	.k,
	.muted {
		margin: 0;
		color: var(--vo-text-muted);
	}
	.thumb {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		min-height: 32px;
		padding: 0 10px;
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-pill);
		background: var(--vo-surface);
		color: var(--vo-text);
		font: inherit;
		font-weight: 550;
		cursor: pointer;
	}
	.thumb:hover:not(:disabled) {
		background: var(--vo-surface-raised);
	}
	.thumb:disabled {
		cursor: progress;
	}
	.thumb.on {
		border-color: var(--vo-accent-strong);
		background: var(--vo-accent);
	}
	.note {
		display: grid;
		gap: var(--vo-space-2);
		max-width: 40rem;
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
	.link {
		padding: 0;
		border: 0;
		background: none;
		color: var(--vo-accent-ink);
		text-underline-offset: 0.18em;
		font: inherit;
		text-decoration: underline;
		cursor: pointer;
	}
	.review q {
		font-weight: 550;
		color: var(--vo-text);
	}
	.error {
		margin: 0;
		color: var(--vo-critical);
	}
</style>
