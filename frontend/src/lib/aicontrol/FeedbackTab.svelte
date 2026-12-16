<!--
@component
Feedback tab of the AI control page: the ratings of FurnaceMind's answers, newest first, each with its question (a link
to the conversation), the rating and note, and what became of a thumbs-down note: used in that conversation's next
answers, or saved as a preference by the AI check (with the credits the check used). Supervisors and administrators
also see everyone's.
-->
<script lang="ts">
	import MessageSquare from '@lucide/svelte/icons/message-square';
	import ThumbsDown from '@lucide/svelte/icons/thumbs-down';
	import ThumbsUp from '@lucide/svelte/icons/thumbs-up';
	import { resolve } from '$app/paths';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import ErrorState from '#lib/components/ErrorState.svelte';
	import Panel from '#lib/components/Panel.svelte';
	import Skeleton from '#lib/components/Skeleton.svelte';
	import StatusChip from '#lib/components/StatusChip.svelte';
	import { istDateTime } from '#lib/time/format.ts';
	import { creditsText, reviewNote, type FeedbackItem } from './aicontrol.ts';
	import type { AiControl } from './aicontrol.svelte.ts';

	interface Props {
		board: AiControl;
		/** Supervisors and administrators may list everyone's. */
		wide: boolean;
	}

	let { board, wide }: Props = $props();

	const note = (item: FeedbackItem) => reviewNote({ ...item, review_pending: false });
</script>

<Panel
	title={board.feedbackEveryone ? 'Everyone’s feedback' : 'Your feedback'}
	icon={MessageSquare}
	note="A rating is used in its conversation’s next answers; a general wish in a “Needs work” note becomes a preference."
	busy={board.feedbackState.loading && board.feedback.length > 0}
>
	{#snippet actions()}
		{#if wide}
			<label class="toggle">
				<input
					type="checkbox"
					checked={board.feedbackEveryone}
					onchange={(e) => void board.setFeedbackEveryone(e.currentTarget.checked)}
				/>
				Everyone’s
			</label>
		{/if}
	{/snippet}
	{#if board.feedbackState.loading && !board.feedback.length}
		<Skeleton variant="block" height="8rem" label="Loading the feedback" />
	{:else if board.feedbackState.error}
		<ErrorState
			compact
			title="Feedback not loaded"
			message={board.feedbackState.error}
			onretry={() => void board.loadFeedback()}
		/>
	{:else if !board.feedback.length}
		<EmptyState
			compact
			title="No feedback yet"
			message="Rate an answer in FurnaceMind with the thumbs below it."
		/>
	{:else}
		<ul class="list">
			{#each board.feedback as item (`${item.conversation_id}:${item.seq}`)}
				{@const n = note(item)}
				<li class="item">
					<div class="head">
						{#if item.rating === 'up'}
							<span class="rating up"><ThumbsUp size={14} aria-hidden="true" /> Useful</span>
						{:else}
							<span class="rating down"><ThumbsDown size={14} aria-hidden="true" /> Needs work</span>
						{/if}
						<a class="question" href="{resolve('/furnacemind')}?c={encodeURIComponent(item.conversation_id)}"
							>{item.question || 'Open the conversation'}</a
						>
					</div>
					{#if item.comment}<p class="comment">“{item.comment}”</p>{/if}
					{#if n}
						<div class="review">
							<StatusChip kind={n.kind} label={n.label} size="sm" />
							<span>
								{n.text}
								{#if n.preference}<q>{n.preference.text}</q>{/if}
							</span>
						</div>
					{/if}
					<p class="meta">
						{istDateTime(new Date(item.updated_at))} IST{board.feedbackEveryone
							? ` · ${item.author}`
							: ''}{item.review?.credits ? ` · check ${creditsText(item.review.credits)}` : ''}
					</p>
				</li>
			{/each}
		</ul>
	{/if}
</Panel>

<style>
	.toggle {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		font-size: var(--vo-fs-label);
	}
	.list {
		display: grid;
		gap: var(--vo-space-2);
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.item {
		display: grid;
		gap: 4px;
		padding: var(--vo-space-2) var(--vo-space-3);
		border: 1px solid var(--vo-border);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
	}
	.head {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: var(--vo-space-2);
	}
	.rating {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		font-size: var(--vo-fs-label);
		font-weight: 600;
	}
	.rating.up {
		color: var(--vo-ok);
	}
	.rating.down {
		color: var(--vo-warning);
	}
	.question {
		min-width: 0;
		overflow-wrap: anywhere;
		font-weight: 550;
		color: var(--vo-text);
	}
	.comment {
		margin: 0;
		overflow-wrap: anywhere;
	}
	.review {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--vo-space-2);
		font-size: var(--vo-fs-label);
	}
	.meta {
		margin: 0;
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
</style>
