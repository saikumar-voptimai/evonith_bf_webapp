<!--
@component
Explanation behind an info sign: a heading (or nothing) with a small (i) button beside it; the text opens below the
row and closes with the button or Escape. Keeps long rules of a form section out of the way until asked for. Never
place it inside a `<summary>` (a button there is nested interactive content).
-->
<script lang="ts">
	import type { Snippet } from 'svelte';
	import Info from '@lucide/svelte/icons/info';

	interface Props {
		/** What the text explains, for the button's name and title, e.g. `How the controls are held`. */
		label: string;
		/** Shown beside the sign (e.g. a section heading); without it the sign stands alone with `label` as text. */
		heading?: Snippet;
		children: Snippet;
	}

	let { label, heading, children }: Props = $props();
	let open = $state(false);
	const uid = $props.id();
</script>

<div class="info">
	<div class="row">
		{#if heading}{@render heading()}{/if}
		<button
			type="button"
			class="sign"
			aria-expanded={open}
			aria-controls="{uid}-text"
			title={label}
			onclick={() => (open = !open)}
			onkeydown={(e) => {
				if (e.key === 'Escape') open = false;
			}}
		>
			<Info size={15} strokeWidth={2.25} aria-hidden="true" />
			{#if heading}<span class="sr-only">{label}</span>{:else}<span>{label}</span>{/if}
		</button>
	</div>
	<div id="{uid}-text" class="text" hidden={!open}>
		{@render children()}
	</div>
</div>

<style>
	.info {
		display: grid;
		gap: var(--vo-space-2);
		min-width: 0;
	}
	.row {
		display: flex;
		align-items: center;
		gap: 6px;
		min-width: 0;
	}
	.sign {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		min-height: 28px;
		padding: 0 6px;
		border: 0;
		border-radius: var(--vo-radius-control);
		background: none;
		color: var(--vo-text-muted);
		font-size: var(--vo-fs-label);
		font-weight: 550;
		cursor: pointer;
	}
	.sign:hover,
	.sign[aria-expanded='true'] {
		background: var(--vo-surface-raised);
		color: var(--vo-text);
	}
	.text {
		display: grid;
		gap: var(--vo-space-2);
		padding: var(--vo-space-2) var(--vo-space-3);
		border-left: 3px solid var(--vo-border);
		background: var(--vo-surface-raised);
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	.text[hidden] {
		display: none;
	}
	.text :global(p) {
		margin: 0;
	}
</style>
