<!--
@component
The month's AI credits in the page header: what is left, in the status colours (amber from 80 % used, red when used
up), linking to the AI control page. Left out when credits are not counted (`creditsBadge`, read every 2 minutes).
-->
<script lang="ts">
	import { resolve } from '$app/paths';
	import Coins from '@lucide/svelte/icons/coins';
	import { badgeText, creditsText, summaryStatus } from '../../aicontrol/aicontrol.ts';
	import { formatNumber } from '../../format/number.ts';
	import { creditsBadge } from '../../aicontrol/aicontrol.svelte.ts';

	const summary = $derived(creditsBadge.summary);
	const text = $derived(badgeText(summary));
	const standing = $derived(summaryStatus(summary));
	/** Phones: the number alone. */
	const short = $derived(
		summary?.status === 'used_up' ? 'Used up' : `${formatNumber(Math.max(summary?.left ?? 0, 0), 0)} left`
	);
	const title = $derived(
		summary
			? `AI credits this month: ${creditsText(summary.used, 0)} used of ${creditsText(summary.total, 0)} (${standing.label}). Open the AI control page.`
			: ''
	);
</script>

{#if text && summary}
	<a class={['badge', standing.kind]} href="{resolve('/ai-control')}?tab=credits" {title}>
		<Coins size={14} strokeWidth={2.25} aria-hidden="true" />
		<span class="full">{text}</span>
		<span class="short" aria-hidden="true">{short}</span>
	</a>
{/if}

<style>
	.badge {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		padding: 3px 10px 3px 8px;
		border-radius: var(--vo-radius-pill);
		font-size: var(--vo-fs-label);
		font-weight: 550;
		white-space: nowrap;
		text-decoration: none;
		background: var(--vo-surface);
		border: 1px solid var(--vo-border);
		color: var(--vo-text);
	}
	.badge:hover {
		background: var(--vo-surface-raised);
	}
	.warning {
		border-color: transparent;
		background: var(--vo-warning-bg);
		color: var(--vo-warning);
	}
	.critical {
		border-color: transparent;
		background: var(--vo-critical-bg);
		color: var(--vo-critical);
	}
	.short {
		display: none;
	}
	@media (max-width: 639px) {
		.full {
			position: absolute;
			width: 1px;
			height: 1px;
			overflow: hidden;
			clip-path: inset(50%);
			white-space: nowrap;
		}
		.short {
			display: inline;
		}
	}
</style>
