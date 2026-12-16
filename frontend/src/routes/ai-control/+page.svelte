<script lang="ts">
	/**
	 * AI control (user decisions 16 Dec 2026): the month's AI credits and what used them, the preferences every AI
	 * answer follows (yours and the plant's), and the ratings of FurnaceMind's answers. Every role reads it; the
	 * administrators set the month's credits and see everyone's use, supervisors and administrators write the plant's
	 * preferences and see everyone's feedback. The tab is kept in the URL (`?tab=credits|preferences|feedback`).
	 */
	import { untrack } from 'svelte';
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import { AI_TABS, aiTab, type AiTab } from '#lib/aicontrol/aicontrol.ts';
	import { AiControl } from '#lib/aicontrol/aicontrol.svelte.ts';
	import CreditsTab from '#lib/aicontrol/CreditsTab.svelte';
	import FeedbackTab from '#lib/aicontrol/FeedbackTab.svelte';
	import PreferencesTab from '#lib/aicontrol/PreferencesTab.svelte';
	import Tabs from '#lib/components/Tabs.svelte';
	import { hasRole, session } from '#lib/session/session.svelte.ts';

	const board = new AiControl();
	const tab = $derived(aiTab(page.url.searchParams.get('tab')));
	const admin = $derived(session.user?.role === 'admin');
	const wide = $derived(hasRole(session.user?.role, 'supervisor'));

	$effect(() => {
		const id = tab;
		untrack(() => void board.show(id));
	});

	function show(next: string): void {
		const id: AiTab = aiTab(next);
		if (id === tab) return;
		const href = id === 'credits' ? resolve('/ai-control') : resolve(`/ai-control?tab=${id}`);
		void goto(href, { replace: true, reset: false });
	}
</script>

<Tabs label="AI control" tabs={[...AI_TABS]} bind:value={() => tab, show}>
	{#snippet panel(id)}
		{#if id === 'credits'}
			<CreditsTab {board} {admin} />
		{:else if id === 'preferences'}
			<PreferencesTab {board} />
		{:else}
			<FeedbackTab {board} {wide} />
		{/if}
	{/snippet}
</Tabs>
