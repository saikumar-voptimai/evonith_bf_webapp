<!--
@component
One run parameter that replaces a page-11 default: empty keeps the default, an entry outside the API's bounds is
refused (never clamped). Reports its validity to the form, which blocks the run while an entry is refused.
-->
<script lang="ts">
	import { untrack } from 'svelte';
	import NumberInput from '../components/NumberInput.svelte';
	import type { FieldSpec } from './optimiser.ts';

	interface Props {
		spec: FieldSpec;
		value: number | null;
		hint: string;
		/** Tooltip of the hint. */
		hintTitle?: string;
		disabled?: boolean;
		/** Width of the input box (default the column's). */
		width?: string;
		onchange: (key: string, value: number | null) => void;
		onvalid: (key: string, valid: boolean) => void;
	}

	let { spec, value, hint, hintTitle, disabled = false, width = '100%', onchange, onvalid }: Props = $props();
	let valid = $state(true);

	// Depends on the entry's validity and the field only. `onvalid` reads and writes the form's state: called tracked,
	// an invalid entry (the first digit of 1150 °C is below the 900 °C floor) made the cleanup clear the flag and the
	// body set it again on every pass (effect_update_depth_exceeded, the page's "Internal error").
	$effect(() => {
		const key = spec.key;
		const ok = valid;
		untrack(() => onvalid(key, ok));
		return () => untrack(() => onvalid(key, true));
	});
</script>

<NumberInput
	label={spec.label}
	unit={spec.unit || undefined}
	min={spec.min}
	max={spec.max}
	step={spec.step}
	digits={spec.digits}
	{hint}
	{hintTitle}
	{value}
	{disabled}
	{width}
	bind:valid
	onchange={(v) => onchange(spec.key, v)}
/>
