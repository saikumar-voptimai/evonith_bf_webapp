<!--
@component
Edits one row of the operator inputs (a ferrous material: offered, price, share bounds, and for administrators the
stock entered by hand and the composition; a flux: price, stock, quantity bounds) or the fuel prices, and saves the
whole section as a new version of the operator inputs (`PUT /api/operator-inputs`, supervisors, audited). The next
optimiser run reads it.
-->
<script lang="ts">
	import Save from '@lucide/svelte/icons/save';
	import Button from '../components/Button.svelte';
	import Drawer from '../components/Drawer.svelte';
	import NumberInput from '../components/NumberInput.svelte';
	import { formatQuantity } from '../format/number.ts';
	import { jobErrorText } from '../live/jobs.svelte.ts';
	import { dustProblems, rowProblems, type DustRow, type InputEdit, type InputRow } from './optimiser.ts';

	interface Props {
		open: boolean;
		edit: InputEdit | null;
		onsave: (edit: InputEdit, note: string | null) => Promise<void>;
		/** Administrators also replace an ore's composition and enter its stock (user decisions 12 Nov and 23 Dec 2026:
		 * others edit the price, the share bounds and the tick only). */
		admin?: boolean;
		/** The ore composition fields, label and decimals, in the table's order. */
		chemFields?: { key: string; label: string; digits: number }[];
	}

	let { open = $bindable(false), edit, onsave, admin = false, chemFields = [] }: Props = $props();
	let chem = $state<Record<string, number | null>>({});
	let chemValid = $state<Record<string, boolean>>({});

	// The ore's stock as shown at opening: an unchanged field saves no entry (a price change does not freeze the
	// stock table's reading); a changed one is the entry, an emptied one removes it.
	let openedStock = $state<number | null>(null);
	let row = $state<InputRow>({
		id: '',
		name: '',
		offered: true,
		price: null,
		min: null,
		max: null,
		stock: null
	});
	let coke = $state<number | null>(null);
	let nut = $state<number | null>(null);
	let pci = $state<number | null>(null);
	let dust = $state<DustRow>({
		id: '',
		name: '',
		enabled: true,
		kgPerCharge: null,
		moisture: null,
		sio2: null,
		al2o3: null,
		cao: null,
		mgo: null,
		fe: null,
		source: null
	});
	let note = $state('');
	let saving = $state(false);
	let error = $state<string | null>(null);
	let priceValid = $state(true);
	let minValid = $state(true);
	let maxValid = $state(true);
	let stockValid = $state(true);
	let cokeValid = $state(true);
	let nutValid = $state(true);
	let pciValid = $state(true);
	let dustValid = $state<Record<string, boolean>>({});

	const DUST_FIELDS = [
		{ key: 'cao', label: 'CaO of the dry dust' },
		{ key: 'mgo', label: 'MgO of the dry dust' },
		{ key: 'sio2', label: 'SiO₂ of the dry dust' },
		{ key: 'al2o3', label: 'Al₂O₃ of the dry dust' },
		{ key: 'fe', label: 'Fe of the dry dust' },
		{ key: 'moisture', label: 'Moisture' }
	] as const;
	const DUST_VALID_KEYS = ['kgPerCharge', ...DUST_FIELDS.map((f) => f.key)];

	// Every `bind:valid` target exists before its NumberInput mounts: a bind to an undefined entry of a record is a
	// Svelte error (props_invalid_value) because `valid` has a fallback, and the drawer would not open.
	$effect.pre(() => {
		if (!open || !edit) return;
		if (edit.kind === 'fuel') {
			coke = edit.prices['coke'] ?? null;
			nut = edit.prices['nut_coke'] ?? null;
			pci = edit.prices['pci'] ?? null;
		} else if (edit.kind === 'dust') {
			dust = { ...edit.row };
			dustValid = Object.fromEntries(DUST_VALID_KEYS.map((k) => [k, true]));
		} else {
			row = { ...edit.row };
			openedStock = edit.row.stock;
			chem = Object.fromEntries(chemFields.map((f) => [f.key, edit.row.chem?.[f.key] ?? null]));
			chemValid = Object.fromEntries(chemFields.map((f) => [f.key, true]));
		}
		note = '';
		error = null;
	});

	const problems = $derived(
		!edit || edit.kind === 'fuel'
			? []
			: edit.kind === 'dust'
				? dustProblems(dust)
				: rowProblems(row, edit.kind)
	);
	const fieldsValid = $derived(
		edit?.kind === 'fuel'
			? cokeValid && nutValid && pciValid
			: edit?.kind === 'dust'
				? Object.values(dustValid).every(Boolean)
				: priceValid && minValid && maxValid && stockValid && Object.values(chemValid).every(Boolean)
	);
	const blocked = $derived(problems.length > 0 || !fieldsValid);
	const title = $derived(
		!edit
			? 'Operator inputs'
			: edit.kind === 'fuel'
				? 'Fuel prices'
				: edit.kind === 'dust'
					? `Top-gas dust: ${edit.row.name}`
					: `${edit.kind === 'ore' ? 'Ferrous material' : 'Flux'}: ${edit.row.name}`
	);

	async function save(): Promise<void> {
		if (!edit) return;
		saving = true;
		error = null;
		try {
			const stockEntry = edit.kind === 'ore' && admin && row.stock !== openedStock ? row.stock : undefined;
			const next: InputEdit =
				edit.kind === 'fuel'
					? { kind: 'fuel', prices: { coke, nut_coke: nut, pci } }
					: edit.kind === 'dust'
						? { kind: 'dust', row: { ...dust } }
						: edit.kind === 'ore' && admin && chemFields.length
							? { kind: 'ore', row: { ...row, stockEntry, chem: { ...chem } } }
							: { kind: edit.kind, row: { ...row, stockEntry } };
			await onsave(next, note.trim() || null);
			open = false;
		} catch (e) {
			error = jobErrorText(e);
		} finally {
			saving = false;
		}
	}
</script>

<Drawer
	bind:open
	{title}
	description="Saved as a new version of the operator inputs; the next run reads it."
	size="sm"
>
	{#if edit && edit.kind === 'dust'}
		<div class="fields">
			<label class="check"
				><input type="checkbox" bind:checked={dust.enabled} /> Deducted from the burden before the slag forms</label
			>
			<NumberInput
				label="Dust per charge, wet"
				unit="kg/charge"
				bind:value={dust.kgPerCharge}
				min={0}
				step={10}
				hint="The plant burden sheet's row is 530 kg/charge; spread over each blend's charges per tHM"
				bind:valid={dustValid['kgPerCharge']}
			/>
			{#each DUST_FIELDS as f (f.key)}
				<NumberInput
					label={f.label}
					unit="%"
					bind:value={dust[f.key]}
					min={0}
					max={100}
					step={0.1}
					digits={2}
					bind:valid={dustValid[f.key]}
				/>
			{/each}
		</div>
	{:else if edit && edit.kind !== 'fuel'}
		<div class="fields">
			{#if edit.kind === 'ore'}
				<label class="check"
					><input type="checkbox" bind:checked={row.offered} /> Offered to the optimisers</label
				>
			{/if}
			<NumberInput
				label="Price, wet"
				unit="Rs/t"
				bind:value={row.price}
				min={0}
				step={50}
				bind:valid={priceValid}
			/>
			{#if edit.kind === 'ore'}
				<NumberInput
					label="Share, min"
					unit="%"
					bind:value={row.min}
					min={0}
					max={100}
					step={1}
					digits={1}
					bind:valid={minValid}
				/>
				<NumberInput
					label="Share, max"
					unit="%"
					bind:value={row.max}
					min={0}
					max={100}
					step={1}
					digits={1}
					bind:valid={maxValid}
				/>
				{#if admin}
					<NumberInput
						label="Stock in the yard, wet"
						unit="t"
						bind:value={row.stock}
						min={0}
						step={100}
						digits={0}
						hint={`${row.stockNote ? `${row.stockNote}. ` : ''}An entry is used until the stock table has a newer reading; empty it to use the table's stock.`}
						bind:valid={stockValid}
					/>
				{:else}
					<p class="hint">
						Stock in the yard, wet: {formatQuantity(row.stock, 0, 't')}{row.stockNote
							? ` (${row.stockNote})`
							: ''}. Only an administrator enters the stock.
					</p>
				{/if}
			{:else}
				<NumberInput
					label="Stock"
					unit="t"
					bind:value={row.stock}
					min={0}
					step={10}
					bind:valid={stockValid}
				/>
				<NumberInput
					label="Charged, min"
					unit="t/d"
					bind:value={row.min}
					min={0}
					step={1}
					bind:valid={minValid}
				/>
				<NumberInput
					label="Charged, max"
					unit="t/d"
					bind:value={row.max}
					min={0}
					step={1}
					hint="Empty: the stock"
					bind:valid={maxValid}
				/>
			{/if}
			{#if edit.kind === 'ore' && admin && chemFields.length}
				<h3 class="vo-eyebrow">Composition, dry basis (administrators)</h3>
				<p class="hint">Replaces the laboratory's values for every optimiser until cleared.</p>
				<div class="chem">
					{#each chemFields as f (f.key)}
						<NumberInput
							label={f.label}
							unit="%"
							value={chem[f.key] ?? null}
							onchange={(v) => (chem[f.key] = v)}
							min={0}
							max={100}
							step={0.01}
							digits={f.digits}
							bind:valid={chemValid[f.key]}
						/>
					{/each}
				</div>
			{/if}
		</div>
	{:else if edit}
		<div class="fields">
			<NumberInput label="Coke" unit="Rs/t" bind:value={coke} min={0} step={100} bind:valid={cokeValid} />
			<NumberInput label="Nut coke" unit="Rs/t" bind:value={nut} min={0} step={100} bind:valid={nutValid} />
			<NumberInput label="PCI" unit="Rs/t" bind:value={pci} min={0} step={100} bind:valid={pciValid} />
		</div>
	{/if}
	<label class="note-field">
		<span>Reason for the change</span>
		<input bind:value={note} maxlength="500" placeholder="Optional, saved with the version" />
	</label>
	{#each problems as p (p)}<p class="problem">{p}</p>{/each}
	{#if error}<p class="problem" role="alert">{error}</p>{/if}

	{#snippet footer()}
		<Button variant="primary" icon={Save} disabled={blocked || saving} onclick={() => void save()}
			>Save new version</Button
		>
		<Button variant="ghost" onclick={() => (open = false)}>Cancel</Button>
	{/snippet}
</Drawer>

<style>
	.fields {
		display: grid;
		gap: var(--vo-space-3);
		margin-bottom: var(--vo-space-3);
	}
	.chem {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: var(--vo-space-2) var(--vo-space-3);
	}
	.hint {
		margin: 0;
		font-size: var(--vo-fs-label);
		color: var(--vo-text-muted);
	}
	.check {
		display: flex;
		align-items: center;
		gap: var(--vo-space-2);
		min-height: 40px;
		font-size: var(--vo-fs-body);
	}
	.check input {
		width: 18px;
		height: 18px;
		accent-color: var(--vo-accent-ink);
	}
	.note-field {
		display: grid;
		gap: 4px;
		font-size: var(--vo-fs-label);
		font-weight: 550;
	}
	.note-field input {
		min-height: 40px;
		padding: 0 var(--vo-space-2);
		border: 1px solid var(--vo-border-input);
		border-radius: var(--vo-radius-control);
		background: var(--vo-surface);
		font-size: var(--vo-fs-body);
		font-weight: 400;
	}
	.problem {
		margin: var(--vo-space-2) 0 0;
		color: var(--vo-critical);
		font-size: var(--vo-fs-label);
	}
</style>
