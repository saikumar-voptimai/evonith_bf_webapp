/**
 * Navigation of the operator console: page routes, labels, icons and the issue that builds each page.
 * The rail, the page titles and the planned-page placeholders all read this list.
 *
 * Client navigation (SV-7.2, #325): a `user` sees the Furnace pages (Furnace status is the landing page; `/` redirects
 * to it), the two optimisers and the digital twin as one entry, Models. The four model views (Live Twin, TRACE, FORGE,
 * STRATA) are developer views under Admin.
 */
import type { LucideIcon } from '@lucide/svelte';
import type { RouteId } from '$app/types';
import Activity from '@lucide/svelte/icons/activity';
import Blend from '@lucide/svelte/icons/blend';
import BookOpen from '@lucide/svelte/icons/book-open';
import Boxes from '@lucide/svelte/icons/boxes';
import Brain from '@lucide/svelte/icons/brain';
import CalendarClock from '@lucide/svelte/icons/calendar-clock';
import ChartLine from '@lucide/svelte/icons/chart-line';
import ClipboardList from '@lucide/svelte/icons/clipboard-list';
import Flame from '@lucide/svelte/icons/flame';
import FlaskConical from '@lucide/svelte/icons/flask-conical';
import Gauge from '@lucide/svelte/icons/gauge';
import Layers from '@lucide/svelte/icons/layers';
import Scale from '@lucide/svelte/icons/scale';
import ScrollText from '@lucide/svelte/icons/scroll-text';
import ServerCog from '@lucide/svelte/icons/server-cog';
import Shield from '@lucide/svelte/icons/shield';
import SlidersHorizontal from '@lucide/svelte/icons/sliders-horizontal';
import Sparkles from '@lucide/svelte/icons/sparkles';
import Thermometer from '@lucide/svelte/icons/thermometer';
import Users from '@lucide/svelte/icons/users';
import Wind from '@lucide/svelte/icons/wind';
import type { LegacyPage } from './legacy.ts';
import { hasRole, type Role } from './session/session.svelte.ts';

export interface NavItem {
	href: RouteId;
	label: string;
	/** Page title in the page header and the browser tab. */
	title: string;
	icon: LucideIcon;
	/** One line under the page title. */
	subtitle: string;
	/** What the page shows, in the operator's terms. */
	summary: string;
	/** GitHub issue that builds the page. */
	issue: number;
	/** Streamlit page that covers the same ground until the Svelte page ships. */
	legacy?: LegacyPage;
	/** Views of a section, listed in its sub-navigation (`SectionNav`) rather than in the rail. */
	children?: NavItem[];
}

export interface NavGroup {
	label: string;
	items: NavItem[];
	/** Minimum role that sees the group. */
	role?: Role;
}

/** A row of a section's views: one line of its sub-navigation and one panel of its index page. */
export interface NavRow {
	label: string;
	/** What the row's views have in common; the note of the row's panel on the index page. */
	note: string;
	items: NavItem[];
}

export const ISSUE_URL = 'https://github.com/saikumar-voptimai/evonith_bf_webapp/issues/';

/** The landing page: `/` redirects to it (`routes/+page.ts`). */
export const HOME_PATH: RouteId = '/status';

/**
 * Developer views of the digital twin's models (SV-7.2, #325): the pages the twin programme built (SV-1.9 to SV-1.12),
 * now under Admin; the operator reads the models together on the Models page.
 */
export const MODEL_VIEWS: NavItem[] = [
	{
		href: '/admin/live-twin',
		label: 'Live Twin',
		title: 'Live Twin',
		subtitle: 'Coke rate by model, HMT forecast and the burden in the furnace, every hour.',
		icon: Activity,
		summary:
			'Coke rate from TRACE, FORGE and STRATA side by side, the HMT forecast, implied shaft efficiency and the burden in the furnace, refreshed every hour.',
		issue: 289,
		legacy: 'Coke Energy Model'
	},
	{
		href: '/admin/trace',
		label: 'TRACE',
		title: 'TRACE',
		subtitle: 'Burnt coke from the gas-side oxygen balance.',
		icon: Wind,
		summary:
			'Burnt coke per shift and per hour from the gas-side oxygen balance, with its correction and record.',
		issue: 290,
		legacy: 'Coke Energy Model'
	},
	{
		href: '/admin/forge',
		label: 'FORGE',
		title: 'FORGE',
		subtitle: 'Modelled coke from the two-zone Rist energy balance.',
		icon: Flame,
		summary:
			'Modelled coke from the two-zone Rist energy balance at the calibration, and the terms that drive it.',
		issue: 291,
		legacy: 'Coke Energy Model'
	},
	{
		href: '/admin/strata',
		label: 'STRATA',
		title: 'STRATA',
		subtitle: 'Shaft efficiency from the STRATA-Flow ring model.',
		icon: Layers,
		summary:
			'Shaft efficiency from the STRATA-Flow ring model, its uncertainty, and the certainty tier of each blend.',
		issue: 292,
		legacy: 'Burden & Fuel Optimiser'
	}
];

/**
 * Rows of the admin space (SV-4.1, #304; model views SV-7.2, #325), in the order of its sub-navigation. Each view has
 * its own route, `routes/admin/<view>/+page.svelte`; a view that is not built yet shows the planned-page placeholder of
 * its issue.
 */
export const ADMIN_ROWS: NavRow[] = [
	{
		label: 'Admin views',
		note: 'Every change made in these views is written to the audit log, with the values before and after.',
		items: [
			{
				href: '/admin/facts',
				label: 'Fact register',
				title: 'Fact register',
				subtitle: 'Coefficients, plant bands and default limits, changed with a second review.',
				icon: BookOpen,
				summary:
					'The fact register behind every model and limit: propose a change to a coefficient, band or default limit, have a second administrator review it, and compare the versions.',
				issue: 305
			},
			{
				href: '/admin/what-if',
				label: 'What-if',
				title: 'What-if analysis',
				subtitle: 'Coke rate and cost of a changed blend, blast or limit at the calibration.',
				icon: FlaskConical,
				summary:
					'Change the blend, the blast or a limit and see the coke rate, the cost and the certainty the models give at the current calibration.',
				issue: 306
			},
			{
				href: '/admin/burnt-vs-charged',
				label: 'Burnt vs charged',
				title: 'Burnt vs charged coke',
				subtitle: 'Agreement from a shift to a month, what averages out, lag, mass closure and leak water.',
				icon: Scale,
				summary:
					'Burnt coke from the oxygen balance against the coke charged, per averaging window from a shift to a month: concordance and Bland–Altman limits, the variance split, the lag, the raw mass closure and the leak-water check.',
				issue: 307,
				legacy: 'Burden & Fuel Optimiser'
			},
			{
				href: '/admin/validation',
				label: 'Validation',
				title: 'Validation and STRATA-Learn',
				subtitle: 'Out-of-sample error of the coke models and the STRATA-Learn shadow run.',
				icon: ChartLine,
				summary:
					'Out-of-sample error of STRATA against Fixed-ω (2026 expanding window, strict 2023–24 test) by blend family, and STRATA-Learn in shadow mode: Kalman scale trajectories, champion / challenger gate, drift alarm and register proposals to approve or reject.',
				issue: 308,
				legacy: 'Burden & Fuel Optimiser'
			},
			{
				href: '/admin/calibration',
				label: 'Calibration',
				title: 'Calibration',
				subtitle: 'The 14-day calibration of the balance, its stable shifts and the nightly run.',
				icon: Gauge,
				summary:
					'The 14-day calibration of the two-zone balance: the stable shifts it uses, its parameters, the nightly recalibration and the STRATA-Flow Jacobian of each plan.',
				issue: 309,
				legacy: 'Coke Energy Model'
			},
			{
				href: '/admin/users',
				label: 'Users & hoppers',
				title: 'Users, hoppers and burden',
				subtitle: 'User accounts and roles, hopper materials and the burden distribution.',
				icon: Users,
				summary:
					'User accounts and their roles, the material in each hopper and the burden distribution (rings and angles); every change is written to the audit log.',
				issue: 310,
				legacy: 'Welcome'
			},
			{
				href: '/admin/jobs',
				label: 'Jobs & health',
				title: 'Jobs and health',
				subtitle: 'Job history with cancel and retry, run times, source data age and host health.',
				icon: ServerCog,
				summary:
					'Background jobs and their history with audited cancel and retry, run times (p50 and p95) and missed slots, the data age of every source, the services and the host’s CPU, RAM, disk and temperatures.',
				issue: 311
			},
			{
				href: '/admin/audit',
				label: 'Audit log',
				title: 'Audit log',
				subtitle: 'Who changed what and when, with the values before and after.',
				icon: ScrollText,
				summary:
					'Every admin write and plan decision: who did it, on which object and when, with the values before and after the change.',
				issue: 304
			}
		]
	},
	{
		label: 'Model views',
		note: 'Developer views of the digital twin’s models, one per model; the operator reads them together on the Models page.',
		items: MODEL_VIEWS
	}
];

/** Every view of the admin space, in the order of its sub-navigation. */
export const ADMIN_VIEWS: NavItem[] = ADMIN_ROWS.flatMap((row) => row.items);

export const NAV: NavGroup[] = [
	{
		label: 'Furnace',
		items: [
			{
				href: '/status',
				label: 'Furnace status',
				title: 'Furnace status',
				subtitle: 'Process readings, wall temperatures and stave heat loads.',
				icon: Thermometer,
				summary: 'Current process readings, wall temperatures and stave heat loads on the furnace profile.',
				issue: 294,
				legacy: 'V-Board'
			},
			{
				href: '/reports',
				label: 'Shift reports',
				title: 'Shift reports',
				subtitle: 'Shift handover reports: KPI status, burden, temperatures, twin and narrative.',
				icon: ClipboardList,
				summary:
					'Shift handover reports with KPI status against the thresholds, burden, temperatures, twin values and the LLM narrative; print on A4.',
				issue: 296
			},
			{
				href: '/furnacemind',
				label: 'FurnaceMind',
				title: 'FurnaceMind',
				subtitle: 'Ask about the furnace data; answers come with tables and charts.',
				icon: Brain,
				summary: 'Ask questions about furnace data in plain language and get tables and charts back.',
				issue: 313,
				legacy: 'FurnaceMind'
			},
			{
				href: '/furnacemind/skills',
				label: 'Skills',
				title: 'FurnaceMind skills',
				subtitle:
					'The chat’s quick buttons and the skill library of the scheduled jobs, with their versions.',
				icon: Sparkles,
				summary:
					'Quick buttons and library skills: edit, version, try and publish them; download and upload skill files.',
				issue: 313
			},
			{
				href: '/furnacemind/tasks',
				label: 'Scheduled jobs',
				title: 'Scheduled jobs',
				subtitle: 'FurnaceMind runs skills and your instructions on a schedule; read the answers here.',
				icon: CalendarClock,
				summary:
					'Jobs that run library skills and an instruction at set times, with the tools and model they use, and their answers.',
				issue: 313
			},
			{
				href: '/ai-control',
				label: 'AI control',
				title: 'AI control',
				subtitle: 'The month’s AI credits, the preferences every AI answer follows, and your feedback.',
				icon: SlidersHorizontal,
				summary:
					'Credits left this month and what used them, the preferences (yours and the plant’s) every AI answer follows, and the ratings of FurnaceMind’s answers.',
				issue: 313
			}
		]
	},
	{
		label: 'Optimisers',
		items: [
			{
				href: '/optimiser',
				label: 'Blend & Fuel Optimiser',
				title: 'Blend & Fuel Optimiser',
				subtitle: 'Ore, flux and fuel: fixed production, cheapest level, maximum, and today’s blend.',
				icon: Blend,
				summary:
					'One page for both optimisers (user decision 12 Nov 2026): the blend and fuel plans of the two-zone engine, the production frontier, the live model against the furnace and the plan decision.',
				issue: 300,
				legacy: 'Burden & Fuel Optimiser'
			}
		]
	},
	{
		label: 'Digital twin',
		items: [
			{
				href: '/models',
				label: 'Models',
				title: 'Models',
				subtitle: 'What the digital twin’s models say about the furnace now, in one view.',
				icon: Boxes,
				summary:
					'The digital twin’s models read together: burnt coke, modelled coke, shaft efficiency and the burden in the furnace, with where they agree and where they differ.',
				issue: 329,
				legacy: 'Coke Energy Model'
			}
		]
	},
	{
		label: 'Admin',
		role: 'admin',
		items: [
			{
				href: '/admin',
				label: 'Admin',
				title: 'Admin',
				subtitle: 'Fact register, analyses, calibration, users, jobs and the model views.',
				icon: Shield,
				summary:
					'Fact register, what-if analysis, burnt vs charged coke, validation, calibration, users, job health and the developer views of the twin’s models.',
				issue: 304,
				children: ADMIN_VIEWS
			}
		]
	}
];

/** Titles of routes that are not in the navigation. */
const EXTRA_TITLES: Record<string, { title: string; subtitle: string }> = {
	'/dev/components': {
		title: 'Component catalogue',
		subtitle: 'Base components in their states, on sample values.'
	}
};

/**
 * Admin views shown in demo mode (demo branch, 16 Nov 2026): every view except the accounts and plant tables, which
 * hold the existing plant's people and are not in the demo store.
 */
export const DEMO_ADMIN_HREFS: readonly RouteId[] = ADMIN_VIEWS.map((v) => v.href).filter(
	(href) => href !== '/admin/users'
);

/** Row notes that name a page the demo leaves out, as the demo words them. */
const DEMO_ROW_NOTES: Record<string, string> = {
	'Model views':
		'The digital twin’s models, one view each: what the furnace burnt, what the energy balance asks for and what the learning model adds.'
};

/** Rows of the admin space in demo mode: the views of `DEMO_ADMIN_HREFS` only. */
export function demoRows(rows: NavRow[] = ADMIN_ROWS): NavRow[] {
	return rows
		.map((row) => ({
			...row,
			note: DEMO_ROW_NOTES[row.label] ?? row.note,
			items: row.items.filter((i) => DEMO_ADMIN_HREFS.includes(i.href))
		}))
		.filter((row) => row.items.length > 0);
}

/** True when the demo shows `pathname`: the admin index or one of the demo's admin views. */
export function demoAdminPath(pathname: string): boolean {
	const path = normalise(pathname);
	return path === '/admin' || DEMO_ADMIN_HREFS.some((href) => path === href || path.startsWith(`${href}/`));
}

/**
 * Groups the rail shows to `role`. In demo mode the planned Models page is left out and the Admin section holds the
 * demo's views only (`DEMO_ADMIN_HREFS`).
 */
export function visibleGroups(role: Role | null | undefined, demo = false): NavGroup[] {
	const groups = NAV.filter((g) => !g.role || hasRole(role, g.role));
	if (!demo) return groups;
	const views = demoRows().flatMap((row) => row.items);
	return groups
		.filter((g) => !g.items.every((i) => i.href === '/models'))
		.map((g) => ({
			...g,
			items: g.items.map((i) => (i.href === '/admin' ? { ...i, children: views } : i))
		}));
}

function normalise(pathname: string): string {
	return pathname.length > 1 ? pathname.replace(/\/+$/, '') : pathname;
}

/** Every navigation item: the rail's pages and the views of their sections. */
function allItems(): NavItem[] {
	return NAV.flatMap((g) => g.items.flatMap((i) => [i, ...(i.children ?? [])]));
}

/**
 * Navigation item of a pathname: exact match, or the item whose route contains it (`/admin/trace/2026-10-26`); a
 * section's view wins over the section (`/admin/audit`). The root, `/`, redirects to `HOME_PATH` and has no item.
 */
export function navItemFor(pathname: string): NavItem | undefined {
	const path = normalise(pathname);
	const items = allItems();
	return (
		items.find((i) => i.href === path) ??
		items
			.filter((i) => i.href !== '/' && path.startsWith(`${i.href}/`))
			.sort((a, b) => b.href.length - a.href.length)[0]
	);
}

export interface PageHeading {
	/** Navigation group, shown before the title. */
	group?: string;
	title: string;
	subtitle?: string;
}

/** Heading of a pathname; `fallback` (the furnace's name) for a route outside the navigation. */
export function headingFor(pathname: string, fallback = 'V-OptimAIse'): PageHeading {
	const path = normalise(pathname);
	const item = navItemFor(path);
	const group = item && NAV.find((g) => g.items.some((i) => i === item || (i.children ?? []).includes(item)));
	if (item && group) return { group: group.label, title: item.title, subtitle: item.subtitle };
	const extra = EXTRA_TITLES[path];
	return extra ? { title: extra.title, subtitle: extra.subtitle } : { title: fallback };
}
