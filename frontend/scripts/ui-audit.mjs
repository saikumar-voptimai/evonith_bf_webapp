#!/usr/bin/env node
/**
 * UI audit of the built SPA (SV-0.5, #274; sign-in SV-0.4, #273): axe-core on every page at 1920x1080, 1366x768,
 * 768x1024 and 390x844, horizontal overflow, keyboard and dialog behaviour, sign-in, role guard and sign-out, and
 * screenshots.
 *
 *   pnpm build && pnpm audit:ui                 # serves build/ with `vite preview`
 *   pnpm audit:ui --base http://127.0.0.1:5173  # audits a running server instead
 *   pnpm audit:ui --out ../audit-shots
 *
 * Needs Playwright with Chromium (`pnpm dlx playwright install chromium` on a dev machine). The script answers
 * /api/health, /api/stream, /api/auth/* (account `auditor`, password `correct-horse`), /api/admin/audit
 * (`scripts/fixtures/audit-page.json`, checked against the API model by tests/test_api_admin.py), /api/admin/calibration
 * (`scripts/fixtures/calibration-console.json`, checked by tests/test_api_calibration.py), /api/admin/users, /hoppers and
 * /burden (`scripts/fixtures/plant-admin.json`, checked by tests/test_api_plant_admin.py), /api/admin/learn
 * (`scripts/fixtures/learn-console.json`, checked by tests/test_api_learn.py) and the STRATA page's
 * /api/strata/* (`strata-mock.mjs`), /api/version and the Live Twin's reads (`src/lib/twin/fixtures/payloads.ts`, moved
 * to the present; Node >= 22.18 strips its types) itself, so the audit does not need the twin-api. Pages whose reads are
 * not mocked (`mocked: false` in ROUTES) are audited in their error state: every other /api read is answered with a
 * 503 problem and listed as unmocked; on a mocked page such a read is a failure. Exit code 1 on a critical or serious
 * axe violation, a horizontal overflow, a console error or a failed behaviour check.
 */
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { strataMock } from './strata-mock.mjs';
import { traceFixture } from './trace-fixture.mjs';
import * as twinPayloads from '../src/lib/twin/fixtures/payloads.ts';
import { sampleLiveInputs } from '../src/lib/inputs/sample.ts';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const AXE = require.resolve('axe-core/axe.min.js');
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

const argv = process.argv.slice(2);
const arg = (name, fallback) => {
	const i = argv.indexOf(`--${name}`);
	return i >= 0 && argv[i + 1] ? argv[i + 1] : fallback;
};
const OUT = resolve(arg('out', join(ROOT, '.audit')));
// Page of GET /api/admin/audit: a changed, a list-item, a created, a details-only and a deleted entry (SV-4.1, #304).
const AUDIT_PAGE = JSON.parse(readFileSync(join(ROOT, 'scripts', 'fixtures', 'audit-page.json'), 'utf8'));
// GET /api/admin/calibration: today's calibration with its mask, an earlier fallback day, three Jacobian files, two runs
// (SV-4.6, #309).
const CALIBRATION = JSON.parse(
	readFileSync(join(ROOT, 'scripts', 'fixtures', 'calibration-console.json'), 'utf8')
);
// GET /api/admin/users, /hoppers, /burden: three accounts, three hopper and three burden snapshots, one of them later
// (SV-4.7, #310).
const PLANT_ADMIN = JSON.parse(readFileSync(join(ROOT, 'scripts', 'fixtures', 'plant-admin.json'), 'utf8'));
// GET /api/admin/learn: a shadow run with an evaluated gate, the last 60 evidence days of the trajectories and proposal
// items in every state (SV-4.5, #308).
const LEARN = JSON.parse(readFileSync(join(ROOT, 'scripts', 'fixtures', 'learn-console.json'), 'utf8'));
// The Blend Mix Optimiser's plan (SV-7.4, #327): the recorded Step 2 run of page 11's case report
// (`src/lib/optimiser/fixtures/result.json`, checked by tests/test_api_optimiser.py), moved to the present.
const OPTIMISER = JSON.parse(
	readFileSync(join(ROOT, 'src', 'lib', 'optimiser', 'fixtures', 'result.json'), 'utf8')
);
const PORT = 4179;
let base = arg('base', null);

// The phone width is a page viewport like the others (13 Nov 2026): measured only on the catalogue before, a panel
// header of controls that did not wrap pushed Furnace status and FurnaceMind sideways on a phone unnoticed.
const VIEWPORTS = [
	{ name: '1920x1080', width: 1920, height: 1080 },
	{ name: '1366x768', width: 1366, height: 768 },
	{ name: '768x1024', width: 768, height: 1024 },
	{ name: '390x844', width: 390, height: 844 }
];
// `/` redirects to /status (SV-7.2, #325) and is checked below, not listed here: every entry must land on its path.
const ROUTES = [
	{ name: 'models', path: '/models' },
	{ name: 'live-twin', path: '/admin/live-twin' },
	{ name: 'trace', path: '/admin/trace' },
	{ name: 'strata', path: '/admin/strata' },
	{ name: 'catalogue', path: '/dev/components' },
	{ name: 'admin', path: '/admin' },
	{ name: 'admin-audit', path: '/admin/audit' },
	{ name: 'admin-calibration', path: '/admin/calibration' },
	{ name: 'admin-users', path: '/admin/users' },
	{ name: 'admin-hoppers', path: '/admin/users?tab=hoppers' },
	{ name: 'admin-burden', path: '/admin/users?tab=burden' },
	{ name: 'admin-validation', path: '/admin/validation' },
	{ name: 'ai-control', path: '/ai-control' },
	{ name: 'ai-control-preferences', path: '/ai-control?tab=preferences' },
	{ name: 'ai-control-feedback', path: '/ai-control?tab=feedback' },
	{ name: 'not-found', path: '/no-such-page' },
	// Reads not mocked: the page's error state (shell, headings, error panels) is audited.
	{ name: 'forge', path: '/admin/forge', mocked: false },
	{ name: 'status', path: '/status', mocked: false },
	{ name: 'reports', path: '/reports', mocked: false },
	{ name: 'furnacemind', path: '/furnacemind', mocked: false },
	{ name: 'furnacemind-skills', path: '/furnacemind/skills', mocked: false },
	{ name: 'furnacemind-tasks', path: '/furnacemind/tasks', mocked: false },
	{ name: 'optimiser', path: '/optimiser', mocked: false },
	{ name: 'admin-facts', path: '/admin/facts', mocked: false },
	{ name: 'admin-what-if', path: '/admin/what-if', mocked: false },
	{ name: 'admin-burnt-vs-charged', path: '/admin/burnt-vs-charged', mocked: false },
	{ name: 'admin-jobs', path: '/admin/jobs', mocked: false }
];

const HOUR_MS = 3_600_000;
const ISO_TIME = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})$/;
/** `value` with every ISO date-time moved by `ms` (recorded payloads made current). */
function shifted(value, ms) {
	if (typeof value === 'string' && ISO_TIME.test(value))
		return new Date(Date.parse(value) + ms).toISOString();
	if (Array.isArray(value)) return value.map((v) => shifted(v, ms));
	if (value && typeof value === 'object')
		return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, shifted(v, ms)]));
	return value;
}
const AXE_TAGS = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'];

const failures = [];
const report = { pages: [], checks: [] };

function fail(message) {
	failures.push(message);
	console.error(`FAIL ${message}`);
}

async function startPreview() {
	// Bound to the address the audit opens: `localhost` resolves to ::1 first on hosts such as the GitHub runners, and
	// a server on [::1] refuses the connection to 127.0.0.1. Vite's CLI runs on this Node directly: `spawn('pnpm')`
	// fails with ENOENT on Windows (pnpm is a .cmd shim), and a shell in between would outlive `kill()`.
	const vite = join(ROOT, 'node_modules', 'vite', 'bin', 'vite.js');
	const args = [vite, 'preview', '--host', '127.0.0.1', '--port', String(PORT), '--strictPort'];
	const proc = spawn(process.execPath, args, {
		cwd: ROOT,
		stdio: ['ignore', 'pipe', 'pipe']
	});
	await new Promise((ok, bad) => {
		const timer = setTimeout(() => bad(new Error('vite preview did not start in 30 s')), 30_000);
		proc.stdout.on('data', (chunk) => {
			if (String(chunk).includes(String(PORT))) {
				clearTimeout(timer);
				ok();
			}
		});
		proc.on('exit', (code) => bad(new Error(`vite preview exited with ${code}`)));
	});
	return proc;
}

async function axe(page, label) {
	await page.addScriptTag({ path: AXE });
	const result = await page.evaluate(
		async (tags) =>
			await window.axe.run(document, { runOnly: { type: 'tag', values: tags }, resultTypes: ['violations'] }),
		AXE_TAGS
	);
	const violations = result.violations.map((v) => ({
		id: v.id,
		impact: v.impact,
		help: v.help,
		nodes: v.nodes.length,
		targets: v.nodes.slice(0, 4).map((n) => n.target.join(' '))
	}));
	for (const v of violations) {
		const line = `${label}: axe ${v.impact} ${v.id} (${v.nodes}) ${v.help} -> ${v.targets.join(' | ')}`;
		if (v.impact === 'critical' || v.impact === 'serious') fail(line);
		else console.warn(`WARN ${line}`);
	}
	return violations;
}

async function overflow(page, label) {
	const o = await page.evaluate(() => ({
		scroll: document.documentElement.scrollWidth,
		inner: window.innerWidth
	}));
	if (o.scroll > o.inner) fail(`${label}: horizontal overflow, scrollWidth ${o.scroll} > ${o.inner}`);
	return o;
}

async function settle(page) {
	await page.evaluate(() => document.fonts.ready);
	await page.waitForTimeout(250);
}

async function check(name, fn) {
	try {
		await fn();
		report.checks.push({ name, ok: true });
		console.log(`ok   ${name}`);
	} catch (e) {
		report.checks.push({ name, ok: false, error: String(e) });
		fail(`${name}: ${e instanceof Error ? e.message : e}`);
	}
}

function expect(cond, message) {
	if (!cond) throw new Error(message);
}

const preview = base ? null : await startPreview();
base ??= `http://127.0.0.1:${PORT}`;
mkdirSync(OUT, { recursive: true });

// Every /api read without a mock (Playwright tries the routes registered last first) is answered with a 503 problem
// and kept here (URL -> path). `current` is the ROUTES entry being audited (null during the behaviour checks).
let current = null;
const unmocked = new Map();

const browser = await chromium.launch();
try {
	const context = await browser.newContext({ deviceScaleFactor: 1, reducedMotion: 'reduce' });
	await context.route(/\/api\//, (route) => {
		const url = route.request().url();
		const path = new URL(url).pathname;
		unmocked.set(url, path);
		if (current && current.mocked !== false) fail(`${current.label}: unmocked read ${path}`);
		return route.fulfill({
			status: 503,
			contentType: 'application/problem+json',
			body: JSON.stringify({
				type: 'about:blank',
				title: '503',
				status: 503,
				detail: 'Not mocked by the UI audit.'
			})
		});
	});
	await context.route('**/api/version', (route) =>
		route.fulfill({
			status: 200,
			contentType: 'application/json',
			body: JSON.stringify({
				version: '0.1.0',
				release: 'v0.1.0-audit',
				git_sha: '0000000',
				environment: 'audit',
				python: '3.12',
				started_at: new Date(Date.now() - 2 * HOUR_MS).toISOString(),
				installed_at: null,
				frontend_build: null
			})
		})
	);
	// Live Twin (SV-1.9, #289): the recorded payloads of its Vitest suite, moved to the present.
	const twinShift = Date.now() - twinPayloads.NOW_MS;
	const twinBodies = {
		now: twinPayloads.twinNow,
		series: twinPayloads.series,
		transit: twinPayloads.transit,
		alarms: twinPayloads.alarms,
		'hot-metal': twinPayloads.hotMetal,
		window: twinPayloads.snapshot
	};
	await context.route(/\/api\/twin\/(now|series|transit|alarms|hot-metal|window)(\?.*)?$/, (route) => {
		const key = new URL(route.request().url()).pathname.split('/').pop();
		return route.fulfill({
			status: 200,
			contentType: 'application/json',
			body: JSON.stringify(shifted(twinBodies[key], twinShift))
		});
	});
	await context.route('**/api/optimiser/latest', (route) =>
		route.fulfill({
			status: 200,
			contentType: 'application/json',
			body: JSON.stringify(shifted(twinPayloads.plan, twinShift))
		})
	);
	await context.route(/\/api\/stream\/recent(\?.*)?$/, (route) => {
		const at = new Date().toISOString();
		const events = [
			{ id: '0-1', type: 'live.status', at, data: shifted(twinPayloads.liveStatus, twinShift) },
			{ id: '0-2', type: 'forecast.si', at, data: shifted(twinPayloads.siForecast, twinShift) }
		];
		return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(events) });
	});
	await context.route('**/api/health', (route) =>
		route.fulfill({
			status: 200,
			contentType: 'application/json',
			body: '{"status":"ok","service":"twin-api"}'
		})
	);
	// Event stream mock: one heartbeat per connection; the EventSource reconnects after `retry` (SV-0.7, #276).
	await context.route(/\/api\/stream(\?.*)?$/, (route) => {
		const at = new Date().toISOString();
		const beat = JSON.stringify({ id: '0-0', type: 'heartbeat', at, data: { at } });
		return route.fulfill({
			status: 200,
			headers: { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' },
			body: `retry: 3000\n\nevent: heartbeat\ndata: ${beat}\n\n`
		});
	});
	// Blend & Fuel Optimiser (SV-7.4, #327): the case report's Step 2 run as the shift's run (scheduled, with a certainty
	// tier) and as a page run made 1 h later (held shaft efficiency, accepted), the live-inputs sample.
	const bmoShift = Date.now() - 2 * HOUR_MS - Date.parse(OPTIMISER.step2.finished_at);
	const stepRun = shifted(OPTIMISER.step2, bmoShift);
	const PAGE_RUN_ID = '7d2e4f60-1c3b-4a5d-9e8f-0a1b2c3d4e5f';
	const shiftResult = {
		...stepRun,
		omega_mode: 'strata',
		certainty: 'High',
		plan: {
			...stepRun.plan,
			shaft_efficiency: { ...stepRun.plan.shaft_efficiency, mode: 'blend', certainty: 'High' }
		}
	};
	const pageResult = {
		...stepRun,
		run_id: PAGE_RUN_ID,
		started_at: shifted(stepRun.started_at, HOUR_MS),
		finished_at: shifted(stepRun.finished_at, HOUR_MS)
	};
	const runRef = (res, extra) => ({
		id: res.run_id,
		job_id: null,
		requested_by: 'scheduler',
		status: res.status,
		started_at: res.started_at,
		finished_at: res.finished_at,
		production_t_d: res.plan.production_t_d,
		cost_rs_thm: res.plan.cost.total_rs_thm,
		saving_rs_thm: res.saving_rs_thm,
		coke_kg_thm: res.plan.fuel.coke_dry_kg_thm,
		fuel_rate_kg_thm: res.plan.fuel.fuel_rate_kg_thm,
		decision: null,
		...extra
	});
	const bmoShiftRun = runRef(shiftResult, { trigger: 'schedule', omega_mode: 'strata', certainty: 'High' });
	const bmoPageRun = runRef(pageResult, {
		trigger: 'user',
		requested_by: 'auditor',
		omega_mode: 'fixed',
		certainty: null,
		decision: {
			decision: 'accepted',
			decided_by: 'auditor',
			decided_at: shifted(pageResult.finished_at, 10 * 60_000),
			shift_key: null,
			comment: 'Apply from the next cast'
		}
	});
	const bmoBoard = {
		read_at: new Date().toISOString(),
		implied: {
			production_t_d: OPTIMISER.step1.plan.production_t_d,
			run_id: OPTIMISER.step1.run_id,
			omega_mode: 'strata',
			trigger: 'schedule',
			finished_at: shifted(stepRun.finished_at, 15 * 60_000)
		},
		shift_run: bmoShiftRun,
		latest_run: bmoPageRun,
		recent: [bmoPageRun, bmoShiftRun],
		slag_bands: OPTIMISER.reference.slag_bands.map(({ quantity, low, high }) => ({ quantity, low, high }))
	};
	const json = (route, body) =>
		route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
	await context.route('**/api/bmo/plan', (route) => json(route, bmoBoard));
	await context.route(/\/api\/optimiser\/runs\/[^/]+\/result$/, (route) => {
		const id = new URL(route.request().url()).pathname.split('/').at(-2);
		return json(route, id === PAGE_RUN_ID ? pageResult : shiftResult);
	});
	await context.route(/\/api\/inputs\/live(\?.*)?$/, (route) => json(route, sampleLiveInputs(new Date())));
	// STRATA page (SV-1.12, #292): its three reads answered with generated values.
	await context.route(/\/api\/strata\/(omega|summary|live-point)(\?.*)?$/, (route) =>
		route.fulfill({
			status: 200,
			contentType: 'application/json',
			body: JSON.stringify(strataMock(route.request().url()))
		})
	);
	// Session mock: `auth.role` is the signed-in role, or null when signed out.
	const auth = { role: 'admin' };
	const problem = (route, status, detail) =>
		route.fulfill({
			status,
			contentType: 'application/problem+json',
			body: JSON.stringify({ type: 'about:blank', title: String(status), status, detail })
		});
	const sessionBody = () =>
		JSON.stringify({
			user: { username: 'auditor', role: auth.role, user_id: 'u-audit' },
			expires_at: new Date(Date.now() + 12 * 3600_000).toISOString()
		});
	await context.route('**/api/auth/me', (route) =>
		auth.role
			? route.fulfill({ status: 200, contentType: 'application/json', body: sessionBody() })
			: problem(route, 401, 'Sign in to continue.')
	);
	await context.route('**/api/auth/login', (route) => {
		const body = route.request().postDataJSON();
		if (body?.username !== 'auditor' || body?.password !== 'correct-horse')
			return problem(route, 401, 'Unknown user name or wrong password.');
		auth.role = 'admin';
		return route.fulfill({ status: 200, contentType: 'application/json', body: sessionBody() });
	});
	await context.route('**/api/auth/logout', (route) => {
		auth.role = null;
		return route.fulfill({ status: 204, body: '' });
	});
	// Audit log mock: the fixture page whatever the filters; `auditQueries` keeps each request's query.
	const auditQueries = [];
	await context.route(/\/api\/admin\/audit(\?.*)?$/, (route) => {
		const query = Object.fromEntries(new URL(route.request().url()).searchParams);
		auditQueries.push(query);
		const offset = Number(query.offset ?? 0);
		const body = { ...AUDIT_PAGE, offset, entries: offset > 0 ? [] : AUDIT_PAGE.entries };
		return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
	});
	// Calibration console mock: the fixture, made 3 h ago so that it reads as current.
	await context.route(/\/api\/admin\/calibration(\?.*)?$/, (route) => {
		const madeAt = new Date(Date.now() - 3 * 3600_000).toISOString();
		const body = { ...CALIBRATION, calibration: { ...CALIBRATION.calibration, made_at: madeAt } };
		return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
	});
	// User, hopper and burden admin mock (GET only): the fixture.
	await context.route(/\/api\/admin\/(users|hoppers|burden)(\?.*)?$/, (route) => {
		const key = new URL(route.request().url()).pathname.split('/').pop();
		return route.fulfill({
			status: 200,
			contentType: 'application/json',
			body: JSON.stringify(PLANT_ADMIN[key])
		});
	});
	// Validation console mock: the fixture, its run finished 3 h ago so that it reads as current.
	await context.route(/\/api\/admin\/learn(\?.*)?$/, (route) => {
		const at = new Date(Date.now() - 3 * 3600_000).toISOString();
		const body = { ...LEARN, run: { ...LEARN.run, at } };
		return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
	});
	// TRACE page (SV-1.10, #290): synthetic answers shaped as the API's response models.
	const trace = traceFixture();
	await context.route(/\/api\/trace(\/series|\/agreement)?(\?.*)?$/, (route) => {
		const url = new URL(route.request().url());
		const body = url.pathname.endsWith('/series')
			? trace.series(url.searchParams)
			: url.pathname.endsWith('/agreement')
				? trace.agreement
				: trace.summary;
		return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
	});
	// AI credits (16 Dec 2026): the top bar's badge reads the month on every page; the AI control page its tabs.
	const ai = aiControlFixture();
	await context.route(/\/api\/credits\/summary(\?.*)?$/, (route) =>
		route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(ai.summary) })
	);
	await context.route(/\/api\/credits(\?.*)?$/, (route) =>
		route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(ai.credits) })
	);
	await context.route(/\/api\/credits\/operations(\?.*)?$/, (route) =>
		route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(ai.operations) })
	);
	await context.route(/\/api\/fm\/preferences(\?.*)?$/, (route) =>
		route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(ai.preferences) })
	);
	await context.route(/\/api\/fm\/feedback(\?.*)?$/, (route) =>
		route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(ai.feedback) })
	);
	const page = await context.newPage();
	const consoleErrors = [];
	page.on('console', (m) => {
		// Expected HTTP statuses: the 404 of the not-found route's document and the 401s of the sign-in checks.
		const url = m.location()?.url ?? '';
		const expected = url.endsWith('/no-such-page') || url.includes('/api/auth/') || unmocked.has(url);
		const at = new URL(page.url()).pathname;
		if (m.type() === 'error' && !expected) consoleErrors.push(`${at}: ${m.text()} ${url}`);
	});
	page.on('pageerror', (e) => consoleErrors.push(`${new URL(page.url()).pathname}: ${e}`));

	for (const vp of VIEWPORTS) {
		await page.setViewportSize({ width: vp.width, height: vp.height });
		for (const route of ROUTES) {
			const label = `${route.name}@${vp.name}`;
			current = { ...route, label };
			await page.goto(base + route.path, { waitUntil: 'networkidle' });
			await settle(page);
			const violations = await axe(page, label);
			const o = await overflow(page, label);
			await page.screenshot({
				path: join(OUT, `${route.name}-${vp.name}.png`),
				fullPage: route.name === 'catalogue'
			});
			if (new URL(page.url()).pathname !== new URL(route.path, base).pathname)
				fail(`${label}: landed on ${page.url()}`);
			report.pages.push({ label, violations, overflow: o });
			current = null;
		}
	}

	// Behaviour at 1366x768 on the catalogue.
	await page.setViewportSize({ width: 1366, height: 768 });
	await page.goto(`${base}/dev/components`, { waitUntil: 'networkidle' });
	await settle(page);

	await check('page header shows the shift, the IST clock and the connection', async () => {
		const text = await page.locator('header.header').innerText();
		expect(/Shift [ABC]/.test(text), `no shift in "${text}"`);
		expect(/\d{2}:\d{2}\s+IST/.test(text), `no IST clock in "${text}"`);
		expect(text.includes('Connected'), `no connection state in "${text}"`);
	});

	await check('skip link moves focus to the page', async () => {
		await page.keyboard.press('Tab');
		const skip = await page.evaluate(() => document.activeElement?.textContent?.trim());
		expect(skip === 'Skip to content', `first tab stop is "${skip}"`);
		await page.keyboard.press('Enter');
		expect((await page.evaluate(() => document.activeElement?.id)) === 'main', 'focus did not reach main');
	});

	await check('rail marks the current page; the Admin section marks the current model view', async () => {
		const current = await page.locator('nav[aria-label="Main"] [aria-current="page"]').count();
		expect(current === 0, 'catalogue is not a navigation item, nothing should be current');
		await page.goto(`${base}/models`, { waitUntil: 'networkidle' });
		let label = await page.locator('nav[aria-label="Main"] [aria-current="page"]').innerText();
		expect(label.trim() === 'Models', `current item is "${label}"`);
		await page.goto(`${base}/admin/forge`, { waitUntil: 'networkidle' });
		label = await page.locator('nav[aria-label="Main"] [aria-current="page"]').innerText();
		expect(label.trim() === 'Admin', `current rail item on a model view is "${label}"`);
		const view = await page.locator('nav[aria-label="Admin pages"] [aria-current="page"]').innerText();
		expect(view.trim() === 'FORGE', `current admin view is "${view}"`);
		// Row labels are upper-cased by CSS: compare the text content, not innerText.
		const rows = await page.locator('nav[aria-label="Admin pages"] .row-label').allTextContents();
		expect(
			rows.map((r) => r.trim()).join('|') === 'Admin views|Model views',
			`admin sub-navigation rows are ${JSON.stringify(rows)}`
		);
		await page.goto(`${base}/dev/components`, { waitUntil: 'networkidle' });
		await settle(page);
	});

	await check('the root opens Furnace status (SV-7.2, #325)', async () => {
		await page.goto(`${base}/`, { waitUntil: 'networkidle' });
		await page.waitForURL('**/status');
		const title = await page.locator('header.header h1').innerText();
		expect(title.trim() === 'Furnace status', `landing page title is "${title}"`);
		await page.goto(`${base}/dev/components`, { waitUntil: 'networkidle' });
		await settle(page);
	});

	await check('tabs follow the arrow keys', async () => {
		await page.getByRole('tab', { name: 'Cost' }).focus();
		await page.keyboard.press('ArrowRight');
		expect(
			(await page.getByRole('tab', { name: 'Fuel' }).getAttribute('aria-selected')) === 'true',
			'ArrowRight did not select Fuel'
		);
		await page.keyboard.press('End');
		const last = await page.locator('[role="tab"][aria-selected="true"]').innerText();
		expect(last.trim().startsWith('Charging'), `End selected "${last}" (CO₂ is disabled)`);
		await page.keyboard.press('Home');
	});

	await check('table sorts by a header and reports aria-sort', async () => {
		const header = page.getByRole('columnheader', { name: /Fe/ }).first();
		await header.getByRole('button').click();
		expect((await header.getAttribute('aria-sort')) === 'descending', 'Fe is not sorted descending');
		const first = await page.locator('table').first().locator('tbody tr').first().innerText();
		expect(first.startsWith('Source B pellet'), `first row after sorting by Fe is "${first.slice(0, 30)}"`);
	});

	await check('number input refuses an entry above the maximum', async () => {
		const input = page.getByRole('spinbutton', { name: /Coke rate/ });
		await input.fill('472');
		const describedBy = await input.getAttribute('aria-describedby');
		const msg = await page.locator(`#${describedBy}`).innerText();
		// Value and unit are joined by a no-break space (formatQuantity, UNIT_SPACE).
		expect(msg.includes('The maximum is 450.0\u00a0kg/tHM.'), `message is "${msg}"`);
		expect((await input.getAttribute('aria-invalid')) === 'true', 'aria-invalid not set');
		await page.locator('.inputs').screenshot({ path: join(OUT, 'inputs-error.png') });
		await input.fill('372.5');
		await input.press('ArrowUp');
		expect((await input.inputValue()) === '373.0', `ArrowUp gave ${await input.inputValue()}`);
	});

	await check('modal traps focus, closes on Escape and returns focus', async () => {
		const opener = page.getByRole('button', { name: 'Open confirmation' });
		await opener.click();
		const dialog = page.getByRole('dialog', { name: 'Apply the plan to shift C?' });
		await dialog.waitFor();
		await settle(page);
		await axe(page, 'modal@1366x768');
		await page.screenshot({ path: join(OUT, 'modal-1366x768.png') });
		for (let i = 0; i < 6; i++) await page.keyboard.press('Tab');
		const inside = await page.evaluate(() => !!document.activeElement?.closest('dialog'));
		expect(inside, 'focus left the modal');
		await page.keyboard.press('Escape');
		await dialog.waitFor({ state: 'hidden' });
		const back = await page.evaluate(() => document.activeElement?.textContent?.trim());
		expect(back === 'Open confirmation', `focus returned to "${back}"`);
	});

	await check('drawer opens from the right and closes on the backdrop', async () => {
		await page.getByRole('button', { name: 'Open side panel' }).click();
		const dialog = page.getByRole('dialog', { name: 'Plan assumptions' });
		await dialog.waitFor();
		await settle(page);
		await axe(page, 'drawer@1366x768');
		await page.screenshot({ path: join(OUT, 'drawer-1366x768.png') });
		const box = await dialog.boundingBox();
		expect(box && Math.round(box.x + box.width) === 1366, 'drawer is not at the right edge');
		await page.mouse.click(40, 400);
		await dialog.waitFor({ state: 'hidden' });
	});

	await check('notifications appear and close', async () => {
		await page.getByRole('button', { name: 'Critical', exact: true }).click();
		await page.getByRole('button', { name: 'Success', exact: true }).click();
		const region = page.getByRole('region', { name: 'Notifications', exact: true });
		await region.waitFor();
		await settle(page);
		await page.screenshot({ path: join(OUT, 'toasts-1366x768.png') });
		await axe(page, 'toasts@1366x768');
		await page.getByRole('button', { name: 'Close notification: Optimiser failed' }).click();
		await page.getByRole('button', { name: 'Close notification: Plan saved' }).click();
		await region.waitFor({ state: 'detached' });
	});

	await check('job button runs through queued and running', async () => {
		const run = page.locator('.job').first().locator('button.run');
		await run.click();
		await page.waitForTimeout(400);
		expect((await run.innerText()).includes('Queued'), 'not queued');
		await page.waitForTimeout(3000);
		const text = await run.innerText();
		expect(/Running \d+ %/.test(text), `running label is "${text}"`);
		await page
			.locator('.job')
			.first()
			.screenshot({ path: join(OUT, 'job-running.png') });
	});

	// Charts and schematic (SV-0.6, #275).
	await check('72 h coke chart renders within 100 ms', async () => {
		const host = page.locator('[data-chart="coke-72h"][data-render-ms]');
		await host.waitFor({ timeout: 15_000 });
		const ms = Number(await host.getAttribute('data-render-ms'));
		report.renderMs = ms;
		expect(ms < 100, `rendered in ${ms} ms`);
	});

	await check('chart legend toggles a series and the table view lists every value', async () => {
		const panel = page.locator('[data-chart="coke-72h"]');
		const forge = panel.getByRole('button', { name: 'FORGE, modelled' });
		await forge.click();
		expect((await forge.getAttribute('aria-pressed')) === 'false', 'FORGE still shown');
		await forge.click();
		await panel.getByRole('button', { name: 'Table' }).click();
		const rows = await panel.locator('table tbody tr').count();
		expect(rows === 72, `table view has ${rows} rows, expected 72 hours`);
		await settle(page);
		await axe(page, 'chart-table@1366x768');
		await panel.getByRole('button', { name: 'Chart' }).click();
		await panel.locator('[data-render-ms]').first().waitFor();
	});

	await check('schematic zone highlights its readings', async () => {
		const tuyere = page.getByRole('button', { name: 'Tuyere', exact: true });
		await tuyere.click();
		expect((await tuyere.getAttribute('aria-pressed')) === 'true', 'zone not selected');
		const on = await page.locator('.schematic .callout.on').count();
		expect(on === 3, `${on} callouts highlighted, expected 3 (blast temperature, RAFT, blast pressure)`);
		await page
			.locator('section.panel', { has: page.getByRole('heading', { name: 'Furnace schematic' }) })
			.screenshot({ path: join(OUT, 'schematic-tuyere-1366x768.png') });
		await tuyere.click();
	});

	await check('catalogue fits a 390 px phone; the schematic lists its readings', async () => {
		await page.setViewportSize({ width: 390, height: 844 });
		await page.goto(`${base}/dev/components`, { waitUntil: 'networkidle' });
		await settle(page);
		const label = 'catalogue@390x844';
		report.pages.push({ label, violations: await axe(page, label), overflow: await overflow(page, label) });
		await page.screenshot({ path: join(OUT, 'catalogue-390x844.png'), fullPage: true });
		const readings = await page.locator('.schematic.compact .readings li').count();
		expect(readings === 8, `${readings} readings in the compact schematic, expected 8`);
		const endLabels = await page
			.locator('[data-chart="coke-72h"] svg text')
			.filter({ hasText: /^TRACE / })
			.count();
		expect(endLabels === 0, 'end labels drawn on a 390 px chart');
		await page.setViewportSize({ width: 1366, height: 768 });
		await page.goto(`${base}/dev/components`, { waitUntil: 'networkidle' });
		await settle(page);
	});

	await check('rail collapses to icons and keeps accessible names', async () => {
		await page.getByRole('button', { name: 'Collapse navigation' }).click();
		await settle(page);
		const width = await page.locator('.rail-slot').evaluate((el) => el.getBoundingClientRect().width);
		expect(width <= 70, `collapsed rail is ${width}px wide`);
		expect(await page.getByRole('link', { name: 'Models' }).isVisible(), 'Models link not visible');
		await page.screenshot({ path: join(OUT, 'rail-collapsed-1366x768.png') });
		await axe(page, 'rail-collapsed@1366x768');
		await page.getByRole('button', { name: 'Expand navigation' }).click();
	});

	await check('navigation drawer replaces the rail below 1024 px', async () => {
		await page.setViewportSize({ width: 768, height: 1024 });
		await page.goto(`${base}/admin/trace`, { waitUntil: 'networkidle' });
		await settle(page);
		expect(!(await page.locator('.rail-slot').isVisible()), 'rail visible at 768 px');
		await page.getByRole('button', { name: 'Open navigation' }).click();
		const dialog = page.getByRole('dialog', { name: 'V-OptimAIse' });
		await dialog.waitFor();
		await settle(page);
		await axe(page, 'nav-drawer@768x1024');
		await page.screenshot({ path: join(OUT, 'nav-drawer-768x1024.png') });
		await dialog.getByRole('link', { name: 'Models' }).click();
		await page.waitForURL('**/models');
		await dialog.waitFor({ state: 'hidden' });
	});

	await check('a user sees the client pages in the rail and no model view (SV-7.2, #325)', async () => {
		auth.role = 'user';
		try {
			await page.setViewportSize({ width: 1366, height: 768 });
			await page.goto(`${base}/status`, { waitUntil: 'networkidle' });
			await settle(page);
			const rail = page.locator('nav[aria-label="Main"] .groups');
			const labels = (await rail.getByRole('link').allInnerTexts()).map((t) => t.trim());
			const want = [
				'Furnace status',
				'Shift reports',
				'FurnaceMind',
				'Skills',
				'Scheduled jobs',
				'AI control',
				'Blend & Fuel Optimiser',
				'Models'
			];
			expect(labels.join('|') === want.join('|'), `a user's rail is ${JSON.stringify(labels)}`);
			// Group labels are upper-cased by CSS: compare the text content, not innerText.
			const groups = (await rail.locator('.group-label').allTextContents()).map((t) => t.trim());
			expect(
				groups.join('|') === 'Furnace|Optimisers|Digital twin',
				`a user's groups are ${JSON.stringify(groups)}`
			);
			await page.goto(`${base}/admin/trace`, { waitUntil: 'networkidle' });
			await settle(page);
			const text = await page.locator('main').innerText();
			expect(
				text.includes('The Admin pages are for administrators.'),
				`a model view shows a user "${text.slice(0, 80)}"`
			);
			await axe(page, 'model-view-403@1366x768');
			await page.screenshot({ path: join(OUT, 'model-view-403-1366x768.png') });
		} finally {
			auth.role = 'admin';
		}
	});

	await check(
		'audit viewer asks for 30 IST days of 50 entries and shows an entry before and after',
		async () => {
			await page.setViewportSize({ width: 768, height: 1024 });
			auditQueries.length = 0;
			await page.goto(`${base}/admin/audit`, { waitUntil: 'networkidle' });
			await settle(page);
			const q = auditQueries.at(-1);
			expect(q, 'no request to /api/admin/audit');
			const days = (Date.parse(q.until) - Date.parse(q.since)) / 86_400_000;
			const since = new Date(q.since);
			expect(days === 30, `period of ${days} days, expected 30`);
			expect(since.getUTCHours() === 18 && since.getUTCMinutes() === 30, `since ${q.since} is not 00:00 IST`);
			expect(q.limit === '50' && q.offset === '0', `limit ${q.limit}, offset ${q.offset}`);

			const table = page.getByRole('table', { name: 'Audit log entries, newest first' });
			const records = await table.locator('tbody tr').allInnerTexts();
			const want = [
				'2 fields changed',
				'1 field changed',
				'Created, 3 fields',
				'Details only',
				'Deleted, 3 fields'
			];
			expect(
				records.length === want.length && want.every((w, i) => records[i].includes(w)),
				`records ${JSON.stringify(records.map((r) => r.replace(/\s+/g, ' ')))}`
			);
			const pager = (await page.locator('.pager').innerText()).trim();
			expect(pager === '5 entries', `pager reads "${pager}"`);

			await page.getByRole('button', { name: /^Open entry 105,/ }).click();
			const drawer = page.getByRole('dialog', { name: 'Entry 105: facts.edit' });
			await drawer.waitFor();
			await settle(page);
			const label = 'audit-drawer@768x1024';
			report.pages.push({ label, violations: await axe(page, label), overflow: await overflow(page, label) });
			await page.screenshot({ path: join(OUT, 'audit-drawer-768x1024.png') });
			const diff = drawer.getByRole('table', { name: 'Fields changed by entry 105' });
			const rows = await diff.locator('tbody tr').allInnerTexts();
			const flat = rows.map((r) => r.replace(/\s+/g, ' ').trim());
			expect(
				flat.length === 2 && flat[0] === 'overlay.ASM-08.value Changed 190 185.5',
				`changed fields ${JSON.stringify(flat)}`
			);
			expect(flat[1] === 'note Added — PCI trial on shift B', `added field "${flat[1]}"`);
			await page.keyboard.press('Escape');
			await drawer.waitFor({ state: 'hidden' });
			const back = await page.evaluate(() => document.activeElement?.getAttribute('aria-label') ?? '');
			expect(back.startsWith('Open entry 105,'), `focus returned to "${back}"`);

			await page.getByRole('button', { name: /^Open entry 102,/ }).click();
			const details = page.getByRole('dialog', { name: 'Entry 102: plan.decide' });
			await details.waitFor();
			const text = await details.innerText();
			expect(
				text.includes('No values recorded'),
				'details-only entry does not say that no values are recorded'
			);
			expect(text.includes('Apply from 14:00'), 'details-only entry does not show its comment');
			await details.getByRole('button', { name: 'Close', exact: true }).first().click();
			await details.waitFor({ state: 'hidden' });
		}
	);

	await check('signed-out visit goes to the sign-in page and back', async () => {
		auth.role = null;
		await page.setViewportSize({ width: 1366, height: 768 });
		await page.goto(`${base}/admin/strata`, { waitUntil: 'networkidle' });
		await page.waitForURL('**/login?next=%2Fadmin%2Fstrata');
		await settle(page);
		for (const vp of VIEWPORTS) {
			await page.setViewportSize({ width: vp.width, height: vp.height });
			await settle(page);
			const label = `login@${vp.name}`;
			report.pages.push({ label, violations: await axe(page, label), overflow: await overflow(page, label) });
			await page.screenshot({ path: join(OUT, `login-${vp.name}.png`) });
		}
		await page.setViewportSize({ width: 1366, height: 768 });
		await page.getByLabel('User name').fill('auditor');
		await page.getByLabel('Password', { exact: true }).fill('wrong');
		await page.getByRole('button', { name: 'Sign in' }).click();
		const alert = page.getByRole('alert');
		await alert.getByText('Unknown user name or wrong password.').waitFor();
		await page.screenshot({ path: join(OUT, 'login-refused-1366x768.png') });
		expect(
			(await page.getByLabel('Password', { exact: true }).inputValue()) === '',
			'password field kept the refused password'
		);
		await page.getByLabel('Password', { exact: true }).fill('correct-horse');
		await page.getByRole('button', { name: 'Sign in' }).click();
		await page.waitForURL('**/admin/strata');
		const current = await page.locator('nav[aria-label="Admin pages"] [aria-current="page"]').innerText();
		expect(current.trim() === 'STRATA', `after sign-in the current page is "${current}"`);
	});

	await check('the Admin pages refuse a supervisor', async () => {
		auth.role = 'supervisor';
		await page.goto(`${base}/status`, { waitUntil: 'networkidle' });
		expect(
			(await page.getByRole('link', { name: 'Admin' }).count()) === 0,
			'Admin link shown to a supervisor'
		);
		await page.goto(`${base}/admin`, { waitUntil: 'networkidle' });
		await settle(page);
		const text = await page.locator('main').innerText();
		expect(
			text.includes('The Admin pages are for administrators.'),
			`admin page shows "${text.slice(0, 80)}"`
		);
		await axe(page, 'admin-403@1366x768');
		await page.screenshot({ path: join(OUT, 'admin-403-1366x768.png') });
	});

	await check('sign-out ends the session and shows the sign-in page', async () => {
		auth.role = 'admin';
		await page.goto(`${base}/admin/forge`, { waitUntil: 'networkidle' });
		await page.getByRole('button', { name: /account menu/ }).click();
		await page.getByRole('button', { name: 'Sign out' }).click();
		await page.waitForURL('**/login');
		expect(auth.role === null, 'logout was not called');
	});

	await check('no console errors', async () => {
		const counts = new Map();
		for (const e of consoleErrors) counts.set(e.slice(0, 400), (counts.get(e.slice(0, 400)) ?? 0) + 1);
		const lines = [...counts].slice(0, 20).map(([e, n]) => `${n} x ${e}`);
		expect(consoleErrors.length === 0, `${consoleErrors.length} errors: ${lines.join(' | ')}`);
	});
} finally {
	await browser.close();
	preview?.kill('SIGTERM');
}

report.unmocked = [...new Set(unmocked.values())].sort();
writeFileSync(join(OUT, 'report.json'), JSON.stringify({ ...report, failures }, null, 2));
if (report.unmocked.length) console.log(`unmocked reads (503): ${report.unmocked.join(', ')}`);
const total = report.pages.reduce((n, p) => n + p.violations.length, 0);
console.log(
	`\n${report.pages.length} page views, ${total} axe findings, ${report.checks.length} checks, ${failures.length} failures`
);
console.log(`Screenshots and report: ${OUT}`);
process.exit(failures.length ? 1 : 0);

/** AI control page (16 Dec 2026): a month part used, the work behind it, two preferences and two ratings. */
function aiControlFixture() {
	const now = Date.now();
	const at = (hoursAgo) => new Date(now - hoursAgo * HOUR_MS).toISOString();
	const summary = {
		configured: true,
		mode: 'enforce',
		account: 'plant',
		month: at(0).slice(0, 7),
		total: 10000,
		used: 1588.42,
		left: 8411.58,
		pct_used: 15.88,
		status: 'ok',
		resets_at: new Date(now + 15 * 24 * HOUR_MS).toISOString(),
		waiting: 0
	};
	const operations = [
		{ id: 3, key: 'chat:c1:2', feature: 'chat', label: 'Question', status: 'complete', at: at(1), who: 'auditor',
			calls: 3, searches: 1, credits: 1.18, level: 'Medium', title: 'Why did the fuel rate go up in shift B?',
			href: '/furnacemind?c=c1' },
		{ id: 2, key: 'fmrun:41', feature: 'fm.task', label: 'Scheduled job', status: 'complete', at: at(3),
			who: 'auditor', calls: 5, searches: 0, credits: 1.84, level: 'Medium', title: 'Job: Shift handover note',
			href: '/furnacemind/tasks?task=t1&run=41' },
		{ id: 1, key: 'feedback:7:1', feature: 'feedback.review', label: 'Feedback check', status: 'complete',
			at: at(5), who: 'auditor', calls: 1, searches: 0, credits: 0.02, level: 'Low',
			title: 'Feedback check: Always give rates in kg/tHM', href: '/ai-control?tab=feedback' }
	]; // prettier-ignore
	const credits = {
		summary,
		by_feature: [
			{ feature: 'chat', label: 'Questions', times: 1210, refused: 0, credits: 1307.4 },
			{ feature: 'fm.task', label: 'Scheduled jobs', times: 144, refused: 0, credits: 264.96 },
			{ feature: 'report.narrative', label: 'Shift report narratives', times: 45, refused: 0, credits: 15.9 },
			{ feature: 'feedback.review', label: 'Feedback checks', times: 8, refused: 0, credits: 0.16 }
		],
		by_day: Array.from({ length: 14 }, (_, i) => ({
			date: new Date(now - (13 - i) * 24 * HOUR_MS).toISOString().slice(0, 10),
			credits: 80 + ((i * 37) % 60)
		})),
		by_person: [
			{ person: 'auditor', times: 900, credits: 1100.2 },
			{ person: 'operator', times: 507, credits: 488.22 }
		],
		rates: {
			version: 1,
			search_per_unit: 0.1,
			levels: [
				{ level: 'Low', label: 'Fast', per_1k_input: 0.01, per_1k_output: 0.06, minimum: 0.02, typical_question: 0.43 },
				{ level: 'Medium', label: 'Medium', per_1k_input: 0.025, per_1k_output: 0.15, minimum: 0.02, typical_question: 1.08 },
				{ level: 'High', label: 'High reasoning', per_1k_input: 0.1, per_1k_output: 0.6, minimum: 0.02, typical_question: 4.31 }
			]
		}, // prettier-ignore
		entries: [
			{ at: new Date(now - 15 * 24 * HOUR_MS).toISOString(), kind: 'grant', credits: 10000, actor: null,
				note: 'Monthly credits' }
		] // prettier-ignore
	};
	const pref = (id, scope, text, extra = {}) => ({
		id, scope, owner: scope === 'plant' ? null : 'auditor', text, active: true, source: 'manual', source_note: '',
		created_by: 'auditor', created_at: at(48), updated_by: 'auditor', updated_at: at(48), editable: true, ...extra
	}); // prettier-ignore
	const preferences = {
		personal: [
			pref(2, 'personal', 'Give fuel and coke rates in kg/tHM, rounded to one decimal.', {
				source: 'feedback',
				source_note: 'From your feedback on 15 Dec 2026, answer to “Show the fuel rate for shift B”'
			}),
			pref(3, 'personal', 'Keep answers short: three lines and a table where useful.', { active: false })
		],
		plant: [pref(1, 'plant', 'Write times in IST on the 24-hour clock.')],
		max_personal: 20,
		max_plant: 30,
		text_chars: 300,
		can_edit_plant: true
	};
	const feedback = [
		{ conversation_id: 'c1', seq: 2, question: 'Show the fuel rate for shift B', rating: 'down',
			comment: 'Always give rates in kg/tHM, rounded to one decimal.', author: 'auditor', updated_at: at(20),
			href: '/furnacemind?c=c1',
			review: { decision: 'preference', reason: 'A wish for every answer.', preference_id: 2,
				preference_text: 'Give fuel and coke rates in kg/tHM, rounded to one decimal.', at: at(20), credits: 0.02 } },
		{ conversation_id: 'c2', seq: 4, question: 'Thermal Watch', rating: 'up', comment: '', author: 'auditor',
			updated_at: at(30), href: '/furnacemind?c=c2', review: null }
	]; // prettier-ignore
	return { summary, credits, operations: { operations, next_before: null }, preferences, feedback };
}
