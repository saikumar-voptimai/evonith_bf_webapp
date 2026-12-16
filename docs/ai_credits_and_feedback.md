# AI credits, answer feedback and preferences: how they will work

This document covers four pieces of work, all for the Svelte app only:

1. **What the app sends to the AI model today.** This is the check you asked for: feedback, preferences and tool
   errors.
2. **Credits.** A monthly budget of **10,000 credits**, kept **only in Neon** (a `billing` schema of its own), used
   up by AI model calls **and** embedding searches.
3. **Feedback and preferences.** Thumbs up or down under each answer, with a note on thumbs down. The feedback goes
   into the next answer, and an AI check turns general feedback into a saved **preference** that every AI answer
   uses.
4. **UAT.** Everything is merged into UAT locally and **not pushed**.

Streamlit is ignored throughout: no new code depends on it, and nothing new is added to it. Part F lists what the
coming Streamlit removal must watch for.

Approved 16 Dec 2026. The `billing` schema was created on Neon the same day (`billing_0001`).

**Built and checked, 16 Dec 2026.** Live on the demo (account `demo`):

- **A Medium question with a document search** used 3 model calls and 1 search, **0.79 credits** in all
  (0.19 + 0.21 + 0.10 + 0.29). No model id appeared in the operation.
- **A general thumbs-down note** ("Always end every answer with the line 'End of note.'") was saved as a preference.
  The check used 0.02 credits, and the next answer ended with that line.
- **A specific note** ("I wanted the coke rate per shift") stayed in the conversation only.
- **The month set to what was used:** the next question was refused with the plain message. The month was then set
  back to 10,000. The journal shows the grant and the two changes.

Two changes from the plan:

- A note is shown as *being checked* for at most 5 minutes after it is saved. After that (for example, the worker
  was not running) it simply reads *noted*.
- The job's owner rates only the run's final answer.

---

## Part A. What the Svelte app sends to the AI model today

| Input to the model | Today | After this work |
|---|---|---|
| The conversation's last 8 messages | ✅ Question and answer **text** only | ✅ Same |
| A tool error in the **same** answer | ✅ The model sees "Tool X failed: …" and can try another way | ✅ Same |
| Tool errors of the **previous** answer | ❌ Not sent. Only the answer's text is replayed, so after "try again" the model does not know what failed | ✅ A short note of the tools that failed in the previous answer |
| Recent tool errors of all users (file `tool_errors.md`, last 2,500 characters) | ⚠️ Sent with ordinary questions, not with skill buttons. Only errors that a tool catches itself are written; errors the agent catches are missed | ✅ Kept. Errors the agent catches are added too, with repeats removed |
| Thumbs up or down and comments | ❌ **Saved and shown, but never sent to the model** | ✅ Sent to the next answers in the same conversation; general ones become preferences |
| User preferences or long-term memory | ❌ **None.** Page 7 (Streamlit) had a conversation summary, long-term memory and "feedback lessons"; none of them were brought to the Svelte app | ✅ **Preferences** (personal and plant-wide) in every AI answer |
| Shift-report narrative, optimiser commentary, scheduled jobs | ❌ Fixed prompts with no feedback or preferences | ✅ Preferences included; a job's next run also gets the feedback on its previous run |

**A defect found along the way.** The tool `search_shift_history` calls an `embed` method that the local embedding
client does not have (`agents/memory/vector_store.py:154, 189`), so it most likely fails every time. It will be
fixed, since embedding searches are now charged.

---

## Part B. Credits

### B1. What is charged

| Activity | Charged? |
|---|---|
| A chat question or a quick-skill button | **Yes**: every model call in it |
| A scheduled-job run | **Yes**: every skill step and the final combining step |
| The narrative of a shift report | **Yes** |
| Optimiser commentary | **Yes** |
| The AI check of a feedback note (Part C) | **Yes**, a small amount |
| **A search of uploaded documents** (`search_knowledge_docs`, cloud embeddings) | **Yes**, a fixed amount per search |
| **A search of shift history** (`search_shift_history`, local embeddings) | **Yes**, the same fixed amount per search |
| Optimiser runs, twin, forecasts, charts, data fetches | No: no AI model is used |
| A model call that failed (rate limit, timeout) | No. A retry that succeeds is charged once |

### B2. How a model call is priced

The model reads **input tokens** (instructions, tool list, conversation, data) and writes **output tokens** (the
answer and its thinking). One token is about 4 characters. The provider reports both counts with every answer.

```
credits of a call = input tokens  ÷ 1,000 × input rate
                  + output tokens ÷ 1,000 × output rate
                  (at least 0.02 per call, rounded to 0.01)
```

**Rate card** (sized so that a typical Medium question costs about 1 credit):

| Level | Input, per 1,000 tokens | Output, per 1,000 tokens | Typical question |
|---|---|---|---|
| **Fast** | 0.01 | 0.06 | about 0.4 credit |
| **Medium** | 0.025 | 0.15 | about 1.1 credits |
| **High reasoning** | 0.10 | 0.60 | about 4.3 credits |
| **Embedding search** (either kind) | fixed **0.10 credit per search** | | |

Work without its own level (report narrative, commentary) is charged at the Medium rate. The feedback check uses
Fast. Rates live in `config/billing.yml`. A change creates a new rate-card version, and past charges keep the version
they were charged at.

### B3. Example: one question at Medium, with a document search

*"Why did the fuel rate go up in shift B yesterday? Check the SOP for fuel-rate changes."*

| Step | Tokens in / out | Credits |
|---|---|---|
| Model call 1: decides to fetch the shift's data and search the documents | 9,200 / 180 | 9.2 × 0.025 + 0.18 × 0.15 = **0.26** |
| Document search (`search_knowledge_docs`) | | **0.10** |
| Model call 2: reads the data and the SOP, decides to draw a chart | 11,400 / 650 | **0.38** |
| Model call 3: writes the answer | 12,100 / 900 | **0.44** |
| **Total** | | **1.18 credits** |

The same three model calls would cost 0.43 at Fast and 4.31 at High reasoning. The search costs 0.10 at every level.

### B4. Example: a scheduled-job run

*Shift handover note*: Medium, two skills plus a combining instruction, runs at 06:05, 14:05 and 22:05.

| Step | Calls (tokens in / out) | Credits |
|---|---|---|
| 1. Shift Pulse | 10,500 / 220 and 13,800 / 1,100 | 0.30 + 0.51 = **0.81** |
| 2. Thermal Watch | 10,300 / 200 and 12,900 / 950 | 0.29 + 0.47 = **0.76** |
| 3. Combine the notes | 6,400 / 700 | **0.27** |
| **Run total** | | **1.84 credits**, about 5.5 a day, about 171 a month |

### B5. The monthly budget: 10,000 credits

- **Monthly reset.** On the 1st of each month at 00:00 IST, the account gets **10,000 credits**. Unused credits do
  not carry over.
- **Spending.** Every charged piece of work subtracts its credits.
- **Changing the budget.** An administrator can change this month's total.
- **The journal.** Every change is one line in an append-only journal:

| When (IST) | Kind | Credits | What |
|---|---|---|---|
| 1 Dec 00:00 | grant | +10,000 | Monthly credits for December |
| 1 Dec 06:05 | spend | −1.84 | Job "Shift handover note" |
| 1 Dec 06:05 | spend | −0.41 | Shift report narrative, shift C |
| 1 Dec 09:14 | spend | −1.18 | Question (Medium) by an operator |
| 1 Dec 09:15 | spend | −0.02 | Feedback check |
| … | | | |
| 20 Dec 11:00 | adjust | +2,000 | Administrator raised December to 12,000 |

**How long 10,000 credits lasts** (illustration):

| Use per day | Credits per day |
|---|---|
| 40 chat questions at Medium (1.08 each) | 43.20 |
| 10 document or shift-history searches (0.10 each) | 1.00 |
| Handover job, 3 runs (1.84 each) | 5.52 |
| A one-skill job every 15 minutes, 96 runs (0.81 each) | 77.76 |
| 3 report narratives and 5 commentaries (0.41 each) | 3.28 |
| 5 feedback checks (0.02 each) | 0.10 |
| **Total** | **about 131 a day, about 4,060 a month (41 %)** |

Without the 15-minute job, use is about 53 a day, or 1,650 a month (16 %). A job running every 15 minutes at High
reasoning would use up the month in about 10 days, which is the kind of mistake the cap is for.

### B6. When the credits run out

Before AI work starts, the app checks that credits are left. Work that has started always finishes, so the balance
can go slightly below zero. At 0:

| Work | What happens |
|---|---|
| A chat question or skill button | Refused: *"This month's credits are used up. An administrator can add credits on the AI control page."* |
| A scheduled job's slot | Recorded as **skipped, credits used up** |
| *Run now* on a job | Recorded as **failed**, with the same message |
| A shift report | Made without the narrative, with a note why |
| Optimiser commentary | Refused, with the same message. The optimiser itself still runs |
| A tool's embedding search inside an answer that has already started | Allowed, because the answer finishes |

The modes are **enforce** (the default), **shadow** (count only, never refuse) and **off**.

### B7. Neon only

- The ledger is only in Neon: a schema `billing` with its own tables, its own migrations (`alembic -n billing`) and
  its own link `BF_BILLING_DB_URL`. There are no links or joins to the app's `twin` tables.
- No SQLite and no local files anywhere for credits.
- **When Neon cannot be reached,** the finished charges wait **in memory** and are written every 30 s once Neon
  answers. Work is never blocked. (Charges waiting when the process restarts are lost; that is the price of keeping
  credits only in Neon.)
- **One schema serves two accounts,** `plant` (UAT and production) and `demo` (the demo laptop), so a demo never uses
  the client's credits. `BF_BILLING_ACCOUNT` picks the account, and `scripts/dev.py --demo` sets `demo`.
- **Creating the schema:** `alembic -n billing upgrade head` on the Neon link in `.env` (Evonith DB, developer
  branch; done 16 Dec 2026). It creates the schema, the tables, the append-only triggers and the two
  accounts, and touches nothing in `twin` or any other schema.

---

## Part C. Feedback and preferences

### C1. The thumbs under an answer

- **Thumbs up:** one click, saved at once, and no box appears.
- **Thumbs down:** a small note box appears: *"What was wrong or missing?"*. Save it with or without a note.
- **Scheduled jobs:** the job owner can now rate a run's answer too. Today it is read-only.

### C2. Feedback goes into the next answer (same conversation)

**Example.**
1. An operator asks: *"Show the hot-metal temperature for shift B."* The answer charts the whole day.
2. Thumbs down, with the note: *"I asked only shift B, not the whole day."*
3. Next question: *"And the silicon?"* The model's instructions now include:

```
FEEDBACK IN THIS CONVERSATION
- Your answer to "Show the hot-metal temperature for shift B" was rated "needs work":
  "I asked only shift B, not the whole day." Do not repeat this.
```

So the silicon answer covers shift B only. Thumbs-up answers are listed as *"rated useful"*, so the model keeps what
worked.

For a scheduled job, each run is a new conversation. The feedback on a job's last run therefore goes into its next
run instead (*"Feedback on the previous run of this job: …"*).

### C3. General feedback becomes a preference

After a thumbs-down note is saved, a small AI check (Fast, about 0.02 credit) decides whether the note is about that
answer only or is a **general** wish:

| Note | Check decides | Result |
|---|---|---|
| "I asked only shift B, not the whole day." | About this answer only | Used in this conversation only (C2) |
| "Always give fuel and coke rates in kg/tHM, not kg/t, rounded to one decimal." | **General** | Saved as the operator's preference: *"Give fuel and coke rates in kg/tHM, rounded to one decimal."* |
| "Too long. I want three lines and a table." | **General** | Saved: *"Keep answers short: three lines and a table where useful."* |

Under the feedback, the operator sees: **"Saved as your preference: Give fuel and coke rates in kg/tHM, rounded to
one decimal. [Edit] [Undo]"**.

### C4. Preferences are used by every AI answer

Every AI-generated text gets a preferences block:

```
OPERATOR PREFERENCES (follow them unless the question asks otherwise)
Plant-wide:
- Write times in IST on the 24-hour clock.
Yours:
- Give fuel and coke rates in kg/tHM, rounded to one decimal.
- Keep answers short: three lines and a table where useful.
```

| AI output | Preferences used |
|---|---|
| Chat questions and skill buttons | Plant-wide + the person's own |
| Scheduled-job runs | Plant-wide + the job owner's, plus the feedback on its previous run |
| Optimiser commentary | Plant-wide + the person who asked for it |
| Shift-report narrative (written by the scheduler for everyone) | Plant-wide only |

**Who owns a preference.**
- A preference saved from feedback is **personal**.
- A supervisor or administrator can make it **plant-wide**, so it reaches everyone and the shift reports, or write a
  plant-wide one directly.

**Limits.** Each preference is at most 300 characters. Each person can have at most 20 active personal preferences,
and the plant at most 30. The block sent to the model is at most 2,500 characters, with plant-wide preferences first.

### C5. The AI control page

**AI control** is a new page under Furnace, for every role, with three tabs:

- **Credits.** This month's credits left, a gauge, use by feature and by day, recent use with links, and what things
  cost. Administrators also see use by person and can set the month's credits.
- **Preferences.**
  - *Yours*: add, edit, turn off, delete. Each shows its source, e.g. "from your feedback on 16 Dec, answer about
    fuel rate".
  - *Plant-wide*: everyone can read them; supervisors and administrators edit them and make personal ones
    plant-wide.
- **Feedback.** Your feedback (supervisors and administrators see everyone's): the answer with a link, the rating,
  the note, what the check decided ("used in this conversation" or "saved as preference"), and its credits.

A credits badge in the top bar (*"8,412 credits left"*, amber from 80 % used, red at 100 %) opens the Credits tab.
Each answer, run, step, report and commentary shows its credits (*"Medium · 3 tool calls · 14.2 s · 1.18
credits"*).

### C6. Tool errors (the fixes from Part A)

- **The previous answer's failed tools.** They go into the next answer. For example, after an InfluxDB timeout the
  operator types "try again", and the model reads: *"In your previous answer: fetch_online_data failed: TimeoutError
  (InfluxDB did not answer in 30 s)."*
- **Errors the agent catches.** The agent's own catch of a failed tool is now also written to the recent-errors log,
  with repeats removed.

---

## Part D. How it is built (for the developer)

**Credits (Neon `billing` schema)**
- **Store.** `src/data/billing/` (PostgreSQL only) and `alembic/billing/`, with a `[billing]` section in
  `alembic.ini`. Migration `billing_0001` creates:
  - `account` (plant, demo);
  - `rate_card` and `meter_rate` (one row per level, plus `embedding_search`);
  - `operation` (one row per question, run, narrative, commentary or feedback check);
  - `call` (each model call or search, with its step label; the model id is kept for the record and never shown);
  - `entry` (the journal of grant, spend and adjust; a trigger refuses edits and deletes).
- **Metering.** `src/agents/llm/meter.py` holds a context variable with the current operation; a job run's turns
  become steps of the run's operation.
  - `OpenRouterClient._record_completion` records token counts. The streamed call asks for `include_usage`, and
    `assemble_stream` reads the usage chunk.
  - The two search tools in `agents/furnace_tools.py` record one search each.
  - `CloudEmbeddingClient` keeps Voyage's `total_tokens` for the record.
- **Where operations open.**
  - `services/furnacemind.run_turn_sync`, inside the turn thread;
  - `services/fm_tasks.execute_run`;
  - `services/reports.generate`;
  - `services/optimiser_commentary.write`;
  - the feedback-check job.
  Keys come from existing ids, such as `chat:<conversation>:<turn>`, stored in the answer's `meta`.
- **Service.** `src/services/billing.py` and `config/billing.yml` (10,000 a month, the rates, mode enforce). It does
  pricing, the monthly grant, the balance check (cached 30 s), the in-memory retry, and the views.
- **API.** `src/api/routers/credits.py`:
  - `GET /api/credits`, `/summary`, `/operations`, `/operations/{key}` and `/rates`;
  - `PUT /api/credits/budget` (administrators).
  Credits are also added to messages, job runs and steps, job cards, the report detail and the commentary. A refusal
  is answered with HTTP 402 and the plain message.

**Feedback and preferences (twin store, migration `twin_0012`)**
- **Tables.** A new `twin.fm_preference` (scope personal or plant, owner, text, active, source feedback, who and
  when). `twin.fm_feedback` gains `review`, a JSON with the decision, the preference id and the time.
- **Service.** `src/services/fm_preferences.py`:
  - create, edit, turn off, delete and make plant-wide, all audited;
  - the limits;
  - `prompt_block(store, user_id, scope)`;
  - `feedback_block(store, conversation_id)`.
- **The check.** A worker job kind `fm.feedback_review` (Fast, about 2 minutes at most). The model answers
  `{general, preference, reason}`; a general note creates a personal preference.
- **Prompts.** The preferences block, the conversation feedback and the previous answer's failed tools go into
  `services/furnacemind` (including skill turns, which get no new tools), `services/fm_tasks`, `services/reports`
  (plant-wide only) and `services/optimiser_commentary`.
- **API.** `src/api/routers/fm_preferences.py`: `/api/fm/preferences` (read: user; plant-wide writes: supervisor)
  and `/api/fm/feedback` (list).

**SPA**
- `FeedbackControls.svelte`: thumbs up saves in one click; thumbs down opens the note.
- `RunAnswer.svelte`: the owner can rate a run.
- New `lib/aicontrol/` and the route `/ai-control` with the tabs Credits, Preferences and Feedback.
- The credits badge in the top bar, and credits on answers, runs, steps, reports and commentary.
- `nav.ts` and the UI audit routes.

**Fixes**
- `search_shift_history` uses `embed_text` instead of the missing `embed`.
- The previous turn's failed tools go into the next turn.
- The agent's tool errors are written to the recent-errors log, without repeats.

---

## Part E. Decisions (your answers of 16 Dec 2026, plus defaults)

1. **Credit size** (your choice). A Medium question is about 1 credit; the budget is 10,000 a month.
2. **Neon link** (your choice). The link already in `.env` (`NEON_STR` / `BF_TWIN_DB_URL`): the Evonith DB
   project, developer branch. The schema `billing` sits beside `twin` there, with no links between them.
   `BF_BILLING_DB_URL` is set to this link in `.env` (its value never printed). Moving the ledger later needs only a
   new link.
3. **Preferences** (your choice). Personal by default; supervisors and administrators make them plant-wide; report
   narratives use plant-wide ones.
4. **Thumbs-down note.** Optional. The AI check runs only when there is a note.
5. **UAT.** The whole feature branch is merged locally and not pushed: skills, jobs, credits, feedback and
   preferences, and demo mode (off unless `BF_DEMO=1`). Deploying needs `twin_0010`, `twin_0011` and `twin_0012` on
   the UAT twin database, and the `billing` schema; I will ask before running the twin migrations.

## Part F. Noted for the Streamlit removal (no change now)

- `data/ml/static_csv.py` imports Streamlit lazily (`st.cache_data`) and is reached from the services through
  `domain/optimization_runtime/dataset_context.py`, `utils/bmo/coke_history.py` and `si_history.py`.
- `services/bmo.finalize_run` calls `utils/bmo/replay.py`, and `utils/bmo/sandbox.py` reads
  `custom_pages/9_Blend_Optimizer.py`.
- Page 7's memory layers (the conversation summary, long-term memory and feedback lessons, with their Qdrant
  collections) go away with Streamlit. The new preferences take over the feedback lessons. A summary for long
  conversations could be added later.
- `OpenAIClient` is used nowhere, so it can go.

---

## Part G. Order of work (local commits on `feature/fm-scheduled-tasks`, nothing pushed)

1. This document.
2. The `billing` store and migration; **create the schema on Neon**; tests on PostgreSQL.
3. Metering of model calls and embedding searches; the billing service; refusals; the credits API; credits on the
   existing views; regenerate the API client.
4. Context fixes: the conversation feedback, the previous turn's failed tools, the agent's errors logged, the
   `search_shift_history` fix.
5. Preferences: `twin_0012`, the service, the `fm.feedback_review` job, the routes, and the block in every AI
   output.
6. SPA: the thumbs behaviour, rating job runs, the AI control page, the badge, and credits shown everywhere.
7. Live check on the demo; CLAUDE.md; memory.
8. UAT: a separate local checkout of `origin/UAT`, merge, run the checks, leave it unpushed.

### Verification

**Python.**
- **Pricing:** the formula, the minimum, embedding searches and the rate version.
- **Streamed answers:** usage read from them.
- **Jobs:** a job's calls grouped by step; a failed call is free.
- **Neon unreachable:** charges kept in memory and written later.
- **Months:** the monthly grant made once; the IST month boundary.
- **Refusals:** each one when credits are used up; shadow mode never refuses.
- **Billing migration:** matches the models on PostgreSQL.
- **Feedback in the prompt:** feedback reaches the next turn's prompt, and a job run gets its previous run's
  feedback.
- **The check:** with a fake model, a general note creates a preference and a specific note does not.
- **Preferences in prompts:** each AI output gets the right block, with its limits.
- **Previous turn's errors:** failed tools reach the next turn.
- **Shift-history search:** `search_shift_history` works.
- **Roles and safety:** the role checks, and no model names in any new view.

**Frontend.** `svelte-check`, `vitest`, `eslint`, the API-types drift test, and the UI audit of `/ai-control` at
four widths.

**Live on the demo** (account `demo`):
1. Ask at each level with a document search; check the credits under the answer and on the badge.
2. Thumbs down with a general note; the preference appears; the next question follows it.
3. Thumbs down with a specific note; the next answer in the conversation corrects it.
4. Rate a job run; the next run gets the feedback.
5. Set the month just above what has been used; the next question is refused; restore the month.
6. Screenshots at laptop and phone width, checked for client names.
