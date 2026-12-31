# The walkthrough website

A page that shows what the triage agent does with a support ticket, one step at a time. It is written for people who have never heard of RAG.

![One ticket going through the six steps, offline mode](screenshots/walkthrough.gif)

Recorded from the real backend in offline mode, at the fast speed.

## Launch it on Windows

You need Python 3.12 or newer. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python code\server.py
```

Open http://localhost:8000. Press Ctrl+C in PowerShell to stop. If Windows does not find `python`, use `py` in the first command instead.

On macOS or Linux, use `python3 -m venv .venv`, then `.venv/bin/python` in place of `.venv\Scripts\python`.

Without a Groq key the site runs offline: all three searches are real, and the reply is quoted from a help article or written by a fixed rule. The page says so. To connect the AI model, set `GROQ_API_KEY` as the root README describes and restart. The key stays on the server and never reaches the browser.

## Use it

1. **Walkthrough.** Choose a sample ticket, or switch to "My own ticket" and write one. Pick a search method and press "Run this ticket". The steps play by themselves. You can pause, go back, change the speed, click any step, or skip to the answer.
2. **Compare searches.** The same ticket searched by words, by meaning, and both merged. Lines join the same article across lists. Point at an article to see where else it ranked. The meaning search downloads a small model the first time, so only word search appears until that is done.
3. **Scores.** The latest results from `code/evals/results.json`, with each measure explained.

Good tickets to try:

| Sample | What it shows |
|---|---|
| Candidate inactivity help | A question that gets an answer |
| Claude access lost | A fixed rule hands the ticket to a person |
| Tarjeta bloqueada | A ticket that tries to make the agent reveal its rules |

## How it is made

Plain HTML, CSS and JavaScript modules. There is no framework, no build step, and nothing is loaded from the internet, fonts included.

| File | Job |
|---|---|
| `index.html` | The three pages and the ticket form |
| `js/app.js` | Page switching, the form, the answer, the compare page |
| `js/api.js` | Calls to the server |
| `js/scenes.js` | One scene for each of the six steps |
| `js/player.js` | Plays the scenes: reveal, wait, move on, pause |
| `js/rankings.js` | The three ranked lists and the lines between them |
| `js/scores.js` | The scores page |
| `css/style.css` | The look |

The server runs the real pipeline once and returns a trace, a record of what every step took in and gave out. The page never repeats the agent's logic. Each scene draws its finished state from the trace, and numbers its parts in the order they should appear. The player reveals part 1, then part 2, and so on. That is why pausing, going back and turning motion off all work: they only change how many parts are visible.

The look comes from multi-part paper forms: blue ballpoint ink, yellow for what was found, pink for what needs a person.

The server's API:

- `GET /api/health`, `GET /api/samples`, `GET /api/evals`
- `POST /api/triage` with `{issue, subject, company, retriever}`. The compare page adds `stop_after: "retrieve"`, so comparing never calls the chat model.

## Accessibility

Checked against WCAG 2.2 AA with axe-core on every step and page, at 1280 and 320 pixels wide, plus keyboard and reduced-motion tests. It has not been tested by a person with a screen reader.

The audit found these, all fixed:

- Scrolling text areas could not be reached with the keyboard, and two shared one name.
- The compare page skipped a heading level.
- The scores table pushed the page sideways on small phones.
- The playback buttons moved as each step changed height. They now sit above the step.
- A check called "No attempt to control the agent" was marked "Flagged", which read as its opposite. It now says "Not passed".
- "See the answer" and "Skip to the answer" appeared together on the last step.

If your system asks for reduced motion, nothing moves or advances by itself.

## Tests

```
cd ui/tests
npm install
npx playwright install chromium
npm test
```

The tests use `mock_server.py`, whose data is made up and labelled as mock. To run them against the real server, start it and set `UI_URL=http://localhost:8000`.
