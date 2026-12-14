# Autonomous AI Browser Agent

A terminal-based autonomous AI browser agent built with **Python**, **Playwright**, **Ollama**, **Pydantic**, and **Rich**.

The agent accepts natural-language instructions, perceives unfamiliar webpages using a DOM-first + accessibility-tree pipeline (with conditional vision fallback), reasons incrementally over a controlled action registry, verifies outcomes, recovers from errors within bounded limits, and saves JSON + Markdown execution reports with checkpoint screenshots.

---

## Architecture

1. **Module 1 — Configuration & AI Model Engine** (`core/`):
   - [core/config.py](core/config.py): Loads `.env` via `python-dotenv`, validates configuration, resolves local vs. hosted Ollama endpoints/auth, and masks credentials.
   - [core/schemas.py](core/schemas.py): Pydantic models for structured conversations and vision observations.
   - [core/llm_client.py](core/llm_client.py): Reusable async Ollama reasoning client with timeout, connection, auth, and JSON/Pydantic validation handling.
   - [core/vision_client.py](core/vision_client.py): Selective async Ollama vision client evaluating `VISION_CONFIDENCE_THRESHOLD`.
2. **Module 2 — Browser Controller** (`browser/`):
   - [browser/browser_controller.py](browser/browser_controller.py), [browser/browser_actions.py](browser/browser_actions.py), [browser/browser_state.py](browser/browser_state.py): Async Chromium/Google Chrome lifecycle, dynamic semantic/DOM element resolution, strict ambiguity detection, dialog/popup/crash handling, and `NavigationPolicy` origin enforcement.
3. **Module 3 — Webpage Perception Engine** (`perception/`):
   - [perception/dom_inspector.py](perception/dom_inspector.py), [perception/accessibility_inspector.py](perception/accessibility_inspector.py), [perception/visual_perception.py](perception/visual_perception.py), [perception/page_perception.py](perception/page_perception.py): Compact DOM + ARIA snapshot extraction, dynamic `ref_id` linking, low-confidence DOM retry, and selective screenshot fallback.
4. **Module 4 — Autonomous Agent & Action Engine** (`agent/`):
   - [agent/agent.py](agent/agent.py), [agent/planner.py](agent/planner.py), [agent/action_registry.py](agent/action_registry.py), [agent/action_executor.py](agent/action_executor.py), [agent/verification.py](agent/verification.py), [agent/recovery.py](agent/recovery.py), [agent/agent_memory.py](agent/agent_memory.py): `OBSERVE -> REASON -> ACT -> VERIFY -> REPEAT` loop, protected credential login, post-action verification, bounded recovery, and mandatory human confirmation for destructive/sensitive operations.
5. **Module 5 — Terminal Interface, Reports & Spreadsheets** (`reporting/` & [main.py](main.py)):
   - [main.py](main.py), [reporting/terminal_logger.py](reporting/terminal_logger.py), [reporting/report_generator.py](reporting/report_generator.py), [reporting/spreadsheet_runner.py](reporting/spreadsheet_runner.py): Rich terminal UI, live secret-redacted logs, checkpoint screenshot evidence (`screenshots/`), JSON + Markdown reports (`reports/`), and `.ods`/`.xlsx`/`.csv` batch test execution (`testcases/`).

---

## Installation

1. **Python 3.11+** recommended.
2. Install Python dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Install Playwright Chromium browser binaries (if not already installed):
   ```powershell
   python -m playwright install chromium
   ```

---

## Environment Configuration

Copy `.env.example` to `.env` and fill in your settings:

```ini
# Target Website
NAVFORMS_URL=https://example.com
NAVFORMS_EMAIL=user@example.com
NAVFORMS_PASSWORD=your-password
NAVFORMS_HEADLESS=true
NAVFORMS_SLOW_MO=0

# Ollama Reasoning
# Local example: http://127.0.0.1:11434 (OLLAMA_API_KEY optional)
# Hosted example: https://ollama.com (OLLAMA_API_KEY required)
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_API_KEY=
OLLAMA_MODEL=qwen2.5:7b

# Vision Fallback
VISION_ENABLED=true
VISION_PROVIDER=ollama
VISION_MODEL=qwen2.5vl:7b
VISION_CONFIDENCE_THRESHOLD=0.6
VISION_TIMEOUT=45
VISION_MAX_RECOVERY_ATTEMPTS=2
```

> **Security:** Credentials (`NAVFORMS_PASSWORD`, `OLLAMA_API_KEY`) are stored as `SecretStr`, never printed in logs or reports, and never sent to the LLM reasoning model.

---

## Supported Controlled Actions

The LLM never generates executable Python or Playwright code. Instead, it selects one validated JSON action per step from `ActionRegistry`:

| Action | Description |
| :--- | :--- |
| `NAVIGATE` | Open an authorized `http://` or `https://` URL |
| `CLICK` | Click an element by dynamic `ref_id` or semantic locator (or visual coordinates fallback) |
| `FILL` | Type text into a field, or enter `email`/`password` via protected `credential_field` |
| `SELECT` | Select a dropdown option by value or visible label |
| `CHECK` / `UNCHECK` | Toggle checkboxes or radio controls |
| `PRESS` | Press a keyboard key on an element or active page |
| `SCROLL` | Scroll `up`, `down`, `left`, `right`, `top`, or `bottom` |
| `WAIT` | Wait a bounded duration (`0 < seconds <= 30`) |
| `SCREENSHOT` | Capture an on-demand screenshot |
| `GO_BACK` / `RELOAD` | Navigate history back or reload current page |
| `VERIFY` | Assert expected URL or visible text on the current page |
| `ASK_USER` | Request clarification from the user in the terminal |
| `FINISH` | End the task with `success`, `partial`, or `blocked` status |

---

## Usage

### Interactive Terminal Mode
```powershell
python main.py
```
Displays the startup banner, prompts `Enter your instruction:`, executes tasks with live `[OBSERVE]` / `[REASON]` / `[ACTION]` / `[VERIFY]` logs, saves reports in `reports/` and checkpoint screenshots in `screenshots/`, and exits cleanly on `exit` or `Ctrl+C`.

### One-Shot CLI Execution
```powershell
python main.py -i "Open the website, log in, navigate to My Forms, find the booking form, duplicate it, and verify that the duplicate was created."
```

### Batch Spreadsheet Execution (`.ods`, `.xlsx`, `.csv`)
Keep one or more `.ods`, `.xlsx`, or `.csv` spreadsheets in the project root (`exp/`) or inside **`testcases/`** (`c:\Users\eng1024\Desktop\exp\testcases\`), set `BATCH_FILE` at the top of `main.py` to the filename you want to run (for example `BATCH_FILE = "agent-testcases.ods"`, or `BATCH_FILE = ""` to auto-detect), and run:
```powershell
python main.py
```
`main.py` loads the configured `BATCH_FILE` (or auto-detects when `BATCH_FILE = ""`), runs every test case row sequentially in a fresh browser tab/session, and writes `Result` (`SUCCESS` / `PARTIAL_SUCCESS` / `FAILED` / `BLOCKED`), `Summary`, and `Playwright Steps` (validated semantic JSON steps) back to the file after each row. (Use `--interactive` to skip batch execution.)

* **Token-Saving Playwright Replay (`Playwright Result`)**: When a row already has `Result = SUCCESS` and valid JSON in the `Playwright Steps` column, subsequent runs replay those Playwright steps directly with **0 LLM calls** and record the replay outcome in **`Playwright Result`**, leaving the AI Agent's `Result` and `Summary` intact. Any row whose `Result` is missing, `FAILED`, `BLOCKED`, or `PARTIAL_SUCCESS` (or lacks saved steps) runs through the autonomous AI Agent (LLM) and updates `Result`, `Summary`, and `Playwright Steps` once it passes.

You can also target a specific file, output path, or row subset explicitly:
```powershell
python main.py --batch path\to\agent-testcases.ods
python main.py --excel testcases.xlsx --output results.xlsx --rows 2-5
```

### Optional Flags
- `--batch` / `--excel` `<PATH>`: Execute all instructions from a `.ods`, `.xlsx`, or `.csv` spreadsheet.
- `--output <PATH>`: Optional output spreadsheet path (defaults to updating `--batch` in place).
- `--sheet <NAME>`: Optional worksheet name.
- `--rows <SPEC>`: Optional 1-based row filter (e.g., `2,3` or `6-10`).
- `--limit <N>`: Optional maximum number of batch rows to execute.
- `--keep-screenshots`: Preserve the `screenshots/` folder after batch execution (by default, `screenshots/` is cleaned automatically once the batch spreadsheet completes).
- `--interactive`: Force interactive prompt mode even if a spreadsheet exists in `testcases/` or the root folder.
- `--url <URL>`: Override starting URL.
- `--auto-login`: Automatically detect and complete login when starting on an auth page.
- `--max-steps <N>`: Maximum loop iterations per task (default `40`).
- `--env-file <PATH>`: Load a specific `.env` file.
- `--check`: Validate configuration and test Ollama connectivity, then exit.

---

## Running Tests

```powershell
python -m pytest -v
```
