# Meeting Notes Organizer — LangGraph Parallel Workflow

A LangGraph project that takes **raw, messy meeting notes** and turns them into a clean, structured summary. Three specialist extractors run in **parallel**, a decision node checks the result for completeness, and a conditional route picks one of two final outputs.

Built on **LangGraph + OpenAI** following the parallel-workflow pattern from `mental_wellness_graph.py`.

## What It Does

You paste meeting notes — bullet points, half-sentences, typos and all — and the graph returns one of two outputs:

1. A **complete meeting summary** (when the notes contain solid Discussion Points, Decisions, and Action Items), or
2. A **summary with gaps** (when something key is missing — for example, action items with no owner or deadline). The "with gaps" output adds a *Missing Details / Follow-up Needed* section listing exactly what the meeting organiser should clarify.

The graph does not hallucinate. Missing owners default to *"Unassigned"*, missing deadlines default to *"TBD"*, and the extractors are told not to invent content.

## Graph Structure

```
                          START
                            |
                       understand_notes
                            |
                            |   (fans out to 3 specialists in parallel)
       +--------------------+--------------------+
       |                    |                    |
extract_discussion_   extract_decisions   extract_action_items
       points               |                    |
       |                    |                    |
       +--------------------+--------------------+
                            |   (fan-in: wait for all 3)
                            v
                   evaluate_completeness
                            |
                       (conditional)
                       /          \
                  complete?      has_gaps?
                     |               |
        complete_meeting_summary    meeting_summary_with_gaps
                     |               |
                     +-------+-------+
                             |
                            END
```

## Components (mapped to the assignment)

| Assignment requirement      | Implementation                                                                 |
|-----------------------------|--------------------------------------------------------------------------------|
| `StateGraph`                | `graph = StateGraph(MeetingNotesState)`                                        |
| Pydantic state model        | `class MeetingNotesState(BaseModel)`                                           |
| Understand / classify node  | `understand_notes`                                                             |
| Specialist node 1           | `extract_discussion_points` — pulls out discussion topics                      |
| Specialist node 2           | `extract_decisions` — pulls out decisions made                                 |
| Specialist node 3           | `extract_action_items` — pulls out owners, tasks, deadlines                    |
| Decision node               | `evaluate_completeness` — reads all 3 outputs, returns structured JSON         |
| Conditional routing fn      | `route_after_decision` — returns `"complete"` or `"with_gaps"`                 |
| Final output node 1         | `complete_meeting_summary`                                                     |
| Final output node 2         | `meeting_summary_with_gaps`                                                    |
| LLM                         | `ChatOpenAI(model="gpt-4o-mini", temperature=0.3)`                             |
| Main entry point            | `run_meeting_notes_organizer(notes)`                                           |

## Prerequisites

- Python 3.10 or higher
- An OpenAI API key ([get one here](https://platform.openai.com/api-keys))

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

Copy the example env file and add your real key:

- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **macOS / Linux:**
  ```bash
  cp .env.example .env
  ```

Open `.env` and replace the placeholder with your actual OpenAI API key:

```
OPENAI_API_KEY=sk-your-actual-key-here
```

## Run

```bash
python meeting_notes_graph.py
```

You'll see an interactive prompt. Paste your meeting notes (multi-line is fine) and type `END` on its own line when you're done:

```
=======================================================
  MEETING NOTES ORGANIZER
=======================================================

  Paste your messy meeting notes and I'll organize them
  into a clean summary with discussion points, decisions,
  and action items.

  Paste your meeting notes below.
  When done, type END on its own line (or 'quit' to exit).
```

## Example

**Input (messy notes):**

```
Q1 planning, Mon Nov 18. Sarah, Mike, Priya joined.
Talked about roadmap. Sarah wants feature X by end Jan.
Mike said engineering tight, pushed back.
Decision: cut feature Y, ship X early Feb.
Mike to send revised timeline by Friday.
Priya talking to design about mockups.
END
```

**Output (complete summary path):**

```
COMPLETE MEETING SUMMARY
=============================================
## Discussion Points
- Q1 product roadmap
- Feature X timeline (Sarah wants end of January)
- Engineering capacity constraints (raised by Mike)

## Decisions Made
- Cut feature Y from Q1
- Ship feature X in early February

## Action Items
- Mike - Send revised timeline - Friday
- Priya - Talk to design about feature X mockups - TBD

The record looks complete.
```

**Input (gappy notes):**

```
Quick sync. Discussed launch.
Need to decide on date. Someone should ping marketing.
Bug fix going out next week.
END
```

**Output (gaps path):**

```
MEETING SUMMARY WITH GAPS
=============================================
## Discussion Points
- Upcoming launch
- Bug fix release

## Decisions Made
- No explicit decisions recorded

## Action Items
- Unassigned - Ping marketing - TBD
- Unassigned - Release bug fix - Next week

## Missing Details / Follow-up Needed
- No launch date decided
- Owner for the marketing ping is unassigned
- No clear owner for the bug fix release
```

## Project Structure

```
.
├── meeting_notes_graph.py   # Main LangGraph code (fully commented)
├── requirements.txt         # Python dependencies
├── .env.example             # API key template (no real key)
├── .gitignore               # Keeps .env, venv, __pycache__ out of git
└── README.md                # This file
```

## Tech Stack

- [LangGraph](https://langchain-ai.github.io/langgraph/) — Stateful multi-node workflow framework
- [LangChain-OpenAI](https://python.langchain.com/) — `ChatOpenAI` wrapper for OpenAI's GPT API
- [OpenAI GPT-4o-mini](https://platform.openai.com/) — The LLM powering each node (temperature `0.3` for fidelity-focused extraction)
- [Pydantic](https://docs.pydantic.dev/) — Typed state model
- [python-dotenv](https://pypi.org/project/python-dotenv/) — Loads the API key from `.env`

## Design Notes

- **Three parallel extractors, each focused on one job.** Splitting discussion / decisions / action items into separate nodes keeps each prompt small and accurate, and lets all three run at the same time.
- **The decision node sees all three outputs at once.** `evaluate_completeness` waits for the fan-in, then returns structured JSON (`has_gaps`, `reason`, `missing_details`) so the conditional router has a clean signal.
- **Two distinct final outputs.** The "complete" path produces a polished summary; the "with gaps" path adds a *Missing Details / Follow-up Needed* section so the user knows exactly what to clarify.
- **No hallucination.** Each extractor is told not to invent topics, decisions, or owners, and to fall back to explicit defaults (`Unassigned`, `TBD`, `No discussion topics identified.`, `No explicit decisions recorded.`, `No action items identified.`).
- **Logged via `messages: Annotated[list, operator.add]`.** Every node appends a log line so the final output shows the path the graph took.
