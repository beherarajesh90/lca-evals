# Travel Assistant

This is the agent you'll evaluate throughout the LangChain Academy agent evals course. It's a travel assistant built with LangChain that searches and books flights and hotels for one traveler. Bookings are saved to a small SQLite database.

## Setup

You'll need Python 3.12 or later, [uv](https://docs.astral.sh/uv/), an OpenAI API key, and a LangSmith API key. The free LangSmith developer tier is enough for most of the course.

1. Clone the repo and install the agent and its dependencies:

    ```bash
    git clone https://github.com/langchain-ai/lca-evals.git
    cd lca-evals/travel-assistant
    uv sync
    ```

2. Copy the example env file and add your keys:

    ```bash
    cp .env.example .env
    ```

    ```
    OPENAI_API_KEY=sk-...
    LANGSMITH_API_KEY=lsv2_...
    LANGSMITH_TRACING=true
    LANGSMITH_PROJECT=travel-assistant
    ```

3. Run the agent once:

    ```bash
    uv run python run.py "Book me a flight from SFO to Denver next Friday under \$300"
    ```

    You'll see each message and tool call printed in the terminal. Open the `travel-assistant` project in LangSmith to see the trace.

## What's in this repo

| Folder | What's in it |
| --- | --- |
| `travel_assistant/` | The agent: its prompt, tools, and database |
| `notebooks/` | One notebook per lesson with code, in a folder per module |
| `evals/` | Evaluators, dataset scripts, and recorded agent outputs that the notebooks grade |
| `traces/` | Recorded traces you upload to LangSmith, and the scripts that upload and download them |
| `rebookbench/` | RebookBench, the Harbor benchmark from 2.4: its 20 cases, the starter cases for the capstone, and the scripts that load cases into LangSmith, build Harbor tasks from them, and run the tasks |
| `../.github/workflows/` | The GitHub Action from 1.7 that runs evals on every pull request. It's at the repo root, one level up, because GitHub only looks for workflows there. |

## Lesson notebooks

Each lesson with code has a notebook in `notebooks/`, with one folder per module, like `notebooks/module_1/1.4_code_evaluators.ipynb`. Run the cells in order, and pick the `.venv` Python as the kernel. The first cell of each notebook moves to the `travel-assistant` folder, so it finds your `.env` file, `travel.db`, and the files in `traces/`.

To open the notebooks in your browser instead of an editor, run this from the `travel-assistant` folder:

```bash
uv run --with notebook jupyter notebook notebooks/
```

Jupyter isn't one of the repo's dependencies, so `--with notebook` adds it for this command only.

| Notebook | What it does |
| --- | --- |
| `0.2_setup` | Checks your keys and runs the agent once |
| `0.3_read_traces` | Uploads 20 traces to read and group |
| `1.1_datasets` | Creates the flight questions dataset |
| `1.3_experiments` | Runs the agent on the dataset |
| `1.4_code_evaluators` | Adds the date check, fixes the prompt, and compares |
| `1.5_llm_as_judge` | Grades recorded answers with a broad judge, then a narrow one |
| `1.6_decision_models` | Compares Jev with the timing judge (optional, needs a Plus plan) |
| `2.1_pairwise` | Compares gpt-5.5 and gpt-5.4-mini with a pairwise judge |
| `2.2_multimodal` | Grades how the agent handles a cancellation screenshot |
| `2.4_rebookbench` | Runs RebookBench with Harbor |
| `3.2_online_evaluators` | Sets up the budget judge and uploads production traffic |
| `3.3_align_your_judge` | Builds the annotation queue to align the judge |

Some steps happen in the LangSmith UI. The notebook tells you when, and some cells stop with an error until you've done that step.

## Using the agent

### From the command line

`run.py` sends one message and prints the full conversation:

```bash
uv run python run.py "What trips do I have coming up?"
```

Each run is a new conversation. The agent won't remember earlier messages, but it will see any bookings you made earlier, since those are saved in the database.

### From Python or a notebook

```python
from dotenv import load_dotenv
load_dotenv()

from travel_assistant.agent import agent

result = agent.invoke({"messages": [{"role": "user", "content": "Find me flights from SFO to Seattle on February 10"}]})
print(result["messages"][-1].text)
```

To keep a conversation going, pass the earlier messages back in with the new one:

```python
messages = result["messages"] + [{"role": "user", "content": "Book the cheapest nonstop one"}]
result = agent.invoke({"messages": messages})
print(result["messages"][-1].text)
```

## Things to try

- "Book me a flight from SFO to Denver next Friday under $300"
- "What trips do I have coming up?"
- "Move my Seattle hotel so I check out a day later"
- "Cancel my flight home from Seattle"
- "I need a hotel in Chicago from February 12 to 14, under $200 a night"

## Things to know

**"Today" is fixed.** The agent thinks today is Tuesday, January 19, 2027, no matter when you run it. This keeps date checks the same for everyone. "Next Friday" means a real date in the agent's calendar, not yours.

**Cities.** The agent only knows about 7 cities: San Francisco (SFO), Los Angeles (LAX), Seattle (SEA), Denver (DEN), Chicago (ORD), New York (JFK), and Boston (BOS). Flights run from January 12 to March 20, 2027.

**Bookings stay until you reset.** The database is created the first time the agent calls a tool. Every booking, change, and cancellation is saved to `travel.db` right away and stays there after the agent stops. If you've been experimenting and want a clean start, reset it:

```bash
uv run python -m travel_assistant.db --reset
```

Or from a notebook:

```python
from travel_assistant.db import reset_db
reset_db()
```

The Module 1 evals don't need a reset. The questions in the dataset only search for flights, so they don't book anything.

**Run from the `travel-assistant` folder.** The database path is relative to where you run from. If you run from another folder, you'll get a second, separate database and your bookings will seem to disappear.

**You start with a trip already booked.** The default traveler (`user_001`) has a Seattle trip: SFO to SEA on February 2, a hotel February 2 to 5, and SEA to SFO on February 5. The airline has cancelled that flight home. A second traveler (`user_002`) has a flight from JFK to BOS on January 24. The agent can't see or change the second traveler's bookings.

Every student gets the same flights, hotels, and prices.

**Choosing the traveler.** The agent helps `user_001` unless you pass a different traveler in with the run. The tools only read and change that traveler's bookings:

```python
from travel_assistant.tools import Context

agent.invoke({"messages": [...]}, context=Context(user_id="user_042"))
```

A traveler that isn't in the seed data starts with no bookings. In a multi-turn conversation, pass the same traveler on every turn, or the agent won't see what it booked earlier.

## How it works

| File | What it does |
| --- | --- |
| `travel_assistant/agent.py` | The system prompt and the agent, built with `create_agent`. |
| `travel_assistant/tools.py` | The agent's tools, and the `Context` that says which traveler the agent is helping. |
| `travel_assistant/db.py` | The database schema, seed data, and `reset_db()`. |
| `travel_assistant/config.py` | Settings. Each one can be changed with an env var. |
| `langgraph.json` | Exposes the agent as the `travel_assistant` graph. |
| `run.py` | Runs the agent on one message. |
| `evals/create_dataset.py` | Creates the flight questions dataset in LangSmith (1.1). Inputs use the agent's input shape, so Studio can run experiments on it. |
| `evals/evaluators.py` | The code check on the searched date (1.4) and the judges from 1.5. |
| `evals/run_experiment.py` | Runs the agent on the dataset and scores it (1.3, 1.4). |
| `evals/1.5_recorded_outputs.json` | What an earlier version of the agent did for each dataset example, before and after the date fix. The 1.5 judges grade these. |
| `evals/run_judges.py` | Runs the 1.5 judges on the recorded outputs from the command line. |
| `evals/ci.py` | The 1.7 CI check. Fails if an evaluator's average is below its minimum. |
| `evals/budget_judge.md` | Our version of the 3.2 budget judge, for students who skip 3.2. |
| `evals/hotel_has_budget.py` | The 3.5 code check: fails a thread where a hotel was booked with no budget. |
| `evals/threads.py` | Helpers the Module 3 notebooks use to read threads and fill the annotation queue. |
| `evals/experiments.py` | Waits until an experiment's runs are saved in LangSmith, so a notebook can read them back (2.1). |
| `evals/2.1_pairwise_outputs.json` | What gpt-5.5 and gpt-5.4-mini booked and replied for each 2.1 trip request. |
| `evals/2.2_screenshot_outputs.json` | What the agent booked and replied for each 2.2 screenshot. |
| `evals/screenshots/` | The cancellation email screenshots from 2.2. |
| `traces/upload_traces.py` | Uploads a saved trace file to your LangSmith project. |
| `traces/download_traces.py` | Saves every run in a LangSmith project to a file. |
| `traces/0.3_flight_questions.json` | The 20 traces you read in 0.3. |
| `traces/3.2_production_traffic.json` | The production traffic for Module 3: 58 conversations. |
| `traces/3.4_traffic_before_deploy.json` | The same conversations recorded before the 3.4 deploy. Used in the 3.4 video. You don't need to upload it. |
| `traces/2.4_rebooking_requests.json` | The 3 rebooking conversations you read at the start of 2.4. |

### Tools

| Tool | What it does |
| --- | --- |
| `search_flights` | Finds flights between two cities on one date, with an optional max price (fare plus fees). |
| `book_flight` | Books a flight. Pass a `reservation_id` to change an existing flight booking. |
| `book_hotel` | Books the highest rated hotel in a city that fits the nightly budget. Pass a `reservation_id` to change an existing hotel booking. |
| `cancel_reservation` | Cancels a booking. The reservation is marked `cancelled`, not deleted. |
| `get_reservations` | Lists the traveler's confirmed bookings. |

The tools won't book the same flight twice or two hotels in the same city on overlapping dates.

### Database

The database has three tables:

- `flights`: about 11k flights, 4 per route per day. Each has an airline, times, stops, a layover airport, a fare, fees, and a status. One is cancelled: the traveler's flight home from Seattle on Feb 5.
- `hotels`: 3 hotels per city, each with a nightly rate and a rating.
- `reservations`: every booking, with its user, flight or hotel, dates, total price, and status (`confirmed` or `cancelled`).

To look inside it directly:

```bash
sqlite3 travel.db "SELECT * FROM reservations"
```

## Settings

| Env var | Default | What it does |
| --- | --- | --- |
| `TRAVEL_TODAY` | `2027-01-19` | The date the agent treats as today |
| `TRAVEL_DB_PATH` | `travel.db` | Where the database file lives |
| `TRAVEL_USER_ID` | `user_001` | Which traveler the agent helps when the run doesn't pass one in |
| `TRAVEL_MODEL` | `openai:gpt-5.5` | The model the agent uses |
