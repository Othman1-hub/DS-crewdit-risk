# Credit Risk Assessment Assistant

Project 4, Introduction to Data Science.

A chat assistant built with LangGraph. It estimates credit risk, answers questions about lending rules and shows what each loan needs. It does not approve or reject loans.

![architecture](architecture.png)

## Files

| File | What it does |
|---|---|
| `train_model.py` | Prepares the German Credit data, trains a logistic regression and saves it |
| `build_vector_db.py` | Splits the documents by section and stores them in ChromaDB |
| `setup_neo4j.py` | Creates the loan graph in Neo4j |
| `tools.py` | The three tools: ML model, document search, graph query |
| `agent.py` | LangGraph agent and command line chat |
| `gui.py` | Chat window |
| `docker-compose.yml` | Runs Neo4j |
| `data/` | Dataset and lending documents |
| `test.py` | Tests each tool on its own, then inside the agent |
| `logs/test_logs.txt` | Output of `test.py`: tool calls and agent answers |

## Setup

You need Python 3.12, [Ollama](https://ollama.com) and Docker Desktop.

Run these in the project folder. The first one starts Neo4j, so wait about half a minute before running `setup_neo4j.py`.

```powershell
docker compose up -d
```

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

```powershell
ollama pull qwen2.5:3b
```

```powershell
python train_model.py
```

```powershell
python build_vector_db.py
```

```powershell
python setup_neo4j.py
```

## Run

Ollama and Docker Desktop must be open. Start Neo4j with `docker compose up -d`. The Neo4j browser is at http://localhost:7474 (user `neo4j`, password `creditrisk123`).

Chat window:

```powershell
python gui.py
```

Or in the terminal:

```powershell
python agent.py
```

Example questions:

- I am 30 years old and want a loan amount of 5000 DM over 24 months. I have been employed for 3 years, my checking account is low, my savings are low and I rent my house. What is my credit risk?
- What if I take 48 months instead?
- Compare my credit risk for 12, 24 and 36 months.
- Which documents are required for a car loan?
- What happens if I make a late payment?

In the window use the `New applicant` button. In the terminal type `new` for a new applicant and `exit` to quit. Each chat is saved in `logs/agent_log.txt`.

## Tests

```powershell
python test.py
```

It tests the three tools on their own (correct, missing and invalid inputs), then asks the agent several questions, and writes everything to `logs/test_logs.txt`. The last two tests replace the LLM with a fake one: one always asks for another search to show the 5 step limit, and one calls a tool that does not exist to show error handling.

## How the agent works

1. The LLM node picks a tool or finishes.
2. The tool node runs the tool and sends the result back as JSON.
3. This repeats at most 5 times. After a tool error the LLM decides what to do next, and an identical repeated call is skipped. It stops early to ask the user when information is missing. If the 5 steps run out, the answer lists what was found and what is still unresolved.
4. The answer node writes the final answer from the tool results.

To avoid made up values, the code removes applicant details the user did not type, reads amounts, months and age directly from the message, and rejects a written answer that contains new numbers.

## Model

Inputs: age, loan amount, months, years of employment, checking account, savings and housing.

Output: chance of bad credit. Below 25% is Low, 25% to below 50% is Medium, 50% or more is High. Test accuracy is 0.73.

## Limitations

- The dataset is small and old, so the estimate is only for learning.
- The lending documents and loan products are made up.
- The local model is small and can sometimes choose the wrong tool or word an answer badly.
- In this dataset people with no checking account mostly paid well, so `none` lowers the estimated risk.
