# Notes for the discussion

For the team. Open the file named in each answer and find the code yourself.

## One request from start to end

Question: "I am 30 ... What is my credit risk?"

1. `ask` in `agent.py` starts the graph with the question.
2. `llm_node` sends the system prompt and messages to the LLM. The LLM answers with a tool call.
3. `tool_node` checks the values, runs the tool and stores the JSON result.
4. The graph goes back to `llm_node`. The LLM sees the result and stops calling tools.
5. `answer_node` writes the final answer.

## Questions and answers

**What is LangGraph doing here?**
It runs the workflow as a graph. Nodes are Python functions and edges say which node comes next. It is not a database.

**What are the nodes?**
`llm`, `tools` and `answer`.

**What is in the state?**
`messages`, `question`, `results` (tool results) and `iteration`.

**Where is the limit of 5?**
`llm_node` adds 1 to `iteration`. `after_tools` goes to the answer node when it reaches `MAX_ITERATIONS`.

**What happens when the 5 steps run out?**
`limit_report` in `agent.py` adds which tools gave results and what is still unresolved (errors, missing values, or that the agent was not finished).

**What does the agent do after a tool error?**
The error goes back to the LLM as JSON and the LLM decides: fix the input, try another tool, or finish. Example in the test log: for "boat loan" it tried the graph again, then told the user the product does not exist.

**How do you stop it from looping on the same failed call?**
`llm_node` remembers every call made for the current question (`calls_this_turn`). If the LLM asks for exactly the same call again, it is skipped and the agent finishes.

**Why does the loop stop when information is missing?**
Only the user can give it, so the agent stops and asks instead of guessing.

**How does it compare scenarios?**
For "what if" questions or "compare 12, 24 and 36 months", the LLM calls `predict_credit_risk` once per option. `compare` in `agent.py` then shows what changed and how much the chance of bad credit went up or down, also against the estimate from the previous question.

**How did you test it?**
`test.py` calls each tool directly, then runs questions through the agent. Two tests use a fake LLM to force the 5 step limit and an unknown tool. Results are in `logs/test_logs.txt`.

**What are the conditional edges?**
`after_llm`: if there is a tool call go to `tools`, otherwise `answer`. `after_tools`: go to `answer` if information is missing or the limit is reached, otherwise back to `llm`.

**How does the LLM know the tools?**
Each tool in `tools.py` has a name, a description and typed inputs. `bind_tools` sends these to the model.

**Which ML model is it?**
Logistic regression on the German Credit data (1000 applicants, 700 good and 300 bad). It is a classification problem.

**What preprocessing was done?**
We chose 7 features, changed codes such as `A11` into words, one hot encoded the text columns and scaled the number columns. These steps are inside one scikit-learn pipeline, so training and prediction match.

**How good is the model?**
On the 20% test set: accuracy 0.73, ROC AUC about 0.78. Recall for bad credit is only about 0.37, so it misses many risky applicants.

**What is ChromaDB used for?**
Search by meaning. Each section of a document is one chunk. ChromaDB turns each chunk into an embedding (a list of numbers) with all-MiniLM-L6-v2 and returns the 2 closest chunks.

**What is a weak point of the search?**
It always returns the 2 closest chunks, even if the question is not about lending.

**What is in the Neo4j graph?**
Nodes: `LoanProduct`, `Condition`, `Document`, `Policy`. Relationships: `HAS_CONDITION`, `REQUIRES_DOCUMENT`, `FOLLOWS_POLICY`.

**Who writes the Cypher queries?**
We do. The LLM only gives the loan product name, which is passed as a parameter.

**ChromaDB or Neo4j, what is the difference?**
ChromaDB finds text with a similar meaning. Neo4j follows exact relationships, such as which documents a car loan requires.

**How do you stop the model from inventing values?**
`only_user_values` removes details the user never typed and reads age, amount and months from the message. If the LLM calls the risk model with no details on a question that is not about risk, the call is skipped so it chooses again. A written answer with new numbers is replaced by the tool results.

**Is the final answer always written by the LLM?**
No. Risk estimates, comparisons, loan lists, missing information and errors are written by the code. The LLM writes the answer for document searches and loan details.

**What happens if Neo4j is off?**
`tool_node` catches the error and returns it as a result, so the program does not crash.

**How does the chat window work?**
`gui.py` uses Tkinter, which comes with Python. It calls the same `ask` function as the terminal chat. The agent runs in a separate thread so the window does not freeze while the model is thinking.

## Try before the discussion

- Run `docker compose stop` and ask for car loan documents, then `docker compose start`.
- Set `MAX_ITERATIONS = 1` in `agent.py` and ask a question with two parts.
- Add a `.md` file in `data/documents`, run `build_vector_db.py` and ask about it.
- Open http://localhost:7474 and run `MATCH (n)-[r]->(m) RETURN n, r, m`.
