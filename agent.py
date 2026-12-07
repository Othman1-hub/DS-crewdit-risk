import json
import os
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from tools import predict_credit_risk, query_loan_graph, search_lending_documents

MAX_ITERATIONS = 5
LOG_FILE = "logs/agent_log.txt"

SYSTEM_PROMPT = """You are a credit risk assistant. Use the tools to get information, never answer from memory.
Risk or what-if: predict_credit_risk with every value the user gave so far. Never guess a value.
Documents, conditions or list of loans: query_loan_graph.
Interest, fees, payments or advice: search_lending_documents.
After the tools have answered everything, reply DONE.
Compare options (for example several loan periods) with one predict_credit_risk call per option.
On a tool error, fix the input, try another tool, or reply DONE."""

ANSWER_PROMPT = """Answer the user's question in short, simple English using only the tool results.
Do not add any fact or number that is not in the results. All money is in DM.
If a result says something failed or does not exist, say so clearly.
Never give your own risk level. You cannot approve or reject loans."""

QUESTIONS = {
    "age": "your age",
    "credit_amount": "the loan amount in DM",
    "duration_months": "the repayment period in months",
    "employment_years": "your years of employment (0 if unemployed)",
    "checking_account": "your checking account (none, negative, low or high)",
    "savings": "your savings (unknown, low, medium or high)",
    "housing": "your housing (own, rent or free)",
}

WORDS_NEEDED = {
    "employment_years": "employ|work|job",
    "checking_account": "checking",
    "savings": "saving",
    "housing": "own|rent|free",
}

NUMBER_PATTERNS = {
    "age": r"(?:i am|i'm|aged) (\d+)",
    "credit_amount": r"(\d+) ?dm\b",
    "duration_months": r"(\d+) ?months?\b",
}

TOOLS = {t.name: t for t in [predict_credit_risk, search_lending_documents, query_loan_graph]}

model = ChatOllama(model="qwen2.5:3b", temperature=0, num_ctx=8192)
model_with_tools = model.bind_tools(list(TOOLS.values()))


class State(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    results: list
    iteration: int


def log(text):
    print(text)
    os.makedirs("logs", exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(text + "\n")


def numbers(text):
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))}


def only_user_values(arguments, messages):
    typed = [m.content.lower().replace(",", "") for m in messages if isinstance(m, HumanMessage)]
    said = " ".join(typed)
    kept = {}

    for name, value in arguments.items():
        if value in (None, ""):
            continue
        if name in WORDS_NEEDED:
            if not re.search(WORDS_NEEDED[name], said):
                continue
        elif not numbers(str(value)) <= numbers(said):
            continue
        kept[name] = value

    for name, pattern in NUMBER_PATTERNS.items():
        if kept.get(name) in numbers(typed[-1]):
            continue
        for message in reversed(typed):
            found = set(re.findall(pattern, message))
            if found:
                if len(found) == 1:
                    kept[name] = float(found.pop())
                break

    return kept


def call_key(call):
    return call["name"] + json.dumps(call["args"], sort_keys=True)


def calls_this_turn(messages):
    keys = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage):
            keys += [call_key(call) for call in message.tool_calls]
    return keys


def llm_node(state):
    reply = model_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT)] + state["messages"])
    iteration = state["iteration"] + 1

    done_before = calls_this_turn(state["messages"])
    new_calls = [call for call in reply.tool_calls if call_key(call) not in done_before]
    repeated = len(reply.tool_calls) - len(new_calls)
    reply = AIMessage(content=reply.content, tool_calls=new_calls)

    if new_calls:
        action = "call " + ", ".join(call["name"] for call in new_calls)
    else:
        action = "finish"
    if repeated:
        action += f" (skipped {repeated} repeated call)"
    log(f"[iteration {iteration}] action: {action}")

    return {"messages": [reply], "iteration": iteration}


def tool_node(state):
    messages = []
    results = list(state["results"])

    for call in state["messages"][-1].tool_calls:
        arguments = call["args"]
        if call["name"] == "predict_credit_risk":
            arguments = only_user_values(arguments, state["messages"])

        try:
            if call["name"] == "predict_credit_risk" and not arguments and "risk" not in state["question"].lower():
                output = {"status": "skipped", "message": "The user did not ask about risk. Choose another tool."}
            elif call["name"] not in TOOLS:
                raise ValueError(f"There is no tool called {call['name']}")
            else:
                output = TOOLS[call["name"]].invoke(arguments)
        except ValueError as error:
            output = {"status": "error", "message": str(error)}
        except Exception as error:
            output = {"status": "error", "message": f"{type(error).__name__}: {error}"}

        log(f"  tool: {call['name']}")
        log(f"  input: {json.dumps(arguments)}")
        log(f"  output: {json.dumps(output)}")

        results.append({"tool": call["name"], "input": arguments, "output": output})
        messages.append(ToolMessage(content=json.dumps(output), tool_call_id=call["id"]))

    return {"messages": messages, "results": results}


def show(value):
    return f"{value:g}" if isinstance(value, (int, float)) else value


def compare(old, new):
    before, after = old["applicant"], new["applicant"]
    changes = [
        f"{name.replace('_', ' ')} from {show(before[name])} to {show(after[name])}"
        for name in after
        if before[name] != after[name]
    ]
    if not changes or len(changes) > 3:
        return ""

    difference = round(new["bad_credit_probability_percent"] - old["bad_credit_probability_percent"], 1)
    direction = "higher" if difference > 0 else "lower"
    return (
        f"Compared with the previous estimate ({', '.join(changes)}): the chance of bad credit is "
        f"{abs(difference)} points {direction} "
        f"({old['bad_credit_probability_percent']}% to {new['bad_credit_probability_percent']}%)."
    )


def describe(output):
    if "risk_category" in output:
        applicant = output["applicant"]
        return (
            f"Risk estimate: {output['risk_category']} "
            f"({output['bad_credit_probability_percent']}% chance of bad credit) for "
            f"{show(applicant['credit_amount'])} DM over {show(applicant['duration_months'])} months."
        )
    if "passages" in output:
        return "\n".join(passage["text"] for passage in output["passages"])
    if "products" in output:
        names = ", ".join(output["products"])
        return f"Loan products: {names}. Name one to see its conditions and documents."

    return "\n".join([
        f"{output['product']}: {output['min_amount']} to {output['max_amount']} DM, "
        f"up to {output['max_months']} months.",
        "Conditions: " + "; ".join(output["conditions"]) + ".",
        "Required documents: " + "; ".join(output["documents"]) + ".",
        "Policies: " + " ".join(output["policies"]),
    ])


def write_answer(question, results, earlier_estimate):
    outputs = [r["output"] for r in results]
    good = [o for o in outputs if o["status"] == "ok"]
    errors = ["I could not do that. " + o["message"] for o in outputs if o["status"] == "error"]
    others = list(dict.fromkeys(describe(o) for o in good if "risk_category" not in o))
    has_estimate = any("risk_category" in o for o in good)
    wants_approval = "approve" in question.lower()
    parts = []

    if wants_approval:
        parts.append("I cannot approve or reject loans. Only a credit officer can do that.")

    previous = earlier_estimate
    shown = []
    for output in good:
        if "risk_category" in output and output["applicant"] not in shown:
            shown.append(output["applicant"])
            parts.append(describe(output))
            if previous:
                comparison = compare(previous, output)
                if comparison:
                    parts.append(comparison)
            previous = output

    parts += errors

    if has_estimate or wants_approval or all("products" in o for o in good):
        parts += others
    elif others:
        facts = "\n\n".join(errors + others)
        text = model.invoke([
            SystemMessage(content=ANSWER_PROMPT),
            HumanMessage(content=f"Question: {question}\n\nTool results:\n{facts}"),
        ]).content
        if not numbers(text) <= numbers(facts + question):
            text = facts
        parts.append(text)

    for output in outputs:
        if output["status"] == "missing_information":
            parts.append("Please also tell me: " + ", ".join(QUESTIONS[name] for name in output["missing"]) + ".")

    if has_estimate:
        parts.append("This is only an estimate, not a loan approval or rejection.")
    if not parts:
        parts.append("I can estimate credit risk, explain lending rules and show what each loan needs.")

    return "\n\n".join(parts)


def limit_report(results):
    found = sorted({r["tool"] for r in results if r["output"]["status"] == "ok"})
    unresolved = []

    for result in results:
        output = result["output"]
        if output["status"] == "error":
            unresolved.append(f"{result['tool']} failed: {output['message']}")
        if output["status"] == "missing_information":
            unresolved.append("missing " + ", ".join(output["missing"]))

    if not unresolved:
        unresolved.append("the assistant ran out of steps before it decided it had enough information")

    return "\n".join([
        f"I reached the limit of {MAX_ITERATIONS} steps.",
        f"Found: results from {', '.join(found) if found else 'no tool'}.",
        "Still unresolved: " + "; ".join(unresolved) + ".",
    ])


def last_earlier_estimate(messages):
    estimate = None
    for message in messages:
        if isinstance(message, ToolMessage) and "risk_category" in message.content:
            estimate = json.loads(message.content)
    return estimate


def answer_node(state):
    turn_start = max(i for i, m in enumerate(state["messages"]) if isinstance(m, HumanMessage))
    earlier = last_earlier_estimate(state["messages"][:turn_start])
    answer = write_answer(state["question"], state["results"], earlier)

    if state["iteration"] >= MAX_ITERATIONS and isinstance(state["messages"][-1], ToolMessage):
        answer = limit_report(state["results"]) + "\n\n" + answer

    return {"messages": [AIMessage(content=answer)]}


def after_llm(state):
    return "tools" if state["messages"][-1].tool_calls else "answer"


def after_tools(state):
    needs_user = any(r["output"]["status"] == "missing_information" for r in state["results"])
    if needs_user or state["iteration"] >= MAX_ITERATIONS:
        return "answer"
    return "llm"


graph = StateGraph(State)
graph.add_node("llm", llm_node)
graph.add_node("tools", tool_node)
graph.add_node("answer", answer_node)
graph.add_edge(START, "llm")
graph.add_conditional_edges("llm", after_llm, ["tools", "answer"])
graph.add_conditional_edges("tools", after_tools, ["llm", "answer"])
graph.add_edge("answer", END)
agent = graph.compile()


def ask(question, history):
    log(f"\nUser: {question}")
    state = agent.invoke({
        "messages": history + [HumanMessage(content=question)],
        "question": question,
        "results": [],
        "iteration": 0,
    })
    log(f"Assistant: {state['messages'][-1].content}")
    history[:] = state["messages"]
    return state


def main():
    history = []
    print("Credit Risk Assistant. Type 'new' for a new applicant or 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()
        if question == "exit":
            break
        if question == "new":
            history = []
        elif question:
            try:
                ask(question, history)
            except Exception as error:
                print(f"Something went wrong: {error}")
                print("Check that Ollama and Neo4j are running.")


if __name__ == "__main__":
    main()
