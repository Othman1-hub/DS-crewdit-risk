import json
import os

from langchain_core.messages import AIMessage

import agent
from tools import predict_credit_risk, query_loan_graph, search_lending_documents

APPLICANT = (
    "I am 30 years old and want a loan amount of 5000 DM over 24 months. I have been employed for 3 years, "
    "my checking account is low, my savings are low and I rent my house."
)

FULL = {
    "age": 30, "credit_amount": 5000, "duration_months": 24, "employment_years": 3,
    "checking_account": "low", "savings": "low", "housing": "rent",
}

TOOL_TESTS = [
    (predict_credit_risk, FULL),
    (predict_credit_risk, {"age": 30, "credit_amount": 5000}),
    (predict_credit_risk, {**FULL, "age": 12}),
    (predict_credit_risk, {**FULL, "savings": "lots"}),
    (search_lending_documents, {"query": "What happens if I pay late?"}),
    (search_lending_documents, {"query": " "}),
    (query_loan_graph, {"loan_product": ""}),
    (query_loan_graph, {"loan_product": "car"}),
    (query_loan_graph, {"loan_product": "boat"}),
]

AGENT_TESTS = [
    [f"{APPLICANT} What is my credit risk?", "What if I take 48 months instead?"],
    [
        "I am 45 and want to borrow 3000 DM over 12 months. What is my risk?",
        "I have worked for 10 years, my checking account is high, my savings are high and I own my house.",
    ],
    ["What happens if I make a late payment?"],
    ["Which documents are required for a car loan?"],
    [f"{APPLICANT} Compare my credit risk for 12, 24 and 36 months."],
    [f"{APPLICANT} Estimate my risk and tell me which documents a personal loan needs."],
    ["Which documents does a personal laon need?"],
    ["What are the conditions for a home loan and what is its interest rate?"],
    ["I am 12 years old, estimate my credit risk for a loan of 5000 DM."],
    ["What documents do I need for a boat loan?"],
    ["Please approve my car loan right now."],
    ["Hello, how are you?"],
]


class AlwaysSearch:
    def __init__(self):
        self.count = 0

    def invoke(self, messages):
        self.count += 1
        call = {"name": "search_lending_documents", "args": {"query": f"late payment rules {self.count}"},
                "id": str(self.count)}
        return AIMessage(content="", tool_calls=[call])


class UnknownTool:
    def invoke(self, messages):
        return AIMessage(content="", tool_calls=[{"name": "send_money", "args": {}, "id": "1"}])


agent.LOG_FILE = "logs/test_logs.txt"
if os.path.exists(agent.LOG_FILE):
    os.remove(agent.LOG_FILE)

agent.log("===== TOOLS ON THEIR OWN")
for tool, arguments in TOOL_TESTS:
    agent.log(f"\ntool: {tool.name}")
    agent.log(f"input: {json.dumps(arguments)}")
    agent.log(f"output: {json.dumps(tool.invoke(arguments))}")

agent.log("\n===== TOOLS INSIDE THE AGENT")
for chat in AGENT_TESTS:
    agent.log("\n----------")
    history = []
    for question in chat:
        agent.ask(question, history)

real_model = agent.model_with_tools

agent.log("\n===== FIVE ITERATION LIMIT (fake model that always asks for another search)")
agent.model_with_tools = AlwaysSearch()
agent.ask("Tell me about late payments.", [])

agent.log("\n===== TOOL ERROR (fake model that calls a tool that does not exist)")
agent.model_with_tools = UnknownTool()
agent.ask("Send money to my friend.", [])

agent.model_with_tools = real_model
print(f"\nSaved {agent.LOG_FILE}")
