from typing import Optional

import chromadb
import joblib
import pandas as pd
from langchain_core.tools import tool
from neo4j import GraphDatabase

NEO4J_URI = "bolt://localhost:7687"
NEO4J_LOGIN = ("neo4j", "creditrisk123")

LIMITS = {
    "age": (18, 75),
    "credit_amount": (250, 20000),
    "duration_months": (4, 72),
    "employment_years": (0, 50),
}

CHOICES = {
    "checking_account": ["none", "negative", "low", "high"],
    "savings": ["unknown", "low", "medium", "high"],
    "housing": ["own", "rent", "free"],
}


@tool(description=(
    "Estimates the credit risk of an applicant with a machine learning model. "
    "Pass only the values the user wrote and leave the others empty. "
    "credit_amount is in DM. employment_years is 0 if unemployed. "
    "checking_account: none, negative, low or high. savings: unknown, low, medium or high. "
    "housing: own, rent or free."
))
def predict_credit_risk(
    age: Optional[float] = None,
    credit_amount: Optional[float] = None,
    duration_months: Optional[float] = None,
    employment_years: Optional[float] = None,
    checking_account: Optional[str] = None,
    savings: Optional[str] = None,
    housing: Optional[str] = None,
):
    applicant = {
        "age": age,
        "credit_amount": credit_amount,
        "duration_months": duration_months,
        "employment_years": employment_years,
        "checking_account": checking_account,
        "savings": savings,
        "housing": housing,
    }

    for name, (low, high) in LIMITS.items():
        if applicant[name] is not None and not low <= applicant[name] <= high:
            return {"status": "error", "message": f"{name} must be between {low} and {high}"}

    for name, allowed in CHOICES.items():
        if applicant[name] is not None and applicant[name] not in allowed:
            return {"status": "error", "message": f"{name} must be one of: {', '.join(allowed)}"}

    missing = [name for name, value in applicant.items() if value is None]
    if missing:
        return {"status": "missing_information", "missing": missing}

    model = joblib.load("credit_model.joblib")
    percent = round(float(model.predict_proba(pd.DataFrame([applicant]))[0][1]) * 100, 1)

    if percent < 25:
        category = "Low"
    elif percent < 50:
        category = "Medium"
    else:
        category = "High"

    return {
        "status": "ok",
        "risk_category": category,
        "bad_credit_probability_percent": percent,
        "applicant": applicant,
    }


@tool(description=(
    "Searches the lending policy documents. Use it for interest rates, fees, late payments, "
    "down payment, guarantor, fair lending and ways to lower risk."
))
def search_lending_documents(query: str):
    if not query.strip():
        return {"status": "error", "message": "The query is empty"}

    collection = chromadb.PersistentClient(path="chroma_db").get_collection("lending")
    found = collection.query(query_texts=[query], n_results=2)
    passages = [
        {"source": info["source"], "text": text}
        for text, info in zip(found["documents"][0], found["metadatas"][0])
    ]
    return {"status": "ok", "passages": passages}


@tool(description=(
    "Looks up loan products in the graph database. Use it for the required documents, eligibility "
    "conditions, policies and limits of a loan. loan_product can be personal, car, home, education "
    "or business. Leave it empty to list all loan products."
))
def query_loan_graph(loan_product: str = ""):
    name = loan_product.lower().replace("loan", "").strip()

    with GraphDatabase.driver(NEO4J_URI, auth=NEO4J_LOGIN) as driver:
        records = driver.execute_query("MATCH (p:LoanProduct) RETURN p.name AS name ORDER BY name").records
        products = [record["name"] for record in records]

        if not name:
            return {"status": "ok", "products": products}

        records = driver.execute_query(
            """
            MATCH (p:LoanProduct)
            WHERE toLower(p.name) CONTAINS $name
            RETURN p.name AS product,
                   p.min_amount AS min_amount,
                   p.max_amount AS max_amount,
                   p.max_months AS max_months,
                   [(p)-[:HAS_CONDITION]->(c) | c.description] AS conditions,
                   [(p)-[:REQUIRES_DOCUMENT]->(d) | d.name] AS documents,
                   [(p)-[:FOLLOWS_POLICY]->(r) | r.name + ': ' + r.description] AS policies
            """,
            name=name,
        ).records

    if not records:
        return {"status": "error", "message": f"Unknown loan product. Available: {', '.join(products)}"}

    return {"status": "ok", **records[0].data()}
