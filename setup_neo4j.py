from neo4j import GraphDatabase

from tools import NEO4J_LOGIN, NEO4J_URI

ID = "National ID"
SALARY = "Salary slips for the last 3 months"
BANK_6 = "Bank statements for the last 6 months"
BANK_12 = "Bank statements for the last 12 months"
DEBT_LIMIT = "Total monthly debt payments below 40 percent of net income"

POLICIES = {
    "Affordability Policy": "Checks that the applicant can pay the monthly installment from their income.",
    "Credit Risk Review Policy": "Applications with a high risk estimate get a manual review by a credit officer.",
    "Fair Lending Policy": "Gender, religion and nationality must not be used to judge an application.",
    "Collateral Policy": "The car, property or business asset is used as security for the loan.",
    "Guarantor Policy": "A second person agrees to repay the loan if the borrower cannot.",
}

PRODUCTS = [
    {
        "name": "Personal Loan", "min_amount": 500, "max_amount": 10000, "max_months": 48,
        "conditions": ["Age between 21 and 65", "Employed for at least 1 year", DEBT_LIMIT],
        "documents": [ID, SALARY, BANK_6],
        "policies": ["Affordability Policy", "Credit Risk Review Policy", "Fair Lending Policy"],
    },
    {
        "name": "Car Loan", "min_amount": 2000, "max_amount": 20000, "max_months": 60,
        "conditions": ["Age between 21 and 65", "Employed for at least 1 year",
                       "Down payment of at least 20 percent of the car price", DEBT_LIMIT],
        "documents": [ID, SALARY, BANK_6, "Driving licence", "Vehicle price quotation"],
        "policies": ["Affordability Policy", "Collateral Policy", "Fair Lending Policy"],
    },
    {
        "name": "Home Loan", "min_amount": 10000, "max_amount": 200000, "max_months": 240,
        "conditions": ["Age between 25 and 60", "Employed for at least 4 years",
                       "Down payment of at least 25 percent of the property value", DEBT_LIMIT],
        "documents": [ID, SALARY, BANK_12, "Property title deed", "Property valuation report"],
        "policies": ["Affordability Policy", "Collateral Policy", "Credit Risk Review Policy",
                     "Fair Lending Policy"],
    },
    {
        "name": "Education Loan", "min_amount": 500, "max_amount": 15000, "max_months": 60,
        "conditions": ["Age between 18 and 35", "Admitted to a recognised school or university",
                       "A guarantor is needed if the student has no regular income"],
        "documents": [ID, "Admission letter", "Tuition fee statement", "Guarantor ID and proof of income"],
        "policies": ["Guarantor Policy", "Fair Lending Policy"],
    },
    {
        "name": "Small Business Loan", "min_amount": 3000, "max_amount": 20000, "max_months": 60,
        "conditions": ["Age between 25 and 65", "Business running for at least 2 years",
                       "Business shows a profit in the last financial year"],
        "documents": [ID, "Commercial registration", "Tax returns for the last 2 years", "Business plan", BANK_12],
        "policies": ["Affordability Policy", "Collateral Policy", "Credit Risk Review Policy",
                     "Fair Lending Policy"],
    },
]

CREATE_POLICY = "MERGE (r:Policy {name: $name}) SET r.description = $description"

CREATE_PRODUCT = """
MERGE (p:LoanProduct {name: $name})
SET p.min_amount = $min_amount, p.max_amount = $max_amount, p.max_months = $max_months
FOREACH (text IN $conditions |
    MERGE (c:Condition {description: text})
    MERGE (p)-[:HAS_CONDITION]->(c))
FOREACH (title IN $documents |
    MERGE (d:Document {name: title})
    MERGE (p)-[:REQUIRES_DOCUMENT]->(d))
FOREACH (policy IN $policies |
    MERGE (r:Policy {name: policy})
    MERGE (p)-[:FOLLOWS_POLICY]->(r))
"""

with GraphDatabase.driver(NEO4J_URI, auth=NEO4J_LOGIN) as driver:
    driver.execute_query("MATCH (n) DETACH DELETE n")
    for name, description in POLICIES.items():
        driver.execute_query(CREATE_POLICY, name=name, description=description)
    for product in PRODUCTS:
        driver.execute_query(CREATE_PRODUCT, parameters_=product)

print("Graph created")
