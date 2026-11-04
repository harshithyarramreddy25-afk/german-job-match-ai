from match import Matcher

TESTS = {
    "Data Analyst": "Data analyst with SQL, Excel, Power BI and dashboards for business reporting.",
    "Data Engineer": "Data engineer building ETL pipelines with Python, Spark, Airflow and cloud.",
    "Data Scientist": "Data scientist with statistics, Python, scikit-learn and predictive modelling.",
    "Machine Learning": "Machine learning engineer with PyTorch, deep learning and model deployment.",
}

m = Matcher()
for expected, profile in TESTS.items():
    top = m.match(profile, top_k=10)
    precision = (top["search_term"] == expected).mean()
    print(f"{expected:18s} precision@10 = {precision:.0%}")