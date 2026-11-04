import streamlit as st
from match import Matcher

st.set_page_config(page_title="JobMatch AI", layout="wide")
st.title("JobMatch AI: CV to Germany jobs")
st.caption("Semantic matching with multilingual embeddings · data: Bundesagentur für Arbeit")

@st.cache_resource
def get_matcher():
    return Matcher()

m = get_matcher()

with st.sidebar:
    cities = st.multiselect("City (optional)", sorted(m.df["city"].dropna().unique()))
    home = st.checkbox("Home office possible only")
    k = st.slider("Number of matches", 5, 30, 10)

cv = st.text_area("Paste your CV or a short profile (German or English)", height=220)

if st.button("Find jobs") and cv.strip():
    res = m.match(cv, top_k=k, cities=cities, homeoffice_only=home)
    st.subheader("Top matches")
    out = res[["title", "employer", "city", "homeoffice", "score"]].copy()
    out["score"] = (out["score"] * 100).round(1)
    st.dataframe(out, width="stretch")

    missing, have = m.skill_gap(cv, res)
    st.subheader("Skill gap")
    st.write("Skills found in your CV:", ", ".join(sorted(have)) or "none detected")
    if missing:
        st.write("Frequently requested but missing:")
        st.bar_chart({s: n for s, n in missing[:8]})