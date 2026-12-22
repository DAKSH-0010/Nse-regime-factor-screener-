"""Entry point: run with `streamlit run app.py`."""
import streamlit as st

st.set_page_config(page_title="NIFTY 500 factor dashboard", layout="wide")

page = st.navigation(
    [
        st.Page("views/overview.py", title="Overview", default=True),
        st.Page("views/screener.py", title="Screener"),
        st.Page("views/regimes.py", title="Regimes"),
        st.Page("views/robustness.py", title="Robustness"),
        st.Page("views/out_of_sample.py", title="Out of sample"),
    ],
    position="top",
)
page.run()
