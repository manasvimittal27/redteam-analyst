"""Red-Team Analyst: Streamlit demo.

    streamlit run app.py

Synthetic data: QuickBite is fictional. The pipeline never sees ground truth;
the app only reveals it after the verdict, in a clearly labelled section.
"""

import sys
from pathlib import Path

# Lets the app import the package on Streamlit Community Cloud without `pip install -e .`
sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st  # noqa: E402

from redteam.ui.pages import REPO  # noqa: E402
from redteam.ui.theme import CSS  # noqa: E402

st.set_page_config(page_title="Red-Team Analyst", page_icon="🛡️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.session_state.setdefault("seed", 42)

nav = st.navigation(
    [
        st.Page("views/overview.py", title="Overview", icon="🛡️", default=True),
        st.Page("views/courier_pay.py", title="Courier pay", url_path="courier-pay"),
        st.Page("views/festival_promo.py", title="Festival promo", url_path="festival-promo"),
        st.Page("views/new_cuisine.py", title="New cuisine", url_path="new-cuisine"),
        st.Page("views/control.py", title="Control", url_path="control"),
    ],
    position="top",
)

_, seed_col = st.columns([5, 1])
with seed_col, st.popover(f"Seed {st.session_state['seed']}", icon="⚙️", width="stretch"):
    st.number_input("Data seed", min_value=1, max_value=10_000, key="seed",
                    help="Each seed generates a different, equally valid QuickBite year. Verdicts should hold.")

nav.run()

st.divider()
st.caption(f"Synthetic data: QuickBite is a fictional food-delivery marketplace. · [Code on GitHub]({REPO})")
