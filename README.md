# MSME Credit Scoring Dashboard

An explainable credit scorecard for small-business lending, built with Streamlit.

- **Score an applicant:** points-based score, Approve / Review / Decline band, estimated default probability and the factors behind it
- **Portfolio insights:** default rates by sector, business age, loan size and term, and by approval year
- **Model check:** AUC/KS, cut-off trade-off, score distribution, ROC curve and calibration
- **Kenya context:** World Bank Enterprise Survey 2025 access-to-finance indicators for Kenya

**Data:** U.S. Small Business Administration loans approved 1987–2010 (paid in full vs charged off), and World Bank Enterprise Surveys, Kenya 2025 Country Profile.

**Run locally:** `pip install -r requirements.txt` then `streamlit run app.py`

Kevin Omondi Owuor · https://kevowuor254.github.io
