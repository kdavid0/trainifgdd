# USD/NOK Adaptive FX Lab

A complete Streamlit research application for indicative USD/NOK prices, adaptive Ridge forecasts at 5/10/15/30 minutes, per-horizon direction accuracy/MAE, chronological 80/20 evaluation and virtual long-USD trades using an assumed **1% total round-trip cost**.

## Install
Upload `app.py`, `model.py`, `requirements.txt` to GitHub. Deploy `app.py` on Streamlit Community Cloud, or locally run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

No Revolut connection and no real trading. The model downloads Yahoo Finance `USDNOK=X` indicative 5-minute data when the app runs. This feed can be delayed, unavailable, or have gaps; historical 5-minute coverage is limited. It is **not** your Revolut Premium executable buy/sell rate. The 1% round-trip fee is a user-specified simulation assumption, not Revolut's published Premium fee. The app cannot promise profits.

The model is refit chronologically with a rolling window of matured outcomes only. The final 20% is held out for reporting. The model uses a fixed selected horizon and entry threshold; it does not optimize on holdout. Trades enter at the next observed 5-minute quote and exit at the first quote at/after the holding horizon, subject to data-gap checks. This is approximate and optimistic versus actual executable spreads.
