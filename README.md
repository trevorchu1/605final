# What Drives Airline Passenger Satisfaction?

An end-to-end data science analysis presented as a Streamlit report, with an
LLM assistant (LangChain + OpenAI API) built in to support analysis decisions.

## Dataset

**Airline Passenger Satisfaction** (Kaggle):
https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction

About 130,000 survey responses from passengers of a US airline (about 104k
train, 26k test), covering passenger and trip details, departure and arrival
delays, 0–5 service ratings, and a binary satisfaction label
(`satisfied` vs `neutral or dissatisfied`).

## Objective

1. Predict whether a passenger will be satisfied from their trip details.
2. Identify which factors most influence satisfaction.
3. Test whether satisfaction differs significantly between travel classes.

Satisfied passengers are more likely to become repeat customers, so these
answers point to where an airline should invest in service.

## Project structure

```
data/      # dataset (train.csv, test.csv); see data/README.md
src/       # app.py (Streamlit report), ai_helper.py (LangChain + OpenAI)
figures/   # generated figures
logs/      # ai_log.json: AI prompts, responses, and decisions
report/    # exported PDF of the final report
```

## How to run

1. Clone the repo and create a virtual environment:
   ```bash
   git clone <repo-url>
   cd airline-satisfaction
   python -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Download `train.csv` and `test.csv` from the Kaggle link above into `data/`.
3. Copy `.env.example` to `.env` and add your OpenAI API key.
4. Run the app from the repo root:
   ```bash
   streamlit run src/app.py
   ```
