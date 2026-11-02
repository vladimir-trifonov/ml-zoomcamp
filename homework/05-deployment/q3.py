import pickle
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("pipeline.bin")

lead = {
    "lead_source": "paid_ads",
    "industry": "technology",
    "employment_status": "employed",
    "location": "north_america",
    "number_of_courses_viewed": 2,
    "annual_income": 79276.0,
    "interaction_count": 4,
    "lead_score": 0.41,
}

with MODEL_PATH.open("rb") as f:
    pipeline = pickle.load(f)

probability = float(pipeline.predict_proba([lead])[0, 1])
assert 0 < probability < 1
print(round(probability, 3))
