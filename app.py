from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load trained model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "plant_health_regression_model.joblib"
)

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
feature_columns = bundle["feature_columns"]
categorical_features = bundle["categorical_features"]

numeric_medians = bundle["numeric_medians"]
thresholds = bundle["class_thresholds"]


# Dropdown options
PLANT_TYPES = [
    "aloe_vera", "basil", "lettuce", "mint",
    "pothos", "rose", "snake_plant", "tomato"
]

HABITATS = [
    "indoor", "garden", "greenhouse",
    "shade_house", "hydroponic", "arid_garden"
]

SEASONS = [
    "spring", "summer", "autumn", "winter", "monsoon"
]


def get_health_class(score):

    if score <= thresholds[0]:
        return "High Stress"

    elif score <= thresholds[1]:
        return "Moderate Stress"

    return "Healthy"


def get_suggestions(status):

    suggestions = {
        "Healthy": [
            "Continue the current plant care routine.",
            "Maintain suitable soil moisture.",
            "Monitor sunlight regularly.",
            "Check plant leaves for any changes."
        ],

        "Moderate Stress": [
            "Monitor soil moisture regularly.",
            "Check temperature and humidity.",
            "Adjust sunlight exposure if needed.",
            "Inspect leaves for signs of stress."
        ],

        "High Stress": [
            "Inspect the plant for signs of damage.",
            "Check soil moisture and drainage.",
            "Review light and temperature conditions.",
            "Consider adjusting the growing environment."
        ]
    }

    return suggestions[status]


@app.route("/")
def home():

    return render_template(
        "index.html",
        plants=PLANT_TYPES,
        habitats=HABITATS,
        seasons=SEASONS
    )


@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get categorical inputs
        input_data = {
            "plant_type": request.form["plant_type"],
            "habitat": request.form["habitat"],
            "season": request.form["season"]
        }

        # Get numerical inputs
        numeric_fields = [
            "air_humidity_pct",
            "soil_humidity_pct",
            "ethylene_ppm",
            "co2_ppm",
            "o2_ppm",
            "ldr_on_plant",
            "leaf_color_index",
            "temperature_c"
        ]

        for field in numeric_fields:
            input_data[field] = float(request.form[field])

        # Create dataframe in training feature order
        input_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        # Match categorical data types
        for col in categorical_features:
            input_df[col] = input_df[col].fillna(
                "Unknown"
            ).astype(str)

        # Predict health score
        prediction = float(model.predict(input_df)[0])

        prediction = max(0, min(100, prediction))

        health_score = round(prediction, 2)

        # Predict health class
        status = get_health_class(health_score)

        suggestions = get_suggestions(status)

        return render_template(
            "result.html",
            score=health_score,
            status=status,
            suggestions=suggestions
        )

    except Exception as e:

        return f"Prediction Error: {str(e)}", 400


if __name__ == "__main__":
    app.run(debug=True)
