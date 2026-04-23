from pathlib import Path
from uuid import uuid4

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from inference import predict_from_image
from symptom_rules import top_symptom_prediction


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
UPLOAD_DIR = PROJECT_ROOT / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(
    __name__,
    template_folder=str(FRONTEND_DIR),
    static_folder=str(FRONTEND_DIR),
    static_url_path="/static",
)
CORS(app)


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/predict")
def predict():
    file = request.files.get("image")
    description = request.form.get("description", "").strip()

    if not file:
        return jsonify({"error": "Please upload an image."}), 400

    file_ext = Path(file.filename).suffix.lower() or ".jpg"
    safe_name = f"{uuid4().hex}{file_ext}"
    image_path = UPLOAD_DIR / safe_name
    file.save(image_path)

    image_result = predict_from_image(image_path)
    symptom_result = top_symptom_prediction(description)

    image_label = image_result.get("label", "unknown")
    symptom_label = symptom_result.get("label", "unknown")

    if image_label == "model_not_trained":
        final_label = symptom_label
    elif symptom_label == "unknown":
        final_label = image_label
    elif image_label == symptom_label:
        final_label = image_label
    else:
        final_label = image_label

    has_disease = final_label not in ("healthy", "unknown", "model_not_trained")
    symptom_notes = symptom_result.get("notes", "")
    top_candidates = symptom_result.get("top_candidates", [])
    image_top_predictions = image_result.get("top_predictions", [])

    possible = []
    seen = set()

    for pred in image_top_predictions:
        label = pred.get("label")
        if not label or label in seen or label in ("model_not_trained", "unknown"):
            continue
        seen.add(label)
        possible.append({"label": label, "source": "image", "score": pred.get("confidence", 0)})

    for cand in top_candidates:
        label = cand.get("label")
        if not label or label in seen or label in ("model_not_trained", "unknown"):
            continue
        seen.add(label)
        possible.append({"label": label, "source": "symptom", "score": cand.get("score", 0)})

    possible = possible[:5]

    if has_disease:
        advice = "Consult a local agronomist for treatment confirmation."
    elif final_label == "healthy":
        advice = "Plant appears healthy based on current inputs."
    else:
        advice = "Try adding sharper image + more symptom details (spots, color, spread speed)."

    if symptom_notes:
        advice = f"{advice} Symptom insight: {symptom_notes}"

    return jsonify(
        {
            "final_prediction": final_label,
            "has_disease": has_disease,
            "image_prediction": image_result,
            "symptom_prediction": symptom_result,
            "top_symptom_candidates": top_candidates,
            "possible_diseases": possible,
            "advice": advice,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
