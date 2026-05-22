from pathlib import Path
import os

import torch
from flask import Flask, jsonify, render_template, request
from transformers import AutoModelForSequenceClassification, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "bert_hotel_reviews"
FALLBACK_MODEL_NAME = os.getenv("FALLBACK_MODEL_NAME", "bert-base-uncased")

LABEL_NAMES = {
    0: "1 étoile",
    1: "2 étoiles",
    2: "3 étoiles",
    3: "4 étoiles",
    4: "5 étoiles",
}


class HotelReviewPredictor:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_source = None
        self.warning = None
        self.tokenizer = None
        self.model = None
        self._load()

    def _load_source(self, source: str | Path) -> bool:
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(source)
            self.model = AutoModelForSequenceClassification.from_pretrained(source)
            self.model.to(self.device)
            self.model.eval()
            self.model_source = str(source)
            return True
        except Exception:
            return False

    def _load(self) -> None:
        model_dir = os.getenv("MODEL_DIR")
        candidate_sources = []
        if model_dir:
            candidate_sources.append(Path(model_dir))
        candidate_sources.append(DEFAULT_MODEL_PATH)
        candidate_sources.append(FALLBACK_MODEL_NAME)

        for source in candidate_sources:
            if isinstance(source, Path) and not source.exists():
                continue
            if self._load_source(source):
                if str(source) == FALLBACK_MODEL_NAME:
                    self.warning = (
                        "Le modèle fine-tuné n'a pas été trouvé localement. "
                        "Chargement du modèle de secours pré-entraîné."
                    )
                return

        raise RuntimeError(
            "Impossible de charger un modèle. Exportez d'abord le meilleur modèle "
            "du notebook dans models/bert_hotel_reviews ou définissez MODEL_DIR."
        )

    def predict(self, text: str) -> dict:
        text = text.strip()
        if not text:
            raise ValueError("Le texte de la critique est vide.")

        encoded = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)
            probabilities = torch.softmax(outputs.logits, dim=-1).squeeze(0)

        prediction_index = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[prediction_index].item())
        star_rating = prediction_index + 1

        class_probabilities = [
            {
                "label": LABEL_NAMES[index],
                "value": round(float(probabilities[index].item()) * 100, 2),
            }
            for index in range(len(LABEL_NAMES))
        ]

        return {
            "prediction_index": prediction_index,
            "star_rating": star_rating,
            "label": LABEL_NAMES[prediction_index],
            "confidence": round(confidence * 100, 2),
            "probabilities": class_probabilities,
        }


app = Flask(__name__)
predictor = HotelReviewPredictor()


@app.route("/", methods=["GET", "POST"])
def index():
    review_text = ""
    result = None
    error = None

    if request.method == "POST":
        review_text = request.form.get("review", "").strip()
        if not review_text:
            error = "Veuillez saisir une critique avant de lancer la prédiction."
        else:
            try:
                result = predictor.predict(review_text)
            except Exception as exc:
                error = str(exc)

    return render_template(
        "index.html",
        review_text=review_text,
        result=result,
        error=error,
        model_source=predictor.model_source,
        warning=predictor.warning,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    review_text = (payload.get("review") or "").strip()
    if not review_text:
        return jsonify({"error": "Le champ 'review' est obligatoire."}), 400

    try:
        result = predictor.predict(review_text)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)