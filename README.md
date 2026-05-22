# Hotel Review Classifier Web App

Application web Flask pour classer une critique d'hôtel en 1 à 5 étoiles avec le meilleur modèle identifié dans le notebook `classification_cretique_hotels.ipynb`.

Le notebook compare plusieurs approches, et le meilleur résultat visible dans le travail est le **fine-tuning BERT** sur `bert-base-uncased`, avec une accuracy d'environ **71 %** sur le test set. L'application Flask reprend cette approche et charge un modèle de séquence Hugging Face.

## Structure

- `app.py` : serveur Flask et logique d'inférence
- `templates/index.html` : interface utilisateur
- `static/style.css` : style visuel
- `requirements.txt` : dépendances Python

## Pré-requis

- Python 3.10+
- Un modèle fine-tuné exporté localement depuis le notebook

## Exporter le meilleur modèle du notebook

Après entraînement dans le notebook, exporte le modèle et le tokenizer dans `models/bert_hotel_reviews` avec un bloc de code similaire à celui-ci :

```python
output_dir = "models/bert_hotel_reviews"
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
```

Si le dossier n'existe pas, l'application tente un modèle de secours `bert-base-uncased`, mais les prédictions ne seront alors pas celles du modèle fine-tuné du notebook.

## Installation

```bash
pip install -r requirements.txt
```

## Lancement

```bash
python app.py
```

Puis ouvre `http://127.0.0.1:5000`.

## API

Endpoint JSON:

```bash
POST /api/predict
Content-Type: application/json

{
  "review": "The room was clean and the staff were excellent."
}
```

Réponse:

```json
{
  "prediction_index": 4,
  "star_rating": 5,
  "label": "5 étoiles",
  "confidence": 92.4,
  "probabilities": [
    {"label": "1 étoile", "value": 0.2}
  ]
}
```

## Notes

- Les classes internes sont indexées de `0` à `4` dans le notebook, puis converties en étoiles de `1` à `5` dans l'application.
- Le texte est tronqué à `256` tokens pour l'inférence web.