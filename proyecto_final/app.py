from flask import Flask, render_template, request, jsonify
import joblib, json, numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)

# Load models
scaler = joblib.load('models/scaler.pkl')
lr_model = joblib.load('models/logistic_regression.pkl')
nn_model = joblib.load('models/neural_network.pkl')
with open('models/metrics.json') as f:
    metrics = json.load(f)

FEATURES = metrics['feature_names']
CLASSES = metrics['classes']

FEATURE_LABELS = {
    'age': 'Edad', 'sex': 'Sexo (1=M, 0=F)', 'cp': 'Tipo de Dolor Torácico (0-3)',
    'trestbps': 'Presión Arterial en Reposo (mmHg)', 'chol': 'Colesterol Sérico (mg/dl)',
    'fbs': 'Glucosa en Ayuno >120mg/dl (1=Sí)', 'restecg': 'Resultados ECG en Reposo (0-2)',
    'thalach': 'Frecuencia Cardíaca Máxima', 'exang': 'Angina Inducida por Ejercicio (1=Sí)',
    'oldpeak': 'Depresión ST por Ejercicio', 'slope': 'Pendiente ST (0-2)',
    'ca': 'Vasos Principales Coloreados (0-3)', 'thal': 'Talasemia (1=Normal, 2=Defecto Fijo, 3=Defecto Reversible)'
}

@app.route('/')
def index():
    return render_template('index.html', features=FEATURES, feature_labels=FEATURE_LABELS, metrics=metrics)

@app.route('/predict_individual', methods=['POST'])
def predict_individual():
    data = request.json
    model_type = data.get('model', 'logistic')
    values = [float(data.get(f, 0)) for f in FEATURES]
    X = np.array(values).reshape(1, -1)
    X_s = scaler.transform(X)
    model = lr_model if model_type == 'logistic' else nn_model
    pred = model.predict(X_s)[0]
    proba = model.predict_proba(X_s)[0].tolist()
    return jsonify({
        'prediction': int(pred),
        'label': CLASSES[int(pred)],
        'probability': proba,
        'model': 'Regresión Logística' if model_type == 'logistic' else 'Red Neuronal'
    })

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    data = request.json
    model_type = data.get('model', 'logistic')
    rows = data.get('rows', [])
    if not rows:
        return jsonify({'error': 'No data provided'}), 400
    df = pd.DataFrame(rows, columns=FEATURES)
    X_s = scaler.transform(df)
    model = lr_model if model_type == 'logistic' else nn_model
    preds = model.predict(X_s)
    true_labels = data.get('true_labels', None)
    result = {'predictions': preds.tolist(), 'labels': [CLASSES[p] for p in preds]}
    if true_labels and len(true_labels) == len(preds):
        y_true = np.array(true_labels)
        cm = confusion_matrix(y_true, preds).tolist()
        result['metrics'] = {
            'confusion_matrix': cm,
            'accuracy': round(accuracy_score(y_true, preds), 4),
            'precision': round(precision_score(y_true, preds, average='weighted'), 4),
            'recall': round(recall_score(y_true, preds, average='weighted'), 4),
            'f1': round(f1_score(y_true, preds, average='weighted'), 4),
        }
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
