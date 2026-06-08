from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib

app = Flask(__name__)
CORS(app)

titanic_model = joblib.load('titanic_model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    
    input_df = pd.DataFrame([data])
    
    prediction = titanic_model.predict(input_df)
    
    return jsonify({"survived": int(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True, port=5000)