from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
try:
    model = joblib.load('A.pkl')
except Exception as e:
    model = None
    print("Error loading model:", e)

@app.route('/')
def home():
    return render_template('index.html')
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Only use the 3 features your model expects
        features = [
            float(request.form['G1']),
            float(request.form['G2']),
            float(request.form['studytime'])
        ]
        features = np.array([features])
        prediction = model.predict(features)
        score = round(prediction[0], 2)
        return render_template('index.html', prediction=f"Estimated Final Grade: {score}")
    except Exception as e:
        print("Error during prediction:", e)
        return render_template('index.html', prediction="Error: Please enter valid numbers.")

if __name__ == '__main__':
    app.run(debug=True)



