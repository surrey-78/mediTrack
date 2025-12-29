from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import google.generativeai as genai
from sklearn import preprocessing
from sklearn.tree import DecisionTreeClassifier
import os

app = Flask(__name__)

# --- 1. Gemini AI Configuration ---
# WARNING: Do not hardcode your API key if you plan to share this code.
# Use a new key. Delete the exposed key ending in ...BP_U immediately.
API_KEY = "AIzaSyDyY2piSS2WNksTjFRcmXRjhgPvYUtBP_U" 
genai.configure(api_key=API_KEY)
gemini_model = genai.GenerativeModel('gemini-2.5-flash')

# --- 2. ML Model Training ---
training = pd.read_csv('Data/Training.csv')
cols = training.columns[:-1]

le = preprocessing.LabelEncoder()
le.fit(training['prognosis'])

X = training[cols]
y = le.transform(training['prognosis'])
clf = DecisionTreeClassifier()
clf.fit(X, y)

def train_secondary():
    df = pd.read_csv('Data/Training.csv')
    sec = DecisionTreeClassifier()
    sec.fit(df.iloc[:, :-1], df['prognosis'])
    return sec

sec_clf = train_secondary()

# --- 3. Master Data Loading ---
def load_description():
    desc = {}
    try:
        df = pd.read_csv('MasterData/symptom_Description.csv', header=None)
        for _, row in df.iterrows(): desc[row[0]] = row[1]
    except Exception: pass
    return desc

def load_severity():
    sev = {}
    try:
        df = pd.read_csv('MasterData/symptom_severity.csv', header=None)
        for _, row in df.iterrows(): sev[row[0]] = int(row[1])
    except Exception: pass
    return sev

def load_precautions():
    pre = {}
    try:
        df = pd.read_csv('MasterData/symptom_precaution.csv', header=None)
        for _, row in df.iterrows(): 
            pre[row[0]] = [r for r in row[1:].tolist() if pd.notna(r)]
    except Exception: pass
    return pre

description_list = load_description()
severityDictionary = load_severity()
precautionDictionary = load_precautions()
symptoms = list(cols)

# --- 4. Routes ---

@app.route('/')
def index():
    return render_template('index.html', symptoms=symptoms)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_input = data.get('message', '').strip()
    
    if not user_input:
        return jsonify({"reply": "I'm listening. Please describe what you are feeling."})

    # Structured prompt for consistent AI behavior
    prompt = (
        f"You are MedPulse AI, a supportive medical assistant. "
        f"Patient input: '{user_input}'. "
        "Task: "
        "1. Acknowledge symptoms mentioned empathetically. "
        "2. If symptoms sound chronic (over 7 days), advise professional consultation. "
        "3. Keep response under 50 words. "
        "4. DO NOT provide a medical diagnosis. "
        "5. Direct them to use the symptom selector grid on the home page for a detailed ML analysis."
    )

    try:
        response = gemini_model.generate_content(prompt)
        if response and response.text:
            return jsonify({"reply": response.text})
        return jsonify({"reply": "I heard you, but I'm having trouble thinking. Please try the symptom grid!"})
    except Exception as e:
        print(f"Gemini API Error: {e}")
        return jsonify({"reply": "My AI module is temporarily offline. Please use the symptom selection grid below."})

@app.route('/predict', methods=['POST'])
def predict():
    selected = request.form.getlist('symptoms')
    name = request.form.get('name', 'Patient')
    
    try:
        days = int(request.form.get('days', 0))
    except ValueError:
        days = 0

    if not selected:
        return redirect(url_for('index'))

    # Prepare input for ML model
    input_vector = np.zeros(len(cols))
    symptoms_dict = {symptom: idx for idx, symptom in enumerate(cols)}
    for s in selected:
        if s in symptoms_dict:
            input_vector[symptoms_dict[s]] = 1

    # Get Predictions
    pred_enc = clf.predict([input_vector])[0]
    pred = le.inverse_transform([pred_enc])[0]
    sec_pred = sec_clf.predict([input_vector])[0]

    # Calculate Advice
    s_score = sum([severityDictionary.get(item, 0) for item in selected])
    # Avoid division by zero if no symptoms are (somehow) selected
    divisor = len(selected) + 1
    advice = "Consult a doctor immediately." if (s_score * days / divisor) > 13 else "Take the precautions listed below."
    
    return render_template(
        'result.html', 
        name=name, 
        disease=pred, 
        second=sec_pred, 
        description=description_list.get(pred, 'No detailed description available.'), 
        precautions=precautionDictionary.get(pred, []), 
        advice=advice
    )

@app.route('/about')
def about(): return render_template('about.html')

@app.route('/blog')
def blog(): return render_template('blog.html')

@app.route('/contact')
def contact(): return render_template('contact.html')

@app.route('/developer')
def developer(): return render_template('developer.html')

if __name__ == '__main__':
    app.run(debug=True)