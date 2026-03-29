from flask import Flask, render_template, request, jsonify, redirect, url_for
import pandas as pd
import numpy as np
import google.genai as genai
from sklearn import preprocessing
from sklearn.tree import DecisionTreeClassifier
import os
import random
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB max file size

# Ensure upload directory exists
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# --- 1. MediTrack AI Configuration ---
# Load API key from environment variable for security
API_KEY = os.environ.get('GOOGLE_API_KEY', 'AIzaSyAvbTjvr-8vJbxhdzTtuc9HuG_d9tlGjws')  # Fallback for development
if not API_KEY or API_KEY == 'AIzaSyAvbTjvr-8vJbxhdzTtuc9HuG_d9tlGjws':
    print("WARNING: Using hardcoded API key. Set GOOGLE_API_KEY environment variable for production.")

client = genai.Client(api_key=API_KEY)

def detect_language(text):
    try:
        prompt = f"Detect the language of this text and respond with only the ISO 639-1 language code (e.g., 'en', 'hi', 'bn'): {text}"
        response = client.generate_content(model='gemini-1.5-flash', contents=prompt)
        lang = response.text.strip().lower()
        return lang if len(lang) == 2 else 'en'
    except:
        return 'en'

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

# --- Iris Disease Detection Model ---
iris_diseases = [
    'Glaucoma', 'Cataract', 'Diabetic Retinopathy', 'Macular Degeneration', 'Healthy',
    'Retinitis Pigmentosa', 'Retinal Detachment', 'Hypertensive Retinopathy', 
    'Central Serous Chorioretinopathy', 'Retinal Vein Occlusion', 'Retinal Artery Occlusion',
    'Optic Neuritis', 'Uveitis', 'Keratoconus', 'Conjunctivitis', 'Dry Eye Syndrome',
    'Blepharitis', 'Chalazion', 'Pterygium', 'Pinguecula'
]

# Detailed descriptions for iris diseases
iris_descriptions = {
    'Glaucoma': 'Glaucoma is a group of eye conditions that damage the optic nerve, which is vital for good vision. This damage is often caused by abnormally high pressure in your eye. Glaucoma is one of the leading causes of blindness for people over the age of 60. It can cause gradual loss of peripheral vision and, if left untreated, can lead to complete blindness. Early detection through regular eye exams is crucial.',
    
    'Cataract': 'A cataract is a clouding of the normally clear lens of your eye. It can develop slowly and may not disturb your eyesight early on. However, as the cataract grows larger, it can cause more noticeable symptoms. Cataracts are very common in older people and can cause blurred vision, faded colors, glare, and difficulty seeing at night. If left untreated, cataracts can lead to significant vision impairment.',
    
    'Diabetic Retinopathy': 'Diabetic retinopathy is a diabetes complication that affects eyes. It\'s caused by damage to the blood vessels of the light-sensitive tissue at the back of the eye (retina). At first, diabetic retinopathy might cause no symptoms or only mild vision problems. But it can lead to blindness if left untreated. It\'s the most common cause of vision loss among people with diabetes and a leading cause of blindness in working-age adults.',
    
    'Macular Degeneration': 'Macular degeneration, also called age-related macular degeneration (AMD), is an eye disorder that affects the macula, the central part of the retina that allows you to see fine details clearly. It causes progressive vision loss in the center of your field of view. There are two types: dry AMD, which is more common and less severe, and wet AMD, which is more serious. It can make it difficult to read, drive, or recognize faces.',
    
    'Healthy': 'Your iris appears healthy with no signs of common eye diseases detected. However, regular eye check-ups are still recommended to maintain good eye health and catch any potential issues early.',
    
    'Retinitis Pigmentosa': 'Retinitis pigmentosa (RP) is a group of rare, genetic disorders that involve a breakdown and loss of cells in the retina. This causes progressive vision loss. RP is characterized by night blindness and loss of peripheral vision, eventually leading to tunnel vision. In advanced stages, it can cause complete blindness. It typically begins in childhood or adolescence.',
    
    'Retinal Detachment': 'Retinal detachment is a serious eye condition where the retina pulls away from the back of the eye. This can cause sudden flashes of light, floaters, or a shadow in your peripheral vision. If not treated promptly, it can lead to permanent vision loss. Risk factors include aging, eye injury, and certain eye conditions like high myopia.',
    
    'Hypertensive Retinopathy': 'Hypertensive retinopathy is damage to the retina caused by high blood pressure. It occurs when high blood pressure damages the blood vessels in the retina. Symptoms may include blurred vision, headaches, and in severe cases, vision loss. It\'s often a sign of uncontrolled hypertension and requires immediate medical attention.',
    
    'Central Serous Chorioretinopathy': 'Central serous chorioretinopathy (CSC) is a condition that causes fluid to build up under the retina, leading to distorted vision. It typically affects one eye and can cause a dark spot in the center of vision. CSC is more common in men aged 20-50 and is often associated with stress or corticosteroid use.',
    
    'Retinal Vein Occlusion': 'Retinal vein occlusion occurs when a vein in the retina becomes blocked, preventing blood from draining out of the retina. This can cause sudden vision loss, usually in one eye. Risk factors include high blood pressure, diabetes, and glaucoma. Prompt treatment is essential to prevent permanent vision damage.',
    
    'Retinal Artery Occlusion': 'Retinal artery occlusion is a blockage of the retinal artery that supplies blood to the retina. This is a medical emergency that can cause sudden, painless vision loss in one eye. It requires immediate treatment to try to restore blood flow and prevent permanent damage.',
    
    'Optic Neuritis': 'Optic neuritis is inflammation of the optic nerve that can cause sudden vision loss, usually in one eye. It often causes pain with eye movement and can lead to blurred vision or loss of color vision. It may be associated with multiple sclerosis or other autoimmune conditions.',
    
    'Uveitis': 'Uveitis is inflammation of the uvea, the middle layer of the eye. It can cause eye redness, pain, blurred vision, and sensitivity to light. If left untreated, it can lead to complications like cataracts, glaucoma, or permanent vision loss. It can be caused by infection, injury, or autoimmune disorders.',
    
    'Keratoconus': 'Keratoconus is a progressive eye disease where the cornea thins and bulges outward into a cone shape. This causes distorted vision, nearsightedness, and astigmatism. It typically begins in the teenage years and can progress rapidly. In severe cases, it may require corneal transplant.',
    
    'Conjunctivitis': 'Conjunctivitis, commonly known as pink eye, is inflammation of the conjunctiva (the thin, transparent layer covering the white part of the eye and inner eyelid). It can cause redness, itching, discharge, and discomfort. It may be caused by viruses, bacteria, allergies, or irritants.',
    
    'Dry Eye Syndrome': 'Dry eye syndrome occurs when your eyes don\'t produce enough tears or the tears evaporate too quickly. This can cause discomfort, redness, burning sensation, and blurred vision. It\'s more common in older adults and can be exacerbated by environmental factors, medications, or certain medical conditions.',
    
    'Blepharitis': 'Blepharitis is inflammation of the eyelids, usually along the edge where the eyelashes are attached. It can cause redness, itching, burning, and crusting of the eyelids. It may be caused by bacterial infection, seborrheic dermatitis, or dysfunction of the oil glands in the eyelids.',
    
    'Chalazion': 'A chalazion is a small, painless lump on the eyelid caused by blockage of an oil gland. It can cause swelling, redness, and discomfort. Chalazia usually resolve on their own but may require medical treatment if they persist or interfere with vision.',
    
    'Pterygium': 'A pterygium is a growth of fleshy tissue on the white of the eye that extends onto the cornea. It can cause irritation, redness, and blurred vision if it grows large enough. Pterygia are more common in people who spend a lot of time outdoors and are associated with UV exposure.',
    
    'Pinguecula': 'A pinguecula is a yellowish, raised growth on the sclera (white of the eye), usually on the side closest to the nose. It\'s caused by degeneration of the conjunctiva due to UV exposure, dust, and wind. It can cause irritation and redness but rarely affects vision.'
}

def predict_iris_disease(image_path):
    try:
        # Use Google Gemini for image analysis
        with open(image_path, 'rb') as img_file:
            image_data = img_file.read()
        
        prompt = (
            "Analyze this eye image and identify if there are any signs of eye diseases. "
            "Possible diseases include: Glaucoma, Cataract, Diabetic Retinopathy, Macular Degeneration, "
            "Retinitis Pigmentosa, Retinal Detachment, Hypertensive Retinopathy, Central Serous Chorioretinopathy, "
            "Retinal Vein Occlusion, Retinal Artery Occlusion, Optic Neuritis, Uveitis, Keratoconus, "
            "Conjunctivitis, Dry Eye Syndrome, Blepharitis, Chalazion, Pterygium, Pinguecula, or Healthy. "
            "Respond with only the most likely disease name from the list above. If uncertain, respond with 'Healthy'."
        )
        
        response = client.generate_content(
            model='gemini-1.5-flash',
            contents=[prompt, {'mime_type': 'image/jpeg', 'data': image_data}]
        )
        
        disease = response.text.strip()
        # Validate that the response is one of the expected diseases
        if disease not in iris_diseases:
            disease = 'Healthy'  # Default if invalid response
        
        return disease
    except Exception as e:
        print(f"Error in iris prediction: {e}")
        return 'Healthy'  # Default fallback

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
symptoms_list = list(cols)

@app.route('/iris')
def iris():
    return render_template('iris.html')

@app.route('/iris_predict', methods=['POST'])
def iris_predict():
    try:
        if 'file' not in request.files:
            return render_template('iris.html', error='No file uploaded'), 400

        file = request.files['file']
        if file.filename == '':
            return render_template('iris.html', error='No file selected'), 400

        if not allowed_file(file.filename):
            return render_template('iris.html', error='Invalid file type. Only PNG, JPG, and JPEG files are allowed.'), 400

        # Check file size (additional check beyond Flask's MAX_CONTENT_LENGTH)
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)
        if file_size > 5 * 1024 * 1024:  # 5MB
            return render_template('iris.html', error='File too large. Maximum size is 5MB.'), 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Predict disease
        disease = predict_iris_disease(filepath)

        # Get description specific to iris diseases
        description = iris_descriptions.get(disease, 'Iris disease detected. Consult an ophthalmologist.')

        # Get precautions specific to each disease
        disease_precautions = {
            'Glaucoma': [
                'Schedule regular eye exams to monitor intraocular pressure.',
                'Use prescribed eye drops consistently.',
                'Avoid activities that increase eye pressure.',
                'Maintain a healthy lifestyle with regular exercise.',
                'Inform your doctor about all medications you\'re taking.'
            ],
            'Cataract': [
                'Wear sunglasses to protect eyes from UV light.',
                'Use proper lighting when reading or working.',
                'Have regular eye examinations.',
                'Consider cataract surgery if vision significantly impaired.',
                'Manage underlying conditions like diabetes.'
            ],
            'Diabetic Retinopathy': [
                'Control blood sugar levels through diet and medication.',
                'Monitor blood pressure regularly.',
                'Have dilated eye exams at least annually.',
                'Maintain healthy cholesterol levels.',
                'Avoid smoking and maintain a healthy weight.'
            ],
            'Macular Degeneration': [
                'Eat a diet rich in leafy greens and fish.',
                'Take supplements as recommended by your doctor.',
                'Quit smoking if you smoke.',
                'Protect eyes from UV light with sunglasses.',
                'Use low-vision aids if needed.'
            ],
            'Retinitis Pigmentosa': [
                'Use vitamin A supplements under medical supervision.',
                'Wear sunglasses during the day.',
                'Use mobility aids for navigation.',
                'Consider genetic counseling.',
                'Join support groups for coping strategies.'
            ],
            'Retinal Detachment': [
                'Seek immediate medical attention for sudden vision changes.',
                'Avoid activities that could cause eye trauma.',
                'Wear protective eyewear during high-risk activities.',
                'Have regular eye exams if you have risk factors.',
                'Be aware of symptoms like flashes and floaters.'
            ],
            'Hypertensive Retinopathy': [
                'Monitor and control blood pressure.',
                'Follow a low-sodium diet.',
                'Exercise regularly and maintain healthy weight.',
                'Take medications as prescribed.',
                'Have regular medical check-ups.'
            ],
            'Central Serous Chorioretinopathy': [
                'Reduce stress through relaxation techniques.',
                'Avoid corticosteroid medications if possible.',
                'Monitor vision changes and report to doctor.',
                'Limit caffeine intake.',
                'Protect eyes from bright lights.'
            ],
            'Retinal Vein Occlusion': [
                'Control underlying conditions like hypertension and diabetes.',
                'Take blood thinners as prescribed.',
                'Monitor vision regularly.',
                'Have regular follow-up appointments.',
                'Report any sudden vision changes immediately.'
            ],
            'Retinal Artery Occlusion': [
                'Seek emergency medical care immediately.',
                'Massage the eye gently as directed by doctor.',
                'Take medications to improve blood flow.',
                'Control cardiovascular risk factors.',
                'Have regular cardiovascular check-ups.'
            ],
            'Optic Neuritis': [
                'Take prescribed corticosteroids or other medications.',
                'Rest the affected eye.',
                'Use pain relief medications as needed.',
                'Monitor for multiple sclerosis symptoms.',
                'Follow up with neurologist if indicated.'
            ],
            'Uveitis': [
                'Use prescribed eye drops and medications.',
                'Wear sunglasses to reduce light sensitivity.',
                'Apply warm compresses if recommended.',
                'Avoid rubbing eyes.',
                'Complete full course of treatment.'
            ],
            'Keratoconus': [
                'Wear specialized contact lenses or glasses.',
                'Avoid eye rubbing.',
                'Consider corneal cross-linking treatment.',
                'Monitor progression with regular exams.',
                'Consider corneal transplant in advanced cases.'
            ],
            'Conjunctivitis': [
                'Practice good hygiene - wash hands frequently.',
                'Avoid touching eyes.',
                'Use prescribed antibiotic drops if bacterial.',
                'Apply cool compresses for comfort.',
                'Stay home from work/school if contagious.'
            ],
            'Dry Eye Syndrome': [
                'Use artificial tears regularly.',
                'Take breaks during screen time (20-20-20 rule).',
                'Use humidifiers to add moisture to air.',
                'Wear sunglasses outdoors.',
                'Consider omega-3 supplements.'
            ],
            'Blepharitis': [
                'Clean eyelids daily with warm compresses.',
                'Use antibiotic ointments as prescribed.',
                'Apply warm compresses twice daily.',
                'Avoid eye makeup until resolved.',
                'Maintain good eyelid hygiene.'
            ],
            'Chalazion': [
                'Apply warm compresses several times daily.',
                'Keep the area clean.',
                'Avoid squeezing or popping the chalazion.',
                'Use prescribed antibiotic ointments.',
                'Consider surgical drainage if persistent.'
            ],
            'Pterygium': [
                'Wear sunglasses and hats for UV protection.',
                'Use lubricating eye drops.',
                'Avoid dusty or windy environments.',
                'Consider surgical removal if vision affected.',
                'Have regular eye exams to monitor growth.'
            ],
            'Pinguecula': [
                'Wear sunglasses and protective eyewear.',
                'Use lubricating eye drops.',
                'Avoid prolonged sun exposure.',
                'Protect eyes from wind and dust.',
                'Have regular eye check-ups.'
            ],
            'Healthy': [
                'Schedule annual comprehensive eye exams.',
                'Wear sunglasses to protect from UV light.',
                'Eat a balanced diet rich in antioxidants.',
                'Maintain healthy blood pressure and blood sugar.',
                'Avoid smoking and limit alcohol consumption.'
            ]
        }

        precautions = disease_precautions.get(disease, [
            'Schedule an appointment with an eye specialist immediately.',
            'Avoid activities that strain your eyes.',
            'Wear sunglasses to protect your eyes from UV light.',
            'Maintain a healthy diet rich in antioxidants.',
            'Monitor your vision regularly and report any changes.'
        ])

        # Translate to Hindi (most common Indian language)
        try:
            description_hi = translate_text(description, 'hi', 'en')
            precautions_hi = [translate_text(p, 'hi', 'en') for p in precautions]
            advice_hi = translate_text('Please consult an eye specialist for accurate diagnosis and treatment.', 'hi', 'en')
            disease_hi = translate_text(disease, 'hi', 'en')
        except:
            description_hi = description
            precautions_hi = precautions
            advice_hi = 'Please consult an eye specialist for accurate diagnosis and treatment.'
            disease_hi = disease

        return render_template('result.html', name='Patient', disease=disease_hi, second='',
                               description=description_hi, precautions=precautions_hi,
                               advice=advice_hi)

    except Exception as e:
        print(f"Iris prediction error: {e}")
        return render_template('iris.html', error='An error occurred while processing your request. Please try again.'), 500

# --- 4. MediTrack Intelligence Routes ---

@app.route('/')
def index():
    return render_template('index.html', symptoms=symptoms_list)

@app.route('/chat', methods=['POST'])
def chat():
    """
    Hybrid Chat Route: Uses Gemini for Intent Classification and Decision Tree for Diagnosis.
    Supports multi-language conversations for Indian languages.
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"reply": "Invalid request format."}), 400

        user_input = data.get('message', '').strip()

        if not user_input:
            return jsonify({"reply": "I'm MediTrack AI. How can I help you today?"})

        # Detect user language
        try:
            detected_lang = detect_language(user_input)
        except:
            detected_lang = 'en'  # Default to English if detection fails

        # Translate to English for processing if not already English
        if detected_lang != 'en':
            try:
                user_input_en = translate_text(user_input, 'en', detected_lang)
            except:
                user_input_en = user_input  # Fallback to original
        else:
            user_input_en = user_input

        # MODIFIED SYSTEM PROMPT:
        # Gemini now acts as a gatekeeper. It only generates the tag if a report is requested.
        prompt = (
            f"You are MediTrack AI, a helpful medical assistant. User says: '{user_input_en}'. "
            "Your behavior instructions: "
            "1. If the user is describing symptoms, respond empathetically and ask clarifying questions. "
            "2. ONLY if the user explicitly asks for a report, diagnosis, or analysis (e.g., 'Generate my report', 'Analyze these'), "
            "you must identify the symptoms mentioned in the conversation and add the tag: "
            "REPORT_REQUESTED: symptom1, symptom2... at the end of your message. "
            "3. Keep the conversation natural and under 50 words."
        )

        try:
            response = client.generate_content(model='gemini-1.5-flash', contents=prompt)
            reply_text = response.text

            # Detect the 'Intent' to generate a report
            if "REPORT_REQUESTED:" in reply_text:
                raw_symptoms = reply_text.split("REPORT_REQUESTED:")[1].strip().split(",")
                clean_symptoms = [s.strip().lower().replace(" ", "_") for s in raw_symptoms]

                input_vector = np.zeros(len(cols))
                symptoms_dict = {symptom: idx for idx, symptom in enumerate(cols)}
                matched = [s for s in clean_symptoms if s in symptoms_dict]

                if matched:
                    for s in matched:
                        input_vector[symptoms_dict[s]] = 1

                    # Run the local ML Prediction
                    pred_enc = clf.predict([input_vector])[0]
                    disease = le.inverse_transform([pred_enc])[0]

                    # Get result data
                    description = description_list.get(disease, 'Data unavailable.')
                    precautions = precautionDictionary.get(disease, [])

                    # Translate result data back to user's language if not English
                    if detected_lang != 'en':
                        try:
                            disease_translated = translate_text(disease, detected_lang, 'en')
                            description_translated = translate_text(description, detected_lang, 'en')
                            precautions_translated = [translate_text(p, detected_lang, 'en') for p in precautions]
                            advice_translated = translate_text("Please consult a doctor for a professional clinical exam.", detected_lang, 'en')
                        except:
                            disease_translated = disease
                            description_translated = description
                            precautions_translated = precautions
                            advice_translated = "Please consult a doctor for a professional clinical exam."
                    else:
                        disease_translated = disease
                        description_translated = description
                        precautions_translated = precautions
                        advice_translated = "Please consult a doctor for a professional clinical exam."

                    # Translate reply back to user's language
                    reply_for_user = reply_text.split("REPORT_REQUESTED:")[0].strip()
                    if detected_lang != 'en':
                        try:
                            reply_for_user = translate_text(reply_for_user, detected_lang, 'en')
                        except:
                            pass  # Keep original if translation fails

                    return jsonify({
                        "reply": reply_for_user,
                        "show_result": True,
                        "result_data": {
                            "disease": disease_translated,
                            "description": description_translated,
                            "precautions": precautions_translated,
                            "advice": advice_translated
                        }
                    })

            # Translate reply back to user's language
            if detected_lang != 'en':
                try:
                    reply_text = translate_text(reply_text, detected_lang, 'en')
                except:
                    pass  # Keep original if translation fails

            return jsonify({"reply": reply_text})
        except Exception as e:
            print(f"Gemini API error: {e}")
            error_msg = "I'm having trouble connecting to my AI module. Please try again later."
            if detected_lang != 'en':
                try:
                    error_msg = translate_text(error_msg, detected_lang, 'en')
                except:
                    pass
            return jsonify({"reply": error_msg})

    except Exception as e:
        print(f"Chat route error: {e}")
        return jsonify({"reply": "An error occurred. Please try again."}), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Standard form-based route logic remains unchanged."""
    try:
        selected = request.form.getlist('symptoms')
        name = request.form.get('name', 'Patient').strip()
        if not name:
            name = 'Patient'

        try:
            days = int(request.form.get('days', 0))
        except ValueError:
            days = 0

        if not selected:
            return render_template('index.html', symptoms=symptoms_list, error='Please select at least one symptom.')

        input_vector = np.zeros(len(cols))
        symptoms_dict = {symptom: idx for idx, symptom in enumerate(cols)}
        matched_symptoms = []

        for s in selected:
            if s in symptoms_dict:
                input_vector[symptoms_dict[s]] = 1
                matched_symptoms.append(s)

        if not matched_symptoms:
            return render_template('index.html', symptoms=symptoms_list, error='No valid symptoms selected.')

        pred_enc = clf.predict([input_vector])[0]
        pred = le.inverse_transform([pred_enc])[0]
        sec_pred = sec_clf.predict([input_vector])[0]

        s_score = sum([severityDictionary.get(item, 0) for item in matched_symptoms])
        advice = "Urgent: Consult a doctor." if (s_score * days / (len(matched_symptoms)+1)) > 13 else "Observe and follow precautions."

        return render_template('result.html', name=name, disease=pred, second=sec_pred,
                               description=description_list.get(pred, 'N/A'),
                               precautions=precautionDictionary.get(pred, []), advice=advice)
    except Exception as e:
        print(f"Prediction error: {e}")
        return render_template('index.html', symptoms=symptoms_list, error='An error occurred while processing your request. Please try again.')

@app.route('/about')
def about():
    try:
        return render_template('about.html')
    except Exception as e:
        print(f"About route error: {e}")
        return "An error occurred loading the page. Please try again.", 500

@app.route('/blog')
def blog():
    try:
        return render_template('blog.html')
    except Exception as e:
        print(f"Blog route error: {e}")
        return "An error occurred loading the page. Please try again.", 500

@app.route('/contact')
def contact():
    try:
        return render_template('contact.html')
    except Exception as e:
        print(f"Contact route error: {e}")
        return "An error occurred loading the page. Please try again.", 500

@app.route('/developer')
def developer():
    try:
        return render_template('developer.html')
    except Exception as e:
        print(f"Developer route error: {e}")
        return "An error occurred loading the page. Please try again.", 500

if __name__ == '__main__':
    app.run(debug=True)