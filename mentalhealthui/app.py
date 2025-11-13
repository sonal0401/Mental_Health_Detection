from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
import contractions

# Download NLTK resources
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

app = Flask(__name__)

# Global vars
model = None
tokenizer = None
max_len = 200

def load_models():
    global model, tokenizer
    try:
        model_path = r"C:\Users\Solanki\OneDrive\Desktop\MentalHealthProject\mentalhealthui\models\bilstm_model.h5"
        tokenizer_path = r"C:\Users\Solanki\OneDrive\Desktop\MentalHealthProject\mentalhealthui\models\tokenizer.pkl"

        model = load_model(model_path)
        print("Model loaded successfully!")

        with open(tokenizer_path, 'rb') as handle:
            tokenizer = pickle.load(handle)
        print("Tokenizer loaded successfully:", type(tokenizer))

    except Exception as e:
        print(f"Error loading models: {e}")

# ---------- Text Preprocessing ----------
def clean_text(text):
    stop_words = set(stopwords.words('english')) - {"not", "no", "nor", "never"}
    lemmatizer = WordNetLemmatizer()
    
    if not text:
        return ""
    
    text = str(text).lower()
    text = contractions.fix(text)
    
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r'[^\w\s!?]', ' ', text)
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens 
              if word not in stop_words and len(word) > 1]
    
    return " ".join(tokens)

# ---------- Feature Extraction ----------
def extract_features(text):
    features = {}
    features['text_length'] = len(text)
    features['word_count'] = len(text.split())
    try:
        blob = TextBlob(text)
        features['sentiment_polarity'] = blob.sentiment.polarity
        features['sentiment_subjectivity'] = blob.sentiment.subjectivity
    except:
        features['sentiment_polarity'] = 0
        features['sentiment_subjectivity'] = 0

    # Expanded emotional words for better coverage
    emotional_words = {
        'depression': ['sad', 'hopeless', 'empty', 'worthless', 'guilty', 'tired', 'alone', 'unhappy', 'miserable', 'pain'],
        'anxiety': ['anxious', 'worry', 'nervous', 'panic', 'fear', 'scared', 'stress', 'tension', 'overthink'],
        'suicide': ['suicide', 'end', 'kill', 'die', 'death', 'hopeless', 'worthless', 'useless', 'borned'],
        'bipolar': ['mood', 'swing', 'mania', 'energy', 'impulsive', 'irritable', 'high', 'low']
    }

    for category, words in emotional_words.items():
        features[f'{category}_words'] = sum(1 for word in words if word in text.lower())

    return features


# ---------- Explanation ----------
def generate_explanation(text, prediction, probabilities):
    explanations = []
    features = extract_features(text)
    
    explanations.append(
        f"The model is {probabilities[prediction]*100:.1f}% confident this text indicates {get_label_name(prediction)}."
    )
    
    if features['sentiment_polarity'] < -0.3:
        explanations.append("The text shows strong negative sentiment.")
    if features['sentiment_polarity'] > 0.3:
        explanations.append("The text shows positive sentiment.")
    if features['depression_words'] >= 2:
        explanations.append(f"Found {features['depression_words']} depression-related words.")
    if features['anxiety_words'] >= 2:
        explanations.append(f"Found {features['anxiety_words']} anxiety-related words.")
    if features['suicide_words'] >= 1:
        explanations.append("Found concerning words that may indicate suicidal thoughts.")
    if features['text_length'] > 100:
        explanations.append("The text is detailed, which provides more context.")
    
    return " ".join(explanations)

# ---------- Advice ----------
def generate_advice(prediction, probabilities):
    advice = []
    if prediction == 0:  # Depression
        advice = [
            "Consider speaking with a mental health professional",
            "Practice regular physical activity",
            "Connect with supportive friends or family"
        ]
    elif prediction == 1:  # Anxiety
        advice = [
            "Try deep breathing exercises",
            "Limit caffeine and get adequate sleep",
            "Practice grounding techniques"
        ]
    elif prediction == 2:  # SuicideWatch
        advice = [
            "🚨 Please reach out to a crisis helpline immediately",
            "Talk to a professional as soon as possible",
            "National Suicide Prevention Lifeline: 988"
        ]
    elif prediction == 3:  # Bipolar
        advice = [
            "Maintain a consistent daily routine",
            "Track mood patterns",
            "Work with a psychiatrist for medication management"
        ]
    else:  # Normal
        advice = [
            "Keep practicing good mental health habits",
            "Maintain social connections",
            "Exercise and eat healthy"
        ]
    advice.append("⚠️ This is not a diagnostic tool. Consult professionals for medical advice.")
    return advice

def get_label_name(label_idx):
    label_map = {0: "Depression", 1: "Anxiety", 2: "SuicideWatch", 3: "Bipolar", 4: "Normal"}
    return label_map.get(label_idx, "Unknown")

# ---------- Routes ----------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        text = request.form.get('text', '').strip()
        if not text:
            results = {
                'prediction': "Error",
                'probabilities': {},
                'explanation': "Please enter some text to analyze.",
                'advice': ["Enter at least 3–5 words for meaningful results."],
                'input_text': text
            }
            return render_template('results.html', results=results)
        
        cleaned_text = clean_text(text)
        if len(cleaned_text.split()) < 3:
            results = {
                'prediction': "Error",
                'probabilities': {},
                'explanation': "Your text is too short for meaningful analysis.",
                'advice': ["Please enter at least 3–5 words for better results."],
                'input_text': text
            }
            return render_template('results.html', results=results)

        # Normal model analysis
        sequence = tokenizer.texts_to_sequences([cleaned_text])
        padded_sequence = pad_sequences(sequence, maxlen=max_len, padding='post', truncating='post')
        probabilities = model.predict(padded_sequence, verbose=0)[0]
        prediction = np.argmax(probabilities)

        # ---------- Rule-based boost for short/rare negative texts ----------
        features = extract_features(cleaned_text)
        negative_keywords = features['depression_words'] + features['suicide_words'] + features['anxiety_words']

        # Only boost if model is uncertain
        if max(probabilities) < 0.6:
            # Strong negative sentiment
            if features['sentiment_polarity'] < -0.2:
                if features['suicide_words'] >= 1:
                    prediction = 2  # SuicideWatch
                elif features['depression_words'] >= 1:
                    prediction = 0  # Depression
                elif features['anxiety_words'] >= 1:
                    prediction = 1  # Anxiety

        results = {
            'prediction': get_label_name(prediction),
            'probabilities': {
                'Depression': float(probabilities[0]),
                'Anxiety': float(probabilities[1]),
                'SuicideWatch': float(probabilities[2]),
                'Bipolar': float(probabilities[3]),
                'Normal': float(probabilities[4])
            },
            'explanation': generate_explanation(text, prediction, probabilities),
            'advice': generate_advice(prediction, probabilities),
            'input_text': text
        }
        return render_template('results.html', results=results)

    except Exception as e:
        results = {
            'prediction': "Error",
            'probabilities': {},
            'explanation': f"Analysis error: {str(e)}",
            'advice': ["Please try again."],
            'input_text': text if 'text' in locals() else ''
        }
        return render_template('results.html', results=results)

if __name__ == '__main__':
    load_models()
    app.run(debug=True, host='0.0.0.0', port=5000)
