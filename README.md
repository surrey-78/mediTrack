# MediTrack: AI-Powered Healthcare Diagnostic Assistant

MediTrack is an intelligent healthcare chatbot and diagnostic tool that combines machine learning and artificial intelligence to help users identify potential health conditions based on symptoms and analyze eye diseases through image recognition. The application provides interactive symptom checking, disease predictions, and detailed medical information to assist users in understanding their health concerns.

## 🚀 Features

### Symptom-Based Disease Prediction
- **Interactive Chatbot**: Users input symptoms, and the system asks targeted follow-up questions to narrow down possible conditions
- **Voice Input Support**: Click the microphone button to speak symptoms naturally - uses browser's speech recognition API
- **Machine Learning Model**: Utilizes a Decision Tree Classifier trained on medical symptom data
- **Comprehensive Disease Database**: Covers 41+ common diseases with detailed descriptions and precautions
- **Severity Assessment**: Provides symptom severity ratings to help prioritize medical attention
- **Multi-Language Support**: Supports conversations in major Indian languages (Hindi, Bengali, Telugu, Marathi, Tamil, etc.) with automatic translation

### Iris Disease Detection
- **AI-Powered Image Analysis**: Uses Google Gemini AI to analyze uploaded eye images
- **20+ Eye Conditions**: Detects glaucoma, cataracts, diabetic retinopathy, macular degeneration, and more
- **Detailed Explanations**: Provides comprehensive descriptions of detected conditions and recommended actions
- **Localized Results**: Results displayed in Hindi for better accessibility in Indian regions

### Additional Features
- **Web-Based Interface**: Clean, responsive Flask web application
- **File Upload Support**: Secure image upload functionality for iris analysis
- **Educational Content**: Blog posts and developer information
- **Contact System**: Built-in contact form for user inquiries

## 🌍 Multi-Language Support

MediTrack now supports conversations in multiple Indian languages to make healthcare accessible to a wider audience:

- **Supported Languages**: Hindi, Bengali, Telugu, Marathi, Tamil, Urdu, Gujarati, Kannada, Odia, Punjabi, Malayalam
- **Automatic Detection**: The system automatically detects the user's language from their input
- **Real-time Translation**: Responses are translated back to the user's native language
- **Localized Results**: Disease descriptions, precautions, and advice are provided in the user's language
- **Iris Analysis**: Results are displayed in Hindi for maximum reach

This feature uses Google Translate API to ensure accurate and natural translations, helping bridge the language barrier in healthcare access.

## 🛠️ Technology Stack

- **Backend**: Python Flask
- **Machine Learning**: scikit-learn (Decision Tree Classifier)
- **AI Integration**: Google Gemini AI (Google GenAI)
- **Data Processing**: Pandas, NumPy
- **Frontend**: HTML, CSS, JavaScript
- **Data Storage**: CSV-based medical datasets

## 📊 Dataset Information

The application uses several medical datasets:

- **Training Data** (`Data/Training.csv`): Binary symptom presence data for 41 diseases
- **Testing Data** (`Data/Testing.csv`): Validation dataset for model accuracy
- **Symptom Descriptions** (`MasterData/symptom_Description.csv`): Detailed explanations of diseases
- **Precautions** (`MasterData/symptom_precaution.csv`): Recommended preventive measures
- **Symptom Severity** (`MasterData/Symptom_severity.csv`): Severity ratings for different symptoms

## 🔧 Installation

### Prerequisites
- Python 3.8 or higher
- Google Gemini API key (for iris detection feature)
- Modern web browser with microphone support (Chrome, Edge, Safari recommended for voice input)

### Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/MediTrack.git
   cd MediTrack
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Google Gemini API key**:
   - Get your API key from [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Set the environment variable:
     ```bash
     export GOOGLE_API_KEY="your-api-key-here"
     ```
   - Or create a `.env` file in the project root with:
     ```
     GOOGLE_API_KEY=your-api-key-here
     ```

5. **Run the application**:
   ```bash
   python app.py
   ```

6. **Access the application**:
   Open your browser and navigate to `http://localhost:5000`

## 📖 Usage

### Symptom Checker
1. Navigate to the home page
2. Click on "Check Symptoms"
3. Enter your symptoms in the chat interface
4. Answer the follow-up questions
5. Receive disease prediction with description and precautions

### Iris Disease Detection
1. Go to the "Iris Analysis" page
2. Upload a clear image of your eye/iris
3. Wait for AI analysis
4. View detailed results and recommendations

### Additional Pages
- **About**: Learn more about the project
- **Blog**: Health-related articles and tips
- **Contact**: Get in touch with the developers
- **Developer**: Information about the project contributors

## 🤖 How It Works

### Symptom Prediction Algorithm
1. **Language Detection**: Automatically identifies the user's input language
2. **Translation**: Converts user input to English for processing
3. **Data Preprocessing**: Symptoms are encoded and normalized
4. **Model Training**: Decision Tree Classifier learns patterns from training data
5. **Interactive Diagnosis**: System asks relevant questions based on initial symptoms
6. **Prediction**: Provides top disease matches with confidence scores
7. **Localization**: Translates results back to the user's language

### Iris Detection Process
1. **Image Upload**: Secure file handling with size and type validation
2. **AI Analysis**: Google Gemini AI processes the image for medical patterns
3. **Classification**: Matches against 20+ eye disease categories
4. **Localized Response**: Provides medical explanations and advice in Hindi

## 📈 Model Performance

- **Training Accuracy**: ~95% on symptom prediction dataset
- **Cross-Validation**: Robust performance across different symptom combinations
- **Iris Detection**: Leverages state-of-the-art AI for accurate image analysis

## 🔒 Security & Privacy

- **API Key Protection**: Sensitive credentials stored as environment variables
- **File Upload Security**: Restricted file types and size limits
- **Data Privacy**: No personal health data stored permanently
- **HTTPS Ready**: Configurable for secure deployments

## 🤝 Contributing

We welcome contributions to improve MediTrack! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 style guidelines
- Add tests for new features
- Update documentation as needed
- Ensure all dependencies are properly listed

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

**MediTrack is not a substitute for professional medical advice, diagnosis, or treatment.** Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition. Never disregard professional medical advice or delay in seeking it because of something you have read on this application.

## 🙏 Acknowledgments

- Medical datasets sourced from reliable healthcare repositories
- Google Gemini AI for advanced image analysis capabilities
- Open-source community for machine learning libraries

## 📞 Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Contact the development team through the app's contact form
- Email: [your-email@example.com]

---

**Note**: This project was developed for educational and research purposes. While we strive for accuracy, medical AI systems should always be validated by healthcare professionals before clinical use.
