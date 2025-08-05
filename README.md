# 💰 Smart Expense Tracker with AI Receipt Scanning

A powerful expense tracking application that uses AI to automatically extract data from receipt images. Built with Python, Streamlit, and Groq AI.

![Expense Tracker Demo](https://img.shields.io/badge/Status-Active-green) ![Python](https://img.shields.io/badge/Python-3.7%2B-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)

## 🌟 Features

### 📸 AI-Powered Receipt Scanning
- **OCR Text Extraction**: Uses Tesseract OCR to extract text from receipt images
- **Smart Data Analysis**: Groq AI processes extracted text to identify merchant, date, amount, and items
- **Category Suggestions**: Automatically categorizes expenses (Food, Shopping, Transportation, etc.)
- **Manual Review**: Users can review and edit extracted data before saving

### ➕ Manual Entry
- Simple form-based expense entry
- Multiple categories and payment methods
- Date picker and amount validation

### 📊 Advanced Analytics
- **Interactive Charts**: Category breakdown, monthly trends, payment method analysis
- **Key Metrics**: Total expenses, average expense, transaction count
- **Time-based Filtering**: View expenses by date range
- **Visual Insights**: Plotly-powered interactive visualizations

### 📋 Expense Management
- View all expenses in organized list
- Filter by category, payment method, and date range
- Delete unwanted expenses
- Local SQLite database storage

## 🛠️ Technology Stack

- **Backend**: Python, SQLite
- **Frontend**: Streamlit
- **AI/ML**: Groq API (LLaMA model)
- **OCR**: Tesseract OCR, OpenCV
- **Visualization**: Plotly
- **Image Processing**: PIL, OpenCV

## 📋 Prerequisites

- Python 3.7 or higher
- Groq API key (free at [console.groq.com](https://console.groq.com))
- Tesseract OCR engine

## 🚀 Installation

### 1. Clone or Download the Project
```bash
git clone <your-repo-url>
cd expense-tracker
```

### 2. Create Virtual Environment
```bash
python -m venv expense_env

# Activate virtual environment
# Windows:
expense_env\Scripts\activate
# Mac/Linux:
source expense_env/bin/activate
```

### 3. Install Python Dependencies
```bash
pip install streamlit pandas plotly groq pillow pytesseract opencv-python sqlite3
```

### 4. Install Tesseract OCR Engine

#### Windows:
1. Download from [GitHub Releases](https://github.com/UB-Mannheim/tesseract/wiki)
2. Install to default location: `C:\Program Files\Tesseract-OCR\`
3. Add to system PATH or update code with path

#### Mac:
```bash
brew install tesseract
```

#### Linux (Ubuntu/Debian):
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

### 5. Get Groq API Key
1. Visit [console.groq.com](https://console.groq.com)
2. Sign up for free account
3. Navigate to API Keys section
4. Create new API key
5. Copy the key (starts with `gsk_`)

### 6. Configure API Key

**Option A: Environment Variable (Recommended)**
```bash
# Windows PowerShell:
$env:GROQ_API_KEY="your_groq_api_key_here"

# Windows CMD:
set GROQ_API_KEY=your_groq_api_key_here

# Mac/Linux:
export GROQ_API_KEY=your_groq_api_key_here
```

**Option B: Secrets File**
1. Create `.streamlit` folder in project directory
2. Create `secrets.toml` file inside `.streamlit`
3. Add content:
```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

### 7. Start the Application
```bash
streamlit run main.py
```

The app will open in your default browser at `http://localhost:8501`


## 📁 Project Structure

```
expense-tracker/
├── main.py                 # Main application file
├── expenses.db            # SQLite database (auto-created)
├── .streamlit/
│   └── secrets.toml       # API key configuration
├── expense_env/           # Virtual environment
└── README.md             # This file
```


---

**Made with ❤️ using Python and AI**
