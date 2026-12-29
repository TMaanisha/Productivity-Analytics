# 🚀 Productivity Analytics – AI-Powered Web Classification System

## Overview

Productivity Analytics is an AI-powered browser intelligence system designed to analyze web content and classify user activity as productive or unproductive in real time. The platform combines Natural Language Processing (NLP), Machine Learning, and browser automation to help users understand and improve their digital habits.

Unlike traditional productivity trackers that only measure screen time, Productivity Analytics focuses on understanding the actual content being consumed, providing meaningful insights into browsing behavior.

---
## 📸 Screenshots

### Chrome Extension Setup (`Productivity Monitor 1.0`)
![Chrome Extension Loaded](screenshots/home.png)

### Real-Time Unproductive Page Alert Overlay
![Chrome Extension Output](screenshots/output.png)



## ✨ Features

### 🔍 Intelligent Content Analysis

* Extracts meaningful textual content from web pages.
* Supports articles, blogs, educational websites, and dynamic web applications.
* Analyzes page content rather than relying solely on website URLs.

### 🤖 AI-Based Classification

* Fine-tuned DistilBERT model for binary classification.
* Categorizes web pages as:

  * Productive
  * Unproductive
* Provides real-time productivity predictions.

### 🌐 Chrome Extension Integration

* One-click webpage analysis.
* Lightweight and user-friendly interface.
* Instant productivity feedback.
* Stores browsing insights locally.

### ⚡ Privacy-Focused Design

* Runs inference on a local FastAPI server.
* No cloud dependency.
* User data remains on the local machine.

### 📊 Activity Monitoring

* Tracks browsing behavior.
* Maintains classification history.
* Generates insights into online activity patterns.

---

## 🏗 System Architecture

Browser Tab

↓

Content Extraction

↓

Chrome Extension

↓

FastAPI Backend

↓

DistilBERT Model

↓

Classification Result

↓

Productive / Unproductive

---

## 🛠 Technology Stack

### Frontend

* Chrome Extension (Manifest V3)
* HTML
* CSS
* JavaScript

### Backend

* FastAPI
* Python

### Machine Learning

* DistilBERT
* Hugging Face Transformers
* PyTorch

### Data Processing

* NLP Pipelines
* Text Preprocessing
* Content Extraction

---

## 🚀 Installation

### Install Dependencies

```bash
pip install fastapi uvicorn torch transformers scikit-learn beautifulsoup4 requests
```

### Run Backend Server

```bash
uvicorn gl_ext.app:app --host 0.0.0.0 --port 8000
```

Server Endpoint:

```text
http://localhost:8000/predict
```

### Load Chrome Extension

1. Open `chrome://extensions/` in Google Chrome.
2. Enable **Developer mode** (top-right toggle).
3. Click **Load unpacked** and select the `gl_ext/ext` folder.

---

## 🎯 How It Works

1. User visits a webpage.
2. Chrome Extension extracts page content.
3. Extracted text is sent to the FastAPI backend.
4. DistilBERT model performs classification.
5. Results are returned instantly.
6. User receives productivity feedback.

---

## 📂 Project Structure

```text
Productivity-Analytics/
├── gl_ext/
│   ├── app.py          # FastAPI local inference server
│   └── ext/            # Chrome Extension (Manifest V3) files
├── screenshots/
│   ├── home.png        # Extension setup preview
│   └── output.png      # Real-time alert overlay preview
├── scrape.ipynb        # Automated web & API dataset scraper
├── train.ipynb         # DistilBERT fine-tuning & evaluation notebook
└── README.md
```



## 📈 Learning Outcomes

Through this project, I gained practical experience in:

* Natural Language Processing
* Transformer-based Models
* Browser Extension Development
* REST API Development
* Machine Learning Deployment
* FastAPI Backend Development
* Real-Time Classification Systems

---

## 🔮 Future Enhancements

* Multi-category classification
* Daily productivity reports
* Analytics dashboard
* Personalized recommendations
* Focus mode for distraction management
* Mobile application support

---

## 👨‍💻 Developer

Maanisha T

Integrated M.Sc. Software Systems

PSG College of Technology


---

