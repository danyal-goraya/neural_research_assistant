# 🧠 Neural Research Assistant

An **Autonomous Multi-Agent AI System** that acts as a fully offline, privacy-first research assistant. Instead of a single AI doing everything, the system delegates work to a team of **4 specialized AI agents** that collaborate in a pipeline — planning, researching, writing, and fact-checking your query automatically.

> 💡 No internet required. No API keys. No data sent anywhere. Runs 100% on your local CPU.

---

## 👨‍💻 Author
**Danyal Ahmad**
- 🔗 GitHub: [github.com/danyal-goraya](https://github.com/danyal-goraya)
- 💼 LinkedIn: [linkedin.com/in/danyalahmadgoraya](https://www.linkedin.com/in/danyalahmadgoraya/)

---

## 🎯 Problem Statement

Modern AI tools like ChatGPT and Gemini require internet, send your private data to external servers, cost money per request, and sometimes generate hallucinated (made-up) answers with no warning. There is no free, private, offline AI research tool that also verifies its own outputs.

**Neural Research Assistant solves this** by running entirely on your own hardware with a built-in hallucination detector.

---

## 🤖 How It Works — The 4-Agent Pipeline

When you type a query like *"Explain how neural networks work"*, this is what happens:

```
Your Query
    │
    ▼
🎯 Planner Agent      → Breaks your query into 3–5 bite-sized research tasks
    │
    ▼
🔍 Researcher Agent   → Searches the local Knowledge Base (ChromaDB) for relevant facts
    │
    ▼
💡 Generator Agent    → Writes a comprehensive answer using the retrieved facts
    │
    ▼
🔎 Critic Agent       → Checks the answer for hallucinations, gives a Reliability Score
    │
    ▼
Final Answer (with Reliability Score)
```

---

## 🧩 ML Models Used

### 1. Large Language Model — `google/flan-t5-base`
- Powers all 4 agents (Planner, Researcher, Generator, Critic)
- Runs entirely on CPU — no GPU needed
- No internet, no API key, total privacy

### 2. Vector Embeddings — `all-MiniLM-L6-v2` + ChromaDB
- Powers the local Knowledge Base
- Meaning-based search — searching "car" also finds "automobile"
- Converts sentences into numerical vectors for semantic similarity

### 3. Query Classifier — Logistic Regression (Scikit-Learn)
- Runs before the pipeline starts
- Categorizes your query into: `Educational`, `Comparison`, `Coding`, or `Research`
- Uses TF-IDF to analyze word frequencies and patterns

### 4. Hallucination Detector — Gradient Boosting (Scikit-Learn)
- Used by the Critic Agent
- Trained on a custom dataset of truths vs. falsehoods
- Builds hundreds of decision trees to detect fake or fabricated facts

---

## 📊 Custom Training Data

Both ML models were trained on a **custom-generated dataset** built from scratch using `generate_datasets.py`:

| Dataset | Rows | Description |
|---|---|---|
| Query Dataset | 930 rows | Diverse user questions across science, programming, history, databases |
| Hallucination Dataset | 567 rows | True statements twisted into false ones (e.g. "The Sun revolves around the Earth") |

TF-IDF was used to convert all text into numerical features for model training.

---

## ✨ Key Features

- **100% Offline** — disconnect your Wi-Fi and it still works perfectly
- **Multi-Agent Pipeline** — 4 specialized agents instead of one overloaded model
- **Built-in Fact Checking** — dedicated ML model detects hallucinations before you see the answer
- **Semantic Search** — ChromaDB finds meaning, not just keywords
- **Real-time Agent Tracking** — premium glassmorphism UI shows each agent working live
- **Zero Cost** — no API subscriptions, no per-request fees

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit (Glassmorphism design) |
| LLM | google/flan-t5-base (HuggingFace Transformers) |
| Embeddings | all-MiniLM-L6-v2 (Sentence-Transformers) |
| Vector Database | ChromaDB |
| ML Models | Scikit-Learn (Logistic Regression, Gradient Boosting) |
| Text Features | TF-IDF Vectorizer |
| Dataset Generation | Custom Python script |
| Language | Python 3.10+ |

---

## 📁 Project Structure

```
neural-research-assistant/
├── app.py                        # Main Streamlit UI
├── agents/
│   ├── planner.py                # Planner Agent
│   ├── researcher.py             # Researcher Agent
│   ├── generator.py              # Generator Agent
│   └── critic.py                 # Critic Agent (hallucination detection)
├── models/
│   ├── llm.py                    # flan-t5-base loader
│   ├── embeddings.py             # Sentence-Transformers loader
│   ├── query_classifier.py       # Logistic Regression classifier
│   └── hallucination_detector.py # Gradient Boosting detector
├── knowledge_base/
│   └── chromadb/                 # Local vector database
├── data/
│   ├── generate_datasets.py      # Script to generate training data
│   ├── query_dataset.csv         # 930 rows — query classification data
│   └── hallucination_dataset.csv # 567 rows — hallucination detection data
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- 4GB+ RAM recommended (for flan-t5-base)
- No GPU required — runs on CPU

### Steps

```bash
# Clone the repo
git clone https://github.com/danyal-goraya/neural-research-assistant.git
cd neural-research-assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

> ⚠️ First run will download `flan-t5-base` (~250MB) and `all-MiniLM-L6-v2` (~80MB) from HuggingFace automatically. After that, everything is cached locally.

### Run

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🚀 Usage

1. Type any research query in the input box
2. Watch the 4 agents work in real-time on the UI
3. Receive a comprehensive answer with a **Reliability Score** from the Critic Agent
4. The score tells you how confident the system is that the answer is factually grounded

---

## 📌 Notes

- `venv/` and model cache folders are excluded via `.gitignore`
- No `.env` file needed — this project has zero external API dependencies
- ChromaDB stores its data locally in `knowledge_base/chromadb/`
- To regenerate training data: `python data/generate_datasets.py`

---

## 📜 License
This project is for educational and portfolio purposes.
