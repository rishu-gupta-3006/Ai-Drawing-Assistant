# 🎨 AI Drawing Assistant

> **Sketch-to-Image Search** using Groq Vision + Semantic AI  
> Edge AI Project 2025-26 · NVIDIA Jetson Nano · Rishabh Gupta (2X14, AI-ML)

Draw a sketch (or point a camera at a paper drawing) and the system finds the **top 5 closest real photographs** from a 50,000-image COCO dataset — fully offline after setup.

---

## 🚀 How It Works

```
Your Sketch / Camera
      ↓
Groq Vision (Llama 4 Scout)  →  "dog running in park"
      ↓
Sentence Transformer          →  384-d vector
      ↓
Cosine Similarity over 50k COCO embeddings  (~0.01s)
      ↓
Top 5 matching real photos ✅
```

---

## ⚙️ Setup

### 1. Clone & install dependencies
```bash
git clone https://github.com/YOUR_USERNAME/ai-drawing-assistant.git
cd ai-drawing-assistant
pip install -r requirements.txt
```

### 2. Set your API keys
```bash
cp config.py config.py   # Edit config.py and fill in your keys
```
- **Groq API key** (free): https://console.groq.com  
- **ngrok token** (free, only for Colab/remote): https://dashboard.ngrok.com/authtokens

### 3. Build the 50k image index (run once, ~4-6 min on CPU)
```bash
python build_index.py
# Saves image_index.pkl (~750 MB)
```
> 💡 Tip: Run this on Google Colab (GPU) for ~1 min, then copy the `.pkl` to your Jetson Nano.

### 4. Launch the app
```bash
python app.py
# Open http://localhost:5000 in your browser
```

---

## 🖥️ Jetson Nano Deployment
```bash
pip install flask flask-cors requests sentence-transformers Pillow numpy
python build_index.py          # or copy pre-built image_index.pkl
python app.py
chromium-browser http://localhost:5000
```

---

## 📁 Project Structure

```
ai-drawing-assistant/
├── app.py               # Flask server + Groq Vision + search logic
├── build_index.py       # One-time COCO 50k index builder
├── config.py            # API keys (not committed to git)
├── requirements.txt     # Python dependencies
├── templates/
│   └── index.html       # Web UI (canvas draw + camera capture)
└── README.md
```

---

## 🔑 Keys Needed (Both Free)

| Key | Link | Used For |
|-----|------|----------|
| Groq API | https://console.groq.com | Vision: Llama 4 Scout reads sketches |
| ngrok | https://dashboard.ngrok.com/authtokens | Public URL (Colab/remote only) |

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| Images indexed | 50,000 (COCO train+val2017) |
| Search latency | < 0.02s (NumPy cosine similarity) |
| Groq Vision time | ~3-5s (API call) |
| Index file size | ~750 MB |
| End-to-end | ~5-10s |

---

## 🛠️ Tech Stack

- **Groq** — `llama-4-scout-17b-16e-instruct` for vision understanding  
- **sentence-transformers** — `all-MiniLM-L6-v2` for semantic encoding  
- **COCO Dataset** — 50k image captions (train2017 + val2017)  
- **Flask + ngrok** — web server and tunneling  
- **OpenCV / Pillow** — camera capture and image processing  
- **NVIDIA Jetson Nano** — edge deployment target  

---

## 📝 License

MIT License — free for educational and personal use.
