This repository contains the **Theft Anomaly Detection Agent**, developed for the **National Agentic AI Hackathon 2025**.

## 🚀 Overview
The project demonstrates an AI-powered surveillance agent built with:
- **Google ADK (Agent Development Kit)** for agent orchestration
- **YOLOv8 (Ultralytics)** for real-time object detection
- **OpenCV** for video stream handling
- **Gemini 2.0 Flash** (via ADK) as the LLM backend

The agent detects potential car/bike theft anomalies in CCTV footage and raises alerts.

## 📂 Project Structure
\`\`\`
theft_ai_system/
  theft_anomaly_detection/
    ├── agent.py        # Main ADK agent definition
    ├── __init__.py
    ├── cctv_videos/    # Demo input videos
    ├── .env            # Local environment variables
\`\`\`

## ⚙️ Features
- **Frame-by-frame video analysis** using YOLOv8
- **Proximity-based anomaly detection** (person loitering near vehicles)
- **Custom logging** for hackathon demos (progress + alerts)
- **Fallback demo event injection** if no anomalies detected by frame 500
- **Alert reporting tool** integrated into ADK workflow

## ▶️ Running Locally
1. Create virtual environment and install dependencies:
   \`\`\`bash
   python3 -m venv .adk-venv
   source .adk-venv/bin/activate
   pip install -r requirements.txt
   \`\`\`

2. Start ADK Web server:
   \`\`\`bash
   adk web theft_ai_system
   \`\`\`

3. Access at [http://127.0.0.1:8000](http://127.0.0.1:8000)

## 📊 Demo Logs
- Logs show when frames are processed
- Counts of persons and vehicles per 50 frames
- Alerts when loitering threshold is crossed

## 📢 Hackathon Notes
- Built for **National Agentic AI Hackathon 2025**
- Team: Qadir Hussain & Wasim Arain
- Focus: Smart surveillance & real-time anomaly detection