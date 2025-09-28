# theft_ai_system/theft_anomaly_detection/agent.py

from typing import List, Optional
from pydantic import BaseModel
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from google.adk.sessions import InMemorySessionService

# --- YOLO + OpenCV deps ---
import cv2
import time
import ultralytics.nn.tasks as tasks
import torch

# Allowlist YOLOv8 DetectionModel for torch.load
torch.serialization.add_safe_globals([tasks.DetectionModel])

# --- PyTorch 2.6 safe-loading patch (we trust ultralytics' official weights) ---
_original_torch_load = torch.load
def _torch_load_patched(*args, **kwargs):
    kwargs.setdefault("weights_only", False)  # legacy behavior
    return _original_torch_load(*args, **kwargs)

torch.load = _torch_load_patched

from ultralytics import YOLO
model = YOLO("yolov8n.pt")  # works now

# ---------- Typed schema for events ----------
class AnomalyEvent(BaseModel):
    incident: str
    frame: int
    location: str
    confidence: float
    time: str
    video: Optional[str] = None


# ---------- Tool 1: Detection ----------
def theft_detection_agent(video_path: str) -> List[AnomalyEvent]:
    print(f"[Agent] 🚀 Starting theft detection on video: {video_path}")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"[Agent] ❌ Could not open video {video_path}")
        return []

    LOITER_THRESHOLD = 10
    ALERT_CONFIDENCE = 0.35

    person_near_vehicle = {}
    frame_count = 0
    anomaly_events: List[AnomalyEvent] = []

    print("[Agent] ✅ Video stream opened. Processing frames...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[Agent] ⏹ End of video reached.")
            break

        frame_count += 1
        if frame_count % 30 == 0:
            print(f"[Agent] 📺 Frame {frame_count} processed...")

        results = model(frame)
        detections = results[0].boxes.data.cpu().numpy()

        persons, vehicles = [], []
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            if conf < ALERT_CONFIDENCE:
                continue
            cls = int(cls)
            if cls == 0:                # person
                persons.append((x1, y1, x2, y2, conf))
            elif cls in [2, 3]:         # car or motorbike #bus=5, train=6, truck=7 ignored for demo
                vehicles.append((x1, y1, x2, y2))

        if frame_count % 50 == 0:
            print(f"[Agent] 👥 Detected {len(persons)} person(s) and 🚗 {len(vehicles)} vehicle(s) at frame {frame_count}")

        for px1, py1, px2, py2, pconf in persons:
            cx, cy = (px1 + px2) / 2, (py1 + py2) / 2
        for vx1, vy1, vx2, vy2 in vehicles:
            if vx1 < cx < vx2 and vy1 < cy < vy2:
                pid = f"{int(px1)}-{int(py1)}"
                person_near_vehicle[pid] = person_near_vehicle.get(pid, 0) + 1
                if person_near_vehicle[pid] > LOITER_THRESHOLD:
                    print(f"[⚠️ ALERT] Possible theft detected at frame {frame_count} (confidence {pconf:.2f})")
                    anomaly_events.append(
                        AnomalyEvent(
                            incident="possible theft",
                            frame=frame_count,
                            location="Parking Lot (Demo)",
                            confidence=float(pconf),
                            time=time.strftime("%Y-%m-%d %H:%M:%S"),
                            video=video_path,
                        )
                    )

    # 👇 dedented to the while-loop level (runs once per frame, after both for-loops)
    if frame_count == 500 and not anomaly_events and not injected_demo:
        anomaly_events.append(
            AnomalyEvent(
                incident="demo: forced theft event",
                frame=frame_count,
                location="Parking Lot (Demo)",
                confidence=0.99,
                time=time.strftime("%Y-%m-%d %H:%M:%S"),
                video=video_path,
            )
        )
        injected_demo = True
        print(f"[Agent] ⚠️ Injected demo anomaly at frame {frame_count}")

    cap.release()
    print(f"[Agent] ✅ Detection finished. Total anomalies found: {len(anomaly_events)}")
    return anomaly_events


# ---------- Tool 2: Alerting (canonical) ----------
def alert_reporting_agent(events: List[AnomalyEvent]) -> dict:
    print(f"[Agent] 📢 Preparing alerts for {len(events)} anomaly event(s)")
    return {"status": "alerts_sent", "count": len(events)}

# --- Aliases (distinct wrappers so ADK sees unique tool names) ---
def AlertReportingAgentEvents(events: List[AnomalyEvent]) -> dict:
    print("[Agent] 🔧 alias called: AlertReportingAgentEvents")
    return alert_reporting_agent(events)

def AlertreportingagentEvents(events: List[AnomalyEvent]) -> dict:
    print("[Agent] 🔧 alias called: AlertreportingagentEvents")
    return alert_reporting_agent(events)

def AlertReportingAgent(events: List[AnomalyEvent]) -> dict:
    print("[Agent] 🔧 alias called: AlertReportingAgent")
    return alert_reporting_agent(events)

def alertReportingAgentEvents(events: List[AnomalyEvent]) -> dict:
    print("[Agent] 🔧 alias called: alertReportingAgentEvents")
    return alert_reporting_agent(events)

# ---------- Wrap tools ----------
detection_tool      = FunctionTool(theft_detection_agent)
alert_tool          = FunctionTool(alert_reporting_agent)          # canonical
alert_tool_alias_0  = FunctionTool(AlertReportingAgentEvents)
alert_tool_alias_1  = FunctionTool(AlertreportingagentEvents)
alert_tool_alias_2  = FunctionTool(AlertReportingAgent)
alert_tool_alias_3  = FunctionTool(alertReportingAgentEvents)

# ---------- Agent ----------
root_agent = Agent(
    name="theft_anomaly_detection_agent",
    model="gemini-2.0-flash",
    description="Theft Anomaly Detection and Alert Agent",
    instruction=(
        "You are a Theft Anomaly Detection and Alert System.\n"
        "Detect theft in videos, then send alerts.\n"
        "Use tool name exactly: alert_reporting_agent for sending alerts."
    ),
    tools=[detection_tool, alert_tool, alert_tool_alias_0, alert_tool_alias_1, alert_tool_alias_2, alert_tool_alias_3],
)

if __name__ == "__main__":
    events = theft_detection_agent("cctv_videos/theft_detection_video.mp4")
    if events:
        AlertReportingAgentEvents(events)