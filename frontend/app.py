from glob import glob as find_files
import json
import os
import time

import streamlit as st
import requests
import pandas as pd
from streamlit_image_annotation import detection
from PIL import Image
from fpdf import FPDF
import glob   # <--- Add this line!
st.set_page_config(layout="wide", page_title="YOLO Smart Mobility Dashboard")
BACKEND_URL = "http://backend:8000"
DATA_DIR = "/data"  # Mounted shared container directory

# 🔑 FIX 1: Explicitly ensuring MAPPING_FILE is globally declared right here
MAPPING_FILE = os.path.join(DATA_DIR, "metadata_mappings.json")

st.title("🚗 YOLO Smart Mobility Infrastructure Control")

# --- Sidebar: Configuration & Controls ---
st.sidebar.header("Global Pipeline Parameters")
zip_interval = st.sidebar.slider("Scraped Data Zip Interval (Hours)", 1, 48, 12)
confidence_thresh = st.sidebar.slider("YOLO Confidence Threshold", 0.1, 1.0, 0.25)

if st.sidebar.button("Save System Configurations"):
    try:
        requests.put(f"{BACKEND_URL}/config", json={
            "zip_interval_hours": zip_interval,
            "detection_threshold": confidence_thresh
        })
        st.sidebar.success("Config updated globally!")
    except Exception as e:
        st.sidebar.error(f"Failed to connect to backend: {e}")

# --- Creating Layout Tabs ---
tab1, tab2, tab3 , tab4 = st.tabs([
    "🎮 Pipeline Control", 
    "🗄️ Database Viewer & Metrics", 
    "🖼️ Frame History Player",
    "Pipeline Controls"
])

with tab1:
    st.header("🔗 Active Stream Ingestion")
    with st.form("add_camera_form"):
        cam_name = st.text_input("Camera / Parking Lot Name")
        cam_url = st.text_input("Public Webcam URL / Stream Endpoint")
        if st.form_submit_button("Deploy Processing Pipeline"):
            if cam_name and cam_url:
                try:
                    requests.post(f"{BACKEND_URL}/cameras/", json={"name": cam_name, "url": cam_url})
                    st.success(f"Pipeline initiated for: {cam_name}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error connecting to backend service: {e}")
            else:
                st.warning("Please fill out both the Name and URL fields.")

with tab2:
    st.header("📊 Database Assets Overview")
    
    try:
        # 1. Fetch stats
        stats_response = requests.get(f"{BACKEND_URL}/cameras/stats", timeout=3.0)
        
        if stats_response.status_code == 200:
            data = stats_response.json()
            if data:
                raw_df = pd.DataFrame(data)
                raw_df["id"] = raw_df["id"].astype(str)
                
                display_df = raw_df.copy()
                display_df.columns = [col.replace('_', ' ').title() for col in display_df.columns]
                
                m_col1, m_col2 = st.columns(2)
                m_col1.metric("Total Monitored Streams", f"{len(display_df)} Active")
                
                st.markdown("---")
                
                st.dataframe(
                    display_df, 
                    use_container_width=True, 
                    hide_index=True
                )
                
                st.markdown("---")
                st.subheader("🕹️ Operational Command Deck")

                # 1. Safely extract options
                camera_options = raw_df["name"].tolist()

                if camera_options:
                    # Use index-based selection or explicit default to keep session state stable
                    selected_cam_name = st.selectbox(
                        "🎯 Choose a target camera system to issue orders:", 
                        options=camera_options,
                        key="selected_camera_name"
                    )
                    
                    if selected_cam_name:
                        selected_row = raw_df[raw_df["name"] == selected_cam_name].iloc[0]
                        
                        # Safely extract values without strict type assumptions
                        target_id = int(selected_row["id"])
                        target_url = str(selected_row["url"])
                        
                        st.markdown(f"Selected System Active Pipeline Node: **{selected_cam_name}** (ID: `{target_id}`)")
                        
                        b_col1, b_col2, b_col3 = st.columns(3)
                        payload = {"camera_id": target_id, "url": target_url}
                        
                        # 2. Add explicit unique keys to every button so Streamlit doesn't mix up events
                        with b_col1:
                            if st.button("▶️ Start Pipeline", type="primary", use_container_width=True, key=f"btn_start_{target_id}"):
                                try:
                                    res = requests.post(f"{BACKEND_URL}/pipeline/start", json=payload, timeout=3.0)
                                    if res.status_code == 200:
                                        st.toast(f"✅ Dispatched START for Cam {target_id}")
                                    else:
                                        st.error(f"HTTP {res.status_code}: {res.text}")
                                except Exception as err:
                                    st.error(f"Failed transmission: {err}")
                                        
                        with b_col2:
                            if st.button("⏸️ Pause Pipeline", use_container_width=True, key=f"btn_pause_{target_id}"):
                                try:
                                    res = requests.post(f"{BACKEND_URL}/pipeline/pause", json=payload, timeout=3.0)
                                    if res.status_code == 200:
                                        st.toast(f"⏸️ Dispatched PAUSE for Cam {target_id}")
                                    else:
                                        st.error(f"HTTP {res.status_code}: {res.text}")
                                except Exception as err:
                                    st.error(f"Failed transmission: {err}")
                                        
                        with b_col3:
                            if st.button("⏹️ Stop Pipeline", use_container_width=True, key=f"btn_stop_{target_id}"):
                                try:
                                    res = requests.post(f"{BACKEND_URL}/pipeline/stop", json=payload, timeout=3.0)
                                    if res.status_code == 200:
                                        st.toast(f"🛑 Dispatched STOP for Cam {target_id}")
                                    else:
                                        st.error(f"HTTP {res.status_code}: {res.text}")
                                except Exception as err:
                                    st.error(f"Failed transmission: {err}")

                     #####--------------------------
            else:
                st.info("No cameras found in the database.")
        else:
            st.error(f"Backend returned status code: {stats_response.status_code}")
            
    except requests.exceptions.Timeout:
        st.error("⏰ Connection timed out! The backend is taking too long to respond.")
    except Exception as e:
        st.error(f"🔌 Connection Lost: Could not communicate with backend. ({e})")
# --- Tab 3: Metadata Mappings History Explorer ---
# --- Cached Metadata Registry Loader ---
# --- Highly Optimized Metadata Loader ---
@st.cache_data(ttl=10, show_spinner=False)
def load_metadata_df(file_path: str, file_mtime: float):
    """
    Parses JSON completely in-memory. Zero disk checks inside the loop.
    """
    if not os.path.exists(file_path):
        return pd.DataFrame()

    try:
        with open(file_path, "r") as f:
            mappings = json.load(f)

        if not mappings:
            return pd.DataFrame()

        # Build list fast without running path validation on disk
        records = [
            {
                "frame_key": frame_key,
                "camera_id": str(item.get("camera_id", "")),
                "timestamp": item.get("timestamp"),
                "vehicle_count": item.get("vehicle_count", 0),
                "raw_path": os.path.join(DATA_DIR, item.get("file_paths", {}).get("raw", "")),
                "masked_path": os.path.join(DATA_DIR, item.get("file_paths", {}).get("masked", "")),
                "results_path": os.path.join(DATA_DIR, item.get("file_paths", {}).get("results", ""))
            }
            for frame_key, item in mappings.items()
        ]

        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    except Exception as err:
        st.error(f"Error reading metadata mapping file: {err}")
        return pd.DataFrame()


# ==========================================
# TAB 3: Metadata Mappings History Explorer
# ==========================================
# with tab3:
#     st.header("🖼️ Pipeline Stage Image Player")

#     if not os.path.exists(MAPPING_FILE):
#         st.warning(f"Metadata file not found at path: `{MAPPING_FILE}`.")
#     else:
#         # Get mtime once to trigger cache invalidation only when file changes
#         file_mtime = os.path.getmtime(MAPPING_FILE)
#         df_meta = load_metadata_df(MAPPING_FILE, file_mtime)

#         if df_meta.empty:
#             st.info("The metadata mappings registry is currently empty or unreadable.")
#         else:
#             # Quick in-memory extraction of camera IDs
#             camera_ids = sorted(df_meta["camera_id"].unique().tolist())

#             c1, c2, c3 = st.columns([2, 1, 2])
#             with c1:
#                 selected_cam = st.selectbox(
#                     "Select Target Camera History:", 
#                     options=camera_ids, 
#                     key="tab3_cam_select"
#                 )
#             with c2:
#                 fps_input = st.number_input("Video FPS (Playback Speed)", min_value=1, max_value=30, value=5, step=1)
#             with c3:
#                 st.markdown("<br>", unsafe_allow_html=True)
#                 compile_btn = st.button("🎬 Compile Video via Celery", type="primary", use_container_width=True)

#             # --- Fast In-Memory Filtering ---
#             filtered_df = df_meta[df_meta["camera_id"] == selected_cam].sort_values(by="timestamp").reset_index(drop=True)

#             if filtered_df.empty:
#                 st.info(f"No captured files recorded for Camera ID: {selected_cam}")
#             else:
#                 # 1. Handle Celery Video Compile Request
#                 if compile_btn:
#                     with st.spinner("🚀 Dispatching compilation task to Celery..."):
#                         try:
#                             payload = {"camera_id": selected_cam, "fps": fps_input}
#                             response = requests.post(
#                                 f"{BACKEND_URL}/pipeline/compile_video", 
#                                 json=payload,
#                                 timeout=5.0
#                             )
#                             if response.status_code == 200:
#                                 res_data = response.json()
#                                 st.success(f"⚡ Task queued! Task ID: `{res_data.get('task_id')}`")
#                             else:
#                                 st.error(f"Backend rejected request: {response.text}")
#                         except Exception as err:
#                             st.error(f"Could not reach backend: {err}")

#                 # 2. Render Video Player (Single check, no loop)
#                 expected_local_path = os.path.join(DATA_DIR, "raw", "animation", selected_cam, "pipeline_history.mp4")
#                 if os.path.exists(expected_local_path):
#                     st.markdown("### 🎞️ Available Compiled History Playback")
#                     st.video(expected_local_path)

#                 st.markdown("---")
                
#                 # 3. Truncated Dataframe View (Limits memory footprint on websocket render)
#                 st.subheader("📊 Recent Tracking Timeline Index (Latest 100 Frames)")
#                 display_table = filtered_df[["timestamp", "vehicle_count", "frame_key"]].tail(100)
#                 st.dataframe(
#                     display_table, 
#                     use_container_width=True, 
#                     hide_index=True
#                 )

#                 st.markdown("---")
#                 st.subheader("📌 Latest Pipeline Frame Captures")

#                 # 4. Safely render only the absolute latest frame images
#                 latest_row = filtered_df.iloc[-1]
#                 st.info(f"🗓️ **Latest Captured Timestamp:** `{latest_row['timestamp']}` | 🚗 **Vehicles Detected:** `{latest_row['vehicle_count']}`")

#                 img_col1, img_col2, img_col3 = st.columns(3)
                
#                 def safe_show_image(col, label, path):
#                     with col:
#                         st.markdown(f"#### {label}")
#                         if path and os.path.isfile(path):
#                             try:
#                                 st.image(path, use_column_width=True)
#                             except Exception:
#                                 st.error("Image file locked or unreadable.")
#                         else:
#                             st.warning("Frame file missing on disk.")

#                 safe_show_image(img_col1, "📷 1. Raw Ingestion", latest_row['raw_path'])
#                 safe_show_image(img_col2, "🎭 2. Masked Area", latest_row['masked_path'])
#                 safe_show_image(img_col3, "🎯 3. Inference Results", latest_row['results_path'])

# --- HELPER: Generate PDF Report from Camera Mapping JSON ---
def generate_mapping_pdf(camera_id: int, mapping_data: dict) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, f"Camera {camera_id} - Metadata Mapping Report", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(5)

    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Total Captured Records: {len(mapping_data)}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 10)
    # Table Header
    pdf.cell(50, 7, "Timestamp", border=1)
    pdf.cell(35, 7, "Vehicle Count", border=1)
    pdf.cell(105, 7, "Frame UID", border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 9)
    # Add top 50 entries
    for frame_uid, meta in list(mapping_data.items())[:50]:
        ts = str(meta.get("timestamp", "N/A"))[:19]
        count = str(meta.get("vehicle_count", 0))
        
        pdf.cell(50, 6, ts, border=1)
        pdf.cell(35, 6, count, border=1, align="C")
        pdf.cell(105, 6, str(frame_uid), border=1, new_x="LMARGIN", new_y="NEXT")

    # FIX HERE: Explicitly wrap pdf.output() in bytes()
    return bytes(pdf.output())

# --- STREAMLIT TAB IMPLEMENTATION ---
def render_frame_inspection_tab():
    st.header("🔍 Frame-by-Frame Pipeline Inspector")
    st.caption("Inspect pipeline stages (Raw, Masked, Results) and export camera mapping records.")

    # 1. Fetch available cameras from Backend DB
    try:
        res = requests.get(f"{BACKEND_URL}/cameras/stats", timeout=5)
        cameras = res.json() if res.status_code == 200 else []
    except Exception as e:
        st.error(f"Failed to load cameras: {e}")
        cameras = []

    if not cameras:
        st.warning("No cameras available in database.")
        return

    # Camera selector
    cam_map = {f"Camera {c['id']}: {c['name']}": c['id'] for c in cameras}
    selected_cam_label = st.selectbox("Select Camera:", list(cam_map.keys()))
    selected_cam_id = cam_map[selected_cam_label]

    col_info, col_export = st.columns([2, 1])

    # 2. PDF Export Logic
    mapping_path = os.path.join(DATA_DIR, "mapping", f"camera_{selected_cam_id}", f"{selected_cam_id}_mapping.json")
    
    mapping_data = {}
    if os.path.exists(mapping_path):
        try:
            with open(mapping_path, "r") as f:
                mapping_data = json.load(f)
        except Exception:
            mapping_data = {}

    with col_export:
        if mapping_data:
            pdf_bytes = generate_mapping_pdf(selected_cam_id, mapping_data)
            st.download_button(
                label=f"📄 Export Mapping PDF (Cam {selected_cam_id})",
                data=pdf_bytes,
                file_name=f"camera_{selected_cam_id}_mapping_report.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        else:
            st.info("No mapping JSON found yet.")

    st.divider()

    # 3. Load Sorted Frames for Raw, Masked, and Results
    raw_dir = os.path.join(DATA_DIR, "raw", f"camera_{selected_cam_id}")
    raw_files = sorted(glob.glob(os.path.join(raw_dir, "*_raw.jpg")))

    if not raw_files:
        st.info(f"No processed frames found for Camera {selected_cam_id} in `{raw_dir}`.")
        return

    # Track index state in session
    state_key = f"frame_idx_cam_{selected_cam_id}"
    if state_key not in st.session_state:
        st.session_state[state_key] = 0

    total_frames = len(raw_files)

    # 4. Stepper Controls (+ / -)
    btn_col1, btn_col2, metric_col, slider_col = st.columns([1, 1, 2, 4])

    with btn_col1:
        if st.button("➖ Prev", use_container_width=True):
            if st.session_state[state_key] > 0:
                st.session_state[state_key] -= 1

    with btn_col2:
        if st.button("➕ Next", use_container_width=True):
            if st.session_state[state_key] < total_frames - 1:
                st.session_state[state_key] += 1

    current_idx = st.session_state[state_key]

    with metric_col:
        st.subheader(f"Frame {current_idx + 1} / {total_frames}")

    with slider_col:
        st.session_state[state_key] = st.slider(
            "Jump to frame", 
            min_value=0, 
            max_value=total_frames - 1, 
            value=st.session_state[state_key],
            label_visibility="collapsed"
        )

    # 5. Build File Paths for current frame
    current_raw_path = raw_files[st.session_state[state_key]]
    base_name = os.path.basename(current_raw_path).replace("_raw.jpg", "")

    current_masked_path = os.path.join(DATA_DIR, "masked", f"camera_{selected_cam_id}", f"{base_name}_masked.jpg")
    current_result_path = os.path.join(DATA_DIR, "results", f"camera_{selected_cam_id}", f"{base_name}_results.jpg")

    st.caption(f"**Current Frame UID:** `{base_name}`")

    # 6. Display 3-Column Synchronized Visualizer
    img_col1, img_col2, img_col3 = st.columns(3)

    with img_col1:
        st.markdown("### 📷 Raw Frame")
        if os.path.exists(current_raw_path):
            st.image(Image.open(current_raw_path), use_column_width=True)
        else:
            st.error("Raw frame missing")

    with img_col2:
        st.markdown("### 🎭 Masked Frame")
        if os.path.exists(current_masked_path):
            st.image(Image.open(current_masked_path), use_column_width=True)
        else:
            st.warning("Masked frame missing")

    with img_col3:
        st.markdown("### 🎯 YOLO Results")
        if os.path.exists(current_result_path):
            st.image(Image.open(current_result_path), use_column_width=True)
        else:
            st.warning("Results frame missing")
with tab3:
    render_frame_inspection_tab()
with tab4:
    st.header("📹 Camera Pipeline Control Center")
    st.caption("Manage live execution states (Start, Pause, Stop) for registered system cameras.")

    # Helper function to fetch all camera statuses from backend
    def fetch_cameras():
        try:
            response = requests.get(f"{BACKEND_URL}/cameras/stats", timeout=5)
            if response.status_code == 200:
                return response.json()
            else:
                st.error(f"Failed to fetch cameras. Server returned code {response.status_code}")
                return []
        except Exception as e:
            st.error(f"Error connecting to backend API: {e}")
            return []

    # Refresh Button
    if st.button("🔄 Refresh Cameras List"):
        st.rerun()

    cameras = fetch_cameras()

    if not cameras:
        st.warning("No registered cameras found in database. Add a camera first to manage its pipeline.")
    else:
        # Create a dropdown mapping formatted strings to camera dicts
        camera_options = {
            f"ID {cam['id']}: {cam['name']} [{cam['status'].upper()}]": cam 
            for cam in cameras
        }
        
        selected_label = st.selectbox(
            "Select Camera to Manage:",
            options=list(camera_options.keys())
        )
        
        selected_camera = camera_options[selected_label]
        
        # Display selected camera details in metric cards
        st.subheader(f"Camera Details: {selected_camera['name']}")
        col1, col2, col3 = st.columns(3)
        col1.metric("Camera ID", selected_camera["id"])
        
        # Color-coded status display
        status_val = selected_camera.get("status", "unknown").lower()
        if status_val == "active":
            col2.metric("Current State", "🟢 ACTIVE")
        elif status_val == "paused":
            col2.metric("Current State", "🟡 PAUSED")
        else:
            col3_val = "🔴 STOPPED" if status_val == "stopped" else f"⚪ {status_val.upper()}"
            col2.metric("Current State", col3_val)

        col3.metric("Hours Recorded", f"{selected_camera.get('hours_recorded', 0.0):.4f} hrs")

        st.markdown(f"**Stream URL / File Path:** `{selected_camera.get('url', 'N/A')}`")
        st.divider()

        # Action Buttons
        st.subheader("Execute Pipeline Action")
        btn_col1, btn_col2, btn_col3 = st.columns(3)

        action_triggered = None
        
        # Disable buttons logically based on current state
        is_active = status_val == "active"
        is_paused = status_val == "paused"
        is_stopped = status_val == "stopped"

        with btn_col1:
            if st.button("▶️ Start / Resume", use_container_width=True, disabled=is_active):
                action_triggered = "start"

        with btn_col2:
            if st.button("⏸️ Pause", use_container_width=True, disabled=is_paused or is_stopped):
                action_triggered = "pause"

        with btn_col3:
            if st.button("⏹️ Stop", use_container_width=True, disabled=is_stopped):
                action_triggered = "stop"

        # Handle Action Execution
        if action_triggered:
            cam_id = selected_camera["id"]
            cam_url = selected_camera.get("url", "")
            
            with st.spinner(f"Sending '{action_triggered}' command to pipeline..."):
                try:
                    # Target endpoint: POST /pipeline/{start|pause|stop}
                    # Passing camera_id in URL query string to match FastAPI signatures
                    endpoint = f"{BACKEND_URL}/pipeline/{action_triggered}?camera_id={cam_id}"
                    payload = {"camera_id": cam_id, "url": cam_url}

                    res = requests.post(endpoint, json=payload, timeout=5)
                    
                    st.subheader("API Response")
                    if res.status_code == 200:
                        st.success(f"Action '{action_triggered}' executed successfully!")
                        st.json(res.json())
                    else:
                        st.error(f"HTTP {res.status_code} Error: {res.text}")

                except Exception as e:
                    st.error(f"Failed to execute action request: {e}")

            # Short delay and rerun to reflect new status from DB immediately
            st.rerun()