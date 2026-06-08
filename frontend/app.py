import streamlit as st
import requests
import json
import time
import datetime
import psutil

API_URL = "http://localhost:8000"

# --- Page Config ---
st.set_page_config(
    page_title="Neural Research Assistant Pro",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Theme & State Management ---
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "current_query" not in st.session_state:
    st.session_state.current_query = ""
if "terminal_logs" not in st.session_state:
    st.session_state.terminal_logs = []

# --- Custom CSS System ---
def load_css():
    theme = "dark" if st.session_state.dark_mode else "light"
    
    if theme == "dark":
        bg_color = "#030712"  # Ultra dark for pro feel
        card_bg = "rgba(17, 24, 39, 0.7)"
        card_border = "rgba(55, 65, 81, 0.5)"
        text_primary = "#f9fafb"
        text_muted = "#9ca3af"
        accent_1 = "#3b82f6"  # Professional blue
        accent_2 = "#8b5cf6"  # Deep violet
        glass_shadow = "0 4px 24px -1px rgba(0, 0, 0, 0.5)"
        terminal_bg = "#000000"
    else:
        bg_color = "#f3f4f6"
        card_bg = "rgba(255, 255, 255, 0.9)"
        card_border = "rgba(229, 231, 235, 1)"
        text_primary = "#111827"
        text_muted = "#6b7280"
        accent_1 = "#2563eb"
        accent_2 = "#7c3aed"
        glass_shadow = "0 10px 25px -5px rgba(0, 0, 0, 0.1), 0 8px 10px -6px rgba(0, 0, 0, 0.1)"
        terminal_bg = "#1f2937"

    st.markdown(f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
        
        /* Global Styles */
        html, body, [class*="css"]  {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            background-color: {bg_color};
            color: {text_primary};
        }}
        
        /* Hide Streamlit elements */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        header {{background-color: transparent !important;}}
        
        /* Glassmorphism Cards */
        .glass-card {{
            background: {card_bg};
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid {card_border};
            border-radius: 12px;
            padding: 24px;
            box-shadow: {glass_shadow};
            margin-bottom: 24px;
            transition: all 0.3s ease;
        }}
        .glass-card:hover {{
            border-color: rgba(59, 130, 246, 0.3);
        }}
        
        /* Typography */
        .gradient-text {{
            background: linear-gradient(135deg, {accent_1}, {accent_2});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            letter-spacing: -0.02em;
        }}
        .subtitle {{
            color: {text_muted};
            font-size: 1.05rem;
            font-weight: 500;
            margin-top: -10px;
            margin-bottom: 30px;
            letter-spacing: -0.01em;
        }}
        .section-title {{
            font-size: 1.15rem;
            font-weight: 700;
            margin-bottom: 16px;
            color: {text_primary};
            display: flex;
            align-items: center;
            gap: 10px;
            letter-spacing: -0.01em;
        }}
        
        /* Badges */
        .pro-badge {{
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}
        .badge-reliable {{ background: rgba(16, 185, 129, 0.1); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.2); }}
        .badge-unreliable {{ background: rgba(239, 68, 68, 0.1); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.2); }}
        .badge-category {{ background: rgba(59, 130, 246, 0.1); color: #3b82f6; border: 1px solid rgba(59, 130, 246, 0.2); }}
        
        /* Pipeline Steps */
        .pipeline-container {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin: 40px 0;
            position: relative;
        }}
        .pipeline-container::before {{
            content: '';
            position: absolute;
            top: 50%;
            left: 5%;
            right: 5%;
            height: 2px;
            background: {card_border};
            z-index: 0;
        }}
        .pipeline-step {{
            background: {card_bg};
            border: 2px solid {card_border};
            border-radius: 50%;
            width: 70px;
            height: 70px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            z-index: 1;
            font-size: 0.75rem;
            font-weight: 700;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        }}
        .pipeline-step i {{
            font-size: 1.2rem;
            margin-bottom: 2px;
        }}
        .step-active {{
            border-color: {accent_1};
            box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.2);
            transform: scale(1.15);
        }}
        .step-completed {{
            background: {accent_1};
            border-color: {accent_1};
            color: white;
        }}
        
        /* Custom Inputs & Buttons */
        .stTextInput input {{
            background: {card_bg} !important;
            border: 1px solid {card_border} !important;
            color: {text_primary} !important;
            border-radius: 8px !important;
            padding: 16px !important;
            font-size: 1.05rem !important;
            box-shadow: none !important;
            transition: all 0.2s ease;
        }}
        .stTextInput input:focus {{
            border-color: {accent_1} !important;
            box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.15) !important;
        }}
        .stButton>button {{
            background: {text_primary} !important;
            color: {bg_color} !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 12px 24px !important;
            font-weight: 600 !important;
            letter-spacing: 0.02em !important;
            transition: all 0.2s ease !important;
            width: 100% !important;
        }}
        .stButton>button:hover {{
            transform: translateY(-1px) !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2) !important;
            opacity: 0.9 !important;
        }}
        .stDownloadButton>button {{
            background: transparent !important;
            border: 1px solid {card_border} !important;
            color: {text_primary} !important;
        }}
        .stDownloadButton>button:hover {{
            border-color: {accent_1} !important;
            color: {accent_1} !important;
        }}
        
        /* Answer Box */
        .answer-box {{
            background: {card_bg};
            border-top: 4px solid {accent_1};
            border-radius: 8px;
            padding: 30px;
            font-size: 1.05rem;
            line-height: 1.7;
            margin-top: 16px;
            box-shadow: {glass_shadow};
            white-space: pre-wrap;
        }}
        
        /* Progress Bars */
        .progress-bar-bg {{
            background: {card_border};
            border-radius: 4px;
            height: 6px;
            width: 100%;
            margin-top: 10px;
            overflow: hidden;
        }}
        .progress-bar-fill {{
            background: {accent_1};
            height: 100%;
            border-radius: 4px;
            transition: width 1s ease-out;
        }}
        .progress-bar-fill.danger {{ background: #ef4444; }}
        .progress-bar-fill.success {{ background: #10b981; }}
        
        /* Terminal */
        .terminal-box {{
            background-color: {terminal_bg};
            border-radius: 8px;
            padding: 16px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85rem;
            color: #10b981;
            height: 200px;
            overflow-y: auto;
            border: 1px solid #374151;
        }}
        .terminal-line {{ margin-bottom: 4px; }}
        .terminal-time {{ color: #6b7280; margin-right: 8px; }}
        
        /* Animations */
        @keyframes fadeInUp {{
            from {{ opacity: 0; transform: translateY(15px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        .animate-fade-in {{ animation: fadeInUp 0.5s cubic-bezier(0.4, 0, 0.2, 1) forwards; }}
        
        /* Sidebar */
        .sidebar-item {{
            background: transparent;
            border-left: 2px solid transparent;
            padding: 10px 16px;
            margin-bottom: 4px;
            font-size: 0.9rem;
            color: {text_muted};
            transition: all 0.2s ease;
            cursor: pointer;
            font-weight: 500;
        }}
        .sidebar-item:hover {{
            border-left-color: {accent_1};
            color: {text_primary};
            background: rgba(59, 130, 246, 0.05);
        }}
        .stat-box {{
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px dashed {card_border};
            font-size: 0.85rem;
        }}
        .stat-label {{ color: {text_muted}; }}
        .stat-value {{ font-family: 'JetBrains Mono', monospace; font-weight: 600; color: {accent_1}; }}
        </style>
    """, unsafe_allow_html=True)

load_css()

# --- Utility Functions ---
def check_api_health():
    try:
        res = requests.get(f"{API_URL}/health", timeout=2)
        return res.status_code == 200
    except:
        return False

def get_history():
    try:
        res = requests.get(f"{API_URL}/history", timeout=2)
        if res.status_code == 200:
            return res.json().get("history", [])
    except:
        pass
    return []

def log_terminal(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    st.session_state.terminal_logs.append(f"<div class='terminal-line'><span class='terminal-time'>[{ts}]</span>{msg}</div>")

# --- System Stats Mock/Real ---
cpu_percent = psutil.cpu_percent()
mem = psutil.virtual_memory()
mem_percent = mem.percent

# --- Header ---
col1, col2 = st.columns([10, 1])
with col1:
    st.markdown("<h1 class='gradient-text'>Enterprise Research AI</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Autonomous Local Intelligence Engine • v2.1.0 Pro</p>", unsafe_allow_html=True)
with col2:
    if st.button("🌓"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

is_healthy = check_api_health()
if not is_healthy:
    st.error("⚠️ Local inference engine is unreachable. Please start the backend service.")

# --- Main Input & Suggestions ---
query_input = st.text_input("Define research objective", value=st.session_state.current_query, placeholder="e.g. Compare the memory efficiency of Transformers vs LSTMs")

sc1, sc2, sc3, sc4 = st.columns(4)
suggestions = ["Quantum Error Correction", "Rust vs Go Concurrency", "Implementing JWT Auth", "Future of RAG Systems"]
if sc1.button(suggestions[0], use_container_width=True): st.session_state.current_query = suggestions[0]
if sc2.button(suggestions[1], use_container_width=True): st.session_state.current_query = suggestions[1]
if sc3.button(suggestions[2], use_container_width=True): st.session_state.current_query = suggestions[2]
if sc4.button(suggestions[3], use_container_width=True): st.session_state.current_query = suggestions[3]

if st.button("Initialize Pipeline"):
    if not query_input.strip():
        st.warning("Please define a research objective.")
    else:
        st.session_state.current_query = query_input
        st.session_state.terminal_logs = []
        
        # Pipeline Animation Container
        pipeline_placeholder = st.empty()
        terminal_placeholder = st.empty()
        
        def update_ui(step_num, log_msg):
            steps = [("🎯", "PLAN"), ("🔍", "SEARCH"), ("💡", "SYNTH"), ("🔎", "VERIFY")]
            
            # Update Pipeline Visuals
            html = "<div class='pipeline-container'>"
            for i, (icon, name) in enumerate(steps):
                if i < step_num: cls = "step-completed"
                elif i == step_num: cls = "step-active"
                else: cls = ""
                html += f"<div class='pipeline-step {cls}'><i>{icon}</i><span>{name}</span></div>"
            html += "</div>"
            pipeline_placeholder.markdown(html, unsafe_allow_html=True)
            
            # Update Terminal
            if log_msg: log_terminal(log_msg)
            term_html = f"<div class='terminal-box'>{''.join(st.session_state.terminal_logs)}</div>"
            terminal_placeholder.markdown(term_html, unsafe_allow_html=True)

        try:
            update_ui(0, "System Initialized. Awaiting query processing...")
            time.sleep(0.3)
            update_ui(0, f"Dispatching Planner Agent for query: '{query_input[:20]}...'")
            time.sleep(0.5)
            update_ui(1, "Planner generated strategy. Invoking Researcher Agent...")
            
            # Make API call
            response = requests.post(f"{API_URL}/query", json={"query": query_input}, timeout=60)
            
            update_ui(2, "Context retrieved. Invoking Generator Agent (flan-t5)...")
            time.sleep(0.5)
            update_ui(3, "Synthesis complete. Running ML Hallucination Critic...")
            time.sleep(0.5)
            
            pipeline_placeholder.empty()
            terminal_placeholder.empty()
            
            if response.status_code == 200:
                st.toast("Pipeline execution completed successfully", icon="✅")
                st.session_state.latest_result = response.json()
            else:
                st.error(f"Error {response.status_code}: {response.text}")
                
        except Exception as e:
            st.error(f"Failed to execute pipeline: {e}")

# --- Results Display ---
if st.session_state.latest_result:
    res = st.session_state.latest_result
    
    st.markdown("<div class='animate-fade-in'>", unsafe_allow_html=True)
    
    # Action Bar
    a1, a2, a3 = st.columns([8, 1, 1])
    with a2:
        st.download_button("💾 Export", data=json.dumps(res, indent=2), file_name="research_report.json", mime="application/json", use_container_width=True)
    with a3:
        st.button("📋 Copy", on_click=lambda: st.toast("Result copied to clipboard!", icon="📋"), use_container_width=True)
    
    # Metrics Row
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f"""
        <div class='glass-card'>
            <div style='display:flex; justify-content:space-between; align-items:center;'>
                <span class='section-title' style='margin:0;' title='Predicted by Logistic Regression Model'>📑 Classification</span>
                <span class='pro-badge badge-category'>{res['category']}</span>
            </div>
            <div style='margin-top: 12px;'>
                <div style='display:flex; justify-content:space-between; font-size:0.8rem; color:#6b7280; font-weight:600;'>
                    <span>CONFIDENCE</span>
                    <span>{res['category_confidence']:.1f}%</span>
                </div>
                <div class='progress-bar-bg'><div class='progress-bar-fill' style='width: {res['category_confidence']}%;'></div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with m2:
        rel_class = "success" if res['is_reliable'] else "danger"
        badge_class = "badge-reliable" if res['is_reliable'] else "badge-unreliable"
        st.markdown(f"""
        <div class='glass-card'>
            <div style='display:flex; justify-content:space-between; align-items:center;'>
                <span class='section-title' style='margin:0;' title='Verified by Gradient Boosting Model'>🛡️ Verification Status</span>
                <span class='pro-badge {badge_class}'>{res['reliability_label']}</span>
            </div>
            <div style='margin-top: 12px;'>
                <div style='display:flex; justify-content:space-between; font-size:0.8rem; color:#6b7280; font-weight:600;'>
                    <span>CONFIDENCE</span>
                    <span>{res['reliability_confidence']:.1f}%</span>
                </div>
                <div class='progress-bar-bg'><div class='progress-bar-fill {rel_class}' style='width: {res['reliability_confidence']}%;'></div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Main Answer
    st.markdown("<div class='section-title' style='margin-top:16px;'>💡 Executive Summary</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='answer-box'>{res['final_answer']}</div>", unsafe_allow_html=True)
    
    # Critic Verdict
    st.markdown(f"""
    <div class='glass-card' style='margin-top: 24px; border-left: 4px solid #8b5cf6;'>
        <div class='section-title' style='margin-top:0;'>🧐 Critic Analysis</div>
        <p style='margin:0; font-size: 0.95rem; line-height: 1.6;'>{res['verdict']}</p>
    </div>
    """, unsafe_allow_html=True)

    # Professional Expanders
    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["📋 Execution Plan", "📚 Vector Context"])
    with tab1:
        st.markdown(f"<div style='background:rgba(0,0,0,0.05); padding:16px; border-radius:8px; font-family:\"JetBrains Mono\", monospace; font-size:0.85rem; white-space:pre-wrap;'>{res['plan']}</div>", unsafe_allow_html=True)
    with tab2:
        st.markdown(f"<div style='background:rgba(0,0,0,0.05); padding:16px; border-radius:8px; font-size:0.9rem; line-height:1.6; white-space:pre-wrap;'>{res['context']}</div>", unsafe_allow_html=True)
        
    st.markdown(f"<p style='text-align:right; font-size:0.7rem; color:#9ca3af; margin-top:24px; font-family:\"JetBrains Mono\", monospace;'>ID: {res['timestamp']} • Local Execution</p>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=60)
    st.markdown("<h2 style='font-size:1.2rem; font-weight:700; margin-bottom: 24px;'>Dashboard Control</h2>", unsafe_allow_html=True)
    
    # System Status
    st.markdown("<div style='font-size:0.75rem; font-weight:700; color:#6b7280; letter-spacing:0.05em; margin-bottom:8px;'>SYSTEM METRICS</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='stat-box'><span class='stat-label'>Inference Engine</span><span class='stat-value' style='color:#10b981;'>ONLINE</span></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='stat-box'><span class='stat-label'>CPU Load</span><span class='stat-value'>{cpu_percent}%</span></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='stat-box'><span class='stat-label'>Memory</span><span class='stat-value'>{mem_percent}%</span></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='stat-box'><span class='stat-label'>Active LLM</span><span class='stat-value'>flan-t5-base</span></div>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Agent Configuration
    with st.expander("⚙️ Agent Configuration"):
        st.slider("Generator Temperature", 0.0, 1.0, 0.7, 0.1)
        st.slider("Max Context Tokens", 512, 4096, 2048, 256)
        st.checkbox("Strict Mode (Halt on Hallucination)", value=False)
        st.markdown("<p style='font-size:0.7rem; color:#6b7280;'>*Requires engine restart</p>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # History
    st.markdown("<div style='font-size:0.75rem; font-weight:700; color:#6b7280; letter-spacing:0.05em; margin-bottom:8px;'>RECENT QUERIES</div>", unsafe_allow_html=True)
    history = get_history()
    
    if history:
        for entry in reversed(history[:5]):
            st.markdown(f"<div class='sidebar-item'>› {entry}</div>", unsafe_allow_html=True)
    else:
        st.markdown("<p style='font-size:0.85rem; color:#6b7280; padding:10px;'>No telemetry data found.</p>", unsafe_allow_html=True)
        
    st.markdown("<div style='position:absolute; bottom:20px; font-size:0.7rem; color:#6b7280;'>© 2026 Enterprise AI Solutions</div>", unsafe_allow_html=True)
