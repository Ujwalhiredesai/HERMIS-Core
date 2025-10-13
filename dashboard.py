# ==================== HERMIS AI - WITH MACHINE LEARNING & POWER ANALYTICS ====================
import streamlit as st
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from streamlit_autorefresh import st_autorefresh
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import sqlite3
import plotly.graph_objects as go

st.set_page_config(page_title="HERMIS AI | Predictive Maintenance", layout="wide", page_icon="🏭")

# ------------------- STYLING -------------------
st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #1e1e2e 0%, #2d2d44 100%); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%); }
    [data-testid="stMetricValue"] { font-size: 28px; font-weight: 700; color: #00d4ff; }
    h1, h2, h3 { color: #ffffff !important; }
    .ml-card { background: linear-gradient(135deg, #2a2a3e 0%, #1f1f2e 100%); border-radius: 12px; padding: 20px; border: 1px solid rgba(0, 212, 255, 0.3); margin: 10px 0; }
    .prediction-high { color: #00e676; font-weight: 700; }
    .prediction-medium { color: #ffb74d; font-weight: 700; }
    .prediction-low { color: #f44336; font-weight: 700; }
    .alert-card { background: rgba(42, 42, 62, 0.6); border-radius: 10px; padding: 15px; margin: 10px 0; border-left: 4px solid; }
    .alert-critical { border-left-color: #f44336; }
    .alert-warning { border-left-color: #ff9800; }
</style>
""", unsafe_allow_html=True)

# ------------------- DATABASE -------------------
conn = sqlite3.connect("hermis_data.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""CREATE TABLE IF NOT EXISTS sensor_data (
    timestamp TEXT, machine_id TEXT, power_watts REAL, temperature_c REAL, vibration REAL
)""")

cursor.execute("""CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, machine_id TEXT,
    alert_type TEXT, severity TEXT, message TEXT, value REAL, threshold REAL, status TEXT DEFAULT 'active'
)""")

cursor.execute("""CREATE TABLE IF NOT EXISTS alert_config (
    machine_id TEXT PRIMARY KEY, power_max REAL DEFAULT 500, temp_max REAL DEFAULT 85, vibration_max REAL DEFAULT 1.2,
    energy_max REAL DEFAULT 10
)""")

conn.commit()

# ------------------- DATABASE FUNCTIONS -------------------
def save_to_db(row):
    cursor.execute("INSERT INTO sensor_data VALUES (?, ?, ?, ?, ?)", 
                   (row["timestamp"], row["machine_id"], row["power_watts"], row["temperature_c"], row["vibration"]))
    conn.commit()

def fetch_data(machine_id=None, limit=300):
    query = f"SELECT * FROM sensor_data {'WHERE machine_id=?' if machine_id else ''} ORDER BY timestamp DESC LIMIT {limit}"
    df = pd.read_sql_query(query, conn, params=[machine_id] if machine_id else [])
    if len(df) > 0: 
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df[::-1]

def save_alert(machine_id, alert_type, severity, message, value, threshold):
    cursor.execute("""INSERT INTO alerts (timestamp, machine_id, alert_type, severity, message, value, threshold, status)
                      VALUES (?, ?, ?, ?, ?, ?, ?, 'active')""",
                   (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), machine_id, alert_type, severity, message, value, threshold))
    conn.commit()

def get_alerts(status='active', limit=50):
    return pd.read_sql_query("SELECT * FROM alerts WHERE status=? ORDER BY timestamp DESC LIMIT ?", conn, params=[status, limit])

def resolve_alert(alert_id):
    cursor.execute("UPDATE alerts SET status='resolved' WHERE id=?", (alert_id,))
    conn.commit()

def get_alert_config(machine_id):
    result = pd.read_sql_query("SELECT * FROM alert_config WHERE machine_id=?", conn, params=[machine_id])
    if result.empty:
        cursor.execute("INSERT INTO alert_config (machine_id) VALUES (?)", (machine_id,))
        conn.commit()
        return {"power_max": 500, "temp_max": 85, "vibration_max": 1.2, "energy_max": 10}
    return result.iloc[0].to_dict()

def update_alert_config(machine_id, power_max, temp_max, vib_max, energy_max):
    cursor.execute("""INSERT OR REPLACE INTO alert_config (machine_id, power_max, temp_max, vibration_max, energy_max)
                      VALUES (?, ?, ?, ?, ?)""", (machine_id, power_max, temp_max, vib_max, energy_max))
    conn.commit()

# ------------------- ALERT CHECK -------------------
def check_and_create_alerts(machine_id, latest_data, config):
    alerts_triggered = []
    # Power alert
    if latest_data['power_watts'] > config['power_max']:
        severity = 'critical' if latest_data['power_watts'] > config['power_max'] * 1.2 else 'warning'
        msg = f"Power exceeded: {latest_data['power_watts']:.1f}W > {config['power_max']}W"
        save_alert(machine_id, 'power', severity, msg, latest_data['power_watts'], config['power_max'])
        alerts_triggered.append(severity)
    # Temperature alert
    if latest_data['temperature_c'] > config['temp_max']:
        severity = 'critical' if latest_data['temperature_c'] > config['temp_max'] * 1.1 else 'warning'
        msg = f"Temperature exceeded: {latest_data['temperature_c']:.1f}°C > {config['temp_max']}°C"
        save_alert(machine_id, 'temperature', severity, msg, latest_data['temperature_c'], config['temp_max'])
        alerts_triggered.append(severity)
    # Vibration alert
    if latest_data['vibration'] > config['vibration_max']:
        severity = 'critical' if latest_data['vibration'] > config['vibration_max'] * 1.3 else 'warning'
        msg = f"Vibration exceeded: {latest_data['vibration']:.2f} > {config['vibration_max']}"
        save_alert(machine_id, 'vibration', severity, msg, latest_data['vibration'], config['vibration_max'])
        alerts_triggered.append(severity)
    return alerts_triggered

# ------------------- ML FUNCTIONS -------------------
def train_isolation_forest(df):
    if len(df) < 50: return None
    features = df[['power_watts', 'temperature_c', 'vibration']].values
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    model = IsolationForest(contamination=0.05, random_state=42, n_estimators=100)
    model.fit(features_scaled)
    return {'model': model, 'scaler': scaler}

def predict_anomaly(model_data, latest_reading):
    if model_data is None: return 0, 0.5
    features = np.array([[latest_reading['power_watts'], latest_reading['temperature_c'], latest_reading['vibration']]])
    features_scaled = model_data['scaler'].transform(features)
    prediction = model_data['model'].predict(features_scaled)[0]
    score = abs(model_data['model'].score_samples(features_scaled)[0])
    return prediction, score

def calculate_rul(df):
    if len(df) < 10: return None
    results = {}
    thresholds = {'power_watts': 600, 'temperature_c': 95, 'vibration': 1.8}
    for col, threshold in thresholds.items():
        recent = df[col].tail(30).values
        X, y = np.arange(len(recent)).reshape(-1, 1), recent
        model = LinearRegression()
        model.fit(X, y)
        slope, intercept = model.coef_[0], model.intercept_
        if slope > 0 and recent[-1] < threshold:
            steps = (threshold - intercept) / slope - len(recent)
            if steps > 0:
                results[col] = {'rul_minutes': int(steps * 2)}
    return results if results else None

def simple_predict(df, feature_col, steps=5):
    if len(df) < 20: return None
    values = df[feature_col].tail(50).values
    predictions = []
    for i in range(steps):
        pred = np.mean(values[-10:]) + (values[-1] - values[-10]) * 0.3
        predictions.append(pred)
        values = np.append(values, pred)
    return predictions

def classify_failure(df):
    if len(df) < 20: return "Insufficient data"
    recent = df.tail(20)
    p_trend = (recent['power_watts'].iloc[-1] - recent['power_watts'].iloc[0]) / recent['power_watts'].iloc[0]
    t_trend = (recent['temperature_c'].iloc[-1] - recent['temperature_c'].iloc[0]) / recent['temperature_c'].iloc[0]
    v_trend = (recent['vibration'].iloc[-1] - recent['vibration'].iloc[0]) / recent['vibration'].iloc[0]
    if p_trend > 0.15 and t_trend > 0.15: return "⚡ Power Surge + Overheating"
    elif t_trend > 0.2: return "🔥 Thermal Degradation"
    elif v_trend > 0.3: return "📳 Mechanical Imbalance"
    elif p_trend > 0.2: return "⚡ Electrical Overload"
    else: return "✅ Normal Operation"

# ------------------- SENSOR SIMULATOR -------------------
class SensorSimulator:
    def __init__(self, mid, bp=320, bt=55, bv=0.35):
        self.machine_id, self.base_power, self.base_temp, self.base_vib = mid, bp, bt, bv
    def generate(self):
        spike = random.random() < 0.03
        return {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "machine_id": self.machine_id,
                "power_watts": round(self.base_power + random.uniform(-40, 60) + (200 if spike else 0), 2),
                "temperature_c": round(self.base_temp + random.uniform(-5, 20) + (30 if spike else 0), 2),
                "vibration": round(self.base_vib + random.uniform(-0.1, 0.6) + (0.9 if spike else 0), 2)}

# ------------------- POWER FUNCTIONS -------------------
def calculate_total_power(df, interval_minutes=2):
    if df.empty: return 0
    energy = (df['power_watts'] / 1000 * interval_minutes / 60).sum()
    return round(energy, 3)

def power_stats(df):
    if df.empty: return {'average': 0, 'peak': 0}
    return {'average': round(df['power_watts'].mean(), 2), 'peak': round(df['power_watts'].max(), 2)}

def power_trend(df):
    if len(df) < 10: return "Insufficient data"
    recent = df['power_watts'].tail(30).values
    X = np.arange(len(recent)).reshape(-1, 1)
    model = LinearRegression()
    model.fit(X, recent)
    slope = model.coef_[0]
    if slope > 0.1: return "⚡ Increasing"
    elif slope < -0.1: return "🔻 Decreasing"
    else: return "Stable"

# ------------------- SIDEBAR -------------------
with st.sidebar:
    st.markdown("### ⚙️ CONTROLS")
    autostart = st.checkbox("🔄 Auto-Refresh", value=True)
    interval = st.slider("Interval (s)", 1, 10, 2)
    
    st.markdown("---")
    st.markdown("### 🔔 ALERT CENTER")
    active_alerts = get_alerts(status='active')
    critical_count = len(active_alerts[active_alerts['severity'] == 'critical']) if len(active_alerts) > 0 else 0
    warning_count = len(active_alerts[active_alerts['severity'] == 'warning']) if len(active_alerts) > 0 else 0
    
    if critical_count > 0:
        st.error(f"🚨 {critical_count} Critical Alert(s)")
    if warning_count > 0:
        st.warning(f"⚠️ {warning_count} Warning(s)")
    if critical_count == 0 and warning_count == 0:
        st.success("✅ No Active Alerts")
    
    if st.button("📋 View Alert Dashboard", use_container_width=True):
        st.session_state["show_alerts"] = not st.session_state.get("show_alerts", False)
    
    st.markdown("---")
    st.markdown("### 🤖 AI STATUS")
    
    if "ml_models" not in st.session_state:
        st.session_state["ml_models"] = {}
    
    if st.button("🧠 Train ML Models", use_container_width=True):
        with st.spinner("Training AI..."):
            for mid in st.session_state.get("simulators", {}).keys():
                df = fetch_data(machine_id=mid, limit=500)
                if len(df) > 50:
                    model = train_isolation_forest(df)
                    st.session_state["ml_models"][mid] = model
            st.success("✅ Models Trained!")
    
    models_trained = len(st.session_state.get("ml_models", {}))
    if models_trained > 0:
        st.success(f"✅ {models_trained} AI Model(s) Active")
    else:
        st.info("ℹ️ Train models to enable predictions")
    
    st.markdown("---")
    num_machines = st.slider("🏭 Machines", 1, 5, 3)

MACHINE_IDS = [f"M-{str(i+1).zfill(3)}" for i in range(num_machines)]

if "simulators" not in st.session_state or len(st.session_state["simulators"]) != num_machines:
    st.session_state["simulators"] = {mid: SensorSimulator(mid, random.randint(280,360), random.randint(45,65), random.uniform(0.25,0.45)) for mid in MACHINE_IDS}

if "show_alerts" not in st.session_state:
    st.session_state["show_alerts"] = False

if autostart:
    st_autorefresh(interval=interval*1000, key="refresh")

if autostart:
    for mid in MACHINE_IDS:
        if mid in st.session_state["simulators"]:
            data = st.session_state["simulators"][mid].generate()
            save_to_db(data)
            config = get_alert_config(mid)
            check_and_create_alerts(mid, data, config)

# ------------------- ALERT BANNER -------------------
active_alerts = get_alerts(status='active')
if len(active_alerts) > 0:
    critical_count = len(active_alerts[active_alerts['severity'] == 'critical'])
    warning_count = len(active_alerts[active_alerts['severity'] == 'warning'])
    
    if critical_count > 0:
        st.error(f"🚨 **CRITICAL**: {critical_count} critical alert(s) - Immediate action required!")
    elif warning_count > 0:
        st.warning(f"⚠️ **WARNING**: {warning_count} warning(s) - Please review")

# ------------------- ALERT DASHBOARD -------------------
if st.session_state.get("show_alerts", False):
    st.markdown("---")
    st.markdown("# 🔔 ALERT MANAGEMENT DASHBOARD")
    
    tab1, tab2, tab3 = st.tabs(["🚨 Active Alerts", "⚙️ Configure", "📜 History"])
    
    with tab1:
        st.markdown("### Active Alerts")
        if len(active_alerts) > 0:
            for _, alert in active_alerts.iterrows():
                severity_icon = "🚨" if alert['severity'] == 'critical' else "⚠️"
                st.markdown(f'<div class="alert-card alert-{alert["severity"]}"><p style="margin: 0; color: white;"><strong>{severity_icon} {alert["machine_id"]}</strong> - {alert["alert_type"].upper()}</p><p style="margin: 5px 0 0 0; color: rgba(255,255,255,0.8);">{alert["message"]}</p><p style="margin: 5px 0 0 0; color: rgba(255,255,255,0.5); font-size: 11px;">{alert["timestamp"]}</p></div>', unsafe_allow_html=True)
                if st.button("Resolve", key=f"resolve_{alert['id']}", use_container_width=True):
                    resolve_alert(alert['id'])
                    st.rerun()
        else:
            st.success("✅ No active alerts!")
    
    with tab2:
        st.markdown("### Configure Alert Thresholds")
        selected = st.selectbox("Select Machine", MACHINE_IDS)
        config = get_alert_config(selected)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            power_max = st.number_input("Max Power (W)", value=float(config['power_max']), min_value=100.0)
        with col2:
            temp_max = st.number_input("Max Temp (°C)", value=float(config['temp_max']), min_value=20.0)
        with col3:
            vib_max = st.number_input("Max Vibration", value=float(config['vibration_max']), min_value=0.01)
        with col4:
            energy_max = st.number_input("Max Energy (kWh)", value=float(config['energy_max']), min_value=1.0)
        
        if st.button("💾 Save Config", use_container_width=True):
            update_alert_config(selected, power_max, temp_max, vib_max, energy_max)
            st.success("✅ Config Saved")
    
    with tab3:
        st.markdown("### Alert History")
        history = get_alerts(status='resolved', limit=100)
        st.dataframe(history)

# ------------------- MACHINE DASHBOARD -------------------
st.markdown("---")
st.markdown("# 🏭 MACHINE MONITORING DASHBOARD")

for mid in MACHINE_IDS:
    st.markdown(f"### {mid}")
    df = fetch_data(machine_id=mid, limit=300)
    
    if df.empty:
        st.info("Collecting data...")
        continue
    
    stats = power_stats(df)
    total_energy = calculate_total_power(df)
    trend = power_trend(df)
    rul_info = calculate_rul(df)
    failure_status = classify_failure(df)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg Power", f"{stats['average']:.0f} W")
    col2.metric("Peak Power", f"{stats['peak']:.0f} W")
    col3.metric("Total Energy", f"{total_energy} kWh")
    col4.metric("Status", f"{failure_status}")
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['timestamp'], y=df['power_watts'], mode='lines', name='Power'))
    fig.add_trace(go.Scatter(x=df['timestamp'], y=df['temperature_c'], mode='lines', name='Temperature'))
    fig.add_trace(go.Scatter(x=df['timestamp'], y=df['vibration'], mode='lines', name='Vibration'))
    fig.update_layout(template="plotly_dark", height=250, margin=dict(l=5,r=5,t=5,b=5))
    st.plotly_chart(fig, use_container_width=True)
    
    if rul_info:
        st.markdown("**📈 Predicted RUL (minutes)**")
        st.write(rul_info)

