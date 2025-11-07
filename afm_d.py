import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd
from scipy import signal

# 数据生成（和之前一样）
np.random.seed(42)
N, L = 1200, 1200.0
x = np.linspace(0, L, N)

def create_device_profile(x):
    z = np.zeros_like(x)
    x1, x2, x3, x4 = 200, 500, 800, 1100
    mask1 = (x >= 100) & (x <= x1)
    z[mask1] = 30 * np.sin(np.pi * (x[mask1] - 100) / (x1 - 100))**2
    mask2 = (x > x1) & (x <= x2)
    z[mask2] = 30
    mask3 = (x > x2) & (x <= x3)
    center = (x2 + x3) / 2
    width = x3 - x2
    z[mask3] = 30 + 70 * np.exp(-((x[mask3] - center)/(width/4))**2)
    mask4 = (x > x3) & (x <= x4)
    z[mask4] = z[x3] * (1 - (x[mask4] - x3)/(x4 - x3))
    z = np.convolve(z, np.ones(20)/20, mode='same')
    return z

z_base = create_device_profile(x)

def add_burrs(z, x):
    z_b = z.copy()
    for _ in range(25):
        xc = np.random.uniform(720, 880)
        h = np.random.uniform(8, 18)
        w = np.random.uniform(10, 25)
        z_b += h * np.exp(-((x - xc)/w)**2)
    z_b += 2 * np.random.randn(len(x))
    return z_b

z_true = add_burrs(z_base, x) - np.mean(add_burrs(z_base, x))
Rq_true = np.sqrt(np.mean((z_true - z_true.mean())**2))

def tip_scan(z_true, x, R):
    z_meas = np.zeros_like(z_true)
    for i in range(len(x)):
        dx_i = np.abs(x - x[i])
        mask = dx_i <= R
        if mask.any():
            z_meas[i] = np.max(z_true[mask] + np.sqrt(R**2 - dx_i[mask]**2))
        else:
            z_meas[i] = z_true[i] + R
    return z_meas

def calc_metrics(z_true, z_meas):
    rmse = np.sqrt(np.mean((z_meas - z_true)**2))
    Rq_meas = np.sqrt(np.mean((z_meas - z_meas.mean())**2))
    delta_Rq = abs(Rq_meas - Rq_true)
    freq, psd_t = signal.welch(z_true, fs=1/(L/N), nperseg=256)
    _, psd_m = signal.welch(z_meas, fs=1/(L/N), nperseg=256)
    f_high = freq > 0.03
    hfar = np.trapz(psd_m[f_high], freq[f_high]) / (np.trapz(psd_t[f_high], freq[f_high]) + 1e-12)
    return rmse, delta_Rq, hfar, Rq_meas

# Streamlit 界面
st.title("🔬 AFM 针尖测量模拟")

D = st.slider("针尖直径 (nm):", 5, 100, 20, 5)

R = D / 2
z_meas = tip_scan(z_true, x, R)
rmse, delta_Rq, hfar, Rq_meas = calc_metrics(z_true, z_meas)

# 主图
fig_main = go.Figure()
fig_main.add_trace(go.Scatter(x=x, y=z_true, mode='lines', name='真实表面', line=dict(color='black')))
fig_main.add_trace(go.Scatter(x=x, y=z_meas, mode='lines', name=f'测量 (Ø{D}nm)', line=dict(color='blue', dash='dash')))
fig_main.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([z_true, z_meas[::-1]]),
                   fill='toself', fillcolor='rgba(255,0,0,0.3)', line=dict(color='rgba(255,255,255,0)'), name='失真区域'))
fig_main.update_layout(title=f"针尖直径 = {D} nm", xaxis_title="位置 (nm)", yaxis_title="高度 (nm)", height=500)
st.plotly_chart(fig_main, use_container_width=True)

# 放大图
zoom_idx = (x >= 700) & (x <= 900)
fig_zoom = go.Figure()
fig_zoom.add_trace(go.Scatter(x=x[zoom_idx], y=z_true[zoom_idx], mode='lines', name='真实', line=dict(color='black')))
fig_zoom.add_trace(go.Scatter(x=x[zoom_idx], y=z_meas[zoom_idx], mode='lines', name='测量', line=dict(color='blue', dash='dash')))
fig_zoom.add_trace(go.Scatter(x=np.concatenate([x[zoom_idx], x[zoom_idx][::-1]]), y=np.concatenate([z_true[zoom_idx], z_meas[zoom_idx][::-1]]),
                   fill='toself', fillcolor='rgba(255,0,0,0.4)', line=dict(color='rgba(255,255,255,0)'), name='失真'))
fig_zoom.update_layout(title="放大：毛刺区", height=400)
st.plotly_chart(fig_zoom, use_container_width=True)

# 指标
st.subheader("📊 评估指标")
col1, col2, col3 = st.columns(3)
col1.metric("RMSE", f"{rmse:.2f} nm")
col2.metric("ΔRq", f"{delta_Rq:.2f} nm")
col3.metric("高频保留率HFAR", f"{hfar:.3f}")
st.write(f"真实 Rq: {Rq_true:.2f} nm | 测量 Rq: {Rq_meas:.2f} nm")

# ==================== 打印 5nm, 25nm, 50nm 指标数据 ====================
st.markdown("---")
st.subheader("关键针尖直径量化结果（5nm、25nm、50nm）")

target_diameters = [5, 25, 50]
results = []

print("\n" + "="*60)
print("AFM 针尖卷积效应 — 关键直径量化分析")
print("="*60)

for D in target_diameters:
    R = D / 2
    z_meas = tip_scan(z_true, x, R)
    rmse, delta_Rq, hfar, Rq_meas = calc_metrics(z_true, z_meas)
    results.append({
        '针尖直径 (nm)': D,
        'RMSE (nm)': round(rmse, 2),
        'ΔRq (nm)': round(delta_Rq, 2),
        '高频保留率': round(hfar, 3),
        '测量 Rq (nm)': round(Rq_meas, 2)
    })
    print(f"D = {D:2d} nm → RMSE = {rmse:5.2f} nm | ΔRq = {delta_Rq:+5.2f} nm | HFAR = {hfar:.3f} | Rq_meas = {Rq_meas:5.2f} nm")

df = pd.DataFrame(results)
st.table(df)

print("="*60)
print(f"真实 Rq = {Rq_true:.2f} nm（固定）")