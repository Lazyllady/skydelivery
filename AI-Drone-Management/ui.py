"""Shared look & feel: CSS, hero banners, landing page pieces, timeline, pills."""
import streamlit as st

CSS = """
<style>
.block-container{padding-top:1.2rem;max-width:1280px}
@keyframes floaty{0%,100%{transform:translateY(0)}50%{transform:translateY(-10px)}}
@keyframes glow{0%,100%{box-shadow:0 0 0 0 rgba(56,189,248,.5)}70%{box-shadow:0 0 0 12px rgba(56,189,248,0)}}
.hero{background:linear-gradient(120deg,#0ea5e9 0%,#6366f1 55%,#a855f7 100%);padding:22px 28px;border-radius:20px;
 margin-bottom:18px;box-shadow:0 12px 34px rgba(99,102,241,.38);position:relative;overflow:hidden}
.hero:after{content:"🚁";position:absolute;right:26px;top:10px;font-size:3.2rem;animation:floaty 3.2s ease-in-out infinite;opacity:.9}
.hero h1{margin:0;font-size:1.9rem;color:#fff}.hero p{margin:4px 0 0;color:#e0e7ff;max-width:85%}
.land{background:radial-gradient(circle at 20% 10%,#1d4ed8 0%,#4f46e5 40%,#7e22ce 100%);padding:46px 40px;border-radius:26px;
 margin-bottom:22px;box-shadow:0 18px 50px rgba(79,70,229,.45);position:relative;overflow:hidden}
.land:after{content:"🚁";position:absolute;right:50px;top:28px;font-size:6rem;animation:floaty 3.6s ease-in-out infinite}
.land h1{font-size:2.8rem;margin:0;color:#fff;letter-spacing:-.5px}
.land .sub{font-size:1.2rem;color:#e0e7ff;margin-top:8px;max-width:70%}
.land .am{font-size:1.05rem;color:#c7d2fe;margin-top:6px}
.fcard{background:linear-gradient(145deg,#15203a,#0f1830);border:1px solid #23325a;border-radius:18px;padding:20px;height:100%;
 transition:.2s}.fcard:hover{transform:translateY(-4px);border-color:#38bdf8;box-shadow:0 10px 26px rgba(56,189,248,.18)}
.fcard .ic{font-size:2rem}.fcard h4{margin:6px 0 4px;color:#e6edf7}.fcard p{margin:0;color:#9fb0cf;font-size:.92rem}
[data-testid="stMetric"]{background:linear-gradient(145deg,#15203a,#0f1830);border:1px solid #23325a;border-radius:16px;
 padding:16px 18px;box-shadow:0 4px 16px rgba(0,0,0,.35)}
[data-testid="stMetricValue"]{color:#38bdf8;font-weight:700}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0f1a33,#0b1220);border-right:1px solid #1e2b4d}
.stButton>button,.stDownloadButton>button{border-radius:12px;border:1px solid #2b3d6b;transition:.15s}
.stButton>button:hover{border-color:#38bdf8;transform:translateY(-1px)}
.stButton>button[kind="primary"]{background:linear-gradient(90deg,#0ea5e9,#6366f1);border:0;color:#fff;font-weight:600}
[data-testid="stChatMessage"]{background:#111a2e;border:1px solid #1e2b4d;border-radius:16px}
.badge{display:inline-block;padding:2px 10px;border-radius:99px;background:#1e3a5f;color:#7dd3fc;font-size:.75rem;margin:2px}
.pill{display:inline-block;padding:3px 12px;border-radius:99px;font-size:.78rem;font-weight:600}
.p-awaiting_payment{background:#3b2a0f;color:#fb923c}.p-queued{background:#3b2f0f;color:#fbbf24}.p-to_pickup{background:#10304a;color:#38bdf8}
.p-in_flight{background:#2a1f55;color:#a78bfa}.p-delivered{background:#0f3a26;color:#34d399}.p-cancelled{background:#3b1519;color:#f87171}
.tl{display:flex;justify-content:space-between;margin:14px 0 6px;position:relative}
.tl:before{content:"";position:absolute;top:19px;left:8%;right:8%;height:3px;background:#23325a;z-index:0}
.tl .st{flex:1;text-align:center;position:relative;z-index:1}
.tl .dot{width:40px;height:40px;border-radius:50%;background:#15203a;border:2px solid #23325a;margin:0 auto;display:flex;
 align-items:center;justify-content:center;font-size:1.1rem}
.tl .st.done .dot{background:#0f3a26;border-color:#34d399}
.tl .st.now .dot{background:#10304a;border-color:#38bdf8;animation:glow 1.8s infinite}
.tl .lbl{font-size:.78rem;color:#9fb0cf;margin-top:6px}.tl .st.now .lbl{color:#7dd3fc;font-weight:700}
.code{font-size:2rem;letter-spacing:.5rem;font-weight:800;color:#fbbf24;text-align:center;background:#1c1a0c;border:1px dashed #a16207;
 border-radius:14px;padding:8px}
.okcard{background:linear-gradient(120deg,#052e1b,#0b3d2a);border:1px solid #14633f;border-radius:16px;padding:16px 20px;margin:8px 0}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, sub="AI-powered drone delivery"):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def landing_hero():
    st.markdown('<div class="land"><h1>SkyDeliver</h1><div class="sub">Tell our AI what to deliver and where - '
                'a drone picks it up and brings it to the door.</div>'
                '<div class="am">ምን እንዲደርስ እና የት እንደሚደርስ ብቻ ይንገሩን - ድሮን ወስዶ ያደርሳል።</div></div>', unsafe_allow_html=True)


def feature_cards(items):
    for col, (ic, t, d) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="fcard"><div class="ic">{ic}</div><h4>{t}</h4><p>{d}</p></div>', unsafe_allow_html=True)


def pill(stage, text):
    return f'<span class="pill p-{stage}">{text}</span>'


def timeline(labels, current):
    """labels: list of step names; current: index of the active step (len(labels) = all done)."""
    out = ""
    for i, lab in enumerate(labels):
        cls = "done" if i < current else "now" if i == current else ""
        out += f'<div class="st {cls}"><div class="dot">{"✔" if i < current else ["📝", "🚁", "📦", "🏠"][min(i, 3)]}</div><div class="lbl">{lab}</div></div>'
    st.markdown(f'<div class="tl">{out}</div>', unsafe_allow_html=True)
