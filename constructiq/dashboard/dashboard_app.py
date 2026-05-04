"""
constructiq/dashboard/dashboard_app.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ConstructIQ – Modern Streamlit Dashboard

Sections
--------
  🏠 Overview        KPI cards, charts, recent activity
  ⬆️  Upload          Drag-drop ingestion with live classification preview
  📁 Browse          Filterable file grid with detail drawer
  🔍 Search          Full-text + semantic search with highlights
  🔄 Versions        Version history, diff viewer, rollback
  📊 Analytics       Deeper trend charts
  👥 Users           User management (Admin only)
  ⚙️  Admin           System tools (Admin only)

Run
---
  streamlit run constructiq/dashboard/dashboard_app.py
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title  = "ConstructIQ",
    page_icon   = "🏗️",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

API = os.getenv("CONSTRUCTIQ_API_URL", "http://localhost:8000")


# ═══════════════════════════════════════════════════════════════════════════
# Custom CSS
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #0f172a; }
  [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
  .metric-card {
      background: #1e293b; border-radius: 12px; padding: 20px;
      border-left: 4px solid #3b82f6; margin-bottom: 8px;
  }
  .metric-card h3 { color: #94a3b8; font-size: 0.85rem; margin: 0 0 4px 0; }
  .metric-card h2 { color: #f1f5f9; font-size: 1.8rem; margin: 0; }
  .badge {
      display: inline-block; padding: 2px 10px; border-radius: 999px;
      font-size: 0.75rem; font-weight: 600; margin: 2px;
  }
  .badge-civil       { background:#dbeafe; color:#1d4ed8; }
  .badge-electrical  { background:#fef9c3; color:#a16207; }
  .badge-hvac        { background:#dcfce7; color:#15803d; }
  .badge-plumbing    { background:#ede9fe; color:#7c3aed; }
  .badge-mechanical  { background:#fee2e2; color:#b91c1c; }
  mark { background: #fde68a; border-radius: 3px; padding: 1px 3px; }
  .stButton>button { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# API helpers
# ═══════════════════════════════════════════════════════════════════════════

def _token() -> Optional[str]:
    return st.session_state.get("access_token")


def _headers() -> Dict[str, str]:
    t = _token()
    return {"Authorization": f"Bearer {t}"} if t else {}


def _api(method: str, path: str, **kwargs) -> Optional[Any]:
    """Make an API call; return parsed JSON or None on error."""
    try:
        r = requests.request(
            method, f"{API}{path}",
            headers={**_headers(), **kwargs.pop("headers", {})},
            timeout=60, **kwargs
        )
        if r.status_code == 401:
            st.session_state.clear()
            st.warning("Session expired – please log in again.")
            st.rerun()
        if not r.ok:
            detail = r.json().get("detail", r.text) if r.content else r.status_code
            st.error(f"❌ API {r.status_code}: {detail}")
            return None
        return r.json() if r.content else {}
    except requests.ConnectionError:
        st.error(f"Cannot connect to API at **{API}** – is the server running?")
        return None


def _fmt_size(b: int) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if b < 1024: return f"{b:.1f} {u}"
        b /= 1024
    return f"{b:.1f} TB"


def _badge(label: str, disc: str) -> str:
    cls = {"Civil":"civil","Electrical":"electrical","HVAC":"hvac",
           "Plumbing":"plumbing","Mechanical":"mechanical"}.get(disc, "civil")
    return f'<span class="badge badge-{cls}">{label}</span>'


# ═══════════════════════════════════════════════════════════════════════════
# Login
# ═══════════════════════════════════════════════════════════════════════════

def _login_page():
    _, col, _ = st.columns([1, 1.4, 1])
    with col:
        st.markdown("## 🏗️ ConstructIQ")
        st.markdown("##### AI-Powered Construction Data Platform")
        st.divider()
        with st.form("login"):
            user = st.text_input("Username", placeholder="admin")
            pwd  = st.text_input("Password", type="password")
            ok   = st.form_submit_button("Sign In", use_container_width=True)
        if ok:
            r = requests.post(f"{API}/auth/login", json={"username": user, "password": pwd}, timeout=10)
            if r.ok:
                d = r.json()
                st.session_state.update({
                    "access_token":  d["access_token"],
                    "refresh_token": d["refresh_token"],
                    "role":          d["role"],
                    "username":      d["username"],
                })
                st.rerun()
            else:
                st.error("Invalid credentials")


# ═══════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════

def _sidebar() -> str:
    with st.sidebar:
        st.markdown("### 🏗️ ConstructIQ")
        st.caption(f"v2.0 · AI-Powered DMS")
        st.divider()
        st.markdown(
            f"**{st.session_state.get('username','')}**  "
            f"`{st.session_state.get('role','')}`"
        )
        st.divider()

        pages = ["🏠 Overview", "⬆️ Upload", "📁 Browse", "🔍 Search",
                 "🔄 Versions", "📊 Analytics"]
        role = st.session_state.get("role", "")
        if role in ("Admin", "ProjectManager"):
            pages.append("👥 Users")
        if role == "Admin":
            pages.append("⚙️ Admin")

        choice = st.radio("Navigation", pages, label_visibility="collapsed")
        st.divider()
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.clear()
            st.rerun()
    return choice


# ═══════════════════════════════════════════════════════════════════════════
# Overview
# ═══════════════════════════════════════════════════════════════════════════

def _overview():
    st.title("🏠 Overview")
    stats = _api("GET", "/stats")
    if not stats:
        return

    # ── KPI row ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpis = [
        (c1, "📄 Total Files",    f"{stats['total_files']:,}"),
        (c2, "💾 Storage",        _fmt_size(stats.get("total_size_bytes", 0))),
        (c3, "🏗️ Projects",       str(stats["total_projects"])),
        (c4, "👤 Users",          str(stats["total_users"])),
        (c5, "🔍 OCR Files",      str(stats.get("ocr_files", 0))),
        (c6, "🤖 ML Classified",  str(stats.get("ml_classified", 0))),
    ]
    for col, label, val in kpis:
        with col:
            st.markdown(
                f'<div class="metric-card"><h3>{label}</h3><h2>{val}</h2></div>',
                unsafe_allow_html=True,
            )

    st.divider()

    # ── Charts row ────────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("By Discipline")
        data = stats.get("by_discipline", {})
        if data:
            df = pd.DataFrame(data.items(), columns=["Discipline", "Files"])
            st.bar_chart(df.set_index("Discipline"), height=260)

    with c2:
        st.subheader("By Category")
        data = stats.get("by_category", {})
        if data:
            df = pd.DataFrame(data.items(), columns=["Category", "Files"])
            st.bar_chart(df.set_index("Category"), height=260)

    with c3:
        st.subheader("By Phase")
        data = stats.get("by_phase", {})
        if data:
            df = pd.DataFrame(data.items(), columns=["Phase", "Files"])
            st.bar_chart(df.set_index("Phase"), height=260)

    # ── Extension table ───────────────────────────────────────────────────────
    st.subheader("File Type Distribution")
    ext_data = stats.get("by_extension", {})
    if ext_data:
        df = pd.DataFrame(ext_data.items(), columns=["Extension", "Count"])
        df = df.sort_values("Count", ascending=False)
        st.dataframe(df, use_container_width=True, hide_index=True, height=220)

    # ── Recent activity ───────────────────────────────────────────────────────
    st.subheader("🕒 Recent Activity")
    for ev in stats.get("recent_activity", [])[:8]:
        icon = {"upload":"⬆️","view":"👁️","edit":"✏️","delete":"🗑️",
                "download":"⬇️","restore":"↩️","login":"🔑"}.get(ev["action"], "📌")
        ts   = ev["created_at"][:19].replace("T", " ")
        st.markdown(
            f"{icon} **{ev['action'].upper()}** — "
            f"User #{ev['user_id']} · File #{ev['file_record_id']} · "
            f"`{ts}` — {ev.get('detail','')}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Upload
# ═══════════════════════════════════════════════════════════════════════════

def _upload():
    st.title("⬆️ Upload Files")

    role = st.session_state.get("role", "Viewer")
    if role not in ("Admin", "ProjectManager", "Engineer"):
        st.warning("You do not have upload permission.")
        return

    projects = _api("GET", "/projects") or []
    pmap     = {p["name"]: p for p in projects}

    with st.form("upload_form", clear_on_submit=True):
        files = st.file_uploader(
            "Drop files here (PDF, DOCX, DWG, XLSX, images…)",
            accept_multiple_files=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            pname_sel = st.selectbox("Project", ["➕ New Project"] + list(pmap.keys()))
            new_pname = ""
            if pname_sel == "➕ New Project":
                new_pname = st.text_input("New Project Name")

            disc_ov = st.selectbox("Discipline Override",
                ["Auto-detect","Civil","Mechanical","Electrical","HVAC","Plumbing"])
        with c2:
            cat_ov  = st.selectbox("Category Override",
                ["Auto-detect","Drawings","Reports","Approvals","Safety",
                 "Specifications","Contracts","Correspondence","FinalDraft"])
            phase_ov = st.selectbox("Phase Override",
                ["Auto-detect","Planning","Design","Procurement","Execution","Completion"])
            note    = st.text_input("Change note (optional)")

        submit = st.form_submit_button("🚀 Upload & Classify", use_container_width=True)

    if submit and files:
        pname = new_pname if pname_sel == "➕ New Project" else pname_sel
        pid   = pmap.get(pname_sel, {}).get("id")
        disc  = None if disc_ov  == "Auto-detect" else disc_ov
        cat   = None if cat_ov   == "Auto-detect" else cat_ov
        phase = None if phase_ov == "Auto-detect" else phase_ov

        prog  = st.progress(0)
        info  = st.empty()
        ok    = 0

        for i, uf in enumerate(files):
            info.info(f"Processing **{uf.name}** ({i+1}/{len(files)})…")
            form_data: dict = {"project_name": pname or "Unassigned"}
            if pid:            form_data["project_id"]          = str(pid)
            if disc:           form_data["discipline_override"] = disc
            if cat:            form_data["category_override"]   = cat
            if phase:          form_data["phase_override"]      = phase
            if note:           form_data["change_note"]         = note

            result = _api(
                "POST", "/files/upload",
                files={"file": (uf.name, uf.getvalue(), uf.type or "application/octet-stream")},
                data=form_data,
            )
            if result:
                ok += 1
            prog.progress((i + 1) / len(files))

        info.success(f"✅ {ok}/{len(files)} file(s) uploaded successfully!")


# ═══════════════════════════════════════════════════════════════════════════
# Browse
# ═══════════════════════════════════════════════════════════════════════════

def _browse():
    st.title("📁 Browse Files")

    # ── Filter bar ───────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: disc  = st.selectbox("Discipline",  ["All","Civil","Mechanical","Electrical","HVAC","Plumbing"])
    with c2: cat   = st.selectbox("Category",    ["All","Drawings","Reports","Approvals","Safety","Specifications","Contracts","Correspondence","FinalDraft"])
    with c3: phase = st.selectbox("Phase",       ["All","Planning","Design","Procurement","Execution","Completion"])
    with c4: ptype = st.selectbox("Project Type",["All","Residential","Commercial","Apartments","Hotels","Infrastructure","Others"])
    with c5: limit = st.number_input("Limit", min_value=10, max_value=500, value=100, step=10)

    params: dict = {"limit": limit}
    if disc  != "All": params["discipline"]   = disc
    if cat   != "All": params["category"]     = cat
    if phase != "All": params["phase"]        = phase
    if ptype != "All": params["project_type"] = ptype

    files = _api("GET", "/files", params=params) or []
    if not files:
        st.info("No files match the selected filters.")
        return

    # ── Data table ───────────────────────────────────────────────────────────
    df = pd.DataFrame(files)[[
        "id", "original_filename", "discipline", "category", "phase",
        "project_type", "file_extension", "file_size_bytes",
        "current_version", "discipline_confidence", "ocr_used",
        "classifier_backend", "created_at",
    ]].rename(columns={
        "original_filename":    "Filename",
        "discipline":           "Discipline",
        "category":             "Category",
        "phase":                "Phase",
        "project_type":         "Project Type",
        "file_extension":       "Ext",
        "file_size_bytes":      "Size (B)",
        "current_version":      "Ver",
        "discipline_confidence":"Confidence",
        "ocr_used":             "OCR",
        "classifier_backend":   "Backend",
        "created_at":           "Uploaded",
    })

    st.dataframe(df, use_container_width=True, hide_index=True, height=420)
    st.caption(f"Showing {len(files)} files")

    # ── File actions ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("File Actions")
    fid = st.number_input("File ID", min_value=1, step=1, key="browse_fid")

    ac1, ac2, ac3, ac4 = st.columns(4)

    with ac1:
        if st.button("📋 Details"):
            d = _api("GET", f"/files/{fid}")
            if d:
                with st.expander("File Details", expanded=True):
                    for k, v in d.items():
                        if k not in ("extracted_text",):
                            st.markdown(f"**{k}:** `{v}`")
                    if d.get("keywords"):
                        st.markdown(f"**Keywords:** {d['keywords']}")
                    if d.get("summary"):
                        st.info(f"**AI Summary:** {d['summary']}")

    with ac2:
        if st.button("⬇️ Download"):
            r = requests.get(f"{API}/files/{fid}/download", headers=_headers(), timeout=60)
            if r.ok:
                cd   = r.headers.get("content-disposition", "")
                name = cd.split("filename=")[-1].strip('"') if "filename=" in cd else f"file_{fid}"
                st.download_button("Save File", r.content, file_name=name, key=f"dl_{fid}")

    with ac3:
        role = st.session_state.get("role", "")
        if role in ("Admin", "ProjectManager", "Engineer") and st.button("🏷️ Re-classify"):
            with st.form(f"clf_{fid}"):
                nd = st.selectbox("Discipline", ["Civil","Mechanical","Electrical","HVAC","Plumbing","Unknown"])
                nc = st.selectbox("Category",   ["Drawings","Reports","Approvals","Safety","Specifications","Contracts","Correspondence","FinalDraft","Uncategorized"])
                np = st.selectbox("Phase",      ["Planning","Design","Procurement","Execution","Completion","Unknown"])
                nr = st.text_input("Reason")
                if st.form_submit_button("Apply"):
                    _api("PATCH", f"/files/{fid}/classify", json={
                        "discipline": nd, "category": nc, "phase": np, "reason": nr
                    })
                    st.success("Classification updated!")

    with ac4:
        if role in ("Admin", "ProjectManager") and st.button("🗑️ Soft Delete"):
            if st.session_state.get(f"confirm_del_{fid}"):
                _api("DELETE", f"/files/{fid}")
                st.success("Deleted")
                del st.session_state[f"confirm_del_{fid}"]
                st.rerun()
            else:
                st.session_state[f"confirm_del_{fid}"] = True
                st.warning("Click again to confirm deletion")


# ═══════════════════════════════════════════════════════════════════════════
# Search
# ═══════════════════════════════════════════════════════════════════════════

def _search():
    st.title("🔍 Smart Search")

    with st.form("search_form"):
        query = st.text_input("Search query", placeholder="foundation plan civil drawing…")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1: disc  = st.selectbox("Discipline",  ["","Civil","Mechanical","Electrical","HVAC","Plumbing"])
        with c2: cat   = st.selectbox("Category",    ["","Drawings","Reports","Approvals","Safety","Specifications","Contracts","Correspondence","FinalDraft"])
        with c3: phase = st.selectbox("Phase",       ["","Planning","Design","Procurement","Execution","Completion"])
        with c4: ext   = st.text_input("Extension",  placeholder=".pdf")
        with c5: limit = st.slider("Results", 5, 200, 50)
        submitted = st.form_submit_button("🔍 Search", use_container_width=True)

    if submitted:
        payload: dict = {"query": query, "limit": limit}
        if disc:  payload["discipline"]     = disc
        if cat:   payload["category"]       = cat
        if phase: payload["phase"]          = phase
        if ext:   payload["file_extension"] = ext if ext.startswith(".") else f".{ext}"

        with st.spinner("Searching…"):
            results = _api("POST", "/search", json=payload) or []

        if not results:
            st.info("No results found.")
            return

        st.success(f"**{len(results)}** result(s) found")

        for r in results:
            disc_val = r.get("discipline", "")
            badge    = _badge(disc_val, disc_val) if disc_val else ""
            with st.container(border=True):
                col_l, col_r = st.columns([4, 1])
                with col_l:
                    st.markdown(
                        f"📄 **[{r['file_id']}]** {r['filename']} "
                        f"{badge} "
                        f"— `{r.get('category','')}` · `{r.get('phase','')}` · Score: **{r['score']:.3f}**",
                        unsafe_allow_html=True,
                    )
                    if r.get("highlights"):
                        st.markdown(r["highlights"], unsafe_allow_html=True)
                    if r.get("summary"):
                        st.caption(f"📝 {r['summary'][:200]}")
                with col_r:
                    if st.button("⬇️", key=f"dl_s_{r['file_id']}", help="Download"):
                        dr = requests.get(
                            f"{API}/files/{r['file_id']}/download",
                            headers=_headers(), timeout=60,
                        )
                        if dr.ok:
                            st.download_button(
                                "Save", dr.content,
                                file_name=r["filename"],
                                key=f"save_s_{r['file_id']}",
                            )


# ═══════════════════════════════════════════════════════════════════════════
# Versions
# ═══════════════════════════════════════════════════════════════════════════

def _versions():
    st.title("🔄 Version Control")

    fid = st.number_input("File ID", min_value=1, step=1, key="ver_fid")

    if st.button("📜 Load History"):
        versions = _api("GET", f"/files/{fid}/versions") or []
        if not versions:
            st.info("No version history found.")
        else:
            df = pd.DataFrame(versions)
            st.dataframe(
                df[["version_number","file_hash","file_size_bytes","change_summary","created_at"]],
                use_container_width=True, hide_index=True,
            )

    st.divider()

    role = st.session_state.get("role", "")
    if role in ("Admin", "ProjectManager", "Engineer"):
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("↩️ Rollback")
            target_v = st.number_input("Target version", min_value=1, step=1)
            if st.button("Rollback to v" + str(int(target_v))):
                r = _api("POST", f"/files/{fid}/versions/{int(target_v)}/rollback")
                if r:
                    st.success(f"✅ Rolled back to v{target_v} (new version = v{r['current_version']})")

        with col_b:
            st.subheader("🔀 Diff Two Versions")
            dv1 = st.number_input("Version A", min_value=1, value=1, step=1)
            dv2 = st.number_input("Version B", min_value=1, value=2, step=1)
            if st.button("Compare"):
                diff = _api("GET", f"/files/{fid}/versions/{int(dv1)}/diff/{int(dv2)}")
                if diff:
                    st.markdown(f"**{diff['summary']}**")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Added Lines",   diff["added_lines"])
                    c2.metric("Removed Lines", diff["removed_lines"])
                    c3.metric("Size Delta",    f"{diff['size_delta']:+d} B")

        st.divider()
        st.subheader("⬆️ Upload New Version")
        uv_file = st.file_uploader("Select replacement file")
        uv_note = st.text_input("Change note")
        if uv_file and st.button("Upload New Version"):
            r = _api(
                "POST", f"/files/{fid}/versions",
                files={"file": (uv_file.name, uv_file.getvalue(), uv_file.type or "application/octet-stream")},
                data={"change_note": uv_note} if uv_note else {},
            )
            if r:
                st.success(f"✅ New version v{r['version_number']} uploaded!")


# ═══════════════════════════════════════════════════════════════════════════
# Analytics
# ═══════════════════════════════════════════════════════════════════════════

def _analytics():
    st.title("📊 Analytics")
    stats = _api("GET", "/stats")
    if not stats:
        return

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Project Type Distribution")
        data = stats.get("by_project_type", {})
        if data:
            df = pd.DataFrame(data.items(), columns=["Type", "Files"])
            st.bar_chart(df.set_index("Type"), height=300)

    with c2:
        st.subheader("File Extension Breakdown")
        ext_data = stats.get("by_extension", {})
        if ext_data:
            df = pd.DataFrame(ext_data.items(), columns=["Extension", "Count"])
            df = df.sort_values("Count", ascending=True)
            st.bar_chart(df.set_index("Extension"), height=300)

    st.subheader("Storage by Discipline")
    files = _api("GET", "/files", params={"limit": 500}) or []
    if files:
        df = pd.DataFrame(files)
        if "discipline" in df.columns and "file_size_bytes" in df.columns:
            grouped = df.groupby("discipline")["file_size_bytes"].sum().reset_index()
            grouped["Size (MB)"] = (grouped["file_size_bytes"] / 1048576).round(2)
            st.dataframe(
                grouped[["discipline", "Size (MB)"]].sort_values("Size (MB)", ascending=False),
                use_container_width=True, hide_index=True,
            )


# ═══════════════════════════════════════════════════════════════════════════
# Users
# ═══════════════════════════════════════════════════════════════════════════

def _users():
    st.title("👥 User Management")
    role = st.session_state.get("role", "")
    if role not in ("Admin", "ProjectManager"):
        st.warning("Access restricted.")
        return

    users = _api("GET", "/users") or []
    if users:
        df = pd.DataFrame(users)[["id","username","email","full_name","role","department","is_active","last_login","created_at"]]
        st.dataframe(df, use_container_width=True, hide_index=True, height=280)

    if role == "Admin":
        st.divider()

        tab1, tab2, tab3 = st.tabs(["➕ Create User", "🔄 Change Role", "🚫 Deactivate"])

        with tab1:
            with st.form("create_user"):
                c1, c2 = st.columns(2)
                with c1:
                    nu  = st.text_input("Username")
                    ne  = st.text_input("Email")
                    nfn = st.text_input("Full Name")
                with c2:
                    np  = st.text_input("Password", type="password")
                    nr  = st.selectbox("Role", ["Viewer","Engineer","ProjectManager","Admin"])
                    nd  = st.text_input("Department")
                if st.form_submit_button("Create User"):
                    r = _api("POST", "/users", json={
                        "username": nu, "email": ne, "full_name": nfn,
                        "password": np, "role": nr, "department": nd,
                    })
                    if r:
                        st.success(f"User '{nu}' created!")
                        st.rerun()

        with tab2:
            with st.form("change_role"):
                uid = st.number_input("User ID", min_value=1, step=1)
                nr  = st.selectbox("New Role", ["Viewer","Engineer","ProjectManager","Admin"])
                if st.form_submit_button("Update Role"):
                    _api("PATCH", f"/users/{int(uid)}/role", params={"new_role": nr})
                    st.success("Role updated!")
                    st.rerun()

        with tab3:
            with st.form("deactivate"):
                did = st.number_input("User ID to Deactivate", min_value=1, step=1)
                if st.form_submit_button("Deactivate", type="primary"):
                    _api("DELETE", f"/users/{int(did)}")
                    st.success("User deactivated!")
                    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# Admin
# ═══════════════════════════════════════════════════════════════════════════

def _admin():
    st.title("⚙️ System Administration")
    if st.session_state.get("role") != "Admin":
        st.warning("Admin access required.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(["🔧 Tools", "📋 Audit Logs", "🤖 ML Training", "🗑️ Purge"])

    with tab1:
        st.subheader("Search Index")
        if st.button("🔄 Rebuild Search Index"):
            with st.spinner("Rebuilding…"):
                r = _api("POST", "/admin/rebuild-index")
            if r:
                st.success(r.get("message", "Done!"))

        st.subheader("Health Check")
        if st.button("🏥 Check API Health"):
            r = _api("GET", "/health")
            if r:
                st.json(r)

    with tab2:
        limit = st.number_input("Log limit", min_value=10, max_value=2000, value=100)
        uid_f = st.number_input("Filter by User ID (0 = all)", min_value=0, step=1)
        logs  = _api("GET", "/admin/audit-logs", params={
            "limit": limit, **({"user_id": uid_f} if uid_f else {})
        }) or []
        if logs:
            df = pd.DataFrame(logs)
            st.dataframe(df, use_container_width=True, hide_index=True, height=400)

    with tab3:
        st.subheader("Train ML Classifier")
        st.info("Trains on all labelled file records in the database. Requires ≥ 10 records.")
        if st.button("🤖 Start Training"):
            with st.spinner("Training…"):
                r = _api("POST", "/admin/train-classifier")
            if r:
                st.success(f"Training complete! Used {r.get('records_used','?')} records.")
                if r.get("accuracy"):
                    st.json(r["accuracy"])

    with tab4:
        st.subheader("Purge Soft-Deleted Records")
        days = st.number_input("Older than N days", min_value=1, value=30)
        if st.button("🗑️ Purge Now", type="primary"):
            r = _api("POST", "/admin/purge-deleted", params={"older_than_days": days})
            if r:
                st.success(r.get("message", "Done"))


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    if not _token():
        _login_page()
        return

    page = _sidebar()

    if   "Overview"  in page: _overview()
    elif "Upload"    in page: _upload()
    elif "Browse"    in page: _browse()
    elif "Search"    in page: _search()
    elif "Versions"  in page: _versions()
    elif "Analytics" in page: _analytics()
    elif "Users"     in page: _users()
    elif "Admin"     in page: _admin()


if __name__ == "__main__":
    main()
