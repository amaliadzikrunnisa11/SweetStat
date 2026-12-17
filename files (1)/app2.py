import base64, html as _html, io, mimetypes, pathlib, zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, calinski_harabasz_score, classification_report,
                             confusion_matrix, davies_bouldin_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# ====================== EDIT DI SINI ======================
APP_NAME = "SweetStat"
APP_FULL_NAME = "Smart Workflow for Exploratory & Evaluation Tools in Statistical & Analytical Tasks"
TAGLINE = "Sweet insights from your data"
APP_DESC = (
    f"{APP_NAME} ({APP_FULL_NAME}) adalah aplikasi web analisis data berbasis "
    "Machine Learning yang interaktif dan memudahkan pengguna memodelkan data "
    "melalui supervised learning, unsupervised learning, atau keduanya secara "
    "praktis dalam tampilan yang nyaman dan menyenangkan."
)
TEAM = [
    dict(nama="Agia Syafa Bestari", nim="24031030023", peran="Anggota Kelompok", prodi="Statistika, FMIPA UNY", kontak="agiasyafa.2024@student.uny.ac.id",
         tugas=['Modul Random Forest', 'Modul KNN', 'Deployment web']),
    dict(nama="Amalia Dzikrunnisa Mahpud", nim="24031030035", peran="Anggota Kelompok", prodi="Statistika, FMIPA UNY", kontak="amaliadzikrunnisa.2024@student.uny.ac.id",
         tugas=['Arsitektur web', 'Landing page dan homescreen', 'Modul Logistic Regression', 'Deployment web']),
    dict(nama="Nur’aini Ramadhani", nim="24031030041", peran="Anggota Kelompok", prodi="Statistika, FMIPA UNY", kontak="nurainiramadhani.2024@student.uny.ac.id",
         tugas=['Tab Upload Dataset', 'Modul Decision Tree', 'Deployment web']),
    dict(nama="Nuriva Mulia Ariyanto", nim="24031030044", peran="Anggota Kelompok", prodi="Statistika, FMIPA UNY", kontak="nuriva2738fmipa.2024@student.uny.ac.id",
         tugas=['Modul GMM', 'Tab Results', 'Deployment web']),
    dict(nama="Eka Dila Pratiwi", nim="24031030049", peran="Anggota Kelompok", prodi="Statistika, FMIPA UNY", kontak="ekadila.2024@student.uny.ac.id",
         tugas=['Tab Upload Dataset', 'Modul K-Means', 'Deployment web']),
]
MAX_MB, MAX_ROWS, MAX_COLS = 5, 5000, 30
HERO_BTN = (0.0339, 0.7553, 0.1671, 0.9043)        # area klik tombol di gambar hero (x0, y0, x1, y1)
# ==========================================================

st.set_page_config(page_title=APP_NAME, page_icon="🍓", layout="wide", initial_sidebar_state="expanded")

PAGES = {":material/home: Home": "Home", ":material/cloud_upload: Upload Data": "Upload",
         ":material/psychology: Supervised Learning": "Sup", ":material/hub: Unsupervised Learning": "Uns",
         ":material/bar_chart: Results": "Results"}
LABELS = list(PAGES)
ss = st.session_state
ss.setdefault("page", LABELS[0]); ss.setdefault("df", None); ss.setdefault("entered", False); ss.setdefault("fname", "dataset.csv"); ss.setdefault("member", None); ss.setdefault("dark", False)

AD = pathlib.Path(__file__).parent / "assets"

def _find(n):
    return next(iter(list(AD.glob(n + ".*")) + list(AD.glob(n + "_*.*"))), None)

@st.cache_data
def img(n):
    """Gambar dari folder assets -> data URI. None jika file belum ada (app tetap jalan dengan tampilan cadangan)."""
    p = _find(n)
    if p is None: return None
    return f"data:{mimetypes.guess_type(p.name)[0] or 'image/png'};base64," + base64.b64encode(p.read_bytes()).decode()

def has(n): return img(n) is not None
def dim(n): return Image.open(_find(n)).size

qp = st.query_params
if "enter" in qp: ss.entered = True
if "p" in qp:
    ss.page = next((l for l in LABELS if PAGES[l] == qp["p"]), ss.page)
    del st.query_params["p"]
if "demo" in qp and ss.df is None and pathlib.Path("sample_dataset.csv").exists(): ss.df = pd.read_csv("sample_dataset.csv")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
:root{--berry:#E8476F;--berry-d:#C9254F;--matcha:#7BA05B;--matcha-d:#3E5C3A;--ink:#3A2A2E;--muted:#8A7378;--line:#F3DDE0;--canvas:#FFF8F3;--pink:#FDE8EC;--mint:#EAF3DF}
h1,h2,h3,h4,p,label,button{font-family:'Poppins',sans-serif}
#MainMenu,footer,[data-testid=stToolbarActions],[data-testid=stMainMenu],[data-testid=stAppDeployButton],[data-testid=stDecoration]{display:none!important}
[data-testid=stExpandSidebarButton] *,[data-testid=stSidebarCollapsedControl] *{color:#C9254F!important}
header[data-testid=stHeader]{background:transparent}
.block-container{padding:1.35rem 2.1rem 2.5rem;max-width:1480px}
.stApp{background:var(--canvas);color:var(--ink)}
h1,h2,h3,h4,p,label{color:var(--ink)}
[data-testid=stSidebar]{background-color:var(--matcha-d);background-image:WAVE;background-position:0 calc(100% - 145px);background-size:100% auto;background-repeat:no-repeat;min-width:218px!important;width:218px!important;border-right:1px solid #2F472C}
[data-testid=stSidebar] *{color:#FFF3EA!important}
[data-testid=stSidebar] [role=radiogroup]{gap:9px}
[data-testid=stSidebar] [role=radiogroup] label{padding:12px 15px;border-radius:12px;width:100%;margin:0;transition:background .18s ease,transform .18s ease}
[data-testid=stSidebar] [role=radiogroup] label p{font-size:15.5px!important;font-weight:550;line-height:1.35}
[data-testid=stSidebar] [role=radiogroup] label [data-testid=stIconMaterial]{font-size:22px!important;width:22px!important;height:22px!important}
[data-testid=stSidebar] [role=radiogroup] label:hover{background:#ffffff18;transform:translateX(2px)}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked){background:linear-gradient(100deg,#F0657F,#D63E5E);box-shadow:0 5px 14px #1E2E1C66}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked) *{color:#fff!important;font-weight:650}
[data-testid=stSidebar] [data-testid=stRadioOption]>div>div:first-child{display:none}
.sbteam{display:flex;gap:12px;align-items:center;margin-top:28px;font-size:15px;line-height:1.4}
[data-baseweb=tag]{background:var(--pink)!important;border-radius:9px!important}[data-baseweb=tag] span{color:#9C2A47!important}
div[class*=st-key-c_],.st-key-c_team{background:#fff;border:1px solid var(--line);border-radius:17px;box-shadow:0 5px 18px #E8476F14;padding:19px 21px}
.st-key-c_team{background:#FFF0F2!important;box-shadow:none}
.sec{display:flex;align-items:center;gap:11px;font-weight:750;font-size:19px;color:var(--ink);margin:0 0 13px}
.num{background:linear-gradient(135deg,#F0657F,#D63E5E);color:#fff;border-radius:9px;width:29px;height:29px;display:inline-flex;align-items:center;justify-content:center;font-size:14px;box-shadow:0 3px 8px #E8476F33;flex:none}
.bar{width:5px;height:23px;background:var(--matcha);border-radius:5px;display:inline-block}
.m{border-radius:14px;padding:15px 17px;display:flex;gap:13px;align-items:center;border:1px solid var(--line);min-height:82px;transition:transform .18s ease,box-shadow .18s ease}
.m:hover{transform:translateY(-2px);box-shadow:0 7px 17px #E8476F1A}
.m .v{font-size:25px;font-weight:800;color:var(--ink);line-height:1.12}.m .l{color:var(--muted);font-size:13px;font-weight:600;margin-top:4px}
.mod{display:flex;gap:14px;align-items:flex-start}.tm{display:flex;align-items:center;gap:10px;min-width:0}.tm b{display:block;font-size:14px;line-height:1.35}.tm span{font-size:12px;color:var(--muted);display:block;margin-top:3px}
.tm img{width:48px;height:48px;border-radius:50%;object-fit:cover;object-position:50% 35%;border:2px solid #fff;box-shadow:0 2px 8px #3A2A2E20}
.av{width:48px;height:48px;border-radius:50%;background:linear-gradient(135deg,#F0657F,#7BA05B);color:#fff!important;display:flex;align-items:center;justify-content:center;font-weight:700;flex:none}
.abt{text-align:center;padding:8px 4px}.abt img{width:82px;height:82px;border-radius:50%;margin-bottom:9px;object-fit:cover;border:3px solid #fff;box-shadow:0 3px 12px #3A2A2E20}
.abt .av{width:82px;height:82px;margin:0 auto 9px;font-size:26px}
.pill{display:inline-block;padding:5px 12px;border-radius:999px;font-size:12px;margin-top:7px;color:#5A3A42}
.note{background:var(--mint);border:1px solid #D5E6C3;border-radius:12px;padding:13px 15px;color:var(--matcha-d);font-size:14px;margin:8px 0}
.hd{display:flex;gap:16px;align-items:center;background:linear-gradient(100deg,#FDE0E6,#EAF3DF);border-radius:18px;padding:22px 28px;margin-bottom:14px}
.hi{font-size:38px}.ht{font-size:26px;font-weight:800;color:var(--ink)}.hs{color:var(--muted);font-size:14px}
.flow{display:flex;gap:12px;flex-wrap:wrap}
.step{flex:1;min-width:150px;background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px;display:flex;flex-direction:column;gap:7px}
.step span{font-size:12px;color:var(--muted)}
.info,.info td,.info tr{border:0!important;background:transparent!important}.info td{padding:6px 9px 6px 0;font-size:14px;vertical-align:top}
[data-testid=stFileUploaderDropzone]{border:1.5px dashed #E8A0B0!important;background:#FFFBFA!important}
[data-testid=stFileUploaderDropzone]:hover{border-color:var(--berry)!important;background:#FFF3F5!important}
label[data-testid=stWidgetLabel] p{font-weight:650;color:#5A3A42;font-size:13px}
.stMain [role=radiogroup] label{background:#FFF1F3;border-radius:10px;padding:8px 13px;border:1px solid var(--line)}
.stMain [role=radiogroup] label:has(input:checked){background:#FDE0E6;border-color:var(--berry)}.stMain [role=radiogroup] label>div:first-child{display:none}
.stTabs [data-baseweb=tab-list]{gap:8px;border:0!important;box-shadow:none!important;padding:3px 0 10px}
.stTabs [data-baseweb=tab-highlight],.stTabs [data-baseweb=tab-border]{display:none!important}
.stTabs [role=tab]{background:#F8E9EC!important;border:1px solid var(--line);border-radius:10px;padding:9px 17px;height:auto}
.stTabs [role=tab][aria-selected=true]{background:var(--berry)!important;border-color:var(--berry)!important}.stTabs [aria-selected=true] p{color:#fff!important;font-weight:650}
div.stButton>button[kind=primary],div.stDownloadButton>button{background:linear-gradient(100deg,#F0657F,#D63E5E);border:0;border-radius:10px;color:#fff;font-weight:650;padding:10px 19px;min-height:42px;box-shadow:0 3px 9px #E8476F2B;transition:transform .18s ease,box-shadow .18s ease}
div.stButton>button[kind=primary]:hover,div.stDownloadButton>button:hover{background:linear-gradient(100deg,#F57A92,#DF4A68);transform:translateY(-1px);box-shadow:0 6px 14px #E8476F40}
div.stDownloadButton>button:disabled{background:#E9D9DC;box-shadow:none}
div.stDownloadButton>button p{color:#fff!important}
[data-testid=stDataFrame],.stPlotlyChart{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff}
[data-testid=stDataFrame]{padding:4px}hr{border-color:var(--line)!important}.stAlert{border-radius:12px}
@media(max-width:900px){.block-container{padding:1rem 1rem 2rem}div[class*=st-key-c_]{padding:15px}}
.stApp{color-scheme:light}
.lt{font-size:44px;font-weight:800;background:linear-gradient(90deg,#E8476F,#5E8C3F);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;line-height:1.25}
.st-key-hero_fb{background:linear-gradient(110deg,#FFD3DD 0%,#FFEDE3 50%,#D5E8BE 100%);border-radius:20px;padding:34px 40px;box-shadow:0 6px 22px #E8476F1A}
.hk{font-size:40px}.ht2{font-size:44px;font-weight:800;color:var(--ink);line-height:1.2}.hs2{font-size:18px;color:var(--berry-d);font-weight:600;margin:2px 0 8px}.hp{max-width:none;width:100%;color:#5A4348;font-size:13.5px;line-height:1.55;margin-bottom:14px}
[data-testid=stCaptionContainer],[data-testid=stCaptionContainer] p{color:var(--muted)!important}
[data-baseweb=popover] ul,[data-baseweb=popover] [role=listbox],[data-baseweb=menu]{background:#fff!important}
[data-baseweb=popover] li,[data-baseweb=popover] [role=option]{background:#fff!important;color:var(--ink)!important}
[data-baseweb=popover] li:hover,[data-baseweb=popover] [role=option]:hover,[data-baseweb=popover] [aria-selected=true]{background:var(--pink)!important}
.stNumberInput button{background:#FFF1F3!important;color:var(--ink)!important;border-color:#EBCFD4!important}
.stNumberInput button svg{fill:var(--ink)!important}
div.stButton>button[kind=primary],div.stButton>button[data-testid=stBaseButton-primary]{background:linear-gradient(100deg,#F0657F,#D63E5E)!important;border:0!important;color:#fff!important;border-radius:10px}
div.stButton>button[kind=primary] p,div.stButton>button[data-testid=stBaseButton-primary] p{color:#fff!important}
div.stButton>button[kind=primary]:focus,div.stButton>button[kind=primary]:active{color:#fff!important;background:linear-gradient(100deg,#DF4A68,#C9254F)!important}
div.stButton>button[kind=secondary],[data-testid=stFileUploaderDropzone] button{background:#fff!important;color:var(--ink)!important;border:1px solid #E8A0B0!important;border-radius:10px}
div.stButton>button[kind=secondary] p,[data-testid=stFileUploaderDropzone] button p,[data-testid=stFileUploaderDropzone] small,[data-testid=stFileUploaderDropzone] span{color:var(--ink)!important}
div.stButton>button[kind=secondary]:hover,div.stButton>button[kind=secondary]:focus,div.stButton>button[kind=secondary]:active,[data-testid=stFileUploaderDropzone] button:hover,[data-testid=stFileUploaderDropzone] button:focus{background:var(--pink)!important;color:var(--ink)!important;border-color:var(--berry)!important}
div.stDownloadButton>button,div.stDownloadButton>button:focus,div.stDownloadButton>button:active{color:#fff!important}
div.stDownloadButton>button:disabled,div.stDownloadButton>button:disabled p{background:#E9D9DC!important;color:#8A7378!important}
.stTabs [role=tab] p{color:var(--ink)}
.stMain [role=radiogroup] label p,.stMain [data-testid=stCheckbox] p{color:var(--ink)!important}
.stAlert p,.stAlert li{color:var(--ink)!important}
[data-testid=stDataFrame]{color-scheme:light}
/* kolom input seragam: pink muda, sama dengan tombol +/- */
:is([data-testid=stSelectbox],[data-testid=stMultiSelect],[data-testid=stNumberInput]) :is(div,input):not([data-testid=stWidgetLabel]):not([data-testid=stWidgetLabel] *){background-color:#FFF1F3!important;border-color:#EBCFD4!important;color:#3A2A2E!important}
:is([data-testid=stSelectbox],[data-testid=stMultiSelect],[data-testid=stNumberInput]) input{-webkit-text-fill-color:#3A2A2E!important}
:is([data-testid=stSelectbox],[data-testid=stMultiSelect],[data-testid=stNumberInput]) svg{fill:#3A2A2E!important}
:is([data-testid=stSelectbox],[data-testid=stMultiSelect],[data-testid=stNumberInput]) div:focus-within{border-color:#E8476F!important}
[data-testid=stNumberInput] button{background:#FFF1F3!important;color:#3A2A2E!important}
[data-testid=stFileUploaderDropzone]{background:#FFFBFA!important;border-radius:10px!important}
[role=listbox],div:has(>[role=listbox]),div:has(>div>[role=listbox]){background:#fff!important}
[role=option],[role=option] *{background:#fff!important;color:#3A2A2E!important}
[role=option]:hover,[role=option]:hover *,[role=option][aria-selected=true],[role=option][aria-selected=true] *{background:#FDE8EC!important}
[data-testid=stSpinner] *{color:#3A2A2E!important}
/* tabel putih bersih */
.tw{border:1px solid var(--line);border-radius:12px;overflow:auto;background:#fff}
.tw table{border-collapse:collapse;width:100%;font-size:13px;background:#fff}
.tw th{position:sticky;top:0;background:#FDE8EC;color:#3A2A2E;text-align:left;padding:9px 12px;font-weight:650;border-bottom:1px solid var(--line);white-space:nowrap}
.tw td{padding:8px 12px;border-bottom:1px solid #F8EDEF;color:#3A2A2E;background:#fff;white-space:nowrap}
.tw tr:nth-child(even) td{background:#FFFAFA}
/* kartu anggota (klik untuk popup profil) */
.tcard{height:84px;display:flex;align-items:center;gap:14px;padding:0 16px;background:#fff;border:1.5px solid #F0C9D0;border-radius:18px;box-shadow:0 4px 14px #E8476F14;transition:border-color .18s,box-shadow .18s}
[data-testid=stColumn]:hover .tcard{border-color:var(--berry);box-shadow:0 7px 18px #E8476F2E}
.tcard img,.tcard .av{width:56px;height:56px;border-radius:50%;flex:none;object-fit:cover}
.tt{display:flex;flex-direction:column;min-width:0}.tt b{font-size:14px;line-height:1.3;color:var(--ink)}.tt span{font-size:12px;color:var(--muted)}
/* tab pilihan (tanpa garis) */
div[class*=st-key-tab_] [role=radiogroup]{gap:8px!important}
div[class*=st-key-tab_] [role=radiogroup] label{background:#F8E9EC!important;border:1px solid #F3DDE0!important;border-radius:10px!important;padding:9px 18px!important}
div[class*=st-key-tab_] [role=radiogroup] label:has(input:checked){background:#E8476F!important;border-color:#E8476F!important}
div[class*=st-key-tab_] [role=radiogroup] label:has(input:checked) *{color:#fff!important;font-weight:650}
/* alur kerja */
.st-key-st_up button,.st-key-st_sup button,.st-key-st_uns button,.st-key-st_res button,.st-key-st_up button p,.st-key-st_sup button p,.st-key-st_uns button p,.st-key-st_res button p{font-size:13px!important;white-space:nowrap}
.st-key-st_up button,.st-key-st_sup button,.st-key-st_uns button,.st-key-st_res button{min-height:38px;padding:6px 10px}
/* kartu anggota */
.tcard{user-select:none;padding:0 12px;gap:11px}
.tcard img,.tcard .av{width:48px;height:48px}
.st-key-tm1,.st-key-tm2,.st-key-tm3,.st-key-tm4,.st-key-tm5{position:relative}
.st-key-tmb1,.st-key-tmb2,.st-key-tmb3,.st-key-tmb4,.st-key-tmb5{position:absolute!important;inset:0;margin:0!important;z-index:3;width:100%!important;height:100%!important}
.st-key-tmb1 div,.st-key-tmb1 button,.st-key-tmb2 div,.st-key-tmb2 button,.st-key-tmb3 div,.st-key-tmb3 button,.st-key-tmb4 div,.st-key-tmb4 button,.st-key-tmb5 div,.st-key-tmb5 button{height:100%;width:100%;opacity:0;min-height:0;cursor:pointer}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:14px;padding-top:14px;border-top:1px dashed #EBCFD4}
.kv div{background:#FFF8F6;border:1px solid var(--line);border-radius:10px;padding:9px 13px;min-width:0}
.kv span{display:block;font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.4px;margin-bottom:2px}
.kv b{font-size:14px;color:var(--ink);overflow-wrap:anywhere}
div[class*=st-key-c_],.st-key-c_team{padding:22px 22px 34px!important}
div[class*=st-key-c_] [data-testid=stHorizontalBlock]{margin-bottom:0!important}
.tt b{font-size:13px;line-height:1.25}
.m{background:linear-gradient(100deg,#F0657F,#D63E5E)!important;border:0!important;border-radius:16px;padding:14px 22px 18px!important;gap:16px!important;min-height:0!important;box-shadow:0 6px 16px #E8476F33}
.m img{width:50px;height:50px;flex:none}
.m .tx{display:flex;flex-direction:column;justify-content:space-between;height:50px;min-width:0}
.m .l{font-size:15px;font-weight:600;color:#fff!important;line-height:18px;margin:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.m .v{font-size:28px;font-weight:800;color:#fff!important;line-height:30px}
.fbn{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 18px;display:flex;justify-content:space-between;margin:8px 0 14px}
.tl{margin:0 0 16px 18px!important;padding:0;font-size:14px;line-height:1.7}
.hi{width:60px;height:60px;border-radius:16px;background:linear-gradient(100deg,#F0657F,#D63E5E);display:flex;align-items:center;justify-content:center;box-shadow:0 5px 14px #E8476F33;flex:none;font-size:0}
.hi img{width:34px;height:34px}
[data-testid=stDialog] [role=dialog],[role=dialog]{background:linear-gradient(160deg,#F0657F,#C9254F)!important}
[data-testid=stDialog] button[aria-label="Close"],div[role=dialog] button[aria-label="Close"]{display:none!important}
[role=dialog] *{color:#fff!important}
[role=dialog] .info td:first-child{opacity:1}
[role=dialog] .info tr.tugas-row td{border-top:1px solid rgba(255,255,255,0.45)!important;padding-top:12px!important}
[role=dialog] .pill{background:#ffffff33!important}
[role=dialog] img,[role=dialog] .av{border:3px solid #fff}
[role=dialog] div.stButton>button,[role=dialog] div.stButton>button[kind=primary],[role=dialog] button[data-testid=stBaseButton-primary]{background:#fff!important;border:0!important;box-shadow:none!important}
[role=dialog] div.stButton>button p,[role=dialog] div.stButton>button *{color:#B01E48!important;font-weight:650}
[data-testid=stCaptionContainer]{padding:12px 0 14px!important}
[data-testid=stFileUploaderDropzoneInstructions] *{font-size:0!important}
[data-testid=stFileUploaderDropzoneInstructions]::after{content:"Seret dan lepas file CSV di sini · Maks. 5 MB per file";font-size:14px;color:#3A2A2E}
/* =========================================================
   POLISHING LEVEL UP (100% PALET WARNA ASLI TETAP UTUH)
   ========================================================= */

/* 1. Keyframes Animasi Masuk Halus (Fade In Up & Float) */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes gentleFloat {
    0%, 100% { transform: translateY(0px); }
    50%      { transform: translateY(-6px); }
}

/* Terapkan animasi pada Landing, Banner, Header, dan Card */
.lt, .hk {
    animation: fadeInUp 0.6s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.hk {
    display: inline-block;
    animation: fadeInUp 0.6s ease both, gentleFloat 3.2s ease-in-out infinite 0.6s;
}
.st-key-hero_fb, .hd {
    animation: fadeInUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
    box-shadow: 0 10px 28px -8px rgba(232, 71, 111, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.8);
    position: relative;
    overflow: hidden;
}
div[class*=st-key-c_], .st-key-c_team {
    animation: fadeInUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
    box-shadow: 0 8px 24px -6px rgba(232, 71, 111, 0.09) !important;
    transition: transform 0.25s cubic-bezier(0.4, 0, 0.2, 1), box-shadow 0.25s ease, border-color 0.25s ease !important;
}

/* 2. Efek Hover Terangkat (Lift) pada Kartu Alur Kerja & Kartu Tim */
div[class*=st-key-c_step]:hover {
    transform: translateY(-6px) !important;
    box-shadow: 0 16px 32px -8px rgba(232, 71, 111, 0.20) !important;
    border-color: var(--berry) !important;
}
.tcard {
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease !important;
}
[data-testid=stColumn]:hover .tcard {
    transform: translateY(-4px) !important;
}

/* 3. Sembunyikan Titik Bulat Radio di dalam Tab Pilihan (Sub-Halaman) */
div[class*=st-key-tab_] [role=radiogroup] label > div:first-child {
    display: none !important;
}
div[class*=st-key-tab_] [role=radiogroup] label {
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 6px rgba(232, 71, 111, 0.06);
}
div[class*=st-key-tab_] [role=radiogroup] label:hover {
    transform: translateY(-1px);
    border-color: var(--berry) !important;
}

/* 4. Perbaiki Ukuran Font Tombol Langkah Kerja agar Tidak Mepet */
.st-key-st_up button p, .st-key-st_sup button p,
.st-key-st_uns button p, .st-key-st_res button p {
    font-size: 12px !important;
    letter-spacing: -0.2px;
}

/* 5. Beri Kilau & Kedalaman pada Kartu Metrik (.m) */
.m {
    position: relative;
    overflow: hidden;
    transition: transform 0.22s ease, box-shadow 0.22s ease !important;
}
.m::after {
    content: "";
    position: absolute;
    top: -40%;
    right: -15%;
    width: 110px;
    height: 110px;
    background: radial-gradient(circle, rgba(255,255,255,0.22) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}
.m:hover {
    transform: translateY(-4px) scale(1.01) !important;
    box-shadow: 0 12px 24px -4px rgba(232, 71, 111, 0.38) !important;
}

/* 6. Perhalus Scrollbar & Tampilan Tabel */
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: var(--canvas); }
::-webkit-scrollbar-thumb { background: #E4BCC4; border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: var(--berry); }
/* =====================================================================
   MINECRAFT VOXEL UI EDITION (PALET WARNA SWEETSTAT 100% UTUH!)
   ===================================================================== */
@import url('https://fonts.googleapis.com/css2?family=Silkscreen:wght@400;700&display=swap');

/* 1. Background Grid Kotak-Kotak Halus ala Tekstur Blok */
.stApp {
    background-color: var(--canvas) !important;
    background-image: 
        linear-gradient(to right, rgba(232, 71, 111, 0.045) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(123, 160, 91, 0.055) 1px, transparent 1px) !important;
    background-size: 28px 28px !important;
}

/* 2. Tipografi Pixel Bergaya Game untuk Judul, Angka Metrik & Badge */
.lt, .ht, .ht2, .sec, .m .v, .num {
    font-family: 'Silkscreen', cursive !important;
    letter-spacing: -0.5px !important;
}
.ht, .ht2 { font-size: 24px !important; line-height: 1.3 !important; }
.lt { font-size: 34px !important; }
.sec { font-size: 16px !important; }
.m .v { font-size: 22px !important; }

/* 3. Ubah Semua Kartu & Container Jadi Blok 3D Voxel (Sudut Tajam + Bevel) */
div[class*="st-key-c_"], .st-key-c_team, .st-key-hero_fb, .hd, .fbn, .note, .kv div {
    border-radius: 2px !important;
    border: 2.5px solid #3A2A2E !important;
    box-shadow: 
        inset 3px 3px 0px rgba(255, 255, 255, 0.85),
        inset -3px -3px 0px rgba(58, 42, 46, 0.12),
        5px 5px 0px rgba(58, 42, 46, 0.22) !important;
    transition: transform 0.15s steps(2), box-shadow 0.15s steps(2) !important;
}

div[class*="st-key-c_step"]:hover {
    transform: translate(-3px, -3px) !important;
    box-shadow: 
        inset 3px 3px 0px rgba(255, 255, 255, 0.9),
        8px 8px 0px var(--berry) !important;
}

/* 4. Sidebar: menu bergaya blok 3D (sama seperti tombol Tutup) */
[data-testid="stSidebar"] {
    border-right: 3px solid #243622 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    border: none !important;
    box-shadow: none !important;
    border-radius: 2px !important;
    transition: transform 0.08s ease, box-shadow 0.08s ease !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    border-radius: 2px !important;
    border: 2.5px solid #3A2A2E !important;
    box-shadow:
        inset 3px 3px 0px rgba(255, 255, 255, 0.42),
        inset -3px -3px 0px rgba(130, 15, 45, 0.42),
        4px 4px 0px #3A2A2E !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked):active {
    transform: translate(3px, 3px) !important;
    box-shadow: 1px 1px 0px #3A2A2E !important;
}
.sbteam {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    padding-left: 0 !important;
}
/* 5. Tombol Bergaya Minecraft Button (Efek Tekan Fisik saat Diklik!) */
div.stButton > button[kind="primary"],
div.stButton > button[data-testid="stBaseButton-primary"],
div.stDownloadButton > button {
    border-radius: 2px !important;
    border: 2.5px solid #3A2A2E !important;
    font-family: 'Silkscreen', cursive !important;
    font-size: 12px !important;
    box-shadow: 
        inset 3px 3px 0px rgba(255, 255, 255, 0.42),
        inset -3px -3px 0px rgba(130, 15, 45, 0.42),
        4px 4px 0px #3A2A2E !important;
    transition: transform 0.08s ease, box-shadow 0.08s ease !important;
}
div.stButton > button[kind="primary"]:hover,
div.stDownloadButton > button:hover {
    transform: translate(-2px, -2px) !important;
    box-shadow: 
        inset 3px 3px 0px rgba(255, 255, 255, 0.55),
        inset -3px -3px 0px rgba(130, 15, 45, 0.45),
        6px 6px 0px #3A2A2E !important;
}
div.stButton > button[kind="primary"]:active,
div.stDownloadButton > button:active {
    transform: translate(3px, 3px) !important;
    box-shadow: 1px 1px 0px #3A2A2E !important;
}

/* 6. Kartu Metrik (.m), Badge Nomor (.num) & Kartu Anggota (.tcard) ala Voxel */
.m {
    border-radius: 2px !important;
    border: 2.5px solid #3A2A2E !important;
    box-shadow: 
        inset 3px 3px 0px rgba(255, 255, 255, 0.35),
        inset -3px -3px 0px rgba(130, 15, 45, 0.35),
        4px 4px 0px #3A2A2E !important;
}
.num {
    border-radius: 2px !important;
    border: 2px solid #3A2A2E !important;
    box-shadow: inset 2px 2px 0px rgba(255,255,255,0.4), 2px 2px 0px #3A2A2E !important;
}
.tcard {
    border-radius: 2px !important;
    border: 2.5px solid #3A2A2E !important;
    box-shadow: inset 2px 2px 0px #fff, 4px 4px 0px rgba(232, 71, 111, 0.35) !important;
}
[data-testid="stColumn"]:hover .tcard {
    transform: translate(-3px, -3px) !important;
    box-shadow: 6px 6px 0px var(--berry) !important;
}
.tcard img, .tcard .av {
    border-radius: 4px !important; /* Avatar kotak ala kepala karakter Minecraft */
    border: 2px solid #3A2A2E !important;
}

/* 7. Input, Tab & Tabel Ikut Bergaya Kotak Tegas */
div[class*="st-key-tab_"] [role="radiogroup"] label,
[data-testid="stFileUploaderDropzone"],
[data-testid="stDataFrame"], .stPlotlyChart,
:is([data-testid="stSelectbox"],[data-testid="stMultiSelect"],[data-testid="stNumberInput"]) :is(div,input):not([data-testid="stWidgetLabel"]):not([data-testid="stWidgetLabel"] *) {
    border-radius: 2px !important;
}
div[class*="st-key-tab_"] [role="radiogroup"] label {
    border: 2px solid #3A2A2E !important;
    box-shadow: 3px 3px 0px rgba(58, 42, 46, 0.18) !important;
}
div[class*="st-key-tab_"] [role="radiogroup"] label > div:first-child {
    display: none !important;
}
</style>""".replace("WAVE", f"url({img('wave')})" if has("wave") else "none"), unsafe_allow_html=True)

try: _dark = st.context.theme.type == "dark"
except Exception: _dark = False
st.markdown("<style>[data-testid=stDataFrame],[data-testid=stDataFrame]>div,[data-testid=stDataFrame] [class*=gdg]{background:#FFF7F9!important}[data-testid=stDataFrame] canvas{mix-blend-mode:multiply" + (";filter:invert(1) hue-rotate(180deg) brightness(1.2)" if _dark else "") + "}</style>", unsafe_allow_html=True)
if ss.get("dark"):
    st.markdown("""<style>
    :root {
        --ink: #FFF5F7 !important;
        --muted: #CBB6BC !important;
        --line: #3D2E33 !important;
        --canvas: #181214 !important;
        --pink: #3A2229 !important;
        --mint: #233221 !important;
    }
    .stApp { background-color: #181214 !important; color: #FFF5F7 !important; color-scheme: dark !important; }
    h1, h2, h3, h4, p, label, .ht, .ht2, .sec, .tt b, .kv b { color: #FFF5F7 !important; }
    
    /* Kartu & Container menjadi Dark Berry Charcoal */
    div[class*=st-key-c_], .tcard, .fbn, .kv div {
        background: #241B1E !important;
        border-color: #3D2E33 !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35) !important;
    }
    .st-key-c_team { background: #21181B !important; }
    .st-key-hero_fb, .hd {
        background: linear-gradient(115deg, #3D2028 0%, #2B2224 50%, #223320 100%) !important;
        border-color: #3D2E33 !important;
    }
    .hp, .hs, .hs2 { color: #E2CFD4 !important; }
    .note { background: #1F2E1D !important; border-color: #354F32 !important; color: #CBE6C5 !important; }
    
    /* Input, Dropdown & Tab di Dark Mode */
    :is([data-testid=stSelectbox],[data-testid=stMultiSelect],[data-testid=stNumberInput]) :is(div,input):not([data-testid=stWidgetLabel]):not([data-testid=stWidgetLabel] *) {
        background-color: #2E2226 !important; border-color: #4A373D !important; color: #FFF5F7 !important;
    }
    :is([data-testid=stSelectbox],[data-testid=stMultiSelect],[data-testid=stNumberInput]) input { -webkit-text-fill-color: #FFF5F7 !important; }
    :is([data-testid=stSelectbox],[data-testid=stMultiSelect],[data-testid=stNumberInput]) svg { fill: #FFF5F7 !important; }
    div[class*=st-key-tab_] [role=radiogroup] label, .stMain [role=radiogroup] label {
        background: #2B2023 !important; border-color: #423136 !important;
    }
    div[class*=st-key-tab_] [role=radiogroup] label:has(input:checked) {
        background: var(--berry) !important; border-color: var(--berry) !important;
    }
    [data-testid=stFileUploaderDropzone] { background: #22191C !important; border-color: #593A43 !important; }
    [data-testid=stFileUploaderDropzoneInstructions]::after { color: #FFF5F7 !important; }
    [data-testid=stDataFrame], .stPlotlyChart { background: #241B1E !important; border-color: #3D2E33 !important; }
    </style>""", unsafe_allow_html=True)
# ---------------------------------------------------------------- helper UI
_n = [0]
def box(key=None):
    _n[0] += 1
    return st.container(key=key or f"c_{_n[0]}")

def go(label): ss.page = label
def enter(): ss.entered = True

def hot(name, key, cb, args, rect=(0, 0, 1, 1), rad=14, fb=("", "", "", "Buka")):
    """Gambar desain + area klik transparan di atasnya. Jika gambar belum ada -> kartu cadangan dengan tombol biasa."""
    if not has(name):
        with box():
            st.markdown(f"<div style='font-size:30px'>{fb[0]}</div><div class='sec' style='margin:6px 0'>{fb[1]}</div><p style='color:var(--muted);font-size:14px;min-height:62px'>{fb[2]}</p>", unsafe_allow_html=True)
            st.button(fb[3], key=key, on_click=cb, args=args, type="primary", width="stretch")
        return
    w, h = dim(name); x0, y0, x1, y1 = rect; H = h / w * 100
    st.markdown(f"<img src='{img(name)}' style='width:100%;display:block;border-radius:{rad}px'><style>.st-key-{key}{{margin-top:calc(-{(1-y0)*H:.3f}% - 1rem);margin-left:{x0*100:.3f}%;width:{(x1-x0)*100:.3f}%;aspect-ratio:{(x1-x0)*w:.1f}/{(y1-y0)*h:.1f};position:relative;z-index:3}}.st-key-{key} div,.st-key-{key} button{{height:100%;width:100%;opacity:0;min-height:0;cursor:pointer}}</style>", unsafe_allow_html=True)
    st.button("go", key=key, on_click=cb, args=args)

_SVG = {
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
    "columns": '<path d="M12 3h7a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-7m0-18H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h7m0-18v18"/>',
    "alert": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
    "copy": '<rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "repeat": '<polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/>',
    "award": '<circle cx="12" cy="8" r="7"/><polyline points="8.21 13.89 7 23 12 20 17 23 15.79 13.88"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "up": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
    "down": '<polyline points="23 18 13.5 8.5 8.5 13.5 1 6"/><polyline points="17 18 23 18 23 12"/>',
    "bars": '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
    "upload": '<polyline points="16 16 12 12 8 16"/><line x1="12" y1="12" x2="12" y2="21"/><path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2" ry="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>',
    "share": '<circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/>',
}
_LBL = {
    "Jumlah Observasi": "database", "Jumlah Variabel": "columns", "Missing": "alert", "Duplikat": "copy",
    "Accuracy": "target", "Precision": "check", "Recall": "repeat", "F1": "award",
    "R²": "target", "RMSE": "activity", "MAE": "activity", "MSE": "activity",
    "Silhouette": "up", "Davies": "down", "Calinski": "bars",
}
BG = ["#FDE8EC", "#EAF3DF", "#FFF1D6", "#F6E7F3"]

@st.cache_data
def svg_uri(name):
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">' + _SVG[name] + "</svg>"
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()

HEADS = {
    "up": ("h_up", "upload", "Upload Data", f"Unggah dataset CSV (maks. {MAX_MB} MB, {MAX_ROWS:,} baris, {MAX_COLS} variabel)."),
    "sup": ("h_sup", "cpu", "Supervised Learning", "Prediksi dengan klasifikasi atau regresi."),
    "uns": ("h_uns", "share", "Unsupervised Learning", "Temukan kelompok data dengan clustering."),
    "res": ("h_res", "bars", "Results", "Lihat, evaluasi, dan unduh hasil analisis."),
}

def head(k):
    n, ic, t, s = HEADS[k]
    if has(n): st.markdown(f"<img src='{img(n)}' style='width:100%;display:block;border-radius:18px;margin-bottom:14px'>", unsafe_allow_html=True)
    else: st.markdown(f"<div class='hd'><div class='hi'><img src='{svg_uri(ic)}'></div><div><div class='ht'>{t}</div><div class='hs'>{s}</div></div></div>", unsafe_allow_html=True)

def dsline(t):
    st.markdown(f"<div class='sec'><span class='bar'></span>{t}<span class='pill' style='background:var(--mint);margin:0 0 0 auto'>📄 {ss.fname}</span></div>", unsafe_allow_html=True)

def sec(n, t): st.markdown(f"<div class='sec'><span class='num'>{n}</span>{t}</div>", unsafe_allow_html=True)
def title(t, bar=False): st.markdown(f"<div class='sec'>{'<span class=bar></span>' if bar else ''}{t}</div>", unsafe_allow_html=True)

def metric(icon, label, val, bg=None):
    n = next((v for k, v in _LBL.items() if k in str(label)), "bars")
    st.markdown(f"<div class='m'><img src='{svg_uri(n)}'><div class='tx'><div class='l'>{_html.escape(str(label))}</div><div class='v'>{_html.escape(str(val))}</div></div></div>", unsafe_allow_html=True)

def msg(kind, text):
    bg, bd = {"info": ("#EAF3DF", "#D5E6C3"), "warn": ("#FFF4DC", "#F3DFA8"), "err": ("#FDE0E6", "#F3B8C4")}[kind]
    st.markdown(f"<div style='background:{bg};border:1px solid {bd};border-radius:12px;padding:12px 16px;color:#3A2A2E;font-size:14px;margin:6px 0'>{_html.escape(str(text))}</div>", unsafe_allow_html=True)

def table(df, height=None, hide_index=False, width=None, maxrows=None):
    st.dataframe(df, hide_index=hide_index, width="stretch", **({"height": height} if height else {}))

def _pic(k, size):
    if has(f"av{k}"): return f"<img src='{img(f'av{k}')}' style='width:{size}px;height:{size}px;border-radius:50%;object-fit:cover'>"
    return f"<div class='av' style='width:{size}px;height:{size}px;font-size:{size//3}px;margin:0 auto'>{_html.escape(TEAM[k-1]['nama'][:1].upper())}</div>"

def open_member(i): ss.member = i

@st.dialog("Profil Mahasiswa")
def member_dialog(i):
    m = TEAM[i]; e = lambda k: _html.escape(str(m[k]))
    rows = [("NIM", "nim"), ("Program Studi", "prodi"), ("Kontak", "kontak")]
    tasks = "".join(f"<li>{_html.escape(t)}</li>" for t in m["tugas"])
    st.markdown(
        f"<div style='text-align:center;margin-bottom:10px'>{_pic(i + 1, 96)}"
        f"<div style='font-size:21px;font-weight:800;margin-top:10px'>{e('nama')}</div>"
        f"<span class='pill' style='background:var(--pink)'>{e('peran')}</span></div>"
        "<table class='info' style='width:100%'>"
        + "".join(f"<tr><td style='color:var(--muted);width:130px'>{a}</td><td><b>{e(k)}</b></td></tr>" for a, k in rows)
        + f"<tr class='tugas-row'><td style='color:var(--muted);width:130px'>Tugas</td><td><ul class='tl'>{tasks}</ul></td></tr></table>",
        unsafe_allow_html=True,
    )
    if st.button("Tutup", type="primary", width="stretch"): st.rerun()

def team_cards():
    for i, (c, m) in enumerate(zip(st.columns(len(TEAM)), TEAM), 1):
        with c, st.container(key=f"tm{i}"):
            pic = f"<img src='{img(f'av{i}')}'>" if has(f"av{i}") else f"<div class='av'>{_html.escape(m['nama'][:1].upper())}</div>"
            st.markdown(f"<div class='tcard'>{pic}<div class='tt'><b>{_html.escape(m['nama'])}</b><span>{_html.escape(m['nim'])}</span></div></div>", unsafe_allow_html=True)
            st.button("profil", key=f"tmb{i}", on_click=open_member, args=(i - 1,))

def need_data(head_key=None):
    if head_key:
        head(head_key)
    if ss.df is None:
        msg("info", "Belum ada analisis yang dijalankan karena dataset belum diunggah.")
        st.button("Upload Data", type="primary", on_click=go, args=(LABELS[1],)); st.stop()
    return ss.df

def csv_bytes(df): return df.to_csv(index=False).encode("utf-8")

CL = ["#E8476F", "#6B9B4A", "#F4A261", "#9B5DE5", "#2A9D8F", "#C9254F", "#A7C957", "#8D6E63"]
def sty(fig, h=340):
    ink, deep = "#4A2430", "#8E1F3D"
    fig.update_layout(template="plotly_white", margin=dict(t=20, b=20, l=10, r=10), height=h, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                      font=dict(color=ink, size=13), legend=dict(orientation="h", y=-0.22, font=dict(color=ink, size=13), title_font=dict(color=deep, size=13)),
                      coloraxis_colorbar=dict(tickfont=dict(color=ink, size=12), title_font=dict(color=deep)))
    ax = dict(gridcolor="#F3E2E6", linecolor="#D9A9B4", tickfont=dict(color=ink, size=13), title_font=dict(color=deep, size=14))
    return fig.update_xaxes(**ax).update_yaxes(**ax)

def plot(fig, **kw):
    st.plotly_chart(fig, theme=None, **kw)

# ---------------------------------------------------------------- upload & profil data
SEPS = {"Otomatis": None, "Koma (,)": ",", "Titik koma (;)": ";", "Tab": "\t", "Titik dua (:)": ":", "Pipa (|)": "|", "Titik (.)": "."}

def load_csv(f, sep):
    if not f.name.lower().endswith(".csv"): raise ValueError("File gagal diunggah karena tidak dalam bentuk CSV.")
    if f.size > MAX_MB * 1024 * 1024: raise ValueError(f"File gagal diunggah karena melebihi batas {MAX_MB} MB.")
    raw = f.getvalue()
    if not raw.strip(): raise ValueError("File gagal diunggah karena file kosong.")
    try:
        try: txt = raw.decode("utf-8-sig")
        except UnicodeDecodeError: txt = raw.decode("latin-1")
        d = pd.read_csv(io.StringIO(txt), sep=sep, engine="python" if sep is None else "c")
    except Exception:
        raise ValueError("File gagal diunggah karena file corrupt atau delimiter tidak dapat dibaca. Coba pilih delimiter secara manual.")
    if d.empty: raise ValueError("File gagal diunggah karena tidak berisi data.")
    if d.shape[1] < 2: raise ValueError("File tidak dapat dibaca: hanya terdeteksi 1 kolom (delimiter kemungkinan salah). Pilih delimiter secara manual.")
    if d.shape[1] > MAX_COLS: raise ValueError(f"File gagal diunggah karena jumlah fitur melebihi {MAX_COLS}.")
    if len(d) > MAX_ROWS: raise ValueError(f"Jumlah baris melebihi batas maksimal {MAX_ROWS:,}.")
    d.columns = [str(c).strip() for c in d.columns]
    return d

def guess_task(s):
    return "Klasifikasi" if (not pd.api.types.is_numeric_dtype(s) or s.nunique() <= 10) else "Regresi"

ALGOS = {"Klasifikasi": ["Logistic Regression", "Decision Tree", "Random Forest", "KNN"],
         "Regresi": ["Decision Tree", "Random Forest", "KNN"]}

# ---------------------------------------------------------------- supervised
def build(algo, clf, P, rs):
    dp = None if P.get("md", 0) == 0 else int(P["md"])
    if algo == "Logistic Regression": return LogisticRegression(C=float(P["C"]), max_iter=int(P["it"]))
    if algo == "Decision Tree": return (DecisionTreeClassifier if clf else DecisionTreeRegressor)(max_depth=dp, min_samples_split=int(P["mss"]), random_state=rs)
    if algo == "Random Forest": return (RandomForestClassifier if clf else RandomForestRegressor)(n_estimators=int(P["n"]), max_depth=dp, random_state=rs)
    return (KNeighborsClassifier if clf else KNeighborsRegressor)(n_neighbors=int(P["k"]), weights=P["w"], metric=P["dist"])

def run_sup(d, task, target, preds, algo, split, rs, P):
    clf = task == "Klasifikasi"
    data = d[preds + [target]].dropna(subset=[target]).copy()
    if len(data) < 10: raise ValueError("Data terlalu sedikit (minimal 10 baris dengan target terisi).")
    X, y = data[preds], data[target]
    if clf:
        y = y.astype(str)
        if y.nunique() < 2: raise ValueError("Target harus memiliki minimal 2 kelas.")
        if y.nunique() > 20: raise ValueError("Target memiliki >20 kelas; gunakan Regresi atau pilih target lain.")
    else:
        y = pd.to_numeric(y, errors="coerce")
        if y.isna().any(): raise ValueError("Target regresi harus numerik. Pilih target numerik atau gunakan Klasifikasi.")
    num = X.select_dtypes("number").columns.tolist(); cat = [c for c in preds if c not in num]
    for c in cat:
        if X[c].nunique() > 50: raise ValueError(f"Kolom '{c}' memiliki >50 kategori (kemungkinan kolom ID/teks). Hapus dari fitur.")
    pre = ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
                             ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    strat = y if clf and y.value_counts().min() >= 2 else None
    try: Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=split / 100, random_state=rs, stratify=strat)
    except ValueError: Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=split / 100, random_state=rs)
    P2 = dict(P)
    if "k" in P2: P2["k"] = max(1, min(int(P2["k"]), len(Xtr)))
    pipe = Pipeline([("p", pre), ("m", build(algo, clf, P2, rs))]).fit(Xtr, ytr)
    yp = pipe.predict(Xte)
    imp = None
    try:
        mdl = pipe.named_steps["m"]; nm = [n.split("__", 1)[-1] for n in pipe.named_steps["p"].get_feature_names_out()]
        v = getattr(mdl, "feature_importances_", None)
        if v is None and hasattr(mdl, "coef_"): v = np.abs(np.atleast_2d(mdl.coef_)).mean(axis=0)
        if v is not None: imp = pd.DataFrame({"Fitur": nm, "Pentingnya": v}).sort_values("Pentingnya", ascending=False).head(15)
    except Exception: imp = None
    res = {"task": task, "algo": algo, "target": target, "preds": preds, "split": split, "rs": rs, "ntr": len(Xtr), "nte": len(Xte),
           "ptxt": ", ".join(f"{k}={v}" for k, v in P2.items()) or "-", "imp": imp,
           "table": pd.DataFrame({"No.": range(1, len(Xte) + 1), "Indeks Data": Xte.index, "Aktual": yte.values, "Prediksi": yp if clf else np.round(yp, 4)}),
           "test": Xte.assign(Aktual=yte, Prediksi=yp)}
    if clf:
        lab = sorted(y.unique()); res["labels"] = lab; res["cm"] = confusion_matrix(yte, yp, labels=lab)
        res["report"] = pd.DataFrame(classification_report(yte, yp, output_dict=True, zero_division=0)).T.round(3)
        res["metrics"] = {"Accuracy": accuracy_score(yte, yp), "Precision": precision_score(yte, yp, average="weighted", zero_division=0),
                          "Recall": recall_score(yte, yp, average="weighted", zero_division=0), "F1-Score": f1_score(yte, yp, average="weighted", zero_division=0)}
    else:
        mse = mean_squared_error(yte, yp)
        res["metrics"] = {"R²": r2_score(yte, yp), "RMSE": float(np.sqrt(mse)), "MAE": mean_absolute_error(yte, yp), "MSE": mse}
    return res

def tabs(names, key):
    return st.radio(key, names, horizontal=True, key=key, label_visibility="collapsed")

def info_rows(rows):
    return "<table class='info' style='width:100%'>" + "".join(f"<tr><td style='color:var(--muted);width:42%'>{_html.escape(str(a))}</td><td><b>{_html.escape(str(b))}</b></td></tr>" for a, b in rows) + "</table>"

def dl_card(data, fname, key, what):
    with box():
        title("Download Hasil"); st.caption(f"Unduh {what} dalam format CSV.")
        st.download_button("⬇ Download CSV", data, fname, "text/csv", key=key)

def sup_figs(r):
    t = r["table"]
    if r["task"] == "Klasifikasi":
        f1 = px.imshow(r["cm"], x=r["labels"], y=r["labels"], text_auto=True, color_continuous_scale=["#FFE3E8", "#C9254F"], labels=dict(x="Prediksi", y="Aktual"))
        dd = pd.DataFrame({"Aktual": t["Aktual"].value_counts(), "Prediksi": t["Prediksi"].value_counts()}).fillna(0).rename_axis("Kelas").reset_index().melt("Kelas", var_name="Jenis", value_name="Jumlah")
        f2 = px.bar(dd, x="Kelas", y="Jumlah", color="Jenis", barmode="group", color_discrete_map={"Aktual": "#7BA05B", "Prediksi": "#E8476F"})
    else:
        f1 = px.scatter(t, x="Aktual", y="Prediksi", color_discrete_sequence=["#E8476F"])
        f2 = px.histogram(t.assign(Residual=t.Aktual - t.Prediksi), x="Residual", nbins=30, color_discrete_sequence=["#7BA05B"])
    if r["task"] == "Klasifikasi": f1.update_xaxes(type="category").update_yaxes(type="category"); f1.update_traces(textfont=dict(size=15))
    return sty(f1), sty(f2)

def sup_metrics(r):
    for c, (k, v), bg, ic in zip(st.columns(4), r["metrics"].items(), BG, ["🎯", "✅", "👥", "⭐"]):
        with c: metric(ic, k, f"{v:.3f}", bg)

def show_sup(r, p):
    clf = r["task"] == "Klasifikasi"; f1, f2 = sup_figs(r)
    sup_metrics(r)
    st.caption(f"{r['algo']} · {r['task']} · target: {r['target']} · training {r['ntr']} / testing {r['nte']} · parameter: {r['ptxt']}")
    names = ["Confusion Matrix", "Classification Report", "Visualisasi"] if clf else ["Aktual vs Prediksi", "Metrik Detail", "Visualisasi"]
    sel = tabs(names, f"tab_{p}{'c' if clf else 'r'}")
    if sel == names[0]:
        a, b = st.columns(2)
        with a, box(): title(names[0]); plot(f1, width="stretch", key=f"{p}_f1")
        with b, box(): title("Prediction Results"); table(r["table"], 340, hide_index=True)
    elif sel == names[1]:
        with box():
            title(names[1])
            if clf: table(r["report"])
            else: table(pd.DataFrame({"Metrik": list(r["metrics"]), "Nilai": [round(v, 4) for v in r["metrics"].values()]}), hide_index=True)
    else:
        a, b = st.columns(2)
        with a, box(): title("Distribusi Prediksi" if clf else "Distribusi Residual"); plot(f2, width="stretch", key=f"{p}_f2")
        with b, box():
            title("Pentingnya Fitur (top 15)")
            if r["imp"] is not None: plot(sty(px.bar(r["imp"].iloc[::-1], x="Pentingnya", y="Fitur", orientation="h", color_discrete_sequence=["#E8476F"]), 340), width="stretch", key=f"{p}_f3")
            else: msg("info", "Pentingnya fitur tidak tersedia untuk algoritma ini.")

def info_grid(rows):
    return "<div class='kv'>" + "".join(f"<div><span>{_html.escape(str(a))}</span><b>{_html.escape(str(b))}</b></div>" for a, b in rows) + "</div>"

def title_dl(t, data, fname, key):
    a, b = st.columns([4, 1.3], vertical_alignment="center")
    with a: st.markdown(f"<div class='sec' style='margin:0'>{t}</div>", unsafe_allow_html=True)
    with b: st.download_button("⬇ Download CSV", data, fname, "text/csv", key=key, width="stretch")

def results_sup(r):
    clf = r["task"] == "Klasifikasi"; f1, f2 = sup_figs(r)
    with box():
        title("Ringkasan Evaluasi Model"); sup_metrics(r)
        st.markdown(info_grid([("Algoritma", r["algo"]), ("Jenis Masalah", r["task"]), ("Target", r["target"]), ("Proporsi Data", f"{r['split']}% Training | {100 - r['split']}% Testing"), ("Random State", r["rs"]), ("Parameter", r["ptxt"])]), unsafe_allow_html=True)
    a, b = st.columns(2)
    with a, box(): title("Confusion Matrix" if clf else "Aktual vs Prediksi"); plot(f1, width="stretch", key="r_f1")
    with b, box(): title("Distribusi Prediksi" if clf else "Distribusi Residual"); plot(f2, width="stretch", key="r_f2")
    with box():
        title_dl("Tabel Hasil Prediksi", csv_bytes(r["test"].reset_index()), "hasil_prediksi.csv", "dl_sup")
        table(r["table"], 340, hide_index=True)

# ---------------------------------------------------------------- unsupervised
def run_uns(d, feats, algo, scale, kw):
    X = d[feats]; X = X[~X.isna().all(axis=1)]
    k = int(kw.get("k", 2))
    if len(X) <= k: raise ValueError("Jumlah data lebih kecil atau sama dengan jumlah cluster/komponen. Kurangi jumlah cluster/komponen.")
    Xi = SimpleImputer(strategy="median").fit_transform(X)
    Xs = StandardScaler().fit_transform(Xi) if scale else Xi
    if algo == "K-Means": lab = KMeans(n_clusters=k, max_iter=int(kw["it"]), n_init=10, random_state=42).fit_predict(Xs)
    else: lab = GaussianMixture(n_components=k, covariance_type=kw["cov"], max_iter=int(kw["it"]), random_state=42).fit(Xs).predict(Xs)
    m = lab != -1; met = None
    if 2 <= len(set(lab[m])) < m.sum():
        met = {"Silhouette Score": silhouette_score(Xs[m], lab[m]), "Davies-Bouldin Index": davies_bouldin_score(Xs[m], lab[m]), "Calinski-Harabasz Index": calinski_harabasz_score(Xs[m], lab[m])}
    if len(feats) == 2: co, axes = Xi, list(feats)
    else:
        pc = PCA(2); co = pc.fit_transform(Xs); v = pc.explained_variance_ratio_; axes = [f"PC1 ({v[0]:.0%})", f"PC2 ({v[1]:.0%})"]
    names = ["Noise" if l == -1 else f"Cluster {l+1}" for l in lab]
    out = d.loc[X.index].copy(); out["Cluster"] = names
    summ = out.groupby("Cluster")[feats].mean().round(3)
    summ.insert(0, "Jumlah", out.groupby("Cluster").size()); summ.insert(1, "Persentase", (summ["Jumlah"] / len(out) * 100).round(1))
    return {"algo": algo, "feats": feats, "scale": scale, "out": out, "met": met, "co": co, "axes": axes, "names": names, "summ": summ.reset_index(),
            "ptxt": ", ".join(f"{a}={b}" for a, b in kw.items()) or "-", "noise": int((lab == -1).sum())}

UNS_WARN = "Metrik tertentu (seperti Silhouette Score) tidak dapat dihitung karena hanya terbentuk 1 cluster atau jumlah data lebih kecil dari jumlah cluster. Sesuaikan jumlah cluster/komponen."
UNS_NOTE = "Silhouette mendekati 1 = lebih baik · Davies-Bouldin lebih kecil = lebih baik · Calinski-Harabasz lebih besar = lebih baik."

def uns_fig(r):
    df = pd.DataFrame(r["co"], columns=r["axes"]).assign(Cluster=r["names"])
    return sty(px.scatter(df, x=r["axes"][0], y=r["axes"][1], color="Cluster", symbol="Cluster", color_discrete_sequence=CL), 380)

def uns_caption(r):
    st.caption(f"{r['algo']} · fitur: {', '.join(r['feats'])} · standardisasi: {'ya' if r['scale'] else 'tidak'} · parameter: {r['ptxt']}" + (f" · noise: {r['noise']} titik" if r["noise"] else ""))

def uns_metrics(r):
    if r["met"]:
        for c, (k, v), ic, bg in zip(st.columns(3), r["met"].items(), ["📈", "📉", "📊"], BG):
            with c: metric(ic, k, f"{v:.3f}", bg)
        st.caption(UNS_NOTE)
    else: msg("warn", UNS_WARN)

def show_uns(r, p):
    uns_caption(r)
    sel = tabs(["Visualisasi", "Keanggotaan Cluster"], f"tab_{p}")
    if sel == "Visualisasi":
        with box(): title("Metrik Evaluasi"); uns_metrics(r)
        a, b = st.columns([1.4, 1])
        with a, box(): title("Scatter Plot Clustering"); plot(uns_fig(r), width="stretch", key=f"{p}_sc")
        with b, box(): title("Ringkasan Cluster"); table(r["summ"], 380, hide_index=True)
    else:
        with box(): title("Keanggotaan Cluster"); table(r["out"], 380)

def results_uns(r):
    with box():
        title("Metrik Evaluasi"); uns_metrics(r)
        st.markdown(info_grid([("Algoritma", r["algo"]), ("Fitur", ", ".join(r["feats"])), ("Standardisasi", "Ya" if r["scale"] else "Tidak"), ("Parameter", r["ptxt"]), ("Jumlah Cluster", len(r["summ"]))]), unsafe_allow_html=True)
    a, b = st.columns([1.4, 1])
    with a, box(): title("Scatter Plot Clustering"); plot(uns_fig(r), width="stretch", key="r_sc")
    with b, box(): title("Ringkasan Cluster"); table(r["summ"], 380, hide_index=True)
    with box():
        title_dl("Keanggotaan Cluster", csv_bytes(r["out"]), "hasil_clustering.csv", "dl_uns")
        table(r["out"], 340)

# ---------------------------------------------------------------- ZIP (png + txt + csv)
def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=130, bbox_inches="tight"); plt.close(fig); return b.getvalue()

def mpl_sup(r):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    if r["task"] == "Klasifikasi":
        ax.imshow(r["cm"], cmap="RdPu"); L = r["labels"]
        ax.set_xticks(range(len(L))); ax.set_xticklabels(L, rotation=45, ha="right"); ax.set_yticks(range(len(L))); ax.set_yticklabels(L)
        for (i, j), v in np.ndenumerate(r["cm"]): ax.text(j, i, v, ha="center", va="center")
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title("Confusion Matrix")
    else:
        t = r["table"]; ax.scatter(t["Aktual"], t["Prediksi"], color="#E8476F", alpha=.7)
        lo, hi = min(t["Aktual"].min(), t["Prediksi"].min()), max(t["Aktual"].max(), t["Prediksi"].max()); ax.plot([lo, hi], [lo, hi], "--", color="#7BA05B")
        ax.set_xlabel("Aktual"); ax.set_ylabel("Prediksi"); ax.set_title("Aktual vs Prediksi")
    return png(fig)

def mpl_uns(r):
    fig, ax = plt.subplots(figsize=(6, 4.8)); co = r["co"]; nm = np.array(r["names"])
    for i, c in enumerate(sorted(set(nm))): ax.scatter(co[nm == c, 0], co[nm == c, 1], s=22, color=CL[i % len(CL)], label=c, alpha=.8)
    ax.set_xlabel(r["axes"][0]); ax.set_ylabel(r["axes"][1]); ax.set_title(f"Hasil Clustering - {r['algo']}"); ax.legend(fontsize=8)
    return png(fig)

def make_zip(sup, uns):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        if sup:
            L = [f"Algoritma: {sup['algo']}", f"Jenis: {sup['task']}", f"Target: {sup['target']}", f"Fitur: {', '.join(sup['preds'])}",
                 f"Training/Testing: {sup['ntr']}/{sup['nte']}", f"Parameter: {sup['ptxt']}", "", "Metrik evaluasi:"] + [f"- {k}: {v:.4f}" for k, v in sup["metrics"].items()]
            if sup["task"] == "Klasifikasi": L += ["", "Classification report:", sup["report"].to_string()]
            z.writestr("supervised/ringkasan.txt", "\n".join(L)); z.writestr("supervised/hasil_prediksi.csv", csv_bytes(sup["test"].reset_index()))
            z.writestr("supervised/visualisasi.png", mpl_sup(sup))
        if uns:
            L = [f"Algoritma: {uns['algo']}", f"Fitur: {', '.join(uns['feats'])}", f"Standardisasi: {uns['scale']}", f"Parameter: {uns['ptxt']}", "", "Metrik evaluasi:"]
            L += [f"- {k}: {v:.4f}" for k, v in uns["met"].items()] if uns["met"] else ["- tidak dapat dihitung"]
            L += ["", "Ringkasan cluster:", uns["summ"].to_string(index=False)]
            z.writestr("unsupervised/ringkasan.txt", "\n".join(L)); z.writestr("unsupervised/hasil_clustering.csv", csv_bytes(uns["out"]))
            z.writestr("unsupervised/visualisasi.png", mpl_uns(uns))
    return b.getvalue()

# ============ LANDING ============
if not ss.entered:
    bg = (f"linear-gradient(rgba(255,248,243,.35),rgba(255,248,243,.35)),url({img('landing_bg')}) center/cover fixed" if has("landing_bg")
          else "linear-gradient(135deg,#FFD3DD 0%,#FFEDE3 45%,#D5E8BE 100%) fixed")
    st.markdown("<style>[data-testid=stSidebar],[data-testid=stSidebarCollapsedControl],[data-testid=stExpandSidebarButton]{display:none!important}.stApp{background:" + bg + "}.block-container{max-width:760px;padding-top:14vh}</style>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='text-align:center'>"
        f"<div style='font-size:60px'>🍓🍵</div>"
        f"<div class='lt'>Welcome to {APP_NAME}</div>"
        f"<p style='color:#5A3A42;font-size:18px;margin:2px 0 10px'>{TAGLINE}</p>"
        f"<p style='max-width:720px;margin:0 auto 26px;color:#6B5A5E;font-size:14px;line-height:1.55'>{APP_DESC}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )
    _, c, _ = st.columns([1, 1, 1]); c.button("Mulai Eksplorasi →", type="primary", width="stretch", on_click=enter)
    st.stop()

# ============ SIDEBAR ============
with st.sidebar:
    if has("logo"): st.markdown(f"<img src='{img('logo')}' style='width:170px;margin:-24px 0 18px;border-radius:6px'>", unsafe_allow_html=True)
    else: st.markdown(
        f"<div style='font-size:24px;font-weight:800;margin:-36px 0 14px;padding-bottom:10px;border-bottom:1px solid rgba(255,255,255,0.28)'>🍓 {APP_NAME}</div>",
        unsafe_allow_html=True,
    )
    st.radio("Menu", LABELS, key="page", label_visibility="collapsed")
    st.toggle("🌙 Dark Mode", key="dark")
    team_svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='27' height='27' viewBox='0 0 24 24' "
        "fill='none' stroke='#FFFFFF' stroke-width='2' stroke-linecap='round' stroke-linejoin='round' "
        "style='flex:none'>"
        "<path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/>"
        "<circle cx='9' cy='7' r='4'/>"
        "<path d='M22 21v-2a4 4 0 0 0-3-3.87'/>"
        "<path d='M16 3.13a4 4 0 0 1 0 7.75'/>"
        "</svg>"
    )
    st.markdown(f"<div class='sbteam'>{team_svg}<div><b>Our Team</b><br><span style='font-size:13.5px;opacity:0.92'>{len(TEAM)} anggota</span></div></div>", unsafe_allow_html=True)
page = PAGES[ss.page]

# ============ HOME ============
if page == "Home":
    if has("hero"): hot("hero", "gs", go, (LABELS[1],), rect=HERO_BTN, rad=20)
    else:
        with st.container(key="hero_fb"):
            st.markdown(
                f"<div class='hk'>🍓 🍵</div>"
                f"<div class='ht2'>Welcome to {APP_NAME}</div>"
                f"<div class='hs2'>{TAGLINE}</div>"
                f"<p class='hp'>{APP_DESC}</p>",
                unsafe_allow_html=True,
            )
            hb, _ = st.columns([1, 3]); hb.button("Mulai Analisis →", key="gs", on_click=go, args=(LABELS[1],), type="primary", width="stretch")
    st.write(""); title("Alur Kerja Analisis", True)
    steps = [("1", "Upload Data", "Format CSV · maks. 5 MB · maks. 5.000 baris · maks. 30 variabel."),
             ("2", "Pilih Analisis", "Tentukan jenis analisis: prediksi (supervised) atau pengelompokan data (unsupervised)."),
             ("3", "Pilih Parameter & Jalankan Model", "Dilakukan di halaman analisis yang telah dipilih: tentukan variabel, algoritma, dan parameter, lalu klik Mulai Analisis."),
             ("4", "Hasil Analisis", "Lihat metrik evaluasi, visualisasi, dan tabel hasil dari analisis yang sudah dijalankan."),
             ("5", "Unduh Hasil", "Unduh hasil prediksi atau keanggotaan cluster (CSV) dan paket lengkap (ZIP) di halaman Results.")]
    for i, (c, (n, t, d_)) in enumerate(zip(st.columns(5), steps), 1):
        with c, st.container(key=f"c_step{i}", height=320, border=False):
            st.markdown(f"<div class='num'>{n}</div><div style='font-weight:700;margin:9px 0 4px'>{t}</div><div style='font-size:12px;color:var(--muted);margin-bottom:8px'>{d_}</div>", unsafe_allow_html=True)
            if n == "1": st.button("Upload Data", key="st_up", type="primary", width="stretch", on_click=go, args=(LABELS[1],))
            if n == "2":
                st.button("Supervised Learning", key="st_sup", type="primary", width="stretch", on_click=go, args=(LABELS[2],))
                st.button("Unsupervised Learning", key="st_uns", type="primary", width="stretch", on_click=go, args=(LABELS[3],))
            if n == "4": st.button("Results", key="st_res", type="primary", width="stretch", on_click=go, args=(LABELS[4],))
    st.write("")
    with box("c_team"):
        title("Our Team", True); st.caption("Dikembangkan oleh kelompok kami. Klik kartu untuk melihat profil anggota."); team_cards()
    if ss.get("member") is not None:
        i = ss.member; ss.member = None; member_dialog(i)

# ============ UPLOAD ============
elif page == "Upload":
    head("up")
    c1, c2 = st.columns([3, 1])
    f = c1.file_uploader(f"Pilih file CSV (maks. {MAX_MB} MB · {MAX_ROWS:,} baris · {MAX_COLS} variabel)")
    sep = c2.selectbox("Delimiter", list(SEPS))
    if f is not None and (f.name, f.size, sep) != ss.get("sig"):
        try:
            ss.df = load_csv(f, SEPS[sep]); ss.fname = f"{f.name} ({f.size/1024:.0f} KB)"; ss.sig = (f.name, f.size, sep)
            for k in ("sup", "uns", "zipdata"): ss.pop(k, None)
        except ValueError as e: msg("err", str(e))
    d = ss.df
    if d is None:
        msg("info", "Belum ada dataset. Unggah file CSV untuk memulai. Contoh dataset ada di repository: sample_dataset.csv.")
    else:
        st.markdown(f"<div class='fbn'><span>📄 <b>{ss.fname}</b></span><span style='color:#3E7D32'>✔ File berhasil diunggah!</span></div>", unsafe_allow_html=True)
        c = st.columns(4)
        with c[0]: metric("🗄️", "Jumlah Observasi", f"{len(d):,}", BG[0])
        with c[1]: metric("▦", "Jumlah Variabel", d.shape[1], BG[1])
        with c[2]: metric("❗", "Missing Values", int(d.isna().sum().sum()), BG[2])
        with c[3]: metric("📑", "Duplikat", int(d.duplicated().sum()), BG[3])
        title("Preview data"); table(d.head(20), width="stretch")
        num = d.select_dtypes("number").columns.tolist(); tcol = d.columns[-1]; kind = guess_task(d[tcol])
        rec = {"Klasifikasi": "Random Forest, Logistic Regression, KNN, Decision Tree", "Regresi": "Random Forest, Decision Tree, KNN"}[kind]
        title("Kategori Data & Rekomendasi Analisis")
        st.markdown(f"<div class='note'><b>Kategori data:</b> {len(num)} variabel numerik, {d.shape[1]-len(num)} kategorik. Jika <b>{tcol}</b> (kolom terakhir) dijadikan target, masalah cenderung <b>{kind}</b>.<br>"
                    f"<b>Rekomendasi Supervised ({kind}):</b> {rec}.<br>"
                    f"<b>Rekomendasi Unsupervised:</b> " + ("K-Means atau Gaussian Mixture (GMM)." if len(num) >= 2 else "belum bisa, butuh minimal 2 kolom numerik.") +
                    "<br><i>Ini hanya panduan awal, pilihan Anda tidak dikunci.</i></div>", unsafe_allow_html=True)
        a, b = st.columns(2)
        with a: title("Tipe data"); table(pd.DataFrame({"Variabel": d.columns, "Tipe": d.dtypes.astype(str).values, "Missing": d.isna().sum().values}), hide_index=True, width="stretch")
        with b: title("Statistik deskriptif"); table(d.describe().T.round(4), width="stretch")

# ============ SUPERVISED ============
elif page == "Sup":
    d = need_data("sup"); dsline("Supervised Learning Analysis")
    cols = list(d.columns)
    with box():
        sec(1, "Pengaturan Analisis")
        c1, c2 = st.columns([1.3, 1])
        target = c1.selectbox("Variabel Target (Y)", cols, index=len(cols) - 1)
        task = c2.radio("Jenis Permasalahan", ["Klasifikasi", "Regresi"], index=0 if guess_task(d[target]) == "Klasifikasi" else 1, horizontal=True, key=f"task_{target}")
        others = [c for c in cols if c != target]
        preds = st.multiselect("Variabel Fitur (X)", others, default=others[:10], key=f"pred_{target}")
        c1, c2, c3 = st.columns([1.3, 1, 1])
        algo = c1.selectbox("Algoritma", ALGOS[task])
        split = c2.slider("Proporsi Data Training (%)", 50, 90, 80, 5, help="Sisanya dipakai sebagai data testing.")
        rs = int(c3.number_input("Random State", 0, 9999, 42))
        st.markdown("<div style='font-weight:650;font-size:13px;margin:6px 0 2px'>Parameter Algoritma</div>", unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3); P = {}
        if algo == "Logistic Regression": P["C"] = p1.number_input("Regularization strength (C)", 0.001, 100.0, 1.0, format="%.3f"); P["it"] = p2.number_input("Max iter", 50, 5000, 1000, 50)
        elif algo == "Decision Tree": P["md"] = p1.number_input("Max depth (0 = tanpa batas)", 0, 50, 0); P["mss"] = p2.number_input("Min samples split", 2, 50, 2)
        elif algo == "Random Forest": P["n"] = p1.number_input("n_estimators (jumlah pohon)", 10, 500, 100, 10); P["md"] = p2.number_input("Max depth (0 = tanpa batas)", 0, 50, 0)
        else: P["k"] = p1.number_input("n_neighbors (K)", 1, 50, 5); P["dist"] = p2.selectbox("Metrik jarak", ["euclidean", "manhattan", "chebyshev"]); P["w"] = p3.selectbox("Bobot", ["uniform", "distance"])
        run = st.button("▶  Mulai Analisis", type="primary", width="stretch")
    if run:
        if not preds: msg("err", "Pilih minimal 1 variabel fitur.")
        else:
            try:
                with st.spinner("Melatih model..."): ss.sup = run_sup(d, task, target, preds, algo, split, rs, P)
                ss.pop("zipdata", None)
            except Exception as e: msg("err", f"Analisis gagal: {e}")
    if "sup" in ss:
        st.write("")
        with box(): sec(2, "Hasil Analisis"); show_sup(ss.sup, "s")

# ============ UNSUPERVISED ============
elif page == "Uns":
    d = need_data("uns"); dsline("Unsupervised Learning Analysis")
    numc = d.select_dtypes("number").columns.tolist()
    if len(numc) < 2: msg("err", "Dataset membutuhkan minimal 2 kolom numerik untuk clustering."); st.stop()
    with box():
        sec(1, "Pengaturan Analisis")
        c1, c2 = st.columns([2, 1.2])
        feats = c1.multiselect("Fitur Clustering (numerik)", numc, default=numc[:4])
        algo = c2.selectbox("Algoritma Clustering", ["K-Means", "Gaussian Mixture (GMM)"])
        scale = st.checkbox("Standardisasi fitur (disarankan agar skala fitur tidak timpang)", True)
        st.markdown("<div style='font-weight:650;font-size:13px;margin:6px 0 2px'>Parameter Algoritma</div>", unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3); kw = {}
        kw["k"] = p1.number_input("Jumlah cluster / komponen (k)", 2, 15, 3)
        if algo == "K-Means": kw["it"] = p2.number_input("Max iterations", 10, 1000, 300)
        elif algo == "Gaussian Mixture (GMM)": kw["cov"] = p2.selectbox("Tipe kovarians", ["full", "tied", "diag", "spherical"]); kw["it"] = p3.number_input("Max iterations", 10, 1000, 100)
        run = st.button("▶  Mulai Analisis", type="primary", width="stretch")
    if run:
        if len(feats) < 2: msg("warn", "Pilih minimal 2 fitur numerik untuk clustering dan visualisasi 2D.")
        else:
            try:
                with st.spinner("Menjalankan clustering..."): ss.uns = run_uns(d, feats, algo, scale, kw)
                ss.pop("zipdata", None)
            except Exception as e: msg("err", f"Clustering gagal: {e}")
    if "uns" in ss:
        st.write("")
        with box(): sec(2, "Hasil Clustering"); show_uns(ss.uns, "u")

# ============ RESULTS ============
elif page == "Results":
    d = need_data("res")
    if "sup" not in ss and "uns" not in ss:
        msg("info", "Belum ada hasil analisis yang dijalankan pada sesi ini.")
        a, b, _ = st.columns([1, 1, 2])
        a.button("Supervised Learning", type="primary", on_click=go, args=(LABELS[2],), width="stretch")
        b.button("Unsupervised Learning", type="primary", on_click=go, args=(LABELS[3],), width="stretch")
        st.download_button("⬇ Download CSV", b"", "kosong.csv", disabled=True, key="dl_off"); st.caption("Belum ada hasil untuk diunduh.")
        st.stop()
    names = ["Supervised Learning", "Unsupervised Learning"]
    sel = tabs(names, "tab_res")
    if sel == names[0]:
        if "sup" in ss: results_sup(ss.sup)
        else: msg("info", "Belum ada hasil supervised pada sesi ini."); st.button("Ke Supervised Learning", key="g1", on_click=go, args=(LABELS[2],))
    else:
        if "uns" in ss: results_uns(ss.uns)
        else: msg("info", "Belum ada hasil clustering pada sesi ini."); st.button("Ke Unsupervised Learning", key="g2", on_click=go, args=(LABELS[3],))
    st.write("")
    with box():
        title("📦 Download Semua Hasil (ZIP)"); st.caption("Berisi gambar visualisasi (PNG), ringkasan evaluasi (TXT), dan hasil (CSV).")
        if st.button("Siapkan file ZIP"): ss.zipdata = make_zip(ss.get("sup"), ss.get("uns"))
        if ss.get("zipdata"): st.download_button("⬇ Download ZIP", ss.zipdata, "hasil_analisis.zip", "application/zip", key="dl_zip")