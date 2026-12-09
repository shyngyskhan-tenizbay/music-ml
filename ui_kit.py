"""
ui_kit.py — дизайн: жарық/қараңғы тақырып, CSS, карточкалар, кестелер, графиктер.
Streamlit-ке тәуелсіз таза функциялар (HTML/CSS жолдарын қайтарады).
"""
import hashlib
import html

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THEMES = {
    "light": dict(
        bg="linear-gradient(135deg,#F6F4FF 0%,#FFF1F8 55%,#EEF6FF 100%)",
        card="#FFFFFF", sidebar="#FFFFFF", text="#1E1B3A", muted="#6B6890",
        border="#E7E4F8", accent="#7C5CFF", accent2="#FF6FB5", input="#FFFFFF",
        thead="#F3F0FF", shadow="0 8px 30px rgba(124,92,255,.10)", hover="#F3F0FF",
    ),
    "dark": dict(
        bg="linear-gradient(135deg,#0E0D1A 0%,#17142B 55%,#101326 100%)",
        card="#1B1932", sidebar="#13112A", text="#F1F0FF", muted="#A6A3C9",
        border="#2E2B52", accent="#9D84FF", accent2="#FF7FC0", input="#221F3F",
        thead="#24214A", shadow="0 8px 30px rgba(0,0,0,.35)", hover="#2A2750",
    ),
}
PALETTE = ["#7C5CFF", "#FF6FB5", "#2DD4BF", "#FBBF24", "#60A5FA", "#F87171", "#A3E635", "#C084FC"]


def theme_name(dark: bool) -> str:
    return "dark" if dark else "light"


# ------------------------------------------------------------------ CSS
_STATIC_CSS = """
.stApp{background:var(--bg);background-attachment:fixed}
[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1200px;padding-top:1.4rem;padding-bottom:3rem}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"]{color:var(--text)}
.stApp [data-testid="stCaptionContainer"], .stApp small{color:var(--muted)}
[data-testid="stSidebar"]{background:var(--sidebar);border-right:1px solid var(--border)}
[data-testid="stSidebar"] *{color:var(--text)}
hr{border-color:var(--border)}

/* inputs */
div[data-baseweb="select"]>div, div[data-baseweb="input"]>div, div[data-baseweb="base-input"],
.stTextInput input, .stNumberInput input, textarea{
  background:var(--input)!important;color:var(--text)!important;border-color:var(--border)!important;border-radius:12px!important}
div[data-baseweb="select"] span, div[data-baseweb="select"] input{color:var(--text)!important}
div[data-baseweb="select"] svg{fill:var(--muted)}
div[data-baseweb="popover"], div[data-baseweb="popover"] ul, div[data-baseweb="menu"]{
  background:var(--card)!important;color:var(--text)!important;border-radius:12px}
div[data-baseweb="popover"] li, div[data-baseweb="popover"] li *{color:var(--text)!important}
div[data-baseweb="popover"] li:hover{background:var(--hover)!important}
span[data-baseweb="tag"]{background:var(--accent)!important}
span[data-baseweb="tag"] *{color:#fff!important}
[data-testid="stFileUploaderDropzone"]{background:var(--input);border:1px dashed var(--border);border-radius:14px}
[data-testid="stFileUploaderDropzone"] *{color:var(--text)}
[data-testid="stFileUploaderDropzone"] button{background:var(--card);border:1px solid var(--border)}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--border)!important;border-radius:14px;box-shadow:var(--shadow)}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *{color:var(--text)}
[data-testid="stAlert"]{background:var(--card);border:1px solid var(--border);border-radius:14px}
[data-testid="stAlert"] *{color:var(--text)}
.stButton>button{background:linear-gradient(90deg,var(--accent),var(--accent2));color:#fff!important;border:0;border-radius:12px}

/* tabs */
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--border)}
.stTabs [data-baseweb="tab"]{background:transparent;border-radius:12px 12px 0 0;padding:10px 16px;height:auto}
.stTabs [data-baseweb="tab"] p{color:var(--muted);font-weight:600}
.stTabs [aria-selected="true"] p{color:var(--accent)}
.stTabs [data-baseweb="tab-highlight"]{background:var(--accent)!important}

/* hero */
.hero{padding:6px 0 4px}
.hero .kicker{display:inline-block;font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
  color:var(--accent);background:var(--hover);border:1px solid var(--border);padding:4px 12px;border-radius:999px}
.hero h1{font-size:2.2rem;line-height:1.15;margin:.5rem 0 .2rem;font-weight:800;
  background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;
  background-clip:text;-webkit-text-fill-color:transparent;color:transparent}
.hero p{color:var(--muted)!important;margin:0 0 .6rem}

/* cards */
.card{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:16px 18px;box-shadow:var(--shadow)}
.mcard{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:14px 16px;box-shadow:var(--shadow)}
.mcard .l{font-size:12px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.05em}
.mcard .v{font-size:26px;font-weight:800;color:var(--text);line-height:1.2}
.mcard .h{font-size:12px;color:var(--muted)}
.sec{font-size:1.15rem;font-weight:800;margin:1.3rem 0 .5rem;color:var(--text)}
.note{background:var(--card);border:1px solid var(--border);border-left:4px solid var(--accent);
  border-radius:14px;padding:12px 16px;margin:.5rem 0;color:var(--text)}
.note b{color:var(--accent)}

/* track cards */
.tgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px;margin-top:.6rem}
.tcard{background:var(--card);border:1px solid var(--border);border-radius:18px;overflow:hidden;
  box-shadow:var(--shadow);transition:transform .15s ease}
.tcard:hover{transform:translateY(-3px)}
.tcover{height:96px;padding:12px;display:flex;align-items:flex-end;justify-content:space-between;color:#fff;font-weight:800}
.tcover .rk{font-size:26px;opacity:.9}.tcover .em{font-size:28px}
.tinfo{padding:12px 14px 14px}
.ttitle{font-weight:700;font-size:15px;color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tartist{font-size:13px;color:var(--muted);margin-bottom:8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pill{display:inline-block;font-size:11px;font-weight:700;padding:2px 10px;border-radius:999px;
  background:var(--hover);color:var(--accent);border:1px solid var(--border)}
.bar{height:6px;background:var(--hover);border-radius:999px;margin-top:10px;overflow:hidden}
.bar>div{height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2));border-radius:999px}
.match{font-size:12px;color:var(--muted);margin-top:4px}

/* tables */
.tbl-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:14px;background:var(--card);box-shadow:var(--shadow)}
table.tbl{width:100%;border-collapse:collapse;font-size:13.5px}
table.tbl th{background:var(--thead);color:var(--text);text-align:left;padding:9px 12px;font-weight:700;white-space:nowrap}
table.tbl td{padding:8px 12px;color:var(--text);border-top:1px solid var(--border)}
table.tbl tr:hover td{background:var(--hover)}
table.tbl td.best{font-weight:800;color:var(--accent)}
"""


def build_css(dark: bool) -> str:
    t = THEMES[theme_name(dark)]
    root = ":root{" + "".join(f"--{k}:{v};" for k, v in t.items()) + "}"
    return f"<style>{root}{_STATIC_CSS}</style>"


# ------------------------------------------------------------------ HTML blocks
def esc(x) -> str:
    return html.escape(str(x))


def hero(title: str, subtitle: str, kicker: str = "Machine Learning · Streamlit") -> str:
    return (f'<div class="hero"><span class="kicker">{esc(kicker)}</span>'
            f'<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>')


def section(title: str) -> str:
    return f'<div class="sec">{esc(title)}</div>'


def note(text_html: str) -> str:
    """text_html — сенімді HTML (мысалы <b>)."""
    return f'<div class="note">{text_html}</div>'


def metric_card(label, value, hint="") -> str:
    h = f'<div class="h">{esc(hint)}</div>' if hint else ""
    return (f'<div class="mcard"><div class="l">{esc(label)}</div>'
            f'<div class="v">{esc(value)}</div>{h}</div>')


def _genre_hue(genre: str) -> int:
    return int(hashlib.md5(str(genre).encode()).hexdigest(), 16) % 360


def track_cards(items) -> str:
    """items: [{title, artist, genre, score, rank}]"""
    out = ['<div class="tgrid">']
    for it in items:
        h = _genre_hue(it.get("genre", ""))
        pct = int(round(max(0.0, min(1.0, float(it["score"]))) * 100))
        genre = f'<span class="pill">{esc(it["genre"])}</span>' if it.get("genre") else ""
        out.append(
            f'<div class="tcard"><div class="tcover" style="background:linear-gradient(135deg,'
            f'hsl({h},75%,62%),hsl({(h + 50) % 360},75%,55%))"><span class="rk">#{it["rank"]}</span>'
            f'<span class="em">🎵</span></div><div class="tinfo">'
            f'<div class="ttitle" title="{esc(it["title"])}">{esc(it["title"])}</div>'
            f'<div class="tartist">{esc(it["artist"])}</div>{genre}'
            f'<div class="bar"><div style="width:{pct}%"></div></div>'
            f'<div class="match">ұқсастық {pct}%</div></div></div>')
    out.append("</div>")
    return "".join(out)


def html_table(df: pd.DataFrame, max_rows=20, best_cols=(), digits=3, index=False) -> str:
    d = df.head(max_rows).reset_index() if index else df.head(max_rows)
    best = {}
    for c in best_cols:
        if c in d.columns and len(d):
            best[c] = d[c].astype(float).max()

    def fmt(c, v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.{digits}f}"
        return esc(v)

    head = "".join(f"<th>{esc(c)}</th>" for c in d.columns)
    rows = []
    for _, r in d.iterrows():
        tds = []
        for c in d.columns:
            v = r[c]
            cls = ' class="best"' if c in best and float(v) == best[c] else ""
            tds.append(f"<td{cls}>{fmt(c, v)}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return (f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


# ------------------------------------------------------------------ matplotlib
def apply_mpl_theme(dark: bool):
    t = THEMES[theme_name(dark)]
    plt.rcParams.update({
        "savefig.transparent": True, "figure.facecolor": "none", "axes.facecolor": "none",
        "text.color": t["text"], "axes.labelcolor": t["muted"], "axes.edgecolor": t["border"],
        "xtick.color": t["muted"], "ytick.color": t["muted"], "axes.titlecolor": t["text"],
        "grid.color": t["border"], "axes.grid": True, "grid.alpha": .6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
    })


def new_fig(w=6.4, h=3.4, title=""):
    fig, ax = plt.subplots(figsize=(w, h))
    if title:
        ax.set_title(title, loc="left")
    return fig, ax


def mpl_colors(n):
    return [PALETTE[i % len(PALETTE)] for i in range(n)]
