"""Visual system: verdict colours, badge markup and one scoped CSS block."""

import html

VERDICT = {
    "KILLED":      {"fg": "#c92a2a", "bg": "#fdecec"},
    "UNSUPPORTED": {"fg": "#b7791f", "bg": "#fdf3d7"},
    "SURVIVES":    {"fg": "#0b7a5c", "bg": "#e6f4ef"},
}

CSS = """
<style>
/* layout */
.block-container {max-width: 1080px; padding-top: 2.2rem; padding-bottom: 3rem;}
.rt-prose {max-width: 68ch;}
.rt-eyebrow {font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; color: #5c6575; font-weight: 600; margin-bottom: .25rem;}
.rt-hero {font-size: clamp(2rem, 5vw, 3.1rem); line-height: 1.05; font-weight: 800; letter-spacing: -.02em; margin: .2rem 0 .8rem; color: #13161c;}
.rt-hero em {font-style: normal; color: #c92a2a;}
.rt-lead {font-size: 1.12rem; line-height: 1.55; color: #3d4450; max-width: 68ch;}
.rt-claim {font-size: clamp(1.35rem, 3.2vw, 1.9rem); line-height: 1.25; font-weight: 750; color: #13161c; margin: .2rem 0 1rem; letter-spacing: -.01em;}
.rt-card-claim {font-size: 1.02rem; line-height: 1.4; font-weight: 650; color: #13161c; margin: .35rem 0 .55rem;}
.rt-struck {text-decoration: line-through; text-decoration-color: #c92a2a; text-decoration-thickness: 2px; color: #4b5563;}
.rt-reason {font-size: .95rem; color: #3d4450; margin-top: .5rem;}
.rt-step {font-weight: 800; color: #c92a2a; font-variant-numeric: tabular-nums; margin-right: .35rem;}
.rt-tag {display: inline-block; font-size: .68rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
         padding: 2px 8px; border-radius: 999px; background: #eef0f3; color: #3d4450; margin-left: .4rem; vertical-align: 2px;}
.rt-tag-gate {background: #13161c; color: #fff;}
.rt-badge {display: inline-block; font-weight: 800; font-size: .78rem; letter-spacing: .08em; padding: 5px 12px; border-radius: 999px;}
.rt-badge-lg {font-size: 1rem; padding: 7px 18px;}

/* chart titles live in the page so they wrap on small screens */
.rt-chart-title {font-size: 1.05rem; font-weight: 700; line-height: 1.35; color: #13161c; margin: .2rem 0 .5rem; max-width: 70ch;}
.rt-chart-title b {letter-spacing: .04em;}

/* breathing room at the bottom of cards */
[class*="st-key-verdict-"], [class*="st-key-change-mind"], [class*="st-key-card-"], [class*="st-key-attack-"] {padding-bottom: 1.15rem !important;}

/* keyed containers: verdict accent on the left edge */
[class*="st-key-card-killed"], [class*="st-key-verdict-killed"], [class*="st-key-attack-fail-gate"] {border-left: 6px solid #c92a2a !important;}
[class*="st-key-card-unsupported"], [class*="st-key-verdict-unsupported"] {border-left: 6px solid #b7791f !important;}
[class*="st-key-attack-fail-evidence"] {border-left: 6px solid #b7791f !important;}
[class*="st-key-card-survives"], [class*="st-key-verdict-survives"] {border-left: 6px solid #0b7a5c !important;}
[class*="st-key-attack-pass"] {border-left: 6px solid #0b7a5c !important;}
[class*="st-key-attack-abstain"] {border-left: 6px solid #c7ccd6 !important;}
[class*="st-key-verdict-killed"] {background: #fffafa;}
[class*="st-key-verdict-unsupported"] {background: #fffdf6;}
[class*="st-key-verdict-survives"] {background: #f8fdfb;}

@media (max-width: 640px) {
  .block-container {padding-left: 1rem; padding-right: 1rem; padding-top: 1.2rem;}
  .rt-lead {font-size: 1rem;}
}
</style>
"""


def badge(verdict: str, large: bool = False) -> str:
    c = VERDICT[verdict]
    size = " rt-badge-lg" if large else ""
    return (f"<span class='rt-badge{size}' style='background:{c['bg']};color:{c['fg']};"
            f"border:1px solid {c['fg']}'>{html.escape(verdict)}</span>")


def esc(text: str) -> str:
    return html.escape(text)
