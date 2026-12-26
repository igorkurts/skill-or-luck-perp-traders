"""Turns text/*.md into the three notebooks, runs them and saves each one as a web page. Run: python3 build_notebooks.py

In text/, a line with %% starts a paragraph cell and %% code starts a code cell. {{...}} in a paragraph is worked out here from data/, so no result is typed by hand
unless a computation outside this folder produced it. "alt:" describes a chart for people who can't see it.
"""
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat as nbf
import pandas as pd
from nbclient import NotebookClient
from nbconvert import HTMLExporter

import analysis
import followups
import market
import rare_skill
import selection

PAGES = {"01_cleaning": "1. From public trades to a fair sample", "02_experiment": "2. Do winning day traders win again?", "03_rare_skill": "3. What if skill is extremely rare?"}


def values():
    """Everything the {{...}} in the text can use."""
    read = lambda name: pd.read_csv(f"data/{name}.csv")
    d, other, like, sim, steps = read("accounts"), read("other_measures"), read("like_with_like"), rare_skill.load(), selection.load()
    active = d[d.active_2 == 1]; g = analysis.groups(active).set_index("group").mean_bp; stopped = 1 - d.groupby("won_1").active_2.mean(); oth = lambda i: analysis.from_counts(other.iloc[i])

    def q(share, edge="none", days=30):
        return sim[(sim.market == "equal") & (sim.days == days) & (sim.share_skilled == share) & (sim.edge == edge)].iloc[0]

    def lw(profit, within, bands="1"):
        return like[(like.profit == profit) & (like.compared_within == within) & (like.bands.astype(str) == bands)].iloc[0]

    return dict(
        pct=lambda v, k=1: f"{v:.{k}%}", f=lambda v, k=1: f"{v:.{k}f}", n=lambda v: f"{int(v):,}", len=len,
        active=active, main=analysis.repeat_rates(active.won_1, active.won_2), biased=analysis.same_day_only(), oth=oth, own=oth(0), costs=oth(1), cmp=followups.comparison(d, other),
        gc={r.comparison: r for r in read("group_contrast").itertuples()}, g7=g[7], g10=g[10], top05=read("top_shares").set_index("top_percent").loc[0.5], lw=lw,
        ld={r.costs: r for r in read("period_length_differences").itertuples() if r.comparison == "158 minus 39 days"}, quit_w=stopped[1], quit_l=stopped[0],
        q=q, rs10=q(.10, "moderate"), b_in=q(.01, "moderate").recall_top_1pct, b_out=(1 - q(.01, "moderate").recall_top_1pct) * 100 / 9900, sens=read("rare_skill_sensitivity"),
        none=lambda m: sim[(sim.market == m) & (sim.days == 30) & (sim.share_skilled == 0)][["winners_repeat", "losers_win"]].iloc[0], att=followups.attrition_scenarios(read("attrition")), tip=followups.tipping_point(read("attrition")), sl=sim[(sim.market == "study-like") & (sim.share_skilled == 0)].iloc[0], R=rare_skill, R_se=sim[[c for c in sim if c.endswith("_se") and "return" not in c]].max().max(),
        btc_s=market.summary(market.load()), sel_kept=steps[steps.kind == "kept"].set_index("step").accounts, sel_missing=steps[steps.category.str.startswith("Missing")].accounts.iloc[0], blank=(active.return_2_bp.isna()).sum())


def cells(name, known):
    """The cells of one notebook and the description of each chart, in order."""
    out, alts = [], []; filled = lambda text: re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m[1], known)), text)
    for part in re.split(r"^%%", Path(f"text/{name}.md").read_text(), flags=re.M)[1:]:
        head, body = part.split("\n", 1); body = body.strip()
        if not head.strip().startswith("code"): out.append(nbf.v4.new_markdown_cell(filled(body))); continue
        out.append(nbf.v4.new_code_cell(body))
        if "alt:" in head: alts.append(filled(head.split("alt:", 1)[1].strip()).replace('"', "&quot;"))
    return out, alts


def mathml(text, kept):
    """Formulas as MathML, which browsers draw without scripts. The exporter would strip them, so each one leaves a marker and goes back in at the end."""
    def one(m):
        html = subprocess.run(["pandoc", "--mathml", "-f", "markdown", "-t", "html"], input=m[0], capture_output=True, text=True, check=True).stdout.strip()
        kept.append(re.sub(r"^<p>|</p>$|<annotation.*?</annotation>", "", html, flags=re.S).replace("\n", " ")); return f"FORMULA{len(kept) - 1:03d}"
    return re.sub(r"\$\$.+?\$\$|(?<![\\\w$])\$[^$\n]+?\$", one, text, flags=re.S)


def page(nb, name, alts):
    """One self-contained page: no scripts, charts inside the file, code folded, links to the other pages."""
    nb = nbf.from_dict(nb); alts, kept = iter(alts), []
    for c in nb.cells:
        if c.cell_type == "markdown": c.source = mathml(c.source, kept)
    html, _ = HTMLExporter(embed_images=True).from_notebook_node(nb)
    html = re.sub(r"<script.*?</script>", "", html, flags=re.S); html = re.sub(r"<title>.*?</title>", f"<title>{PAGES[name]}</title>", html, count=1)
    html = re.sub(r"<img [^>]*?(src=\"[^\"]+\")[^>]*>", lambda m: f'<img alt="{next(alts)}" {m[1]}>', html); assert next(alts, None) is None, "a chart is missing"
    html = re.sub(r'(<div class="jp-Cell-inputWrapper"[^>]*>)(?=\s*<div class="jp-Collapser jp-InputCollapser[^>]*>\s*</div>\s*<div class="jp-InputArea jp-Cell-inputArea">\s*<div class="jp-InputPrompt jp-InputArea-prompt">In)', r'<details class="code"><summary>Code</summary>\1', html)
    html = re.sub(r'(<details class="code">.*?</pre></div>\s*</div>\s*</div>\s*</div>\s*</div>)', r"\1</details>", html, flags=re.S)
    assert html.count("<details") == html.count("</details>") == sum(c.cell_type == "code" for c in nb.cells)
    html = html.replace("</head>", f"<style>{Path('text/page.css').read_text()}</style></head>", 1)
    links = " ".join(f'<a href="{o}.html">{t}</a>' if o != name else f"<span>{t}</span>" for o, t in PAGES.items())
    html = re.sub(r"(<body[^>]*>)", lambda m: f"{m[1]}<nav>{links}</nav>", html, count=1)
    for o in PAGES: html = html.replace(f"<code>{o}.ipynb</code>", f'<a href="{o}.html">notebook {o[1]}</a>')
    Path(name + ".html").write_text(re.sub(r"FORMULA(\d{3})", lambda m: kept[int(m[1])], html))


def build(name, known):
    body, alts = cells(name, known)
    nb = nbf.v4.new_notebook(cells=body, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    for i, c in enumerate(nb.cells): c["id"] = f"c{i:02d}"
    NotebookClient(nb, timeout=300, kernel_name="python3").execute()
    for c in nb.cells: c.metadata.pop("execution", None)
    nbf.write(nb, name + ".ipynb"); page(nb, name, alts); return f"{name}: {len(body)} cells, {len(alts)} charts, no errors"


if __name__ == "__main__":
    known = values()
    with ThreadPoolExecutor(3) as pool: print(*pool.map(lambda name: build(name, known), PAGES), sep="\n")
