"""Portable CSV and standalone HTML reports, generated from measured events."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path


def write_report(directory):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    events = json.loads((directory / "events.json").read_text())
    columns = ["trial_id", "budget", "validation_nll", "validation_perplexity", "added_steps",
               "added_target_tokens", "added_train_seconds", "trainable", "params"]
    with (directory / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in events:
            writer.writerow({k: json.dumps(row[k], sort_keys=True) if isinstance(row[k], dict)
                             else row[k] for k in columns})
    trs = []
    for row in events:
        values = [row[k] for k in columns]
        cells = "".join(f"<td>{html.escape(f'{v:.5f}' if isinstance(v, float) else str(v))}</td>" for v in values)
        trs.append(f"<tr data-budget='{row['budget']}'>{cells}</tr>")
    best = summary["best"]
    content = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>LLM Tuning · Study</title>
<style>body{font:16px/1.6 system-ui;margin:0;background:#101721;color:#e6edf4}main{max-width:1280px;margin:auto;padding:40px 24px}
h1{font-size:42px;margin:8px 0}small{color:#8ba4bc}.cards{display:flex;flex-wrap:wrap;gap:16px;margin:24px 0}
.card{background:#1b2736;border:1px solid #32455b;padding:16px 24px;border-radius:10px}.card strong{font-size:25px;display:block;color:#88d5c4}
table{border-collapse:collapse;font-size:13px;width:100%}td,th{text-align:left;border-bottom:1px solid #32455b;padding:10px}
th{background:#1b2736;white-space:nowrap}.scroll{overflow:auto}button,input{font:inherit}button{padding:8px 14px;background:#88d5c4;border:0;border-radius:5px;margin:10px 0;cursor:pointer}
p{max-width:900px}.muted{color:#a5b9cd}</style><main><small>LLM-TUNING / MEASURED STUDY</small>"""
    content += f"<h1>{html.escape(summary['method'])} search</h1>"
    content += "<p class='muted'>Validation negative log-likelihood drives selection. Only full-budget states are eligible to win. The test split is untouched by this study.</p><div class='cards'>"
    for label, value in [("Best validation NLL", f"{best['validation_nll']:.4f}"),
                         ("Configurations", summary["trials"]),
                         ("Optimizer updates", summary["optimizer_updates"]),
                         ("Training seconds", f"{summary['train_seconds']:.2f}")]:
        content += f"<div class='card'><small>{label}</small><strong>{value}</strong></div>"
    content += f"</div><p>Winner: <b>{html.escape(best['trial_id'])}</b> · {html.escape(str(best['params']))}</p>"
    content += f"<label><input id='final' type='checkbox'> Show only full budget ({best['budget']} updates)</label> "
    content += "<button id='sort'>Sort by validation loss</button><div class='scroll'><table><thead><tr>"
    content += "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    content += "</tr></thead><tbody>" + "".join(trs) + "</tbody></table></div>"
    content += "<p class='muted'>Cost columns show additional work at each rung, so resumed trials are not double-counted. Fixed update budgets can involve different token counts or model costs. Tiny synthetic experiments do not establish a universally superior tuning method.</p>"
    content += f"""<script>
document.getElementById('final').onchange=e=>document.querySelectorAll('tbody tr').forEach(r=>r.hidden=e.target.checked&&Number(r.dataset.budget)!=={best['budget']});
document.getElementById('sort').onclick=()=>{{const b=document.querySelector('tbody');[...b.children].sort((a,c)=>Number(a.children[2].textContent)-Number(c.children[2].textContent)).forEach(r=>b.appendChild(r));}};
</script></main></html>"""
    (directory / "report.html").write_text(content, encoding="utf-8")
    return directory / "report.html"
