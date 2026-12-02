"""Generate notebooks/01_eda.ipynb (run via `make eda`, which also executes it)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# 01 — Exploratory data analysis (OULAD)

Narrative EDA for *The Advisor's Monday*: courses, students, clicks, forum activity and assessments.
All dates are days relative to the presentation start. The label is **at-risk = Fail or Withdrawn**.""")
code("""import sys, os
sys.path.insert(0, os.path.abspath('..'))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.load import load_tables, KEY, PRES
from src.cutoffs import compute_cutoffs, label_from_result
pd.set_option('display.width', 160)
t = load_tables('../data/raw', '../data/cache', verbose=True)""")

md("## Courses\n22 module-presentations (7 modules × up to 4 presentations: B = February start, J = October start).")
code("""c = t['courses'].copy()
c['midterm_cutoff'] = compute_cutoffs(t, 'midterm').reindex(pd.MultiIndex.from_frame(c[PRES])).to_numpy()
c['n_students'] = t['info'].groupby(PRES).size().reindex(pd.MultiIndex.from_frame(c[PRES])).to_numpy()
c.sort_values(PRES)""")

md("## Students and outcomes")
code("""info = t['info']
print(info['final_result'].value_counts(normalize=True).round(3))
info['at_risk'] = label_from_result(info['final_result'])
info.groupby('code_module')['at_risk'].agg(['size','mean']).round(3)""")
code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ['imd_band', 'age_band', 'highest_education']):
    info.groupby(col)['at_risk'].mean().plot.bar(ax=ax, color='#4C72B0')
    ax.set_title(f'At-risk rate by {col}'); ax.set_ylabel('at-risk rate')
plt.tight_layout()""")

md("## Clicks (VLE)\nDaily clicks aggregated over all students, and per-student totals by final result.")
code("""clk = t['clicks']
daily = clk.groupby('date')['sum_click'].sum()
ax = daily.plot(figsize=(12, 3), title='Total clicks per day (all presentations)')
ax.axvline(0, color='k', ls='--', lw=0.8); ax.set_xlabel('day')""")
code("""tot = clk.groupby(KEY)['sum_click'].sum().rename('clicks')
d = info.set_index(KEY).join(tot).fillna({'clicks': 0})
d.groupby('final_result')['clicks'].describe().round(0)""")
code("""wk = clk.assign(week=clk['date'] // 7).merge(info[KEY + ['final_result']], on=KEY)
w = wk.groupby(['final_result', 'week'])['sum_click'].sum() / info.groupby('final_result').size()
ax = w.unstack(0).loc[-3:38].plot(figsize=(12, 4), title='Mean weekly clicks per student by final result')
ax.set_ylabel('clicks / student')""")
code("""at = clk.groupby('activity_type')['sum_click'].sum().sort_values(ascending=False)
(at / at.sum()).round(3).head(12)""")

md("## Forum (forumng)\nOULAD records forum *clicks* only — no posts or reply structure.")
code("""f = clk[clk['activity_type'] == 'forumng'].groupby(KEY)['sum_click'].sum().rename('forum')
d = d.join(f).fillna({'forum': 0})
d['forum_share'] = np.where(d['clicks'] > 0, d['forum'] / d['clicks'].clip(lower=1), 0)
d.groupby('final_result')[['forum', 'forum_share']].median().round(3)""")

md("## Assessments\nTMAs (tutor-marked), CMAs (computer-marked) and the final Exam (excluded from features).")
code("""a = t['assess']
print(a.groupby('assessment_type').agg(n=('id_assessment', 'size'), mean_weight=('weight', 'mean')))
s = t['sassess'].merge(a, on='id_assessment')
s = s.merge(info[KEY + ['final_result']], on=KEY)
s['days_late'] = s['date_submitted'] - s['date']
s[s.assessment_type != 'Exam'].groupby('final_result')[['score', 'days_late']].median()""")
code("""fig, ax = plt.subplots(figsize=(8, 4))
for r, g in s[s.assessment_type == 'TMA'].groupby('final_result'):
    ax.hist(g['score'].dropna(), bins=40, histtype='step', density=True, label=r)
ax.set_title('TMA score distribution by final result'); ax.legend(); ax.set_xlabel('score')""")

md("""## Takeaways
* At-risk (Fail + Withdrawn) is the majority of all registrations (~53%), but many withdrawals happen before the midterm and are removed from the midterm population, so the class balance shifts toward ~37% at-risk.
* At-risk students click far less, and the gap opens within the first weeks.
* Forum activity is a large share of clicks and differs by outcome; we have clicks only, so no network analysis.
* TMA scores separate passers from failers clearly; missing submissions (score 0 here) are a strong signal.""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, Path(__file__).with_name("01_eda.ipynb"))
print("wrote notebooks/01_eda.ipynb")
