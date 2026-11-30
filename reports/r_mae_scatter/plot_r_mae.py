"""Plot saved ASCII metric tables only. Requires numpy and matplotlib.

Run from the repository root:
python reports/r_mae_scatter/plot_r_mae.py
Outputs: PDF, 300-dpi PNG, joined CSV, validation JSON, caption, descriptive summary.
Duplicate keys or inconsistent reference/windows fail validation (no ambiguous join).
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


def parse(path, expected):
    text = path.read_text()
    if not text.lstrip().startswith(expected):
        raise ValueError(f'{path}: expected {expected}')
    ref = re.search(r'\((raw|corrected) reference;[^\n]*?(no lag search)\)', text)
    if not ref:
        raise ValueError(f'{path}: reference/lag declaration missing or unsupported')
    lines = [line for line in text.splitlines() if line.strip().startswith('|')]
    cells = lambda line: [v.strip() for v in line.strip().strip('|').split('|')]
    header = cells(lines[0])
    metadata, recordings = {}, []
    for value in header[1:]:
        m = re.fullmatch(r'(.+?):\s*(.*);\s*([-+\d.eE]+)-([-+\d.eE]+) s', value)
        if not m:
            raise ValueError(f'{path}: cannot parse recording header {value!r}')
        recording, pair, start, end = m.groups()
        if recording in metadata:
            raise ValueError(f'{path}: duplicate recording {recording}')
        metadata[recording] = dict(pair=pair, start=float(start), end=float(end))
        recordings.append(recording)
    entries = {}
    for line in lines[1:]:
        row = cells(line)
        if len(row) != len(header):
            raise ValueError(f'{path}: malformed row {row[0]}')
        for recording, cell in zip(recordings, row[1:]):
            key = (row[0], recording)
            if key in entries:
                raise ValueError(f'{path}: duplicate pipeline/recording {key}')
            value = None if cell in ('N/A', 'NaN', 'nan', '') else float(cell)
            entries[key] = value if value is not None and math.isfinite(value) else None
    return entries, metadata, ref.groups()


def classify(name):
    if name.startswith('Bandpass'):
        family, marker = 'Bandpass', 'o'
    elif name.startswith('Envelope-non-aware'):
        family, marker = 'Non-aware demodulation', 'v'
    elif name.startswith('Envelope-aware'):
        family, marker = 'Envelope-aware demodulation', '^'
    else:
        family = {'funet-v74': 'FUNet v74', 'NeoSSNet tuned-model-v12': 'NeoSSNet v12',
                  'tslnet-v9': 'TSLNet v9'}.get(name)
        if family is None:
            raise ValueError(f'Unrecognized pipeline: {name}')
        return 'ML', family, {'FUNet v74': 's', 'NeoSSNet v12': 'D', 'TSLNet v9': 'P'}[family]
    if '(specialized)' in name:
        group = 'Specialized DSP'
    elif '(control 1B, 200-230 Hz)' in name:
        group = 'Fixed DSP'
    else:
        raise ValueError(f'Unrecognized DSP configuration: {name}')
    return group, family, marker


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--r', type=Path, default=Path('.out/correlation_table.txt'))
    ap.add_argument('--mae', type=Path, default=Path('.out/mae_table.txt'))
    ap.add_argument('--out', type=Path, default=Path('reports/r_mae_scatter'))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    r, rm, rr = parse(args.r, 'Pearson R')
    mae, mm, mr = parse(args.mae, 'MAE (bpm)')
    if rr != mr:
        raise ValueError('Reference/lag declarations do not match')
    for recording in rm.keys() & mm.keys():
        if rm[recording] != mm[recording]:
            raise ValueError(f'Mismatched window or specialized-pair metadata: {recording}')
    missing, unmatched, joined = [], [], []
    for key in sorted(r.keys() | mae.keys()):
        if key not in r or key not in mae:
            unmatched.append(dict(pipeline=key[0], recording=key[1], absent_from='R' if key not in r else 'MAE'))
            continue
        if r[key] is None or mae[key] is None:
            missing.append(dict(pipeline=key[0], recording=key[1], r=r[key], mae=mae[key]))
            continue
        if not -1 <= r[key] <= 1 or mae[key] < 0:
            raise ValueError(f'Out-of-range metric at {key}')
        group, family, marker = classify(key[0])
        meta = rm[key[1]]
        joined.append(dict(pipeline=key[0], recording=key[1], pearson_r=r[key], mae_bpm=mae[key],
                           group=group, family=family, marker=marker, reference=rr[0],
                           lag_optimized=False, window_start_s=meta['start'], window_end_s=meta['end'],
                           specialized_pair=meta['pair']))
    if not joined:
        raise ValueError('No complete metric pairs')
    audit = dict(complete_pairs=len(joined), recordings=len({x['recording'] for x in joined}),
                 pipelines=len({x['pipeline'] for x in joined}), expected_current_batch=117,
                 matches_expected_current_batch=len(joined)==117, duplicate_entries=[],
                 missing=missing, unmatched=unmatched, reference=rr[0], lag_optimized=False,
                 input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.r,args.mae)})
    (args.out/'validation.json').write_text(json.dumps(audit, indent=2)+'\n')
    with (args.out/'joined_metrics.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(joined[0])); writer.writeheader(); writer.writerows(joined)
    # Freeze the exact input tables alongside the figure for reproducibility.
    for source, name in ((args.r,'input_correlation_table.txt'),(args.mae,'input_mae_table.txt')):
        (args.out/name).write_text(source.read_text())
    colors={'Fixed DSP':'#0072B2','Specialized DSP':'#D55E00','ML':'#009E73'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.8})
    fig, ax=plt.subplots(figsize=(11.8,8.6))
    fig.subplots_adjust(left=.09,right=.97,top=.86,bottom=.29)
    ymax=max(x['mae_bpm'] for x in joined)
    xmin=min(-.35,min(x['pearson_r'] for x in joined)-.08)
    def scatter(axis, size):
        for pipeline in sorted({x['pipeline'] for x in joined}):
            rows=[x for x in joined if x['pipeline']==pipeline]
            axis.scatter([x['pearson_r'] for x in rows],[x['mae_bpm'] for x in rows],
                         s=size,c=colors[rows[0]['group']],marker=rows[0]['marker'],
                         alpha=.70,edgecolors='white',linewidths=.45,zorder=3)
        axis.grid(color='#dddddd',linewidth=.55,zorder=0)
    scatter(ax,55)
    ax.set(xlim=(xmin,1),ylim=(0,max(15,ymax*1.12)),xlabel='Pearson correlation, R',ylabel='Mean absolute error (BPM)')
    ax.axvline(0,color='#888888',lw=.8,ls=':',zorder=1)
    fig.text(.09,.955,'Heart-rate agreement across pipelines and recordings',fontsize=16,weight='bold')
    fig.text(.09,.922,f"{len(joined)} paired results · {audit['recordings']} recordings · {audit['pipelines']} pipelines · {rr[0]} reference",fontsize=11,color='#555555')
    inset=None
    if ymax>30:
        inset=ax.inset_axes([.54,.43,.44,.51])
        scatter(inset,32)
        inset.set(xlim=(xmin,1),ylim=(0,10))
        inset.set_title(f'Zoom: R {xmin:.2f}–1.00; MAE 0–10 BPM',fontsize=9,pad=7)
        inset.tick_params(labelsize=8)
        ax.add_patch(Rectangle((xmin,0),1-xmin,10,fill=False,edgecolor='#777777',ls='--',lw=.8))
    # Three deterministic main-panel labels: largest failure in each group.
    for group, offset in [('Fixed DSP',(8,9)),('Specialized DSP',(8,8)),('ML',(8,8))]:
        row=max((x for x in joined if x['group']==group),key=lambda x:x['mae_bpm'])
        ax.annotate(row['recording'],(row['pearson_r'],row['mae_bpm']),xytext=offset,
                    textcoords='offset points',fontsize=8,color=colors[group],
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1.5))
    if inset is not None:
        row=min(joined,key=lambda x:x['mae_bpm'])
        inset.annotate(row['recording'],(row['pearson_r'],row['mae_bpm']),xytext=(-25,-16),
                       textcoords='offset points',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.6))
    group_handles=[Line2D([],[],marker='o',ls='',color=c,label=g,markersize=7) for g,c in colors.items()]
    fig.legend(handles=group_handles,loc='upper left',bbox_to_anchor=(.085,.895),ncol=3,frameon=False)
    marker_items=[('o','Bandpass'),('^','Envelope-aware'),('v','Non-aware'),('s','FUNet v74'),('D','NeoSSNet v12'),('P','TSLNet v9')]
    fig.legend(handles=[Line2D([],[],marker=m,ls='',color='#555555',label=label,markersize=6) for m,label in marker_items],
               loc='upper left',bbox_to_anchor=(.085,.25),ncol=3,frameon=False,columnspacing=2.5)
    caption=(f"Each point is one pipeline–recording result ({len(joined)} complete pairs from {audit['pipelines']} pipelines and "
             f"{audit['recordings']} recordings). Pearson R and MAE are transcribed from the saved tables using the {rr[0]} "
             "reference; lag was not optimized (tables specify no lag search). Fixed DSP uses fiber 1B, 200–230 Hz; "
             "specialized DSP uses the recording-specific pair. Colors identify groups and shapes identify methods. "
             "The main axes are linear and retain all outliers; the inset expands MAE 0–10 BPM at the indicated R bounds. "
             "No jitter or fitted trend is applied. Values retain the tables’ two-decimal precision. Each recording contributes "
             "multiple pipeline results, so points are not independent observations. Windows vary across recordings and match "
             "between the two input tables. Lower-right indicates higher correlation and lower error.")
    fig.text(.09,.155,textwrap.fill(caption,145),ha='left',va='top',fontsize=8.1,linespacing=1.35)
    fig.savefig(args.out/'r_mae_scatter.pdf')
    fig.savefig(args.out/'r_mae_scatter.png',dpi=300)
    plt.close(fig)
    (args.out/'caption.txt').write_text(caption+'\n')
    summary={'mae_range':[min(x['mae_bpm'] for x in joined),ymax],
             'r_range':[min(x['pearson_r'] for x in joined),max(x['pearson_r'] for x in joined)],
             'largest_errors':sorted(joined,key=lambda x:x['mae_bpm'],reverse=True)[:6],
             'low_error_low_r':[x for x in joined if x['mae_bpm']<6 and x['pearson_r']<.3]}
    (args.out/'descriptive_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(audit,indent=2))
    print('MAE range:',summary['mae_range'],'R range:',summary['r_range'])
    print('Examples of low MAE with low R:',[(x['recording'],x['family'],x['pearson_r'],x['mae_bpm']) for x in summary['low_error_low_r']])


if __name__=='__main__':
    main()
