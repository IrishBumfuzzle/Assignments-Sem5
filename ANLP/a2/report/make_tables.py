#!/usr/bin/env python3
"""Generate the report's LaTeX result tables from results/.

Every number in the report comes from here, so a rerun of any part updates the
tables by re-running this script -- no hand-copied figures.

    python report/make_tables.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "tables"
OUT.mkdir(exist_ok=True)

P1 = ["dense", "moe_top1", "moe_top2", "moe_shared1_routed1", "moe_top2_wide"]
P2 = ["adamw", "nadamw", "lion", "muon", "sophia"]
NICE = {
    "dense": "1. Dense MLP", "moe_top1": "2. MoE 4e, top-1",
    "moe_top2": "3. MoE 4e, top-2",
    "moe_shared1_routed1": "4. 1 shared + 3 routed, top-1",
    "moe_top2_wide": "5. MoE 4e, top-2 (wide)",
    "adamw": "AdamW", "nadamw": "NAdamW", "lion": "Lion",
    "muon": "Muon", "sophia": "Sophia",
}


def esc(s):
    return str(s).replace("_", r"\_")


def write(name, body):
    (OUT / name).write_text(body)
    print(f"  wrote tables/{name}")


P1_RUN = "part1_lr2p8e-3"   # final Part 1 runs (results/part1 = superseded lr 0.008)
P2_RUN = "part2_full"       # final Part 2 runs (full corpus)


def part1_lr():
    """Final ppl/BLEU per variant at the old (0.008) vs rescaled (2.8e-3) lr."""
    L = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"& \multicolumn{2}{c}{lr $8\times10^{-3}$} & \multicolumn{2}{c}{lr $2.8\times10^{-3}$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"FFN variant & Target ppl & BLEU & Target ppl & BLEU \\", r"\midrule"]
    n = 0
    for v in P1:
        a, b = (ROOT / "results/part1" / v / "result.json", ROOT / "results" / P1_RUN / v / "result.json")
        if not (a.exists() and b.exists()):
            continue
        fa, fb = json.loads(a.read_text())["final"], json.loads(b.read_text())["final"]
        L.append(f"{NICE[v]} & {fa['ppl']:.2f} & {fa['bleu_100']:.2f} & "
                 f"{fb['ppl']:.2f} & {fb['bleu_100']:.2f} " + r"\\")
        n += 1
    if n:
        L += [r"\bottomrule", r"\end{tabular}"]
        write("part1_lr.tex", "\n".join(L) + "\n")


def part1():
    rows = []
    for v in P1:
        p = ROOT / "results" / P1_RUN / v / "result.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        c, f = r["params"], r["final"]
        rows.append((NICE[v], c["total_params"], c["active_params"],
                     f["ppl"], f["bleu_100"]))
    if not rows:
        return
    best_ppl = min(r[3] for r in rows)
    best_bleu = max(r[4] for r in rows)
    L = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"FFN variant & Total params & Active params & Target ppl & BLEU \\",
         r"\midrule"]
    for n, t, a, ppl, bl in rows:
        ps = rf"\textbf{{{ppl:.2f}}}" if ppl == best_ppl else f"{ppl:.2f}"
        bs = rf"\textbf{{{bl:.2f}}}" if bl == best_bleu else f"{bl:.2f}"
        L.append(f"{n} & {t:,} & {a:,} & {ps} & {bs} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("part1_variants.tex", "\n".join(L) + "\n")


def part2():
    a_p = ROOT / "results/part2/summary.json"
    b_p = ROOT / "results/part2_b32/summary.json"
    if not (a_p.exists() and b_p.exists()):
        return
    a, b = json.loads(a_p.read_text()), json.loads(b_p.read_text())
    order = sorted(b, key=lambda k: b[k]["val_loss"])
    # Human-subset batch sweep: both runs share the same eval bank and budget.
    sa, sb = a["adamw"]["steps"], b["adamw"]["steps"]
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         rf"& \multicolumn{{2}}{{c}}{{Batch 256 ({sa:,} steps)}} & \multicolumn{{2}}{{c}}{{Batch 32 ({sb:,} steps)}} & \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Optimizer & Val loss & BLEU & Val loss & BLEU & $\Delta$ val \\",
         r"\midrule"]
    for k in order:
        d = b[k]["val_loss"] - a[k]["val_loss"]
        L.append(f"{NICE[k]} & {a[k]['val_loss']:.4f} & {a[k]['bleu_100']:.4f} & "
                 f"{b[k]['val_loss']:.4f} & {b[k]['bleu_100']:.4f} & {d:+.3f} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("part2_sweep.tex", "\n".join(L) + "\n")

    # Throughput is wall-clock, from scripts/throughput_from_logs.py; the
    # tok/s logged during training was unsynchronized and overstated Sophia ~5x.
    f_p = ROOT / "results" / P2_RUN / "summary.json"
    if not f_p.exists():
        return
    b = json.loads(f_p.read_text())
    order = sorted(b, key=lambda k: b[k]["val_loss"])
    tp_p = ROOT / "results" / P2_RUN / "throughput.json"
    tp = json.loads(tp_p.read_text()) if tp_p.exists() else None
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Optimizer & Val loss & BLEU & Batch & Steps & Tokens/s \\", r"\midrule"]
    for k in order:
        v = b[k]
        # train.py now syncs CUDA around each step, so avg tok/s is wall-clock
        # (eval excluded); throughput.json, when present, is the log-derived check.
        tps = f"{(tp[k]['tokens_per_sec'] if tp else v['avg_tokens_per_sec']):,.0f}"
        batch = tp[k]["batch"] if tp else (8 if k == "sophia" else 32)
        L.append(f"{NICE[k]} & {v['val_loss']:.4f} & {v['bleu_100']:.4f} & "
                 f"{batch} & {v['steps']:,} & {tps} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("part2_final.tex", "\n".join(L) + "\n")


def part3():
    p = ROOT / "results/part3/results.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    cols = [("token_precision", "P"), ("token_recall", "R"), ("token_f1", "F1"),
            ("token_accuracy", "Acc"), ("first_sentence_coverage", "Sent.cov"),
            ("self_perplexity", "Self-ppl")]
    cols = [(k, h) for k, h in cols if k in rows[0]]
    L = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
         "Strategy & " + " & ".join(h for _, h in cols) + r" \\", r"\midrule"]
    for r in rows:
        L.append(esc(r["strategy"]) + " & "
                 + " & ".join(f"{float(r[k]):.4f}" for k, _ in cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("part3_strategies.tex", "\n".join(L) + "\n")

    t = ROOT / "results/part3/beam_timing.csv"
    if t.exists():
        rows = list(csv.DictReader(t.open()))
        base = float(rows[0]["median_sec_per_story"])
        L = [r"\begin{tabular}{rrrr}", r"\toprule",
             r"Beam width & Median s/story & Total s/pass & Relative \\", r"\midrule"]
        for r in rows:
            m = float(r["median_sec_per_story"])
            L.append(f"{r['beam_width']} & {m:.4f} & "
                     f"{float(r['total_sec_per_pass']):.2f} & {m/base:.2f}$\\times$ " + r"\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        write("part3_timing.tex", "\n".join(L) + "\n")


def part3_repetition():
    """Repetition / diversity over the saved sample generations.

    rep-4: fraction of word 4-grams in a generation that repeat an earlier
    4-gram in the same generation (0 = no loops). distinct-2: unique word
    bigrams / total bigrams. Both are averaged over the stories in each
    samples_*.txt file.
    """
    import re
    p = ROOT / "results/part3/results.csv"
    if not p.exists():
        return
    strategies = [r["strategy"] for r in csv.DictReader(p.open())]
    L = [r"\begin{tabular}{lrrr}", r"\toprule",
         r"Strategy & Stories & Rep-4 $\downarrow$ & Distinct-2 $\uparrow$ \\", r"\midrule"]
    for s in strategies:
        f = ROOT / "results/part3" / f"samples_{s}.txt"
        if not f.exists():
            continue
        gens = re.findall(r"GENERATED:[ \t]*(.*?)(?=\n--- story|\Z)", f.read_text(), re.S)
        rep, d2 = [], []
        for g in gens:
            w = g.split()
            ng = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
            bg = [tuple(w[i:i + 2]) for i in range(len(w) - 1)]
            if ng:
                rep.append(1 - len(set(ng)) / len(ng))
            if bg:
                d2.append(len(set(bg)) / len(bg))
        L.append(f"{esc(s)} & {len(gens)} & {sum(rep)/len(rep):.3f} & "
                 f"{sum(d2)/len(d2):.3f} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("part3_repetition.tex", "\n".join(L) + "\n")


def part1_specialisation():
    """Per-layer KL(vi || ja) between the two languages' expert distributions.

    0 means the router treats both source languages identically; larger means
    an expert is preferred for one language over the other.
    """
    import numpy as np
    try:
        import torch
    except ImportError:
        return
    variants = [v for v in P1 if (ROOT / "results" / P1_RUN / v / "expert_usage.pt").exists()]
    if not variants:
        return
    per, ent = {}, {}
    n_layers = 0
    for v in variants:
        u = torch.load(ROOT / "results" / P1_RUN / v / "expert_usage.pt", weights_only=False)
        langs = sorted(u["usage"]); n_layers = u["n_layers"]; nE = u["n_experts"]
        kls = []
        for l in range(n_layers):
            q = np.stack([u["usage"][g][l].numpy().astype(np.float64) for g in langs])
            q = q / q.sum(1, keepdims=True)
            kls.append(float((q[0] * np.log((q[0] + 1e-12) / (q[1] + 1e-12))).sum()))
        per[v] = kls
        tot = np.stack([u["usage"][g].numpy().astype(np.float64).sum(0) for g in langs]).sum(0)
        tot = tot / tot.sum()
        ent[v] = float(-(tot * np.log(tot + 1e-12)).sum()) / float(np.log(nE))

    L = [r"\begin{tabular}{l" + "r" * (n_layers + 1) + "}", r"\toprule",
         "Variant & " + " & ".join(f"L{l}" for l in range(n_layers))
         + r" & Routing entropy \\", r"\midrule"]
    for v in variants:
        L.append(NICE[v] + " & " + " & ".join(f"{k:.3f}" for k in per[v])
                 + f" & {100*ent[v]:.1f}\\%" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("part1_specialisation.tex", "\n".join(L) + "\n")


if __name__ == "__main__":
    print("generating tables from results/ ...")
    part1(); part1_lr(); part1_specialisation(); part2(); part3(); part3_repetition()
    print("done")
