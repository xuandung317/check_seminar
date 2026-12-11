"""Display context-budgeting evaluation reports."""
from __future__ import annotations

from typing import Any


def print_summary_table(report: dict[str, Any]) -> None:
    adapt = report.get("adaptive_budgets", {})
    adapt_s = f"{adapt.get('easy', '-')}/{adapt.get('medium', '-')}/{adapt.get('hard', '-')}"
    first_ov = next(iter(report.get("summaries", {}).values()), {}).get("overall", {})
    art_rec = first_ov.get("candidate_article_recall")
    art_rec_s = f" | E0 ArtRec={art_rec:.1%}" if isinstance(art_rec, (int, float)) else ""

    print("=" * 84)
    print(f"E1 CONTEXT BUDGETING (N={report['n_questions']} | fixed={report['fixed_context_tokens']} | adaptive={adapt_s}{art_rec_s})")
    print("=" * 84)
    hdr = f"{'Policy':<7} | {'CER':>6} | {'MEC':>6} | {'ParRec':>6} | {'EOR':>6} | {'CtxTok':>7} | {'InTok':>7} | {'Save%':>6}"
    print(hdr)
    print("-" * len(hdr))
    for p, summ in report["summaries"].items():
        ov = summ["overall"]
        cer = ov["cer"]["mean"]
        mec = ov["mec"]["mean"]
        par = ov.get("parent_scope_recall")
        eor = ov.get("eor")
        ctx_t = ov["context_tokens"]["mean"]
        in_t = ov["input_tokens_total"]["mean"]
        sav = ov.get("token_saving_rate")
        par_s = f"{par:.3f}" if par is not None else "  n/a"
        eor_s = f"{eor:.3f}" if eor is not None else "  n/a"
        sav_s = f"{sav*100:5.1f}%" if sav is not None else "   n/a"
        print(f"{p:<7} | {cer:6.4f} | {mec:6.4f} | {par_s:>6} | {eor_s:>6} | {ctx_t:7.1f} | {in_t:7.1f} | {sav_s:>6}")

    if report.get("difficulty_estimator"):
        for p, st in report["difficulty_estimator"].items():
            pc = st.get("per_class", {})
            cls_s = ", ".join(
                f"{c}={pc[c]['tp']}/{pc[c]['support']}" for c in ("easy", "medium", "hard") if c in pc
            )
            print(f"\n{p} Difficulty: acc={st['runtime_difficulty_accuracy']:.1%}, macro_f1={st['macro_f1']:.3f} ({cls_s})")

    label_map = {
        "cer": "CER",
        "mec": "MEC",
        "input_tokens_total": "InTok",
        "article_citation_f1": "ArtCit",
        "granular_citation_f1": "GrnCit",
        "ttft_ms": "TTFT",
    }
    print("Paired (B - A):")
    for key, entries in report["comparisons"].items():
        if key == "RQ3_non_inferiority":
            status = "PASS" if entries["passed"] else "FAIL"
            ci = entries["quality_delta_ci95"]
            print(
                f"  RQ3 ({entries['quality_metric'].upper()}, d={entries['delta_margin']}): {status} "
                f"(CI=[{ci[0]:+.4f}, {ci[1]:+.4f}], dTok={entries['token_delta_mean']:+.1f})"
            )
            continue
        shown = [e for e in entries if e["metric"] != "context_tokens"]
        parts = [
            f"{label_map.get(e['metric'], e['metric'])}={e['mean_delta']:+.4f} (p={e['p_value_holm']:.4f})"
            if e["metric"] not in ("input_tokens_total", "ttft_ms")
            else f"{label_map.get(e['metric'], e['metric'])}={e['mean_delta']:+.1f} (p={e['p_value_holm']:.4f})"
            for e in shown
        ]
        print(f"  {key.replace('_', ' ')}: " + ", ".join(parts))
