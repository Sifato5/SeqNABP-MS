import os
import json
import argparse
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, log_loss

from .model import SeqNABPMS
from .data_utils import EmbDataset, collate
from .train import compute_fused_probs
from .utils import config, seed_all, device


def compute_ece_mce(y_true, probs, n_bins=10):
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_stats = []

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(accuracies[mask]))
            conf = float(np.mean(confidences[mask]))
            gap = abs(acc - conf)
            ece += (cnt / len(y_true)) * gap
            mce = max(mce, gap)
        else:
            acc, conf = np.nan, (lo + hi) / 2.0
        bin_stats.append({
            "bin_center": (lo + hi) / 2.0,
            "acc": acc,
            "conf": conf,
            "prop": cnt / len(y_true)
        })
    return float(ece), float(mce), pd.DataFrame(bin_stats)


def compute_brier(y_true, probs):
    oh = np.eye(probs.shape[1])[y_true]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def compute_risk_coverage(y_true, probs):
    conf = np.max(probs, axis=1)
    err = (np.argmax(probs, axis=1) != y_true).astype(float)
    order = np.argsort(-conf)
    err_sorted = err[order]
    n = len(y_true)
    coverages = np.arange(1, n + 1) / n
    risks = np.cumsum(err_sorted) / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risks, coverages))
    return coverages, risks, aurc


def apply_temp(probs, T, eps=1e-12):
    log_p = np.log(np.clip(probs, eps, 1.0)) / float(T)
    log_p -= np.max(log_p, axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / np.sum(exp_p, axis=1, keepdims=True)


def fit_temperature_on_val(val_probs, val_y):
    def nll_obj(t_arr):
        T = t_arr[0]
        if T <= 1e-3:
            return 1e9
        cal_p = apply_temp(val_probs, T)
        return float(log_loss(val_y, cal_p, labels=[0, 1, 2, 3]))

    res = minimize(
        nll_obj, x0=[1.0], bounds=[(0.05, 10.0)], method="L-BFGS-B"
    )
    return float(res.x[0])


def predict_loader(model, loader, dev):
    model.eval()
    ys, ps, pids_out = [], [], []
    with torch.no_grad():
        for x, m, yb, pid_b in loader:
            o = model(x.to(dev), m.to(dev))
            pf = compute_fused_probs(o)
            ps.extend(pf.cpu().numpy())
            ys.extend(yb.tolist())
            pids_out.extend(pid_b)
    return (
        np.asarray(ys, dtype=np.int64),
        np.asarray(ps, dtype=np.float64),
        pids_out
    )


def plot_calibration_curves(y_all, p_uncal, p_cal, save_pdf):
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    sns.set_style("whitegrid")

    ece_u, _, bins_u = compute_ece_mce(y_all, p_uncal)
    ece_c, _, bins_c = compute_ece_mce(y_all, p_cal)
    bs_u = compute_brier(y_all, p_uncal)
    bs_c = compute_brier(y_all, p_cal)
    cov_u, risk_u, aurc_u = compute_risk_coverage(y_all, p_uncal)
    cov_c, risk_c, aurc_c = compute_risk_coverage(y_all, p_cal)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))

    ax1_bar = ax1.twinx()
    ax1_bar.bar(
        bins_c["bin_center"], bins_c["prop"], width=0.08,
        color="#bdc3c7", alpha=0.35, zorder=1
    )
    ax1_bar.set_ylabel("Proportion of Samples", fontsize=10, color="#7f8c8d")
    ax1_bar.set_ylim(0, 1.05)
    ax1_bar.grid(False)

    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.1, label="Perfect Calibration")
    vu = bins_u.dropna(subset=["acc"])
    vc = bins_c.dropna(subset=["acc"])
    ax1.plot(
        vu["conf"], vu["acc"], "o-", color="#e67e22", linewidth=1.8,
        markersize=6, label=f"Uncalibrated (ECE={ece_u:.4f}, Brier={bs_u:.4f})"
    )
    ax1.plot(
        vc["conf"], vc["acc"], "s-", color="#2980b9", linewidth=1.8,
        markersize=6, label=f"Temp-Scaled (ECE={ece_c:.4f}, Brier={bs_c:.4f})"
    )
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("Mean Predicted Confidence", fontsize=10.5)
    ax1.set_ylabel("Empirical Accuracy", fontsize=10.5)
    ax1.set_title("(a) Reliability Diagram", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)

    ax2.plot(
        cov_u * 100, risk_u * 100, "--", color="#e67e22", linewidth=1.6,
        label=f"Uncalibrated (AURC={aurc_u:.4f})"
    )
    ax2.plot(
        cov_c * 100, risk_c * 100, "-", color="#2980b9", linewidth=2.0,
        label=f"Temp-Scaled (AURC={aurc_c:.4f})"
    )

    for cov_pt, dx, dy in [(1.0, -35, -18), (0.8, -28, 12), (0.6, -25, 12)]:
        idx = min(int(round(cov_pt * len(y_all))) - 1, len(y_all) - 1)
        rx, ry = cov_c[idx] * 100, risk_c[idx] * 100
        ax2.scatter([rx], [ry], color="#111111", s=28, zorder=5)
        ax2.annotate(
            f"Cov {int(cov_pt*100)}%\nRisk {ry:.1f}%",
            xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.2, fontweight="bold"
        )

    ax2.set_xlim(15, 103)
    ax2.set_ylim(0, max(risk_u[int(0.15*len(y_all)):]) * 115)
    ax2.set_xlabel("Coverage (% of Retained Test Proteins)", fontsize=10.5)
    ax2.set_ylabel("Selective Risk / Error Rate (%)", fontsize=10.5)
    ax2.set_title("(b) Selective Risk-Coverage Curve", fontsize=11.5,
                  fontweight="bold")
    ax2.legend(loc="upper left", fontsize=9.0, frameon=True)

    plt.tight_layout(pad=1.8)
    plt.savefig(save_pdf, format="pdf", bbox_inches="tight")
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.json")
    a = p.parse_args()

    c = config(a.config)
    seed_all(c["seed"])
    dev = device()

    sf_path = c["embedding_file"]
    if sf_path.endswith(".pt"):
        sf_path = sf_path.rsplit(".", 1)[0] + ".safetensors"
    meta_path = sf_path.replace(".safetensors", "_metadata.json")
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    pids = np.array(list(metadata.keys()))
    y = np.array([int(metadata[p]["label"]) for p in pids])

    missing = [
        p for p in pids
        if "cluster_id" not in metadata[p]
        or metadata[p]["cluster_id"] is None
        or str(metadata[p]["cluster_id"]).strip() == ""
    ]
    if missing:
        raise ValueError(
            f"Missing cluster_id for {len(missing)} proteins; "
            "cluster_id is required for homology-grouped calibration."
        )

    groups = np.array([str(metadata[p]["cluster_id"]) for p in pids])
    outer_cv = StratifiedGroupKFold(
        n_splits=c["n_splits"], shuffle=True, random_state=c["seed"]
    )
    outer_splits = list(outer_cv.split(np.zeros(len(y)), y, groups))

    out_dir = c["output_dir"]
    all_y_test, all_p_uncal, all_p_cal, fold_temps = [], [], [], []
    oof_rows = []

    for fold, (tr_idx, te_idx) in enumerate(outer_splits, 1):
        tr_pids, te_pids = pids[tr_idx], pids[te_idx]
        tr_y, tr_g = y[tr_idx], groups[tr_idx]

        inner_cv = StratifiedGroupKFold(
            n_splits=8, shuffle=True, random_state=int(c["seed"]) + fold
        )
        _, stop_idx = next(inner_cv.split(np.zeros(len(tr_pids)), tr_y, tr_g))
        val_pids = tr_pids[stop_idx]

        ckpt = torch.load(
            os.path.join(out_dir, f"fold_{fold}.pt"),
            map_location=dev, weights_only=True
        )
        model = SeqNABPMS(
            ckpt["input_dim"], c["hidden_dim"], c["num_heads"], c["dropout"]
        ).to(dev)
        model.load_state_dict(ckpt["model_state"])

        val_loader = DataLoader(
            EmbDataset(sf_path, metadata, val_pids),
            batch_size=c["batch_size"], shuffle=False, collate_fn=collate
        )
        test_loader = DataLoader(
            EmbDataset(sf_path, metadata, te_pids),
            batch_size=c["batch_size"], shuffle=False, collate_fn=collate
        )

        vy, vp, _ = predict_loader(model, val_loader, dev)
        ty, tp, te_ids_ordered = predict_loader(model, test_loader, dev)

        T_k = fit_temperature_on_val(vp, vy)
        tp_cal = apply_temp(tp, T_k)

        fold_temps.append({
            "Fold": f"Fold {fold}",
            "Inner_Val_Samples": len(val_pids),
            "Outer_Test_Samples": len(te_pids),
            "Fitted_Temperature_T": round(T_k, 4)
        })

        for pid_s, t_s, pc_s in zip(te_ids_ordered, ty, tp_cal):
            oof_rows.append({
                "fol
                "protein_id": pid_s,
                "true_id": int(t_s),
                "pred_id": int(np.argmax(pc_s)),
                "cal_prob_nonNABP": float(pc_s[0]),
               
     s[2]),
                "cal_prob_SSB": float(pc_s[3]),
                "calibrated_confidence": float(np.max(pc_s))
            })

        all_y_test.append(ty)
        all_p_uncal.append(tp)
        a
        del val_loader, test_loader

    y_pool = np.concatenate(all_y_test)
    pu_pool = np.vstack(all_p_uncal)
    pc_pool = np.vstack(all_p_cal)

    df_temps = pd.DataFrame(fold_temps)
    print("\n=== Fitted Temperature per Fold (on 1/8 Validation Split) ===")
    print(df_temps.to_string(index=False))
    print(f"Mean T = {df_temps['Fitted_Temperature_T'].mean():.4f} +/- "
          f"{df_temps['Fitted_Temperature_T'].std(ddof=1):.4f}")

    summary_rows = []
    for label, probs in [
        ("Uncalibrated SeqNABP-MS", pu_pool),
        ("Temperature-Scaled SeqNABP-MS", pc_pool)
    ]:
        acc = accuracy_score(y_pool, np.argmax(probs, axis=1))
        ece, mce, _ = compute_ece_mce(y_pool, probs)
        bs = compute_brier(y_pool, probs)
        nll = log_loss(y_pool, probs, labels=[0, 1, 2, 3])
        _, _, aurc = compute_risk_coverage(y_pool, probs)
        summary_rows.append({
            "Model Configuration": label,
            "Accuracy": round(acc, 4),
            "ECE": round(ece, 4),
            "MCE": round(mce, 4),
            "Brier Score": round(bs, 4),
            "NLL": round(nll, 4),
            "AURC": round(aurc, 4)
        })

    df_cal = pd.DataFrame(summary_rows)
    print("\n=== Pooled Outer Test Calibration Summary ===")
    print(df_cal.to_string(index=False))

    xl_path = os.path.join(out_dir, "calibration_summary.xlsx")
    with pd.ExcelWriter(xl_path) as w:
        df_temps.to_excel(w, sheet_name="Fold_Temperatures", index=False)
        df_cal.to_excel(w, sheet_name="Calibration_Summary", index=False)

    oof_cal_path = os.path.join(out_dir, "oof_predictions_calibrated.csv")
    pd.DataFrame(oof_rows).to_csv(oof_cal_path, index=False)

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    pdf_path = os.path.join(fig_dir, "fig3_calibration_uncertainty.pdf")
    plot_calibration_curves(y_pool, pu_pool, pc_pool, pdf_path)
    print(f"\nSaved Calibration Excel to: {xl_path}")
    print(f"Saved Calibrated OOF CSV to: {oof_cal_path}")
    print(f"Saved Calibration Figure PDF to: {pdf_path}")


if __name__ == "__main__":
    main()
