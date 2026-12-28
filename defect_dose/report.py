"""Markdown dose-response report from an experiment result dict."""
from .generator import CLASSES

DEFECTS = [
    ("label_noise", "Label noise (flip rate)"),
    ("near_duplicate", "Near-duplicate redundancy (duplicate share)"),
    ("class_imbalance", "Class imbalance (minority share of balanced)"),
    ("stale_vocabulary", "Stale vocabulary (rows converted)"),
]


def dose_response_markdown(report):
    arms = report["arms"]
    clean = arms["clean"]
    lines = [
        "# Dose-response report",
        "",
        f"Clean arm: **{clean['mean_accuracy']:.4f}** mean accuracy "
        f"(+/- {clean['std_accuracy']:.4f}) over {report['n_seeds']} paired seeds; "
        f"chance = {report['chance_accuracy']}.",
        "",
        "| defect | dose | accuracy | delta vs clean | minority (shipping) recall | unique rows |",
        "|---|---|---|---|---|---|",
    ]
    for prefix, label in DEFECTS:
        keys = sorted((k for k in arms if k.startswith(prefix + "_")
                       and not k.startswith("near_duplicate_control")),
                      key=lambda k: float(k.rsplit("_", 1)[1]),
                      reverse=(prefix == "class_imbalance"))
        for k in keys:
            a = arms[k]
            lines.append(
                f"| {label} | {a['dose']} | {a['mean_accuracy']:.4f} | "
                f"{a['mean_accuracy'] - clean['mean_accuracy']:+.4f} | "
                f"{a['mean_recall']['shipping']:.4f} | {a['mean_unique_rows']:.0f} |")
        if prefix == "near_duplicate":
            for k in sorted((k for k in arms if k.startswith("near_duplicate_control_")),
                            key=lambda k: float(k.rsplit("_", 1)[1])):
                a = arms[k]
                lines.append(
                    f"| Near-duplicate CONTROL (matched unique rows) | {a['dose']} | "
                    f"{a['mean_accuracy']:.4f} | {a['mean_accuracy'] - clean['mean_accuracy']:+.4f} | "
                    f"{a['mean_recall']['shipping']:.4f} | {a['mean_unique_rows']:.0f} |")
    lines += ["", "## Per-class recall (mean over seeds)", "",
              "| arm | " + " | ".join(CLASSES) + " |",
              "|" + "---|" * (len(CLASSES) + 1)]
    for name, a in arms.items():
        lines.append(f"| {name} | " + " | ".join(f"{a['mean_recall'][c]:.4f}" for c in CLASSES) + " |")
    lines.append("")
    return "\n".join(lines)
