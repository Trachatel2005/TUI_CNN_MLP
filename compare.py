"""compare.py - porovnanie MLP a CNN. Spustiť až po mlp.py a cnn.py.

Vytvorí tabuľku (results/comparison.md) a graf validačnej accuracy oboch modelov.
"""
import json

import matplotlib.pyplot as plt

OUT = "results"
res = {n: json.load(open(f"{OUT}/{n}/metrics.json")) for n in ("MLP", "CNN")}

rows = ["| Model | Parametre | Čas učenia [s] | Test accuracy | Test macro F1 | Počet chýb |",
        "|---|---|---|---|---|---|"]
for n, r in res.items():
    rows.append(f"| {n} | {r['params']:,} | {r['train_time_s']} | {r['test_acc']:.4f} | "
                f"{r['test_macro_f1']:.4f} | {r['n_errors']} |")
table = "\n".join(rows)
print(table)
for n, r in res.items():
    print(f"{n} najčastejšie zámeny (skutočná, predikovaná, počet):", r["top_confusions"])

with open(f"{OUT}/comparison.md", "w") as f:
    f.write(table + "\n")

for n, r in res.items():
    plt.plot(r["history"]["val_acc"], label=n)
plt.xlabel("epocha")
plt.ylabel("validačná accuracy")
plt.title("MLP vs CNN - validácia")
plt.legend()
plt.savefig(f"{OUT}/comparison_val_acc.png", dpi=150)
