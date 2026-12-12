"""Junta o CSV do trabalho com o dataset original (OpenML 40536, ARFF).

Uso:  python prepare_completo.py caminho/dataset_40536.arff

As 8378 linhas dos dois ficheiros coincidem uma a uma (verificado em age, age_o,
like, prob, int_corr e match), por isso a junção é feita pela posição.
Ficam de fora `decision` e `decision_o` (dariam o `match` de bandeja) e id/partner.
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parent

# colunas do ARFF -> nome no CSV completo
FROM_ARFF = {
    "attractive_partner": "attractive_partner", "sincere_partner": "sincere_partner",
    "intelligence_partner": "intelligence_partner", "funny_partner": "funny_partner",
    "ambition_partner": "ambition_partner", "shared_interests_partner": "shared_interests_partner",
    "attractive_o": "attractive_o", "sinsere_o": "sincere_o",
    "intelligence_o": "intelligence_o", "funny_o": "funny_o",
    "ambitous_o": "ambitious_o", "shared_interests_o": "shared_interests_o",
}
FROM_TRAB = ["age", "age_o", "goal", "date", "go_out", "length", "met", "like", "prob", "int_corr", "match"]


def main(arff_path):
    a = pd.DataFrame(arff.loadarff(arff_path)[0])
    t = pd.read_csv(ROOT / "speedDating_trab.csv")
    assert len(a) == len(t), "os ficheiros deviam ter o mesmo numero de linhas"
    for col_a, col_t in (("age", "age"), ("age_o", "age_o"), ("like", "like"),
                         ("guess_prob_liked", "prob"), ("interests_correlate", "int_corr")):
        x = pd.to_numeric(a[col_a], errors="coerce")
        y = pd.to_numeric(t[col_t], errors="coerce")
        ok = x.notna() & y.notna()
        assert (x[ok].round(2) == y[ok].round(2)).all(), f"{col_a} nao coincide com {col_t}"
    out = t[FROM_TRAB].apply(pd.to_numeric, errors="coerce").copy()
    for col_a, name in FROM_ARFF.items():
        out[name] = pd.to_numeric(a[col_a], errors="coerce")
    out = out[[c for c in out.columns if c != "match"] + ["match"]]
    out.to_csv(ROOT / "speedDating_completo.csv", index=False)
    print(out.shape, "-> speedDating_completo.csv")
    print(out.describe().loc[["min", "max"]].T.to_string())


if __name__ == "__main__":
    main(sys.argv[1])
