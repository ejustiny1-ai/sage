"""Avaliação experimental (capítulo 6 do TCC): validação cruzada estratificada 5x5 com SMOTE-NC
aplicado só ao treino, limiar 0,50, semente 42. Gera models/metrics.json usado na tela /modelo."""
import json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from core import read_csv, FEATURES, LABELS

d = read_csv("data/dados_treino_modelo.csv"); X, y = d[FEATURES], d["evadiu"]
CAT = [FEATURES.index(c) for c in ("serie", "distorcao_idade_serie", "usa_transporte")]
MODELOS = {
    "Floresta Aleatória": lambda: RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1),
    "Árvore de Decisão": lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=42),
    "Regressão Logística": lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
}
pipe = lambda nome: Pipeline([("smote", SMOTENC(CAT, random_state=42)), ("m", MODELOS[nome]())])
splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y))

res, oof = {}, {}
for nome in MODELOS:
    R = []; p_oof = np.zeros(len(y))
    for k, (tr, te) in enumerate(splits):
        m = pipe(nome).fit(X.iloc[tr], y.iloc[tr]); pr = m.predict_proba(X.iloc[te])[:, 1]; pl = (pr >= .5).astype(int); yt = y.iloc[te]
        R.append([accuracy_score(yt, pl), precision_score(yt, pl), recall_score(yt, pl), f1_score(yt, pl), roc_auc_score(yt, pr)])
        if k < 5: p_oof[te] = pr  # primeira rodada completa: cada registro previsto por modelo que não o viu
    R = np.array(R); oof[nome] = p_oof
    res[nome] = {c: {"m": float(R[:, i].mean()), "dp": float(R[:, i].std())} for i, c in enumerate(["acuracia", "precisao", "recall", "f1", "auc"])}
    print(nome, {c: round(v["m"] * (1 if c == "auc" else 100), 3) for c, v in res[nome].items()})

rf = "Floresta Aleatória"; p = oof[rf]
matriz = confusion_matrix(y, (p >= .5).astype(int)).tolist()
lim = []
for t in (.30, .40, .50):
    pl = (p >= t).astype(int)
    lim.append({"limiar": t, "sinalizados": int(pl.sum()), "precisao": precision_score(y, pl), "recall": recall_score(y, pl), "f1": f1_score(y, pl)})
roc = {}
for nome in MODELOS:
    f, t, _ = roc_curve(y, oof[nome]); roc[nome] = {"fpr": f.round(3).tolist(), "tpr": t.round(3).tolist(), "auc": float(roc_auc_score(y, oof[nome]))}

imp = np.zeros(len(FEATURES))
for tr, te in splits[:5]:
    m = pipe(rf).fit(X.iloc[tr], y.iloc[tr])
    imp += permutation_importance(m, X.iloc[te], y.iloc[te], scoring="roc_auc", n_repeats=10, random_state=42).importances_mean
imp = np.clip(imp / 5, 0, None); imp = 100 * imp / imp.sum()
importancias = {LABELS[f]: round(float(v), 1) for f, v in zip(FEATURES, imp)}

json.dump({"melhor": rf, "n_avaliacoes": len(splits), "n": len(y), "taxa_evasao": float(y.mean()), "modelos": res, "matriz": matriz,
           "limiares": lim, "roc": roc, "importancias": importancias}, open("models/metrics.json", "w"), ensure_ascii=False, indent=1)
print("Matriz (VN FP / FN VP):", matriz)
for l in lim: print({k: round(v, 3) if isinstance(v, float) else v for k, v in l.items()})
print("ROC AUC agregada:", {n: round(v["auc"], 3) for n, v in roc.items()})
print("Importâncias (%):", importancias)
