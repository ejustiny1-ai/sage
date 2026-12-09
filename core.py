import pandas as pd
FEATURES = ["serie","idade","distorcao_idade_serie","frequencia_perc","faltas_consecutivas","media_notas","usa_transporte"]
LABELS = {"serie":"série","idade":"idade","distorcao_idade_serie":"distorção idade-série","frequencia_perc":"frequência baixa",
          "faltas_consecutivas":"faltas consecutivas","media_notas":"média de notas","usa_transporte":"dependência de transporte rural"}
def read_csv(src):
    d = pd.read_csv(src, sep=None, engine="python")
    miss = [c for c in FEATURES if c not in d.columns]
    if miss: raise ValueError("Colunas ausentes: " + ", ".join(miss))
    if "id_aluno" not in d: d.insert(0, "id_aluno", range(1, len(d)+1))
    d = d.dropna(subset=FEATURES).copy()
    d["frequencia_perc"] = d["frequencia_perc"].clip(0, 100); d["media_notas"] = d["media_notas"].clip(0, 10)
    return d
def band(p): return "baixo" if p < .30 else "medio" if p < .60 else "alto"
def explain(model, ref, row, k=3):
    base = float(model.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1]); out = []
    for f in FEATURES:
        r = dict(row); r[f] = ref[f]
        d = base - float(model.predict_proba(pd.DataFrame([r])[FEATURES])[0, 1])
        if d > .01: out.append({"fator": LABELS[f], "impacto": round(d, 3)})
    return sorted(out, key=lambda x: -x["impacto"])[:k]
