"""Treina o modelo final do SAGE: Floresta Aleatória (class_weight='balanced', sem SMOTE),
conforme a seção 6.1 do TCC. A comparação entre algoritmos está em avaliacao.py."""
import joblib
from sklearn.ensemble import RandomForestClassifier
from core import read_csv, FEATURES

d = read_csv("data/dados_treino_modelo.csv")
X, y = d[FEATURES], d["evadiu"]
modelo = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                random_state=42, n_jobs=-1).fit(X, y)
ref = X[y == 0].median().to_dict()  # referência usada na análise de sensibilidade por estudante
joblib.dump({"model": modelo, "ref": ref, "name": "Floresta Aleatória"}, "models/model.joblib")
print("Modelo treinado: Floresta Aleatória em", len(d), "registros")
