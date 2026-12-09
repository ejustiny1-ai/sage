# SAGE — Sistema de Apoio à Gestão Educacional
Predição de risco de evasão no ensino médio (Porteirinha - MG) com Aprendizado de Máquina.
Trabalho de Conclusão de Curso — Bacharelado em Sistemas de Informação, IFNMG Campus Porteirinha.

```
pip install -r requirements.txt
python train.py       # treina o modelo final (Floresta Aleatória, class_weight='balanced', sem SMOTE)
python avaliacao.py   # CV estratificada 5x5 com SMOTE-NC; gera models/metrics.json (tela "Modelo de IA")
python app.py         # http://localhost:5000
```

## Dados
A base de treino (`data/dados_treino_modelo.csv`) é **sintética** (1.000 registros), calibrada com indicadores do Censo Escolar 2025 (INEP). Não há dados pessoais reais. Os resultados são experimentais e não comprovam desempenho em dados reais.

O SAGE inicia **vazio**: entre como administrador e use **Importar dados** (CSV/XLSX). Colunas obrigatórias: `serie, idade, distorcao_idade_serie, frequencia_perc, faltas_consecutivas, media_notas, usa_transporte`; opcionais: `nome, turma, matricula`. Há uma planilha de exemplo na própria tela de importação.

Faixas de risco: baixo < 30%, médio 30–60%, alto ≥ 60% (provisórias, ajustáveis em Configurações).

## Acesso inicial (somente protótipo local)
admin / admin123 · ana / educador123 · carlos / educador123 — troque as senhas antes de qualquer uso real.

## Limitações
Protótipo local: SQLite sem criptografia, sem HTTPS, chave de sessão no código. Não está pronto para dados reais de estudantes (ver TCC, seção 6.4).
