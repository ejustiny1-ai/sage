import io, json, sqlite3, joblib, pandas as pd
from functools import wraps
from flask import Flask, request, session, redirect, render_template, flash, abort, send_file, url_for
from werkzeug.security import generate_password_hash as gh, check_password_hash as ch
from urllib.parse import urlencode
from core import FEATURES, read_csv, explain
app = Flask(__name__); app.secret_key = "troque-esta-chave-antes-de-publicar"
DB = "data/sage.db"; M = joblib.load("models/model.joblib")
REN = {"distorcao": "distorcao_idade_serie", "consecutivas": "faltas_consecutivas", "media": "media_notas", "transporte": "usa_transporte"}
def cfg():
    c = db(); r = {x["k"]: x["v"] for x in c.execute("select k,v from config")}; c.close()
    return {"escola": r.get("escola", "Escola Estadual"), "lm": float(r.get("lm", 30)), "la": float(r.get("la", 60)), "g": int(r.get("g", 3))}
def band(p, C=None):
    C = C or cfg(); return "alto" if p * 100 >= C["la"] else "medio" if p * 100 >= C["lm"] else "baixo"
def log(txt):
    c = db(); c.execute("insert into auditoria(usuario,acao) values(?,?)", (session.get("u", {}).get("nome", "-"), txt)); c.commit(); c.close()
def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; return c
def init():
    c = db(); c.executescript("""create table if not exists usuario(id integer primary key, nome text, login text unique, senha text, papel text, turmas text default '');
    create table if not exists aluno(id integer primary key, matricula text, nome text, turma text, serie integer, idade integer, distorcao integer default 0, transporte integer default 0,
    aulas integer default 200, faltas integer default 0, consecutivas integer default 0, media real default 0, obs text default '');""")
    if not c.execute("select 1 from usuario").fetchone():
        for n, l, s, p, t in [("Administração", "admin", "admin123", "admin", ""), ("Prof. Ana", "ana", "educador123", "educador", "1A,1B,1C"),
                              ("Prof. Carlos", "carlos", "educador123", "educador", "2A,2B,2C,3A,3B,3C")]:
            c.execute("insert into usuario(nome,login,senha,papel,turmas) values(?,?,?,?,?)", (n, l, gh(s), p, t))
    c.execute("create table if not exists intervencao(id integer primary key, aluno_id integer, status text, nota text default '', usuario text, criado text default current_timestamp)")
    c.execute("create table if not exists config(k text primary key, v text)")
    c.execute("create table if not exists auditoria(id integer primary key, usuario text, acao text, quando text default (datetime('now','localtime')))")
    c.commit(); c.close()
init()
def login_required(papel=None):
    def deco(f):
        @wraps(f)
        def w(*a, **k):
            if "u" not in session: return redirect(url_for("login"))
            if papel and session["u"]["papel"] != papel: abort(403)
            return f(*a, **k)
        return w
    return deco
def alunos():
    c = db(); d = pd.read_sql("select * from aluno", c); c.close()
    u = session["u"]
    if u["papel"] == "educador": d = d[d.turma.isin(u["turmas"].split(","))]
    d = d.rename(columns=REN)
    if d.empty:
        for k in ("frequencia_perc", "prob", "faixa", "alerta"): d[k] = []
        return d
    d["frequencia_perc"] = (100 * (1 - d.faltas / d.aulas)).round(1); C = cfg(); d["alerta"] = d.faltas_consecutivas >= C["g"]
    d["prob"] = M["model"].predict_proba(d[FEATURES])[:, 1]; d["faixa"] = d.prob.map(lambda p: band(p, C))
    return d
@app.context_processor
def ctx(): return {"C": cfg(), "u": session.get("u"), "NOME": {"baixo": "Baixo", "medio": "Médio", "alto": "Alto"}}
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        c = db(); r = c.execute("select * from usuario where login=?", (request.form["login"].strip(),)).fetchone(); c.close()
        if r and ch(r["senha"], request.form["senha"]):
            session["u"] = {k: r[k] for k in ("id", "nome", "login", "papel", "turmas")}; log("Entrou no sistema"); return redirect("/")
        flash("Usuário ou senha incorretos.")
    return render_template("login.html")
@app.get("/sair")
def sair(): session.clear(); return redirect("/login")
@app.get("/")
@login_required()
def painel():
    d = alunos(); n = len(d); f = d.faixa.value_counts().to_dict()
    t = d.groupby(["turma", "faixa"]).size().unstack(fill_value=0).reindex(columns=["baixo", "medio", "alto"], fill_value=0)
    t["n"] = t.sum(axis=1)
    return render_template("painel.html", n=n, f=f, turmas=t.reset_index().to_dict("records"), top=d.sort_values("prob", ascending=False).head(8).to_dict("records"),
                           na=int(d.alerta.sum()) if n else 0, nac=int(d.id.map(estados()).eq("acompanhando").sum()) if n else 0, alerta=d[d.alerta == True].sort_values("faltas_consecutivas", ascending=False).head(6).to_dict("records"))
@app.get("/alunos")
@login_required()
def lista():
    d = alunos(); A = request.args; q, tu, ordem = A.get("q", ""), A.get("turma", ""), A.get("ordem", "risco"); pg = max(int(A.get("p", 1) or 1), 1)
    aba = A.get("aba") or A.get("faixa") or ("alerta" if A.get("alerta") else "todos"); todas = sorted(d.turma.unique()); d["st"] = d.id.map(estados())
    if q: d = d[d.nome.str.contains(q, case=False, regex=False) | d.matricula.str.contains(q, regex=False)]
    if tu: d = d[d.turma == tu]
    cont = {"todos": len(d), "alto": int((d.faixa == "alto").sum()), "medio": int((d.faixa == "medio").sum()), "baixo": int((d.faixa == "baixo").sum()),
            "alerta": int(d.alerta.sum()), "acomp": int((d.st == "acompanhando").sum())}
    if aba in ("alto", "medio", "baixo"): d = d[d.faixa == aba]
    elif aba == "alerta": d = d[d.alerta == True]
    elif aba == "acomp": d = d[d.st == "acompanhando"]
    d = d.sort_values({"nome": "nome", "freq": "frequencia_perc", "media": "media_notas"}.get(ordem, "prob"), ascending=ordem in ("nome", "freq", "media"))
    pages = max((len(d) + 19) // 20, 1); qs = lambda **kw: urlencode({**{k: v for k, v in A.items() if k not in ("p", "faixa", "alerta")}, **kw})
    return render_template("alunos.html", rows=d.iloc[(pg - 1) * 20:pg * 20].to_dict("records"), total=len(d), cont=cont, turmas=todas, q=q, tu=tu, aba=aba, ordem=ordem, pg=pg, pages=pages, qs=qs)
@app.get("/alunos/<int:i>")
@login_required()
def ver(i):
    d = alunos(); r = d[d.id == i]
    if r.empty: abort(404)
    r = r.iloc[0].to_dict()
    c = db(); h = c.execute("select * from intervencao where aluno_id=? order by id desc", (i,)).fetchall(); c.close()
    return render_template("aluno.html", a=r, hist=h, fatores=explain(M["model"], M["ref"], {k: float(r[k]) for k in FEATURES}))
@app.route("/alunos/novo", methods=["GET", "POST"])
@app.route("/alunos/<int:i>/editar", methods=["GET", "POST"])
@login_required("admin")
def editar(i=None):
    c = db(); a = c.execute("select * from aluno where id=?", (i,)).fetchone() if i else None
    if request.method == "POST":
        f = request.form; v = (f["matricula"], f["nome"], f["turma"].upper(), int(f["turma"][0]), int(f["idade"]), int("distorcao" in f), int("transporte" in f), f["obs"])
        if i: c.execute("update aluno set matricula=?,nome=?,turma=?,serie=?,idade=?,distorcao=?,transporte=?,obs=? where id=?", v + (i,))
        else: c.execute("insert into aluno(matricula,nome,turma,serie,idade,distorcao,transporte,obs) values(?,?,?,?,?,?,?,?)", v)
        c.commit(); log("Salvou o aluno " + f["nome"]); flash("Aluno salvo."); return redirect("/alunos")
    return render_template("form_aluno.html", a=a)
@app.route("/diario", methods=["GET", "POST"])
@login_required()
def diario():
    u = session["u"]; turmas = sorted(alunos().turma.unique()); tu = request.values.get("turma", turmas[0] if turmas else "")
    if tu and tu not in turmas: abort(403)
    if request.method == "POST":
        c = db()
        for k in request.form:
            if k.startswith("f_"):
                i = k[2:]; c.execute("update aluno set aulas=?,faltas=?,consecutivas=?,media=? where id=? and turma=?",
                    (int(request.form["a_" + i]), min(int(request.form[k]), int(request.form["a_" + i])), int(request.form["c_" + i]), min(float(request.form["m_" + i].replace(",", ".")), 10), i, tu))
        c.commit(); log("Atualizou o diário da turma " + tu); flash("Diário salvo. Os riscos foram recalculados."); return redirect(f"/diario?turma={tu}")
    d = alunos(); return render_template("diario.html", rows=d[d.turma == tu].sort_values("nome").to_dict("records"), turmas=turmas, tu=tu)
@app.get("/exportar")
@login_required()
def exportar():
    d = alunos(); d = d[d.faixa.isin(request.args.get("faixas", "alto,medio,baixo").split(","))].sort_values("prob", ascending=False)
    o = d[["matricula", "nome", "turma", "frequencia_perc", "faltas_consecutivas", "media_notas", "prob", "faixa"]].rename(columns={"prob": "prob_evasao"})
    o["prob_evasao"] = (o.prob_evasao * 100).round(1); b = io.BytesIO()
    if request.args.get("fmt") == "csv": b.write(o.to_csv(index=False, sep=";").encode("utf-8-sig")); n, m = "relatorio.csv", "text/csv"
    else: o.to_excel(b, index=False, sheet_name="Risco"); n, m = "relatorio_risco.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    b.seek(0); return send_file(b, as_attachment=True, download_name=n, mimetype=m)
@app.route("/importar", methods=["GET", "POST"])
@login_required("admin")
def importar():
    if request.method == "GET": return render_template("importar.html")
    a = request.files["arquivo"]; raw = a.read()
    try:
        d = pd.read_excel(io.BytesIO(raw)) if a.filename.endswith("xlsx") else pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
        d = d.dropna(subset=["serie", "idade", "frequencia_perc", "faltas_consecutivas", "media_notas", "usa_transporte", "distorcao_idade_serie"]); c = db()
        if request.form.get("substituir"): c.execute("delete from aluno")
        for i, r in d.reset_index(drop=True).iterrows():
            nome = r.get("nome", f"Aluno {str(r.get('id_aluno', i + 1)).removesuffix('.0')}"); tu = str(r.get("turma", f"{int(r.serie)}{'ABC'[i % 3]}")).upper()
            c.execute("insert into aluno(matricula,nome,turma,serie,idade,distorcao,transporte,faltas,consecutivas,media) values(?,?,?,?,?,?,?,?,?,?)",
                      (str(r.get("matricula", r.get("id_aluno", ""))).removesuffix(".0"), nome, tu, int(r.serie), int(r.idade), int(r.distorcao_idade_serie), int(r.usa_transporte), round((100 - float(r.frequencia_perc)) * 2), int(r.faltas_consecutivas), float(r.media_notas)))
        c.commit(); log(f"Importou {len(d)} alunos"); flash(f"{len(d)} alunos importados. Os riscos já foram calculados."); return redirect("/")
    except Exception as e: flash(f"Não foi possível importar: {e}")
    return redirect("/alunos")
@app.route("/usuarios", methods=["GET", "POST"])
@login_required("admin")
def usuarios():
    c = db()
    if request.method == "POST":
        f = request.form
        try: c.execute("insert into usuario(nome,login,senha,papel,turmas) values(?,?,?,?,?)", (f["nome"], f["login"], gh(f["senha"]), f["papel"], f["turmas"].replace(" ", "").upper())); c.commit(); log("Criou o usuário " + f["login"]); flash("Usuário criado.")
        except sqlite3.IntegrityError: flash("Esse login já existe.")
    return render_template("usuarios.html", rows=c.execute("select * from usuario").fetchall())
def estados():
    c = db(); r = {x["aluno_id"]: x["status"] for x in c.execute("select aluno_id,status from intervencao where id in (select max(id) from intervencao group by aluno_id)")}; c.close(); return r
@app.get("/acompanhamento")
@login_required()
def acompanhamento():
    d = alunos()
    if d.empty: return render_template("acompanhamento.html", sus=[], ac=[], nsus=0, rs=0)
    d["st"] = d.id.map(estados()); pend = (d.faixa != "baixo") & d.st.isna()
    sus = d[pend].sort_values("prob", ascending=False).head(12).to_dict("records")
    for s in sus: s["fatores"] = explain(M["model"], M["ref"], {k: float(s[k]) for k in FEATURES})
    return render_template("acompanhamento.html", sus=sus, nsus=int(pend.sum()), rs=int((d.st == "resolvido").sum()), ac=d[d.st == "acompanhando"].sort_values("prob", ascending=False).to_dict("records"))
@app.post("/alunos/<int:i>/acao")
@login_required()
def acao(i):
    st = {"acompanhar": "acompanhando", "descartar": "descartado", "resolver": "resolvido"}.get(request.form.get("acao"))
    if not st or not (alunos().id == i).any(): abort(404)
    c = db(); c.execute("insert into intervencao(aluno_id,status,nota,usuario) values(?,?,?,?)", (i, st, request.form.get("nota", ""), session["u"]["nome"])); c.commit(); c.close()
    log("Decisão de acompanhamento: " + st + " (aluno " + str(i) + ")"); flash({"acompanhando": "Aluno incluído no acompanhamento.", "descartado": "Suspeita descartada.", "resolvido": "Acompanhamento concluído."}[st]); return redirect("/acompanhamento")
@app.post("/api/simular")
@login_required()
def simular():
    r = {f: float(request.json[f]) for f in FEATURES}; p = float(M["model"].predict_proba(pd.DataFrame([r])[FEATURES])[0, 1])
    return {"prob": round(p, 3), "faixa": band(p)}
@app.route("/configuracoes", methods=["GET", "POST"])
@login_required()
def configuracoes():
    u = session["u"]; adm = u["papel"] == "admin"; c = db()
    if request.method == "POST":
        f = request.form; sec = f.get("secao"); put = lambda k, v: c.execute("insert or replace into config(k,v) values(?,?)", (k, str(v)))
        if sec == "conta":
            r = c.execute("select senha from usuario where id=?", (u["id"],)).fetchone()
            if not ch(r["senha"], f["atual"]): flash("Senha atual incorreta.")
            elif len(f["nova"]) < 6 or f["nova"] != f["conf"]: flash("A nova senha precisa ter 6 ou mais caracteres e ser igual à confirmação.")
            else: c.execute("update usuario set senha=? where id=?", (gh(f["nova"]), u["id"])); c.commit(); log("Alterou a própria senha"); flash("Senha alterada.")
        elif adm and sec == "escola": put("escola", f["escola"].strip() or "Escola Estadual"); c.commit(); log("Alterou o nome da escola"); flash("Dados da escola salvos.")
        elif adm and sec == "risco":
            lm, la, g = float(f["lm"]), float(f["la"]), int(f["g"])
            if 0 < lm < la < 100 and g >= 1: put("lm", lm); put("la", la); put("g", g); c.commit(); log(f"Alterou os parâmetros de risco ({lm}%, {la}%, {g} faltas)"); flash("Parâmetros salvos. Os riscos já foram reclassificados.")
            else: flash("Valores inválidos: o limite médio deve ser menor que o alto, entre 0 e 100.")
        c.close(); return redirect("/configuracoes")
    logs = c.execute("select * from auditoria order by id desc limit 30").fetchall() if adm else []; c.close()
    return render_template("configuracoes.html", logs=logs)
@app.post("/usuarios/<int:i>/excluir")
@login_required("admin")
def excluir_usuario(i):
    if i == session["u"]["id"]: flash("Você não pode excluir o próprio usuário.")
    else: c = db(); c.execute("delete from usuario where id=?", (i,)); c.commit(); c.close(); log(f"Excluiu o usuário {i}"); flash("Usuário excluído.")
    return redirect("/usuarios")
@app.get("/modelo")
@login_required("admin")
def modelo():
    m = json.load(open("models/metrics.json", encoding="utf-8")); cores = {"Floresta Aleatória": "#2563eb", "Árvore de Decisão": "#f59e0b", "Regressão Logística": "#16a34a"}
    curvas = [(n, cores.get(n, "#64748b"), " ".join(f"{30 + x * 240:.1f},{270 - y * 240:.1f}" for x, y in zip(r["fpr"], r["tpr"])), r["auc"]) for n, r in m["roc"].items()]
    imp = sorted(m["importancias"].items(), key=lambda x: -x[1])
    return render_template("modelo.html", m=m, b=m["modelos"][m["melhor"]], curvas=curvas, imp=imp)
@app.get("/planilha-modelo")
@login_required()
def planilha_modelo():
    h = "nome;turma;serie;idade;distorcao_idade_serie;frequencia_perc;faltas_consecutivas;media_notas;usa_transporte\nMaria Souza;2A;2;16;0;88.5;1;7.5;0\n"
    return send_file(io.BytesIO(h.encode("utf-8-sig")), as_attachment=True, download_name="planilha_modelo_sage.csv", mimetype="text/csv")
if __name__ == "__main__": app.run(debug=True, port=5000)
