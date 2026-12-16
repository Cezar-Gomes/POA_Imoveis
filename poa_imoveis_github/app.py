# -*- coding: utf-8 -*-
import os
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st

import poa_busca as pb
import poa_geo as geo
import poa_ia as ia
from poa_dados import carregar_base

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV = os.environ.get("POA_CSV") or os.path.join(_BASE_DIR, "imoveis_poa_TRATADO.csv")
TIPOS = ia.TIPOS_VALIDOS
ROTULO_PRIO = {"equilibrado": "Equilibrado", "preco": "Menor preço", "espaco": "Mais espaço",
               "localizacao": "Localização", "entorno": "Comodidades a pé"}
EXEMPLOS = ["Alugar apartamento de 2 quartos no Centro até R$ 3.000",
            "Comprar casa até R$ 800 mil na Zona Sul, com parque e mercado perto",
            "Quero alugar perto da UFRGS, longe de área de enchente"]

st.set_page_config(page_title="POA Imóveis", page_icon="🏣", layout="wide")


# ------------------------------------------------------------------ dados (cache)
@st.cache_data(show_spinner="Carregando e limpando a base…")
def carregar():
    # O site só lê arquivos locais. Nenhuma chamada GeoPOA/Nominatim/Overpass na inicialização.
    arq_bairros = geo.ARQ_BAIRROS if os.path.isabs(geo.ARQ_BAIRROS) else os.path.join(_BASE_DIR, geo.ARQ_BAIRROS)
    arq_entorno = geo.ARQ_ENTORNO if os.path.isabs(geo.ARQ_ENTORNO) else os.path.join(_BASE_DIR, geo.ARQ_ENTORNO)
    bairros = pd.read_csv(arq_bairros) if os.path.exists(arq_bairros) else None
    entorno = pd.read_csv(arq_entorno) if os.path.exists(arq_entorno) else None
    nomes = dict(zip(bairros["bairro_key"], bairros["bairro"])) if bairros is not None else None
    df, rel = carregar_base(CSV, nomes)
    if bairros is None:
        bairros_nome = df.dropna(subset=["bairro_key"]).drop_duplicates("bairro_key")[["bairro_key", "bairro"]].assign(
            lat=np.nan, lon=np.nan, risco_enchente="Não verificado")
    else:
        bairros_nome = bairros
    return pb.enriquecer(df, bairros, entorno), bairros_nome, rel, bairros is not None, entorno is not None


@st.cache_resource
def gazetteer(_bairros):
    return geo.Gazetteer(_bairros)


def chave_gemini():
    chave = os.environ.get("GEMINI_API_KEY", "").strip()
    if chave:
        return chave
    try:
        return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        return ""


@st.cache_data(ttl=86400, show_spinner=False)
def foto_anuncio(url):
    """og:image do anúncio. Muitos portais bloqueiam robôs; nesse caso, sem foto (nunca imagem falsa)."""
    try:
        html = requests.get(url, timeout=4, headers={"User-Agent": "Mozilla/5.0 (compatible; POAImoveis/2.0)"}).text[:200_000]
        import re
        m = re.search(r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)', html, re.I) or \
            re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image["\']', html, re.I)
        return m.group(1) if m and m.group(1).startswith("http") else None
    except Exception:
        return None


def moeda(v):
    return "—" if pd.isna(v) else "R$ " + f"{v:,.0f}".replace(",", ".")


def inteiro(v):
    return "—" if pd.isna(v) else f"{v:.0f}"


# ------------------------------------------------------------------ estado
df, bairros, rel, tem_bairros, tem_entorno = carregar()
gz = gazetteer(bairros)
pb.NOMES_BAIRRO.update(dict(zip(bairros["bairro_key"], bairros["bairro"])))  # nomes com acento nos rótulos
ss = st.session_state
ss.setdefault("req", pb.novo_req())
ss.setdefault("ver", 0)            # muda quando a IA/atalho altera os requisitos: recria os widgets com os novos valores
ss.setdefault("msgs", [{"role": "assistant", "content":
                        "Oi! Me conte o que você procura, do jeito que vier. Eu transformo isso em requisitos, "
                        "confiro com os números reais da base e te digo o que está apertando a busca."}])
ss.setdefault("mostrar", 10)
if "ia" not in ss:
    ss.ia = ia.Gemini(chave_gemini(), os.environ.get("GEMINI_MODEL", ""))


def aplicar_req(novo):
    ss.req, ss.mostrar = novo, 10
    ss.ver += 1


# ------------------------------------------------------------------ painel de requisitos (sidebar)
def painel(req, v):
    k = lambda n: f"{n}_{v}"  # noqa: E731
    r = pb.novo_req(**req)
    st.sidebar.header("Requisitos")
    r["finalidade"] = st.sidebar.radio("Finalidade", [None, "aluguel", "venda"], horizontal=True, key=k("fin"),
                                       index=[None, "aluguel", "venda"].index(r["finalidade"]),
                                       format_func=lambda x: {"aluguel": "Alugar", "venda": "Comprar"}.get(x, "Indefinida"))
    r["uso"] = st.sidebar.selectbox("Uso", ["residencial", "comercial", "terreno"], key=k("uso"),
                                    index=["residencial", "comercial", "terreno"].index(r["uso"]) if r["uso"] in ("residencial", "comercial", "terreno") else 0)
    r["tipos"] = st.sidebar.multiselect("Tipo de imóvel", TIPOS, default=r["tipos"], key=k("tipos"), placeholder="Qualquer")
    opcoes = dict(zip(bairros["bairro_key"], bairros["bairro"]))
    r["bairros"] = st.sidebar.multiselect("Bairros", list(opcoes), default=[b for b in r["bairros"] if b in opcoes],
                                          format_func=opcoes.get, key=k("bairros"), placeholder="Qualquer")
    passo = 100 if r["finalidade"] == "aluguel" else 10_000
    c1, c2 = st.sidebar.columns(2)
    pmin = c1.number_input("Preço mín. (R$)", 0, value=int(r["preco_min"] or 0), step=passo, key=k("pmin"))
    pmax = c2.number_input("Preço máx. (R$)", 0, value=int(r["preco_max"] or 0), step=passo, key=k("pmax"),
                           help="0 = sem limite")
    r["preco_min"], r["preco_max"] = (pmin or None), (pmax or None)
    c1, c2, c3 = st.sidebar.columns(3)
    r["quartos_min"] = c1.selectbox("Quartos", [0, 1, 2, 3, 4, 5], index=min(int(r["quartos_min"] or 0), 5), key=k("q"),
                                    format_func=lambda x: "Todos" if x == 0 else f"{x}+") or None
    r["banheiros_min"] = c2.selectbox("Banh.", [0, 1, 2, 3, 4], index=min(int(r["banheiros_min"] or 0), 4), key=k("b"),
                                      format_func=lambda x: "Todos" if x == 0 else f"{x}+") or None
    r["vagas_min"] = c3.selectbox("Vagas", [0, 1, 2, 3, 4], index=min(int(r["vagas_min"] or 0), 4), key=k("vg"),
                                  format_func=lambda x: "Todas" if x == 0 else f"{x}+") or None
    c1, c2 = st.sidebar.columns(2)
    r["area_min"] = c1.number_input("Área mín. (m²)", 0, value=int(r["area_min"] or 0), step=10, key=k("amin")) or None
    r["area_max"] = c2.number_input("Área máx. (m²)", 0, value=int(r["area_max"] or 0), step=10, key=k("amax")) or None
    r["mobiliado"] = st.sidebar.toggle("Só mobiliados", r["mobiliado"], key=k("mob"))
    r["aceita_pet"] = st.sidebar.toggle("Aceita pets", r["aceita_pet"], key=k("pet"))

    st.sidebar.subheader("Preferências")
    nivel = {None: 0, "alto": 1, "medio": 2}
    escolha = st.sidebar.selectbox("Enchentes (mancha CPRM do bairro)", [0, 1, 2], index=nivel[r["evitar_enchente"]], key=k("enc"),
                                   format_func=lambda x: ["Tanto faz", "Evitar risco alto", "Evitar risco médio e alto"][x])
    r["evitar_enchente"] = [None, "alto", "medio"][escolha]
    r["entorno"] = st.sidebar.multiselect("Quero ter por perto", list(geo.CATEGORIAS), default=r["entorno"], key=k("ent"),
                                          format_func=lambda c: pb.ROTULO_CAT[c].capitalize(), placeholder="Nada em especial")
    r["prioridade"] = st.sidebar.selectbox("O que pesa mais no ranking", list(ROTULO_PRIO), key=k("prio"),
                                           index=list(ROTULO_PRIO).index(r["prioridade"]), format_func=ROTULO_PRIO.get)
    r["_fotos"] = st.sidebar.toggle("Carregar fotos dos anúncios", os.environ.get("POA_FOTOS", "1") == "1", key=k("fotos"))
    ref = r["referencia"]
    if ref:
        st.sidebar.markdown(f"**Perto de:** {ref['nome']}")
        raio = st.sidebar.slider("Raio (km)", 0.3, 8.0, float(min(max(ref["raio_km"], 0.3), 8.0)), 0.1, key=k("raio"))
        manter = st.sidebar.checkbox("Manter este ponto de referência", True, key=k("manter"))
        r["referencia"] = {**ref, "raio_km": raio} if manter else None
    return r


def status_dados():
    with st.sidebar.expander("Dados e IA", expanded=False):
        ia_ok = ss.ia.ativo
        st.write(("🟢 Gemini: " + (ss.ia.modelo_ativo or "pronto")) if ia_ok else
                 "🟡 Modo local (sem Gemini): " + (ss.ia.ultimo_erro or "GEMINI_API_KEY não configurada"))
        st.write(f"{'🟢' if tem_bairros else '⚪'} Bairros e enchentes (GeoPOA)")
        st.write(f"{'🟢' if tem_entorno else '⚪'} Comércio e serviços (OpenStreetMap)")
        st.caption(f"{rel['linhas_validas']:,} anúncios válidos de {rel['linhas_brutas']:,} ".replace(",", ".") +
                   f"· {rel['finalidade_corrigida']} finalidades corrigidas · {rel['duplicados_removidos']} duplicados")
        st.caption("Dados geográficos são pré-processados separadamente; o site não faz consultas externas ao abrir.")


# ------------------------------------------------------------------ página
req = painel(ss.req, ss.ver)
ss.req = req
status_dados()

st.title("🏘️ POA Imóveis")
st.caption("")
if not tem_bairros:
    st.warning("Sem coordenadas dos bairros: “perto de…” e enchentes estão desligados. "
               "Gere os dados geográficos na barra lateral (Dados e IA).")

# ---- chat
caixa = st.container(height=330, border=True)
with caixa:
    for m in ss.msgs:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
if len(ss.msgs) == 1:
    cols = st.columns(len(EXEMPLOS))
    for c, ex in zip(cols, EXEMPLOS):
        if c.button(ex):
            ss.sugerido = ex
            st.rerun()
fala = st.chat_input("Ex.: alugar apartamento de 2 quartos no Centro até R$ 3.000, com mercado e farmácia a pé") or ss.pop("sugerido", None)
if fala:
    ss.msgs.append({"role": "user", "content": fala})
    with st.spinner("Traduzindo sua conversa em requisitos…"):
        saida = ia.interpretar(ss.ia, fala, ss.msgs[:-1], ss.req, df, gz)
        if saida["acao"] == "perguntar":
            resposta = saida["mensagem"]
        else:
            resposta = ia.explicar(ss.ia, saida["req"], pb.buscar(df, saida["req"]), saida["notas"])
    if saida["fonte"] == "local":
        resposta += "\n\n_(Interpretado em modo local: confira os requisitos na barra lateral.)_"
    ss.msgs.append({"role": "assistant", "content": resposta})
    aplicar_req(saida["req"])
    st.rerun()

# ---- busca (reativa a qualquer mudança nos widgets)
if not req["finalidade"]:
    st.info("Defina se quer **alugar** ou **comprar** (na conversa ou na barra lateral) para começar.")
    st.stop()

ordem_rot = {"score": "Melhor combinação", "preco": "Menor preço", "preco_m2": "Menor R$/m²", "area": "Maior área",
             "distancia": "Mais perto da referência"}
res = pb.buscar(df, req)
r = res["df"]
s = res["stats"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Imóveis encontrados", f"{s['n']:,}".replace(",", "."))
if s["n"]:
    m2.metric("Preço mediano", moeda(s["preco_mediano"]))
    m3.metric("Faixa típica (25–75%)", f"{moeda(s['preco_p25'])} – {moeda(s['preco_p75'])}")
    m4.metric("R$/m² mediano", moeda(s["preco_m2_mediano"]) if s["preco_m2_mediano"] else "—")

with st.expander("Como a busca chegou nesse número (funil de requisitos)"):
    ant = None
    for rot, n in res["funil"]:
        st.write(f"**{n:,}**".replace(",", ".") + f" · {rot}" + ("" if ant is None else f"  _(−{ant - n})_" if ant != n else ""))
        ant = n
for av in res["avisos"]:
    st.caption("⚠️ " + av)

if res["relaxamentos"]:
    st.markdown("**Flexibilizar para ampliar:**")
    cols = st.columns(len(res["relaxamentos"]))
    for i, (c, rx) in enumerate(zip(cols, res["relaxamentos"])):
        if c.button(f"{rx['rotulo']}  (+{rx['ganho']})", key=f"rx{i}_{ss.ver}"):
            aplicar_req({**req, **rx["patch"]})
            st.rerun()

if r.empty:
    st.error("Nenhum anúncio atende a todos os requisitos. Use os botões acima ou peça à IA para ajustar.")
    st.stop()

aba_lista, aba_mapa, aba_mercado = st.tabs(["Imóveis", "Mapa", "Mercado"])

with aba_lista:
    opcoes = [o for o in ordem_rot if o != "distancia" or req["referencia"]]
    modo = st.selectbox("Ordenar por", opcoes, format_func=ordem_rot.get, label_visibility="collapsed")
    r = pb.ordenar_resultados(r, modo)
    pagina = r.head(ss.mostrar)
    if req.get("_fotos"):
        with ThreadPoolExecutor(8) as ex:
            fotos = list(ex.map(foto_anuncio, pagina["url"]))
    else:
        fotos = [None] * len(pagina)
    for (_, x), foto in zip(pagina.iterrows(), fotos):
        with st.container(border=True):
            ci, cd = st.columns([1, 2.6])
            if foto:
                ci.image(foto)
            else:
                ci.markdown("<div style='height:140px;display:flex;align-items:center;justify-content:center;"
                            "font-size:48px;opacity:.35'>🏠</div>", unsafe_allow_html=True)
            sufixo = "/mês" if x["finalidade"] == "aluguel" else ""
            cd.markdown(f"**{x['titulo_exibicao']}**  \n{x['bairro']} · {x['portal']}")
            cd.markdown(f"### {moeda(x['preco'])}{sufixo}")
            cd.caption(f"📏 {inteiro(x['area_m2'])} m² · 🛏️ {inteiro(x['quartos'])} quartos · 🚿 {inteiro(x['banheiros'])} banh. · "
                       f"🚗 {inteiro(x['vagas'])} vagas · {moeda(x['preco_m2'])}/m²")
            cd.progress(min(max(x["score"], 0), 100) / 100, text=f"Compatibilidade com seus requisitos: {x['score']:.0f}/100")
            for mt in pb.motivos(x, req):
                cd.markdown(f"- {mt}")
            busca_osm = (f"{x['rua']}, {x['bairro']}, Porto Alegre" if isinstance(x["rua"], str) else f"{x['bairro']}, Porto Alegre")
            osm = "https://www.openstreetmap.org/search?query=" + urllib.parse.quote(busca_osm)
            cd.markdown(f"[Ver anúncio ↗]({x['url']}) · [Ver no mapa ↗]({osm})")
    if len(r) > ss.mostrar and st.button(f"Mostrar mais ({len(r) - ss.mostrar} restantes)"):
        ss.mostrar += 10
        st.rerun()

with aba_mapa:
    pts = r.dropna(subset=["lat_bairro", "lon_bairro"])
    if pts.empty:
        st.info("Sem coordenadas dos bairros. Execute atualizar_geografia.py para habilitar coordenadas e dados geográficos.")
    else:
        import pydeck as pdk
        g = pts.groupby(["bairro", "lat_bairro", "lon_bairro"]).agg(n=("preco", "size"), mediana=("preco", "median"),
                                                                    score=("score", "mean")).reset_index()
        g["raio"] = 150 + 60 * np.sqrt(g["n"])
        g["texto"] = g.apply(lambda y: f"{y['bairro']}: {y['n']} imóveis · mediana {moeda(y['mediana'])}", axis=1)
        camadas = [pdk.Layer("ScatterplotLayer", g, get_position="[lon_bairro, lat_bairro]", get_radius="raio",
                             get_fill_color="[20, 116, 138, 150]", pickable=True)]
        if req["referencia"]:
            ref = req["referencia"]
            alvo = pd.DataFrame([{"lat": ref["lat"], "lon": ref["lon"], "raio": ref["raio_km"] * 1000, "texto": ref["nome"]}])
            camadas.append(pdk.Layer("ScatterplotLayer", alvo, get_position="[lon, lat]", get_radius="raio",
                                     get_fill_color="[230, 80, 60, 40]", get_line_color="[230, 80, 60]", stroked=True, pickable=True))
        st.pydeck_chart(pdk.Deck(layers=camadas, map_provider="carto", map_style="light",
                                 initial_view_state=pdk.ViewState(latitude=float(g["lat_bairro"].mean()),
                                                                  longitude=float(g["lon_bairro"].mean()), zoom=11),
                                 tooltip={"text": "{texto}"}))
        st.caption("Cada círculo é um bairro (ponto central), não um endereço. Mapa base: CARTO/OpenStreetMap.")

with aba_mercado:
    top = r.groupby("bairro").agg(anuncios=("preco", "size"), preco_mediano=("preco", "median"),
                                  preco_m2=("preco_m2", "median")).query("anuncios >= 3").sort_values("anuncios", ascending=False).head(15)
    if top.empty:
        st.info("Poucos anúncios por bairro para comparar.")
    else:
        st.markdown("**Mediana de R$/m² por bairro** (bairros com 3+ anúncios nos seus requisitos)")
        st.bar_chart(top["preco_m2"].sort_values())
        st.dataframe(top.rename(columns={"anuncios": "Anúncios", "preco_mediano": "Preço mediano", "preco_m2": "R$/m² mediano"}),
                     )

with st.expander("Limites e metodologia"):
    st.markdown(
        "- O CSV **não tem endereço com número nem coordenadas**: a localização do anúncio é a do **bairro**. "
        "Distâncias saem do ponto central do bairro (por isso há folga de 0,7 km no raio).\n"
        "- **Enchente**: classe máxima CPRM que cruza o bairro (GeoPOA). Não é risco do imóvel; confira a rua.\n"
        "- **Entorno**: contagem de comércio/serviços do OpenStreetMap em 1,2 km do centro do bairro; "
        "o mapeamento colaborativo é desigual entre bairros.\n"
        "- **Dados ausentes** (banheiros, vagas) não eliminam o anúncio, mas aparecem como aviso.\n"
        "- O **ranking** combina preço/m² e área frente ao segmento (finalidade × tipo), localização, entorno, enchente e "
        "completude do anúncio; o peso de cada um muda com a prioridade escolhida.")
