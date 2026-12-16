# -*- coding: utf-8 -*-
"""Carrega e saneia o CSV de anúncios.

O CSV bruto tem problemas conhecidos (auditados no notebook):
  * finalidade errada em todo o portal Foxter (todos são venda, mas vinham como aluguel);
  * tipo_imovel errado no portal Chaves na Mão (apartamento marcado como 'Casa de condominio');
  * 'titulo' do Chaves é só o cabeçalho da página, mas a URL traz tipo/quartos/área/preço/bairro;
  * bairros escritos de formas diferentes ('Centro' x 'Centro Historico', 'Passo Da Areia' x 'Passo da Areia');
  * anúncios comerciais misturados com residenciais e preços/áreas absurdos.
"""
import re
import unicodedata

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- texto
def norm(valor) -> str:
    """minúsculas, sem acento, espaços colapsados."""
    if valor is None or (not isinstance(valor, str) and pd.isna(valor)):
        return ""
    s = unicodedata.normalize("NFKD", str(valor).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


_MINUSCULAS = {"de", "da", "do", "das", "dos", "e"}


def titulo_bairro(chave: str) -> str:
    return " ".join(p if p in _MINUSCULAS else p.capitalize() for p in chave.split())


# bairros que o CSV grafa de dois jeitos
FUNDIR_BAIRROS = {"centro": "centro historico"}

# --------------------------------------------------------------------------- tipos
TIPOS = [  # (regex sobre slug/texto normalizado, tipo, uso)
    (r"casa(?: de| em)? condominio", "Casa em condomínio", "residencial"),
    (r"casa comercial", "Casa comercial", "comercial"),
    (r"sobrado", "Casa", "residencial"),
    (r"casa", "Casa", "residencial"),
    (r"cobertura", "Cobertura", "residencial"),
    (r"kitnet|jk|studio|loft|flat", "Kitnet / Studio / Loft", "residencial"),
    (r"apartamento|apto", "Apartamento", "residencial"),
    (r"terreno|lote", "Terreno", "terreno"),
    (r"chacara|sitio|fazenda", "Chácara / Sítio", "residencial"),
    (r"sala|loja|galpao|predio|ponto comercial|conjunto|pavilhao|garagem|comercial", "Comercial", "comercial"),
]


def classificar_tipo(texto: str):
    t = norm(texto)
    for padrao, tipo, uso in TIPOS:
        if re.search(rf"\b(?:{padrao})\b", t):
            return tipo, uso
    return None, None


# --------------------------------------------------------------------------- parsers por portal
_RUA = r"(?:Rua|Avenida|Av\.?|Travessa|Alameda|Estrada|Pra[çc]a|Largo|Beco|Rodovia|Servid[ãa]o|Via|Caminho)"
_RX_END = re.compile(rf"({_RUA}\s[^,·•]+?),\s*([^,·•]+?)\s*(?:,|·)\s*Porto Alegre", re.I)
_RX_FOXTER_TIPO = re.compile(
    r"\d+\s*(?:quartos?|banheiros?|vagas?)\s+"
    r"(Apartamento|Casa de Condom[ií]nio|Casa em Condom[ií]nio|Casa Comercial|Casa|Cobertura|Terreno|"
    r"Kitnet(?: / JK / Studio)?|Studio|Loft|Flat|Sala(?: Comercial)?|Loja|Galp[aã]o|Pr[eé]dio|Conjunto|Pavilh[aã]o)",
    re.I,
)
_RX_CHAVES = re.compile(
    r"/imovel/(?P<slug>[^/]+)/id-(?P<id>\d+)", re.I)


def _flag_mobiliado(txt: str):
    t = norm(txt)
    if re.search(r"\bsemi ?mobiliad", t):
        return "semi"
    if re.search(r"\bmobiliad", t):
        return "sim"
    return None


def _flag_pet(txt: str):
    t = norm(txt)
    if re.search(r"aceita (animais|pets?)|pet friendly", t):
        return True
    return None


def _endereco(txt: str):
    m = _RX_END.search(txt)
    if not m:
        return None, None
    return m.group(1).strip(), m.group(2).strip()


def parse_chaves(url: str) -> dict:
    out = {}
    m = _RX_CHAVES.search(url)
    if not m:
        return out
    slug = m.group("slug")
    out["portal_id"] = m.group("id")
    f = re.search(r"-(a-venda|para-alugar|aluguel)(?:-|$)", slug)
    if f:
        out["finalidade"] = "venda" if f.group(1) == "a-venda" else "aluguel"
        out["_tipo_txt"] = slug[: f.start()].replace("-", " ")
    q = re.search(r"-(\d+)-quartos?\b", slug)
    if q:
        out["quartos"] = float(q.group(1))
    a = re.search(r"-(\d+)m2-RS(\d+)$", slug)
    if a:
        out["area_m2"] = float(a.group(1))
        out["preco"] = float(a.group(2))
    b = re.search(r"-rs-porto-alegre-(.+?)-\d+m2-RS", slug)
    if b:
        out["bairro"] = b.group(1).replace("-", " ")
    return out


def parse_foxter(titulo: str, url: str) -> dict:
    out = {}
    m = re.search(r"/imovel/(\d+)", url)
    if m:
        out["portal_id"] = m.group(1)
    if re.search(r"\bà venda\b|\bvenda\b", titulo, re.I):
        out["finalidade"] = "venda"
    elif re.search(r"para alugar|\baluguel\b|\bloca[çc][ãa]o\b", titulo, re.I):
        out["finalidade"] = "aluguel"
    t = _RX_FOXTER_TIPO.search(titulo)
    if t:
        out["_tipo_txt"] = t.group(1)
    for chave, rx in (("quartos", r"(\d+)\s*quartos?"), ("banheiros", r"(\d+)\s*banheiros?"), ("vagas", r"(\d+)\s*vagas?")):
        q = re.search(rx, titulo, re.I)
        if q:
            out[chave] = float(q.group(1))
    rua, bairro = _endereco(titulo)
    if rua:
        out["rua"], out["bairro_titulo"] = rua, bairro
    cond = re.search(r"•\s*((?:Edif[ií]cio|Residencial|Condom[ií]nio|Torre|Ed\.)[^•]*?)\s+" + _RUA + r"\s", titulo, re.I)
    if cond:
        out["condominio"] = cond.group(1).strip()
    out["mobiliado"] = _flag_mobiliado(titulo)
    # o título traz preço cheio e, quando há promoção, o preço atual logo depois
    precos = [float(p.replace(".", "")) for p in re.findall(r"R\$\s*([\d.]+),\d{2}", titulo[:160])[:2]]
    if len(precos) == 2 and precos[1] < precos[0]:
        out["preco_atual"] = precos[1]
    cod = re.search(r"C[óo]d\.\s*(\d+)", titulo)
    if cod:
        out["portal_id"] = cod.group(1)
    return out


def parse_quintoandar(titulo: str, url: str) -> dict:
    out = {}
    m = re.search(r"/imovel/(\d+)/(comprar|alugar)/([a-z-]+?)-(?:\d+-quartos?|\d+-quarto)?", url)
    if m:
        out["portal_id"] = m.group(1)
        out["finalidade"] = "venda" if m.group(2) == "comprar" else "aluguel"
        out["_tipo_txt"] = m.group(3).replace("-", " ")
    rua, bairro = _endereco(titulo)
    if rua:
        out["rua"] = rua
    out["mobiliado"] = _flag_mobiliado(titulo)
    out["aceita_pet"] = _flag_pet(titulo)
    return out


def parse_auxiliadora(url: str) -> dict:
    m = re.search(r"/imovel/(venda|aluguel)/(\d+)/([a-z-]+)\+", url)
    if not m:
        return {}
    return {"finalidade": "venda" if m.group(1) == "venda" else "aluguel",
            "portal_id": m.group(2), "_tipo_txt": m.group(3).replace("-", " ")}


def _parse_linha(r) -> dict:
    p = r["portal"]
    if p == "Chaves":
        return parse_chaves(r["url"])
    if p == "Foxter":
        return parse_foxter(r["titulo"], r["url"])
    if p == "QuintoAndar":
        return parse_quintoandar(r["titulo"], r["url"])
    if p == "Auxiliadora":
        return parse_auxiliadora(r["url"])
    return {}


# --------------------------------------------------------------------------- pipeline
LIMITES = {  # (finalidade, uso) -> (preço mín, preço máx)
    ("aluguel", "residencial"): (300, 60_000),
    ("venda", "residencial"): (30_000, 30_000_000),
    ("aluguel", "comercial"): (300, 300_000),
    ("venda", "comercial"): (30_000, 60_000_000),
    ("aluguel", "terreno"): (300, 300_000),
    ("venda", "terreno"): (10_000, 60_000_000),
}


def carregar_base(caminho: str, nomes_oficiais: dict | None = None):
    """Retorna (df, relatorio). `nomes_oficiais` mapeia chave normalizada -> nome com acento (GeoPOA)."""
    bruto = pd.read_csv(caminho)
    bruto.columns = [c.strip() for c in bruto.columns]
    rel = {"linhas_brutas": len(bruto)}
    df = bruto.copy()
    for c in ("url", "titulo", "portal"):
        df[c] = df[c].fillna("").astype(str).str.strip()

    parsed = pd.DataFrame([_parse_linha(r) for _, r in df.iterrows()], index=df.index)
    for c in ("finalidade", "quartos", "banheiros", "vagas", "area_m2", "preco"):
        if c in parsed:
            novo = parsed[c]
            if c == "finalidade":
                # a URL/título é mais confiável que a coluna original
                rel["finalidade_corrigida"] = int((novo.notna() & (novo != df[c])).sum())
                df[c] = novo.where(novo.notna(), df[c])
            elif c in ("preco", "area_m2"):
                df[c] = df[c].where(df[c].notna(), novo)
            else:
                df[c] = df[c].where(df[c].notna(), novo)
    if "preco_atual" in parsed:  # promoção Foxter: vale o preço atual, não o riscado
        df["preco"] = parsed["preco_atual"].where(parsed["preco_atual"].notna(), df["preco"])
    for c in ("portal_id", "rua", "condominio", "mobiliado", "aceita_pet", "bairro_titulo", "_tipo_txt"):
        df[c] = parsed[c] if c in parsed else np.nan

    # Foxter nunca teve aluguel na coleta: sem sinal no título, preço de venda => venda
    sem_sinal = (df["portal"] == "Foxter") & ~df.index.isin(parsed.index[parsed.get("finalidade").notna()]) if "finalidade" in parsed else df["portal"] == "Foxter"
    corrigir = sem_sinal & (df["finalidade"] == "aluguel") & (df["preco"] > 15_000)
    rel["finalidade_corrigida"] = rel.get("finalidade_corrigida", 0) + int(corrigir.sum())
    df.loc[corrigir, "finalidade"] = "venda"

    # tipo e uso (residencial / comercial / terreno)
    tipos = df["_tipo_txt"].fillna(df["tipo_imovel"]).map(classificar_tipo)
    df["tipo"] = [t[0] for t in tipos]
    df["uso"] = [t[1] for t in tipos]
    sem_tipo = df["tipo"].isna()
    t2 = df.loc[sem_tipo, "titulo"].str[:400].map(classificar_tipo)
    df.loc[sem_tipo, "tipo"] = [t[0] for t in t2]
    df.loc[sem_tipo, "uso"] = [t[1] for t in t2]
    df["tipo"] = df["tipo"].fillna("Outro")
    df["uso"] = df["uso"].fillna("residencial")

    # bairro canônico
    b = df["bairro"].where(df["bairro"].notna(), df["bairro_titulo"])
    df["bairro_key"] = b.map(norm).replace(FUNDIR_BAIRROS).replace("", np.nan)
    nomes = nomes_oficiais or {}
    df["bairro"] = df["bairro_key"].map(lambda k: nomes.get(k) or titulo_bairro(k) if isinstance(k, str) else None)

    # numéricos e métricas
    for c in ("preco", "area_m2", "quartos", "banheiros", "vagas"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # kitnet/studio: quartos ausentes = 1 ambiente
    kit = (df["tipo"] == "Kitnet / Studio / Loft") & df["quartos"].isna()
    df.loc[kit, "quartos"] = 1

    # duplicatas por portal+id (e por atributos idênticos)
    antes = len(df)
    df["portal_id"] = df["portal_id"].fillna(df["url"])
    df = df.drop_duplicates(["portal", "portal_id"]).drop_duplicates(
        ["portal", "finalidade", "bairro_key", "preco", "area_m2", "quartos", "banheiros", "vagas", "tipo"])
    rel["duplicados_removidos"] = antes - len(df)

    # qualidade
    lim = df.apply(lambda r: LIMITES.get((r["finalidade"], r["uso"]), (0, np.inf)), axis=1)
    pmin = lim.map(lambda x: x[0]); pmax = lim.map(lambda x: x[1])
    area_max = np.where(df["uso"] == "terreno", 2_000_000, 20_000)
    area_min = np.where(df["uso"] == "terreno", 20, 8)
    df["preco_valido"] = df["preco"].between(pmin, pmax)
    df["area_valida"] = df["area_m2"].isna() | ((df["area_m2"] >= area_min) & (df["area_m2"] <= area_max))
    df["quartos_valido"] = df["quartos"].isna() | (df["quartos"] <= 12)
    df["valido"] = df["preco_valido"] & df["area_valida"] & df["quartos_valido"] & df["finalidade"].isin(["aluguel", "venda"])
    df["area_m2"] = df["area_m2"].where(df["area_valida"])
    df["preco_m2"] = (df["preco"] / df["area_m2"].where(df["area_m2"] >= 8)).where(df["valido"])
    rel["invalidos"] = int((~df["valido"]).sum())

    df["titulo_exibicao"] = [_titulo(r) for r in df.itertuples()]
    cols = ["portal", "portal_id", "finalidade", "uso", "tipo", "bairro", "bairro_key", "rua", "condominio",
            "preco", "area_m2", "preco_m2", "quartos", "banheiros", "vagas", "mobiliado", "aceita_pet",
            "titulo_exibicao", "url", "valido"]
    rel["linhas_validas"] = int(df["valido"].sum())
    return df[cols].reset_index(drop=True), rel


def _titulo(r) -> str:
    partes = [r.tipo]
    if pd.notna(r.quartos) and r.tipo not in ("Terreno", "Comercial"):
        q = int(r.quartos)
        partes.append(f"{q} quarto{'s' if q != 1 else ''}")
    base = " · ".join(partes)
    local = r.condominio if isinstance(r.condominio, str) and r.condominio else (r.rua if isinstance(r.rua, str) else None)
    return f"{base} — {local}" if local else base
