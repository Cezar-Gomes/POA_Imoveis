# -*- coding: utf-8 -*-
"""IA como analista de requisitos.

Gemini faz três coisas: (1) transforma a conversa em requisitos estruturados, separando exigência de
preferência; (2) confronta o pedido com números reais do mercado do CSV e pergunta o que muda o resultado;
(3) explica o resultado e os trade-offs. Ele recebe só agregados e fatos já calculados, nunca decide
filtro, distância ou ranking. Sem chave ou sem rede, `interpretar_local` mantém tudo funcionando.
"""
import json
import re
import time

import requests

from poa_busca import REQ_VAZIO, motivos, novo_req
from poa_dados import norm
from poa_geo import CATEGORIAS

URL_MODELOS = "https://generativelanguage.googleapis.com/v1beta/models"
TIPOS_VALIDOS = ["Apartamento", "Casa", "Casa em condomínio", "Cobertura", "Kitnet / Studio / Loft", "Chácara / Sítio"]
PRIORIDADES_VALIDAS = ["equilibrado", "preco", "espaco", "localizacao", "entorno"]
_cache_modelos = {"t": 0, "lista": []}


class IAIndisponivel(Exception):
    pass


# ------------------------------------------------------------------ cliente Gemini
class Gemini:
    def __init__(self, chave: str, modelo: str = ""):
        self.chave, self.modelo_forcado = (chave or "").strip(), modelo.strip()
        self.indisponivel_ate = 0.0
        self.modelo_ativo = ""
        self.ultimo_erro = ""

    @property
    def ativo(self):
        return bool(self.chave) and time.time() >= self.indisponivel_ate

    def _modelos(self):
        if time.time() - _cache_modelos["t"] < 900 and _cache_modelos["lista"]:
            return _cache_modelos["lista"]
        r = requests.get(URL_MODELOS, headers={"x-goog-api-key": self.chave}, params={"pageSize": 1000}, timeout=20)
        if r.status_code != 200:
            raise IAIndisponivel(f"listagem de modelos: HTTP {r.status_code}")
        nomes = [m["name"].split("/")[-1] for m in r.json().get("models", [])
                 if "generateContent" in (m.get("supportedGenerationMethods") or [])]
        ruins = ("preview", "exp", "image", "tts", "live", "audio", "embedding", "vision", "thinking", "robotics")
        bons = [n for n in nomes if n.startswith("gemini-") and "flash" in n and not any(x in n for x in ruins)]
        bons.sort(key=lambda n: (tuple(-int(x) for x in re.findall(r"\d+", n)), "lite" in n))  # mais novo; lite por último
        _cache_modelos.update(t=time.time(), lista=bons)
        return bons

    def gerar(self, system: str, prompt: str, json_mode=True, temperatura=0.2) -> str:
        if not self.ativo:
            raise IAIndisponivel(self.ultimo_erro or "sem chave Gemini")
        corpo = {"systemInstruction": {"parts": [{"text": system}]},
                 "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                 "generationConfig": {"temperature": temperatura,
                                      **({"responseMimeType": "application/json"} if json_mode else {})}}
        try:
            candidatos = ([self.modelo_forcado] if self.modelo_forcado else []) + self._modelos()
        except (requests.RequestException, IAIndisponivel) as e:
            return self._falha(f"não consegui listar modelos ({e})")
        for modelo in candidatos[:4]:
            for tentativa in range(2):
                try:
                    r = requests.post(f"{URL_MODELOS}/{modelo}:generateContent", json=corpo, timeout=60,
                                      headers={"x-goog-api-key": self.chave})
                except requests.RequestException as e:
                    self.ultimo_erro = str(e)
                    time.sleep(1.2)
                    continue
                if r.status_code == 200:
                    partes = (r.json().get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                    texto = "".join(p.get("text", "") for p in partes).strip()
                    if texto:
                        self.modelo_ativo, self.ultimo_erro = modelo, ""
                        return texto
                    break
                if r.status_code in (401, 403):
                    return self._falha(f"chave recusada (HTTP {r.status_code})", segundos=600)
                if r.status_code in (429, 500, 503) and tentativa == 0:
                    time.sleep(2)
                    continue
                self.ultimo_erro = f"{modelo}: HTTP {r.status_code}"
                break
        return self._falha(self.ultimo_erro or "nenhum modelo respondeu")

    def _falha(self, motivo, segundos=120):
        self.ultimo_erro = motivo
        self.indisponivel_ate = time.time() + segundos
        raise IAIndisponivel(motivo)


def _json(texto: str) -> dict:
    texto = re.sub(r"^```(?:json)?\s*|\s*```$", "", texto.strip(), flags=re.I)
    dados = json.loads(texto)
    if not isinstance(dados, dict):
        raise ValueError("JSON não é objeto")
    return dados


# ------------------------------------------------------------------ contexto de mercado
def contexto_mercado(df) -> dict:
    """Números reais do CSV que o modelo usa para checar se o pedido é realista."""
    out = {}
    base = df[df["valido"] & (df["uso"] == "residencial")]
    for fin, g in base.groupby("finalidade"):
        q = g["preco"].quantile([.1, .5, .9]).round(-1).to_dict()
        out[fin] = {"anuncios": len(g), "preco_p10": q[.1], "preco_mediano": q[.5], "preco_p90": q[.9],
                    "mediana_por_quartos": {int(k): float(v) for k, v in g.groupby("quartos")["preco"].median().round(-1).items() if k <= 4}}
    return out


# ------------------------------------------------------------------ interpretação (IA + local)
SYSTEM_REQ = f"""Você é um analista de requisitos de um buscador de imóveis de Porto Alegre. A cada mensagem:
1. Traduza o que a pessoa disse em mudanças nos requisitos (campo `patch`). Preserve o que já estava definido.
2. Separe exigência de preferência: exigências viram filtros (preco_max, quartos_min...). Preferências viram
   `prioridade` e `entorno`.
3. Confronte o pedido com o `mercado` (números reais da base). Se o orçamento for irreal para o que pediu, diga isso
   na `mensagem` citando os números e sugira o que ceder.
4. Faça no máximo UMA pergunta, só se a resposta mudar o resultado (ex.: finalidade não informada, ou pedido vago).
   Nesse caso acao="perguntar". Caso contrário acao="buscar".
Regras: nunca invente imóveis, preços, bairros nem coordenadas. Lugares citados vão em `locais` com o texto exato que
a pessoa usou; relacao="morar" quando quer ficar NO bairro/região, "perto_de" quando quer proximidade a um ponto
(shopping, faculdade, hospital, rua, ou também um bairro). Português do Brasil, mensagem curta (até 3 frases).
Responda APENAS JSON neste formato:
{{"acao":"buscar|perguntar","mensagem":"...",
 "patch":{{"finalidade":"aluguel|venda|null","uso":"residencial|comercial|terreno|null","tipos":[subconjunto de {TIPOS_VALIDOS}],
 "preco_min":num|null,"preco_max":num|null,"quartos_min":int|null,"banheiros_min":int|null,"vagas_min":int|null,
 "area_min":num|null,"area_max":num|null,"mobiliado":bool|null,"aceita_pet":bool|null,
 "evitar_enchente":"alto|medio|null","entorno":[subconjunto de {list(CATEGORIAS)}],
 "prioridade":"{'|'.join(PRIORIDADES_VALIDAS)}|null","raio_km":num|null}},
 "locais":[{{"texto":"...","relacao":"morar|perto_de"}}],"limpar":[nomes de campos do patch a remover]}}"""


def _num(v):
    try:
        return None if v in (None, "", "null") else float(v)
    except (TypeError, ValueError):
        return None


def sanear_patch(p: dict) -> dict:
    """Aceita só campos conhecidos, com tipo e faixa válidos. O que o modelo inventar é descartado."""
    out = {}
    if p.get("finalidade") in ("aluguel", "venda"):
        out["finalidade"] = p["finalidade"]
    if p.get("uso") in ("residencial", "comercial", "terreno"):
        out["uso"] = p["uso"]
    tipos = [t for t in (p.get("tipos") or []) if t in TIPOS_VALIDOS]
    if tipos:
        out["tipos"] = tipos
    for k in ("preco_min", "preco_max", "area_min", "area_max"):
        v = _num(p.get(k))
        if v and v > 0:
            out[k] = v
    for k in ("quartos_min", "banheiros_min", "vagas_min"):
        v = _num(p.get(k))
        if v and 0 < v <= 12:
            out[k] = int(v)
    for k in ("mobiliado", "aceita_pet"):
        if isinstance(p.get(k), bool):
            out[k] = p[k]
    if p.get("evitar_enchente") in ("alto", "medio"):
        out["evitar_enchente"] = p["evitar_enchente"]
    ent = [e for e in (p.get("entorno") or []) if e in CATEGORIAS]
    if ent:
        out["entorno"] = ent
    if p.get("prioridade") in PRIORIDADES_VALIDAS:
        out["prioridade"] = p["prioridade"]
    r = _num(p.get("raio_km"))
    if r and 0.1 <= r <= 15:
        out["raio_km"] = r
    return out


def interpretar(ia: Gemini | None, mensagem, historico, req, df, gz) -> dict:
    """-> {"acao","mensagem","req","notas","fonte"}. Nunca levanta exceção: cai no parser local."""
    local = interpretar_local(mensagem, gz)
    patch, locais, limpar, msg, acao, fonte = local["patch"], local["locais"], [], "", "buscar", "local"
    if ia is not None and ia.ativo:
        try:
            prompt = json.dumps({
                "mercado": contexto_mercado(df), "requisitos_atuais": _req_legivel(req),
                "historico": [{"papel": m["role"], "texto": m["content"][:400]} for m in historico[-6:]],
                "mensagem": mensagem}, ensure_ascii=False)
            dados = _json(ia.gerar(SYSTEM_REQ, prompt))
            patch = {**local["patch"], **sanear_patch(dados.get("patch") or {})}  # IA vence; regras locais completam
            locais = [l for l in (dados.get("locais") or []) if isinstance(l, dict) and l.get("texto")] or local["locais"]
            limpar = [c for c in (dados.get("limpar") or []) if c in REQ_VAZIO]
            msg = str(dados.get("mensagem") or "").strip()
            acao = "perguntar" if dados.get("acao") == "perguntar" else "buscar"
            fonte = "gemini"
        except (IAIndisponivel, ValueError, KeyError, requests.RequestException):
            pass
    novo, notas = aplicar(req, patch, locais, limpar, gz)
    if not novo["finalidade"] and acao == "buscar":
        acao, msg = "perguntar", msg or "Você quer alugar ou comprar?"
    return {"acao": acao, "mensagem": msg, "req": novo, "notas": notas, "fonte": fonte}


def aplicar(req, patch, locais, limpar, gz):
    """Funde patch + lugares resolvidos (gazetteer) no requisito. Devolve (req, notas)."""
    r, notas = novo_req(**req), []
    for c in limpar:
        r[c] = REQ_VAZIO[c]
        if c == "bairros":
            r["referencia"] = None
    raio = patch.pop("raio_km", None) if "raio_km" in patch else None
    for k, v in patch.items():
        if k in ("tipos", "entorno"):
            r[k] = list(dict.fromkeys(r[k] + v)) if k == "entorno" else v
        else:
            r[k] = v
    if r["preco_min"] and r["preco_max"] and r["preco_min"] > r["preco_max"]:
        r["preco_min"], r["preco_max"] = r["preco_max"], r["preco_min"]
    for loc in locais:
        achado = gz.resolver(loc["texto"])
        if not achado:
            notas.append(f"Não consegui localizar “{loc['texto']}” no mapa; esse critério ficou de fora.")
            continue
        if loc.get("relacao") == "morar" and achado["bairros"]:
            r["bairros"] = list(dict.fromkeys(r["bairros"] + achado["bairros"]))
        elif achado.get("lat") is not None:
            padrao = 2.0 if achado["tipo"] != "ponto" else 1.0
            r["referencia"] = {"nome": achado["nome"], "lat": achado["lat"], "lon": achado["lon"],
                               "raio_km": raio or (r["referencia"] or {}).get("raio_km") or padrao}
        else:
            notas.append(f"“{loc['texto']}” não tem coordenada na base; usei só o nome do bairro.")
            r["bairros"] = list(dict.fromkeys(r["bairros"] + achado["bairros"]))
    if raio and r["referencia"]:
        r["referencia"]["raio_km"] = raio
    return r, notas


# ------------------------------------------------------------------ parser local (sem IA)
_MULT = {"mil": 1e3, "k": 1e3, "milhao": 1e6, "milhoes": 1e6}
_MIN = r"(?:a partir de|minimo(?: de)?|acima de|mais de|pelo menos|no minimo|desde)"
_MAX = r"(?:ate|no maximo|maximo(?: de)?|menos de|abaixo de|limite de|teto de|orcamento de)"
_PERTO = (r"(?:perto|proximo|proxima|proximos|proximas|pertinho)\s+(?:de|do|da|dos|das|a|ao|aos|as)\s+",
          r"(?:nas\s+)?(?:proximidades|imediacoes|arredores)\s+(?:de|do|da|dos|das)\s+",
          r"(?:ao lado|em frente|na regiao|no entorno|vizinh[oa])\s+(?:de|do|da|dos|das|a|ao)\s+",
          r"a\s+\d+(?:[.,]\d+)?\s*(?:km|m|metros?)\s+(?:de|do|da|dos|das)\s+")
_FIM_LOCAL = (r"\s+(?:com|sem|ate|para|pra|que|e\s+(?:com|ate|que|tambem)|ou|por|ap|apto|num|dentro|raio|a\s+menos|longe|mas|bem|numa?|onde|perto)\b|[,;.!?]")
_ENTORNO = {"mercado": r"mercado|supermercado", "farmacia": r"farmacia", "escola": r"escola|colegio|creche",
            "saude": r"hospital|posto de saude|clinica|saude", "parque": r"parque|praca|area verde|verde",
            "transporte": r"onibus|transporte|metro|trensurb|parada", "restaurante": r"restaurante|cafe|padaria|bar\b",
            "academia": r"academia"}


def _norm_num(texto):
    """Como norm(), mas preserva $ . , para ler valores como 'R$ 800.000' e '1,5 mil'."""
    import unicodedata
    t = unicodedata.normalize("NFKD", str(texto).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 $.,²]", " ", t)


def _dinheiro(t):
    """[(valor, inicio, fim)] de expressões monetárias. Exige R$/reais/mil/k ou número grande isolado."""
    achados = []
    for m in re.finditer(r"(r\$\s*)?(\d{1,3}(?:\.\d{3})+|\d+(?:,\d+)?)\s*(milhoes|milhao|mil|k)?\b(\s*reais)?", t):
        pref, num, mult, suf = m.groups()
        resto = t[m.end():m.end() + 14]
        if re.match(r"\s*(?:m2|m²|metros?|m\b|km|quarto|dorm|banh|vaga|andar|anos|%)", resto):
            continue
        v = float(num.replace(".", "").replace(",", "."))
        if mult:
            v *= _MULT[mult]
        if not (pref or suf or mult) and v < 500:
            continue
        achados.append((v, m.start(), m.end()))
    return achados


def interpretar_local(texto, gz) -> dict:
    t = norm(texto)          # para palavras
    tn = _norm_num(texto)    # para números
    p, locais = {}, []
    if re.search(r"\b(alug\w*|locacao|locar)\b", t):
        p["finalidade"] = "aluguel"
    elif re.search(r"\b(compr\w*|venda|vender|financ\w*)\b", t):
        p["finalidade"] = "venda"
    if re.search(r"\b(sala comercial|loja|escritorio|ponto comercial|galpao|comercial)\b", t):
        p["uso"] = "comercial"
    elif re.search(r"\b(terreno|lote)\b", t):
        p["uso"] = "terreno"
    tipos = [tp for tp, rx in (("Apartamento", r"apartamento|apto|\bap\b"), ("Casa em condomínio", r"casa (?:de |em )?condominio"),
                               ("Casa", r"\bcasas?\b|sobrado"), ("Cobertura", r"cobertura"),
                               ("Kitnet / Studio / Loft", r"kitnet|kit net|studio|loft|\bjk\b")) if re.search(rx, t)]
    if tipos:
        p["tipos"] = tipos

    dinheiro = _dinheiro(tn)
    entre = re.search(r"entre\s+\D{0,4}([\d.,]+\s*(?:mil|k)?)\s+e\s+\D{0,4}([\d.,]+\s*(?:mil|k)?)", tn)
    if len(dinheiro) >= 2 and entre:
        a, b = sorted(v for v, _, _ in dinheiro[:2])
        p["preco_min"], p["preco_max"] = a, b
    else:
        for v, ini, _ in dinheiro:
            antes = tn[max(0, ini - 28):ini]
            ult_min = [m.end() for m in re.finditer(_MIN, antes)]
            ult_max = [m.end() for m in re.finditer(_MAX, antes)]
            if ult_min and (not ult_max or ult_min[-1] > ult_max[-1]):  # vale a palavra-chave mais próxima
                p["preco_min"] = v
            else:
                p["preco_max"] = v
    for chave, rx in (("quartos_min", r"(\d+)\s*(?:quartos?|dormitorios?|dorms?|suites?)"),
                      ("banheiros_min", r"(\d+)\s*(?:banheiros?|wc|lavabos?)"),
                      ("vagas_min", r"(\d+)\s*(?:vagas?|garagens?)")):
        m = re.search(rx, t)
        if m:
            p[chave] = int(m.group(1))
    if re.search(r"\b(garagem|vaga)\b", t) and "vagas_min" not in p:
        p["vagas_min"] = 1
    m = re.search(r"(\d+)\s*(?:m2|m²|metros quadrados|metros)\b", t)
    if m and not re.search(r"(?:raio|ate|a)\s*" + m.group(1) + r"\s*(?:m|metros)\b", t[: m.end()]):
        v = float(m.group(1))
        (p.__setitem__("area_max", v) if re.search(_MAX + r"\s*$", t[:m.start()]) else p.__setitem__("area_min", v))
    if re.search(r"\bmobiliad", t) and not re.search(r"\bsem mobilia|\bnao mobiliad", t):
        p["mobiliado"] = True
    if re.search(r"\b(pet|pets|cachorro|gato|animais|animal)\b", t):
        p["aceita_pet"] = True
    if re.search(r"enchente|alagamento|inundac|alaga", t):
        p["evitar_enchente"] = "medio" if re.search(r"nenhum|zero|sem qualquer|longe", t) else "alto"
    ent = [c for c, rx in _ENTORNO.items() if re.search(rf"\b(?:{rx})", t)]
    if ent:
        p["entorno"] = ent
    for prio, rx in (("preco", r"barat|economic|custo.?beneficio|menor preco"), ("espaco", r"espacos|amplo|grande|espaco"),
                     ("localizacao", r"localizacao|bem localizado"), ("entorno", r"a pe|perto de tudo|pe de tudo|infraestrutura")):
        if re.search(rx, t):
            p["prioridade"] = prio
            break
    r = re.search(r"(?:raio(?: de)?|ate|dentro de|a menos de|a)\s*(\d+(?:[.,]\d+)?)\s*(km|m|metros?)\b", t)
    if r:
        v = float(r.group(1).replace(",", "."))
        p["raio_km"] = v / 1000 if r.group(2) != "km" else v

    # lugares: "perto de X" => ponto de referência; bairros citados soltos => morar
    restante = t
    for rx in _PERTO:
        m = re.search(rx + r"(.+)", restante)
        if m:
            cand = re.split(_FIM_LOCAL, m.group(1))[0].strip()
            generico = re.fullmatch(r"(?:um|uma|algum|alguma|o|a)?\s*(?:" + "|".join(_ENTORNO.values()) + r")s?", cand or "x")
            if cand and not generico:  # "perto de parque" é preferência de entorno, não um lugar
                locais.append({"texto": cand, "relacao": "perto_de"})
                restante = restante[: m.start()] + " " + restante[m.start(1) + len(cand):]
            break
    for k in gz.bairros_no_texto(restante):
        locais.append({"texto": gz.nome(k), "relacao": "morar"})
    for rg in gz.regioes_no_texto(restante):
        locais.append({"texto": rg, "relacao": "morar"})
    return {"patch": p, "locais": locais}


# ------------------------------------------------------------------ explicação
def _req_legivel(req) -> dict:
    return {k: v for k, v in req.items() if v not in (None, [], False) and k != "incluir_sem_dado"}


SYSTEM_EXPLICA = """Você é o consultor do buscador. Escreva em português do Brasil, em até 110 palavras, SEM inventar nada:
use apenas os fatos do JSON. Estrutura: (1) o que foi encontrado e a faixa de preço típica; (2) o principal trade-off
ou gargalo (use `funil` e `relaxamentos`, citando as contagens); (3) uma única pergunta ou próximo passo concreto.
Não liste imóveis um a um. Se houver `avisos`, mencione o mais importante em uma frase."""


def explicar(ia: Gemini | None, req, resultado, notas=()) -> str:
    stats = resultado["stats"]
    if stats["n"] == 0:
        txt = "Nenhum anúncio atende a todos os critérios."
        if resultado["relaxamentos"]:
            r = resultado["relaxamentos"][0]
            txt += f" A mudança que mais ajuda: {r['rotulo'][0].lower() + r['rotulo'][1:]} (+{r['ganho']} anúncios)."
        return " ".join([txt, *notas])
    fatos = {"requisitos": _req_legivel(req), "resultados": stats, "funil": resultado["funil"][1:],
             "relaxamentos": [{"acao": r["rotulo"], "ganho": r["ganho"]} for r in resultado["relaxamentos"][:3]],
             "avisos": resultado["avisos"], "notas": list(notas),
             "top3": [{"titulo": r["titulo_exibicao"], "bairro": r["bairro"], "preco": r["preco"], "score": r["score"],
                       "motivos": motivos(r, req)} for _, r in resultado["df"].head(3).iterrows()]}
    if ia is not None and ia.ativo:
        try:
            return ia.gerar(SYSTEM_EXPLICA, json.dumps(fatos, ensure_ascii=False, default=float), json_mode=False,
                            temperatura=0.4).strip()
        except IAIndisponivel:
            pass
    return _explicar_template(stats, resultado, notas)


def _moeda(v):
    return f"R$ {v:,.0f}".replace(",", ".")


def _explicar_template(stats, resultado, notas):
    txt = (f"Encontrei {stats['n']} anúncios, com preço típico entre {_moeda(stats['preco_p25'])} e "
           f"{_moeda(stats['preco_p75'])} (mediana {_moeda(stats['preco_mediano'])}).")
    if resultado["relaxamentos"]:
        r = resultado["relaxamentos"][0]
        txt += f" Para ampliar a busca, o que mais ajuda é isto: {r['rotulo'][0].lower() + r['rotulo'][1:]} (+{r['ganho']} anúncios)."
    if resultado["avisos"]:
        txt += " Atenção: " + resultado["avisos"][0]
    return " ".join([txt, *notas])
