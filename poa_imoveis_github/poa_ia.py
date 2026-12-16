# -*- coding: utf-8 -*-
"""POA Imóveis IA — interpretação de requisitos e consultoria imobiliária."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from typing import Optional

import requests

from poa_busca import REQ_VAZIO, motivos, novo_req
from poa_dados import norm
from poa_geo import CATEGORIAS


URL_MODELOS = "https://generativelanguage.googleapis.com/v1beta/models"
MODELO_PADRAO = (
    os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    or "gemini-3.5-flash-lite"
)

TIPOS_VALIDOS = [
    "Apartamento",
    "Casa",
    "Casa em condomínio",
    "Cobertura",
    "Kitnet / Studio / Loft",
    "Chácara / Sítio",
]

PRIORIDADES_VALIDAS = [
    "equilibrado",
    "preco",
    "espaco",
    "localizacao",
    "entorno",
]

_CACHE_RESPOSTAS: dict = {}
_CACHE_MODELOS: dict = {}
_HTTP_SESSION = requests.Session()


class IAIndisponivel(Exception):
    """Erro de comunicação, autenticação, cota ou disponibilidade da IA."""


# ============================================================
# GEMINI — FALLBACK AUTOMÁTICO ENTRE MODELOS
# ============================================================

class Gemini:
    """Cliente Gemini com fallback automático quando um modelo atinge a cota."""

    def __init__(self, chave: str, modelo: str = ""):
        self.chave = (chave or "").strip()
        self.modelo_forcado = (modelo or MODELO_PADRAO).strip()
        self.indisponivel_ate = 0.0
        self.modelo_ativo = ""
        self.ultimo_erro = ""
        self.ultimo_status: Optional[int] = None
        self.ultima_resposta = ""
        self._id_chave = (
            hashlib.sha256(self.chave.encode("utf-8")).hexdigest()[:16]
            if self.chave else "sem-chave"
        )

    @property
    def ativo(self) -> bool:
        return bool(self.chave) and time.time() >= self.indisponivel_ate

    @staticmethod
    def _extrair_erro(response) -> dict:
        try:
            data = response.json()
        except (ValueError, json.JSONDecodeError):
            data = {}
        erro = data.get("error", {}) if isinstance(data, dict) else {}
        return {
            "codigo": erro.get("code") or response.status_code,
            "status": erro.get("status") or "",
            "mensagem": str(
                erro.get("message") or response.text or "Erro sem mensagem"
            )[:1200],
            "detalhes": erro.get("details") or [],
        }

    @staticmethod
    def _tempo_retentativa(response, erro=None) -> Optional[float]:
        header = response.headers.get("Retry-After")
        if header:
            try:
                return max(1.0, float(header))
            except (TypeError, ValueError):
                pass
        for detalhe in (erro or {}).get("detalhes", []):
            if not isinstance(detalhe, dict):
                continue
            atraso = detalhe.get("retryDelay")
            if atraso:
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)s", str(atraso))
                if m:
                    return max(1.0, float(m.group(1)))
        return None

    def _cooldown(self, segundos: float) -> None:
        self.indisponivel_ate = time.time() + max(0.0, float(segundos))

    def _listar_modelos_fallback(self) -> list:
        cache = _CACHE_MODELOS.get(self._id_chave)
        if cache and time.time() - cache["t"] < 600:
            return cache["modelos"]
        modelos: list = []
        try:
            response = _HTTP_SESSION.get(
                URL_MODELOS,
                headers={"x-goog-api-key": self.chave},
                timeout=(2, 5),
            )
            if response.status_code != 200:
                print("[GEMINI MODELOS] HTTP", response.status_code,
                      response.text[:300])
                return []
            dados = response.json()
            for item in dados.get("models", []):
                if not isinstance(item, dict):
                    continue
                nome = str(item.get("name", "")).strip()
                if nome.startswith("models/"):
                    nome = nome[len("models/"):]
                metodos = item.get("supportedGenerationMethods", [])
                if not nome or "generateContent" not in metodos:
                    continue
                if "flash-lite" not in nome.lower():
                    continue
                if nome == self.modelo_forcado:
                    continue
                modelos.append(nome)
        except (requests.RequestException, ValueError, TypeError) as exc:
            print("[GEMINI MODELOS] erro:", exc)
            return []
        modelos = sorted(
            set(modelos),
            key=lambda n: tuple(int(x) for x in re.findall(r"\d+", n)),
            reverse=True,
        )
        _CACHE_MODELOS[self._id_chave] = {"t": time.time(), "modelos": modelos}
        print("[GEMINI MODELOS] alternativas:", modelos)
        return modelos

    @staticmethod
    def _eh_erro_de_cota(status_code, erro) -> bool:
        status = str(erro.get("status", "")).upper()
        msg = str(erro.get("mensagem", "")).lower()
        if status_code == 429:
            return True
        if status_code == 403:
            ind = ("quota", "resource_exhausted", "rate limit", "rate_limit",
                   "exceeded", "requests per minute", "tokens per minute")
            return any(x in msg for x in ind)
        return status == "RESOURCE_EXHAUSTED"

    def _gerar_modelo(self, modelo, corpo):
        url = f"{URL_MODELOS}/{modelo}:generateContent"
        inicio = time.perf_counter()
        response = _HTTP_SESSION.post(
            url, json=corpo, timeout=(2, 12),
            headers={
                "x-goog-api-key": self.chave,
                "Content-Type": "application/json",
            },
        )
        duracao = time.perf_counter() - inicio
        if response.status_code != 200:
            erro = self._extrair_erro(response)
            mensagem = (
                f"{modelo}: HTTP {response.status_code} "
                f"{erro['status']} — {erro['mensagem']}"
            )
            print("[GEMINI ERRO]", mensagem)
            return None, response, erro, mensagem
        try:
            dados = response.json()
        except ValueError:
            return None, response, {}, f"{modelo}: JSON inválido."
        candidatos = dados.get("candidates") or []
        if not candidatos:
            fb = dados.get("promptFeedback") or {}
            return None, response, {}, f"{modelo}: sem candidato. {fb}"
        partes = (candidatos[0].get("content") or {}).get("parts") or []
        texto = "".join(
            p.get("text", "") for p in partes if isinstance(p, dict)
        ).strip()
        if not texto:
            motivo = candidatos[0].get("finishReason")
            return None, response, {}, f"{modelo}: vazio. finish={motivo}"
        print(f"[GEMINI OK] {modelo} em {duracao:.2f}s")
        return texto, response, {}, ""

    def gerar(self, system: str, prompt: str, json_mode=True, temperatura=0.2) -> str:
        if not self.chave:
            self.ultimo_erro = "Chave da API Gemini não configurada."
            raise IAIndisponivel(self.ultimo_erro)

        assinatura = hashlib.sha256(
            (self._id_chave + self.modelo_forcado + system + prompt
             + str(json_mode) + str(temperatura)).encode("utf-8")
        ).hexdigest()
        cache = _CACHE_RESPOSTAS.get(assinatura)
        if cache and time.time() - cache["t"] < 90:
            return cache["texto"]

        if not self.ativo:
            rest = max(1, int(self.indisponivel_ate - time.time()))
            raise IAIndisponivel(
                f"Gemini indisponível por {rest}s: "
                f"{self.ultimo_erro or 'aguardando limite'}"
            )

        corpo = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
                "maxOutputTokens": 900 if json_mode else 400,
                "temperature": float(temperatura),
                **({"responseMimeType": "application/json"} if json_mode else {}),
            },
        }

        modelo_principal = self.modelo_forcado or MODELO_PADRAO
        alternativas = None
        erros = []
        houve_cota = False
        cooldown_final = 15
        tentados = set()

        for indice in range(10):
            if indice == 0:
                modelo = modelo_principal
            else:
                if alternativas is None:
                    alternativas = self._listar_modelos_fallback()
                disp = [m for m in alternativas if m not in tentados]
                if not disp:
                    break
                modelo = disp[0]
            if modelo in tentados:
                break
            tentados.add(modelo)

            try:
                texto, response, erro, mensagem = self._gerar_modelo(modelo, corpo)
            except requests.Timeout as exc:
                self.ultimo_erro = f"Timeout ({modelo}): {exc}"
                self._cooldown(2)
                raise IAIndisponivel(self.ultimo_erro) from exc
            except requests.RequestException as exc:
                self.ultimo_erro = f"Rede ({modelo}): {exc}"
                self._cooldown(2)
                raise IAIndisponivel(self.ultimo_erro) from exc

            if texto:
                self.modelo_ativo = modelo
                self.ultimo_erro = ""
                self.ultimo_status = 200
                self.indisponivel_ate = 0.0
                self.ultima_resposta = texto
                if len(_CACHE_RESPOSTAS) > 400:
                    agora = time.time()
                    for k in [k for k, v in _CACHE_RESPOSTAS.items()
                              if agora - v.get("t", 0) >= 90]:
                        _CACHE_RESPOSTAS.pop(k, None)
                    if len(_CACHE_RESPOSTAS) > 400:
                        _CACHE_RESPOSTAS.clear()
                _CACHE_RESPOSTAS[assinatura] = {"t": time.time(), "texto": texto}
                return texto

            self.ultimo_status = response.status_code
            erros.append(mensagem)
            self.ultimo_erro = mensagem

            if self._eh_erro_de_cota(response.status_code, erro):
                houve_cota = True
                espera = self._tempo_retentativa(response, erro)
                if espera:
                    cooldown_final = min(espera, 600)
                print(f"[FALLBACK] {modelo} atingiu cota, tentando outro...")
                continue
            if response.status_code == 404:
                print(f"[FALLBACK] {modelo} não existe.")
                continue
            break

        self.modelo_ativo = ""
        self.ultimo_erro = "Nenhum modelo respondeu. " + " | ".join(erros)
        self._cooldown(cooldown_final if houve_cota else 3)
        print("[GEMINI FALHA FINAL]", self.ultimo_erro)
        raise IAIndisponivel(self.ultimo_erro)


# ============================================================
# NOMINATIM EM RUNTIME (POIs fora do geocache)
# ============================================================

_NOMINATIM_LOCK = threading.Lock()
_NOMINATIM_CACHE: dict = {}
_NOMINATIM_LAST = 0.0
_NOMINATIM_MIN_INTERVAL = 1.1


def _nominatim_search(query: str) -> Optional[dict]:
    try:
        r = _HTTP_SESSION.get(
            "https://nominatim.openstreetmap.org/search",
            params={
                "q": query, "format": "json", "limit": 1,
                "accept-language": "pt-BR",
                "viewbox": "-51.32,-29.90,-51.05,-30.30",
                "bounded": 1, "countrycodes": "br",
            },
            timeout=5,
            headers={"User-Agent": "POAImoveisIA/2.0 (educational)"},
        )
        if r.status_code != 200:
            print(f"[NOMINATIM] HTTP {r.status_code} para '{query}'")
            return None
        data = r.json()
        if not data:
            return None
        item = data[0]
        return {
            "nome": str(item.get("display_name", query)).split(",")[0].strip(),
            "lat": float(item["lat"]),
            "lon": float(item["lon"]),
            "tipo": "ponto",
            "bairros": [],
        }
    except Exception as exc:
        print(f"[NOMINATIM ERRO] '{query}': {exc}")
        return None


def _nominatim_resolver(texto: str) -> Optional[dict]:
    global _NOMINATIM_LAST
    key = texto.strip().lower()
    if not key or len(key) < 3:
        return None
    with _NOMINATIM_LOCK:
        if key in _NOMINATIM_CACHE:
            return _NOMINATIM_CACHE[key]
        espera = _NOMINATIM_MIN_INTERVAL - (time.time() - _NOMINATIM_LAST)
        if espera > 0:
            time.sleep(espera)
        resultado = None
        for q in (f"{texto}, Porto Alegre, RS", f"{texto}, Porto Alegre", texto):
            resultado = _nominatim_search(q)
            if resultado:
                break
        _NOMINATIM_LAST = time.time()
        _NOMINATIM_CACHE[key] = resultado
        if resultado:
            print(f"[NOMINATIM OK] '{texto}' → {resultado['nome']} "
                  f"({resultado['lat']:.4f}, {resultado['lon']:.4f})")
        else:
            print(f"[NOMINATIM MISS] '{texto}'")
        return resultado


# ============================================================
# JSON
# ============================================================

def _json(texto: str) -> dict:
    texto = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(texto).strip(), flags=re.I)
    dados = json.loads(texto)
    if not isinstance(dados, dict):
        raise ValueError("Resposta da IA não é objeto JSON.")
    return dados


# ============================================================
# CONTEXTO DE MERCADO
# ============================================================

def contexto_mercado(df) -> dict:
    out = {}
    if df is None or getattr(df, "empty", True):
        return out
    cols = set(df.columns)
    if "finalidade" not in cols or "preco" not in cols:
        return out
    base = df.copy()
    if "valido" in cols:
        base = base[base["valido"].fillna(False)]
    if "uso" in cols:
        base = base[base["uso"] == "residencial"]

    def faixa_robusta(serie):
        v = serie.dropna()
        v = v[v > 0]
        if len(v) < 5:
            return None
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        iqr = q3 - q1
        f = v[(v >= max(0, q1 - 1.5 * iqr)) & (v <= q3 + 1.5 * iqr)]
        if f.empty:
            return None
        return {
            "referencia_inferior": float(f.quantile(0.25)),
            "referencia_superior": float(f.quantile(0.75)),
            "amostra": int(len(f)),
        }

    for finalidade, grupo in base.groupby("finalidade"):
        faixa = faixa_robusta(grupo["preco"])
        if faixa is None:
            continue
        quartos = {}
        if "quartos" in cols:
            for q, sub in grupo.groupby("quartos"):
                try:
                    q = int(q)
                except (TypeError, ValueError):
                    continue
                if 1 <= q <= 4:
                    r = faixa_robusta(sub["preco"])
                    if r:
                        quartos[q] = r
        out[str(finalidade)] = {
            "anuncios_validos": int(len(grupo)),
            "faixa_referencia_interna": faixa,
            "referencia_por_quartos": quartos,
        }
    return out


# ============================================================
# ENGENHARIA DE REQUISITOS
# ============================================================

SYSTEM_REQ = f"""
Você é o engenheiro de requisitos e consultor imobiliário do POA Imóveis IA,
especializado no mercado de Porto Alegre.

Sua função é compreender o cliente, conduzir a conversa e transformar pedidos
em requisitos precisos para uma busca imobiliária. Aja como corretor
experiente, natural e consultivo.

1. INTERPRETAÇÃO
- Converta a mensagem atual em um patch de requisitos.
- Preserve requisitos anteriores válidos.
- Aplique somente alterações solicitadas ou claramente indicadas agora.
- "Barato"/"econômico"/"bom custo-benefício" → prioridade "preco".
- "Grande"/"espaçoso" → prioridade "espaco" (não invente metragem).
- "Bem localizado" → prioridade "localizacao" (não invente bairro).

2. PRESERVAÇÃO
- Não apague requisitos anteriores sem autorização.
- Para retirar um requisito, use "limpar".
- Pergunta do cliente NÃO muda filtros automaticamente.

3. INTELIGÊNCIA DE MERCADO
- Use contexto de mercado só como referência interna.
- Nunca mostre médias, medianas, percentis, faixas estatísticas ou
  contagens de anúncios eliminados.
- Preços individuais podem ser citados quando forem de um anúncio real.

4. RECOMENDAÇÃO
- Quando a busca for restritiva, identifique o principal obstáculo.
- Sugira a concessão que preserve melhor as necessidades fundamentais.
- Não recomende aumentar orçamento como primeira solução.
- Sugira bairros só quando citados pelo cliente ou nos dados geográficos.

5. LOCALIZAÇÃO
- relacao="morar" → bairros/regiões onde deseja morar.
- relacao="perto_de" → pontos de referência e estabelecimentos.
- Não transforme "Porto Alegre"/"POA" em ponto com raio curto.
- Não invente coordenadas nem locais.

6. PERGUNTAS
- acao="perguntar" só quando faltar info essencial. Uma pergunta por vez.
- Se já for possível buscar, use acao="buscar".

7. MENSAGEM AO CLIENTE
- Português brasileiro, natural, comercial. Máx 3 frases curtas.
- Não fale sobre CSV, filtros, programação, score ou IA.
- Não diga que encontrou imóveis antes da busca acontecer.

Responda APENAS JSON válido:
{{
 "acao":"buscar|perguntar",
 "mensagem":"...",
 "patch":{{
   "finalidade":"aluguel|venda|null",
   "uso":"residencial|comercial|terreno|null",
   "tipos":[subconjunto de {TIPOS_VALIDOS}],
   "preco_min":num|null, "preco_max":num|null,
   "quartos_min":int|null, "banheiros_min":int|null, "vagas_min":int|null,
   "area_min":num|null, "area_max":num|null,
   "mobiliado":bool|null, "aceita_pet":bool|null,
   "evitar_enchente":"alto|medio|null",
   "entorno":[subconjunto de {list(CATEGORIAS)}],
   "prioridade":"{'|'.join(PRIORIDADES_VALIDAS)}|null",
   "raio_km":num|null
 }},
 "locais":[{{"texto":"...","relacao":"morar|perto_de"}}],
 "limpar":[]
}}
"""


# ============================================================
# SANEAMENTO DO PATCH
# ============================================================

def _num(v):
    if v in (None, "", "null"):
        return None
    try:
        n = float(v)
        return None if (math.isnan(n) or math.isinf(n)) else n
    except (TypeError, ValueError):
        return None


def sanear_patch(p: dict) -> dict:
    if not isinstance(p, dict):
        return {}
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
        if v is not None and v > 0:
            out[k] = v
    for k in ("quartos_min", "banheiros_min", "vagas_min"):
        v = _num(p.get(k))
        if v is not None and 0 < v <= 12:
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
    raio = _num(p.get("raio_km"))
    if raio is not None and 0.1 <= raio <= 15:
        out["raio_km"] = raio
    return out


# ============================================================
# DECISÃO DE USO DA IA — SEMPRE TENTA GEMINI
# ============================================================

def _precisa_gemini(mensagem, local):
    """Sempre tenta Gemini quando a IA está ativa.
    O parser local é fallback."""
    return True


# ============================================================
# INTERPRETAÇÃO PRINCIPAL
# ============================================================

def interpretar(ia, mensagem, historico, req, df, gz) -> dict:
    local = interpretar_local(mensagem, gz)
    patch = local["patch"]
    locais = local["locais"]
    limpar = []
    msg = ""
    acao = "buscar"
    fonte = "local"

    ia_ok = ia is not None and ia.ativo and _precisa_gemini(mensagem, local)
    if ia_ok:
        try:
            prompt = json.dumps(
                {
                    "requisitos_atuais": _req_legivel(req),
                    "contexto_mercado": contexto_mercado(df),
                    "historico": [
                        {"papel": m.get("role", ""),
                         "texto": str(m.get("content", ""))[:180]}
                        for m in (historico or [])[-2:]
                    ],
                    "mensagem": str(mensagem)[:1200],
                },
                ensure_ascii=False, default=str,
            )
            dados = _json(ia.gerar(SYSTEM_REQ, prompt, json_mode=True))
            patch_ia = sanear_patch(dados.get("patch") or {})
            patch = dict(patch_ia)
            for k, v in local["patch"].items():
                patch.setdefault(k, v)

            locais_ia = [
                it for it in (dados.get("locais") or [])
                if (isinstance(it, dict)
                    and isinstance(it.get("texto"), str)
                    and it["texto"].strip()
                    and it.get("relacao") in ("morar", "perto_de"))
            ]
            locais = locais_ia or local["locais"]
            limpar = [c for c in (dados.get("limpar") or []) if c in REQ_VAZIO]
            msg = str(dados.get("mensagem") or "").strip()
            acao = "perguntar" if dados.get("acao") == "perguntar" else "buscar"
            fonte = "gemini"
        except (IAIndisponivel, ValueError, KeyError, TypeError,
                requests.RequestException) as exc:
            print("[POA IA] Gemini falhou; usando parser local:", exc)

    novo, notas = aplicar(req, patch, locais, limpar, gz)
    if not novo.get("finalidade") and acao == "buscar":
        acao = "perguntar"
        if not msg:
            msg = "Você pretende comprar ou alugar o imóvel?"
    return {"acao": acao, "mensagem": msg, "req": novo,
            "notas": notas, "fonte": fonte}


# ============================================================
# APLICAÇÃO DOS REQUISITOS — CASCATA DE RESOLUÇÃO
# ============================================================

def aplicar(req, patch, locais, limpar, gz):
    r = novo_req(**req)
    notas = []
    for campo in limpar:
        if campo in r:
            r[campo] = REQ_VAZIO[campo]
        if campo == "bairros" and "referencia" in r:
            r["referencia"] = None

    patch = dict(patch or {})
    raio = patch.pop("raio_km", None)
    for k, v in patch.items():
        if k not in r:
            continue
        if k == "entorno":
            r[k] = list(dict.fromkeys((r.get(k) or []) + v))
        else:
            r[k] = v

    if (r.get("preco_min") is not None and r.get("preco_max") is not None
            and r["preco_min"] > r["preco_max"]):
        r["preco_min"], r["preco_max"] = r["preco_max"], r["preco_min"]

    for loc in (locais or []):
        texto_local = str(loc.get("texto", "")).strip()
        if not texto_local:
            continue

        achado = None
        try:
            achado = gz.resolver(texto_local)
        except Exception as exc:
            print(f"[LOCAL] gz.resolver('{texto_local}') falhou: {exc}")

        if not achado:
            achado = _nominatim_resolver(texto_local)

        if not achado:
            try:
                achados = gz.bairros_no_texto(texto_local)
                if achados:
                    achado = {"nome": texto_local, "bairros": list(achados),
                              "lat": None, "lon": None, "tipo": "bairro"}
            except Exception as exc:
                print(f"[LOCAL] bairros_no_texto falhou: {exc}")

        if not achado:
            notas.append(
                f"Não consegui localizar '{texto_local}'; "
                "esse critério ficou de fora."
            )
            continue

        if loc.get("relacao") == "morar" and achado.get("bairros"):
            r["bairros"] = list(
                dict.fromkeys((r.get("bairros") or []) + achado["bairros"])
            )
        elif achado.get("lat") is not None and achado.get("lon") is not None:
            padrao = 2.0 if achado.get("tipo") != "ponto" else 1.5
            ref_ant = r.get("referencia") or {}
            r["referencia"] = {
                "nome": achado.get("nome") or texto_local,
                "lat": achado["lat"],
                "lon": achado["lon"],
                "raio_km": raio or ref_ant.get("raio_km") or padrao,
            }
        elif achado.get("bairros"):
            r["bairros"] = list(
                dict.fromkeys((r.get("bairros") or []) + achado["bairros"])
            )
        else:
            notas.append(f"'{texto_local}' sem coordenada disponível.")

    if raio and r.get("referencia"):
        r["referencia"]["raio_km"] = raio
    return r, notas


# ============================================================
# INTERPRETAÇÃO LOCAL
# ============================================================

_MULT = {"mil": 1e3, "k": 1e3, "milhao": 1e6, "milhoes": 1e6}
_MIN = r"(?:a partir de|minimo(?: de)?|acima de|mais de|pelo menos|no minimo|desde)"
_MAX = r"(?:ate|no maximo|maximo(?: de)?|menos de|abaixo de|limite de|teto de|orcamento de)"
_PERTO = (
    r"(?:perto|proximo|proxima|proximos|proximas|pertinho|prox\.?)"
    r"\s+(?:de|do|da|dos|das|a|ao|aos|as|à|às)\s+",
    r"(?:nas\s+)?(?:proximidades|imediacoes|arredores)\s+(?:de|do|da|dos|das)\s+",
    r"(?:ao lado|em frente|na regiao|no entorno|vizinh[oa])\s+(?:de|do|da|dos|das|a|ao)\s+",
    r"a\s+\d+(?:[.,]\d+)?\s*(?:km|m|metros?)\s+(?:de|do|da|dos|das)\s+",
)
_FIM_LOCAL = (
    r"\s+(?:com|sem|ate|para|pra|que|e\s+(?:com|ate|que|tambem)|ou|por|"
    r"ap|apto|num|dentro|raio|a\s+menos|longe|mas|bem|numa?|onde|perto|se)\b|[,;.!?]"
)
_ENTORNO = {
    "mercado": r"mercado|supermercado",
    "farmacia": r"farmacia",
    "escola": r"escola|colegio|creche",
    "saude": r"hospital|posto de saude|clinica|saude",
    "parque": r"parque|praca|area verde|verde",
    "transporte": r"onibus|transporte|metro|trensurb|parada",
    "restaurante": r"restaurante|cafe|padaria|bar\b",
    "academia": r"academia",
}


def _norm_num(texto):
    import unicodedata
    t = unicodedata.normalize("NFKD", str(texto).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 $.,²]", " ", t)


def _dinheiro(t):
    achados = []
    padrao = (
        r"(r\$\s*)?(\d{1,3}(?:\.\d{3})+|\d+(?:,\d+)?)"
        r"\s*(milhoes|milhao|mil|k)?\b(\s*reais)?"
    )
    for m in re.finditer(padrao, t):
        pref, num, mult, suf = m.groups()
        resto = t[m.end():m.end() + 14]
        if re.match(r"\s*(?:m2|m²|metros?|m\b|km|quarto|dorm|banh|vaga|"
                    r"andar|anos|%)", resto):
            continue
        valor = float(num.replace(".", "").replace(",", "."))
        if mult:
            valor *= _MULT[mult]
        if not (pref or suf or mult) and valor < 500:
            continue
        achados.append((valor, m.start(), m.end()))
    return achados


def interpretar_local(texto, gz) -> dict:
    t = norm(texto)
    tn = _norm_num(texto)
    p = {}
    locais = []

    if re.search(r"\b(alug\w*|locacao|locar)\b", t):
        p["finalidade"] = "aluguel"
    elif re.search(r"\b(compr\w*|venda|vender|financ\w*)\b", t):
        p["finalidade"] = "venda"

    if re.search(
        r"\b(sala comercial|loja|escritorio|ponto comercial|galpao|comercial)\b",
        t,
    ):
        p["uso"] = "comercial"
    elif re.search(r"\b(terreno|lote)\b", t):
        p["uso"] = "terreno"

    tipos = [
        tipo for tipo, rx in (
            ("Apartamento", r"apartamento|apto|\bap\b"),
            ("Casa em condomínio", r"casa (?:de |em )?condominio"),
            ("Casa", r"\bcasas?\b|sobrado"),
            ("Cobertura", r"cobertura"),
            ("Kitnet / Studio / Loft", r"kitnet|kit net|studio|loft|\bjk\b"),
        )
        if re.search(rx, t)
    ]
    if "Casa em condomínio" in tipos and "Casa" in tipos:
        tipos = [x for x in tipos if x != "Casa"]
    if tipos:
        p["tipos"] = tipos

    dinheiro = _dinheiro(tn)
    faixa = re.search(
        r"(?:entre|de)\s+\D{0,4}([\d.,]+\s*(?:mil|k)?)"
        r"\s*(?:e|a)\s+\D{0,4}([\d.,]+\s*(?:mil|k)?)",
        tn,
    )
    if len(dinheiro) >= 2 and faixa:
        valores = sorted(v for v, _, _ in dinheiro[:2])
        p["preco_min"], p["preco_max"] = valores[0], valores[1]
    else:
        for valor, inicio, _ in dinheiro:
            antes = tn[max(0, inicio - 28):inicio]
            pos_min = [m.end() for m in re.finditer(_MIN, antes)]
            pos_max = [m.end() for m in re.finditer(_MAX, antes)]
            if pos_min and (not pos_max or pos_min[-1] > pos_max[-1]):
                p["preco_min"] = valor
            else:
                p["preco_max"] = valor

    for chave, rx in (
        ("quartos_min", r"(\d+)\s*(?:quartos?|dormitorios?|dorms?|suites?)"),
        ("banheiros_min", r"(\d+)\s*(?:banheiros?|wc|lavabos?)"),
        ("vagas_min", r"(\d+)\s*(?:vagas?|garagens?)"),
    ):
        m = re.search(rx, t)
        if m:
            p[chave] = int(m.group(1))

    if (re.search(r"\b(garagem|vaga)\b", t) and "vagas_min" not in p
            and not re.search(
                r"\b(sem|nao|dispenso|dispensar)\s+(?:uma?\s+)?(garagem|vaga)\b",
                t)):
        p["vagas_min"] = 1

    m = re.search(r"(\d+)\s*(?:m2|m²|metros quadrados|metros)\b", t)
    if m:
        valor = float(m.group(1))
        antes = t[:m.start()]
        if re.search(_MAX + r"\s*$", antes):
            p["area_max"] = valor
        else:
            p["area_min"] = valor

    if re.search(r"\bmobiliad", t):
        p["mobiliado"] = not bool(
            re.search(r"\bsem mobilia|\bnao mobiliad", t)
        )

    if re.search(r"\b(pet|pets|cachorro|gato|animais|animal)\b", t):
        p["aceita_pet"] = not bool(
            re.search(
                r"\b(nao aceita|nao permitem|sem pet|nao quero pet|"
                r"nao quero animal|nao pode)\b",
                t,
            )
        )

    if re.search(r"enchente|alagamento|inundac|alaga", t):
        p["evitar_enchente"] = (
            "medio"
            if re.search(r"nenhum|zero|sem qualquer|longe", t)
            else "alto"
        )

    entorno = [c for c, rx in _ENTORNO.items() if re.search(rf"\b(?:{rx})", t)]
    if entorno:
        p["entorno"] = entorno

    for prioridade, rx in (
        ("preco", r"barat|economic|custo.?beneficio|menor preco"),
        ("espaco", r"espac|amplo|grande"),
        ("localizacao", r"localizacao|bem localizado"),
        ("entorno", r"a pe|perto de tudo|infraestrutura"),
    ):
        if re.search(rx, t):
            p["prioridade"] = prioridade
            break

    raio = re.search(
        r"(?:raio(?: de)?|ate|dentro de|a menos de|a)\s*"
        r"(\d+(?:[.,]\d+)?)\s*(km|m|metros?)\b",
        t,
    )
    if raio:
        valor = float(raio.group(1).replace(",", "."))
        p["raio_km"] = valor / 1000 if raio.group(2) != "km" else valor

    restante = t
    for rx in _PERTO:
        m = re.search(rx + r"(.+)", restante)
        if not m:
            continue
        candidato = re.split(_FIM_LOCAL, m.group(1))[0].strip()
        if candidato and len(candidato) >= 3:
            locais.append({"texto": candidato, "relacao": "perto_de"})
            restante = (restante[:m.start()] + " "
                        + restante[m.start(1) + len(candidato):])
        break

    try:
        bairros = gz.bairros_no_texto(restante)
    except Exception:
        bairros = []
    for bairro in bairros:
        try:
            nome = gz.nome(bairro)
        except Exception:
            nome = str(bairro)
        locais.append({"texto": nome, "relacao": "morar"})

    try:
        regioes = gz.regioes_no_texto(restante)
    except Exception:
        regioes = []
    for regiao in regioes:
        locais.append({"texto": str(regiao), "relacao": "morar"})

    return {"patch": p, "locais": locais}


# ============================================================
# REQUISITOS LEGÍVEIS
# ============================================================

def _req_legivel(req):
    return {
        k: v for k, v in (req or {}).items()
        if (v is not None and v != [] and v is not False
            and k != "incluir_sem_dado")
    }


# ============================================================
# CONSULTORIA — EXPLICAÇÃO LOCAL
# ============================================================

def _preco_seguro(valor):
    try:
        n = float(valor)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def explicar(ia, req, resultado, notas=()):
    stats = resultado.get("stats", {}) or {}
    relaxamentos = resultado.get("relaxamentos", []) or []
    avisos = resultado.get("avisos", []) or []
    df_resultado = resultado.get("df")
    try:
        quantidade = int(stats.get("n", 0) or 0)
    except (TypeError, ValueError):
        quantidade = 0

    top = []
    if df_resultado is not None and not getattr(df_resultado, "empty", True):
        for _, linha in df_resultado.head(3).iterrows():
            titulo = str(linha.get("titulo_exibicao", "") or "").strip()
            bairro = str(linha.get("bairro", "") or "").strip()
            preco = _preco_seguro(linha.get("preco"))
            try:
                razoes = motivos(linha, req)
            except Exception:
                razoes = []
            if isinstance(razoes, str):
                razoes = [razoes]
            elif not isinstance(razoes, (list, tuple)):
                razoes = []
            top.append({
                "titulo": titulo, "bairro": bairro, "preco": preco,
                "motivos": [str(x) for x in razoes[:2] if str(x).strip()],
            })

    if quantidade <= 0:
        texto = "Não encontrei imóveis que atendam a todos os critérios informados."
        criterio = ""
        for item in relaxamentos[:3]:
            if isinstance(item, dict) and item.get("rotulo"):
                criterio = str(item["rotulo"]).strip()
                if criterio:
                    break
        if criterio:
            texto += (f" A alternativa mais direta é flexibilizar "
                      f"{criterio.lower()} para abrir novas possibilidades.")
        else:
            texto += (" Podemos rever primeiro o critério que é menos "
                      "importante para você, preservando o que for essencial.")
        if avisos:
            texto += " Atenção: " + str(avisos[0]).strip()
        obs = [str(x).strip() for x in (notas or []) if str(x).strip()]
        return " ".join([texto, *obs])

    plural = "imóvel" if quantidade == 1 else "imóveis"
    texto = f"Encontrei {quantidade} {plural} compatíveis com sua busca."

    if top:
        d = top[0]
        partes = []
        if d["titulo"]:
            partes.append(d["titulo"])
        if d["bairro"]:
            partes.append(f"no bairro {d['bairro']}")
        if d["preco"] is not None:
            partes.append("por R$ " + f"{d['preco']:,.2f}".replace(",", "X")
                          .replace(".", ",").replace("X", "."))
        if partes:
            texto += " Uma opção que merece atenção é " + ", ".join(partes) + "."
        if d["motivos"]:
            texto += " Ela se destaca por " + " e ".join(d["motivos"]) + "."

    if len(top) > 1 and top[1]["bairro"]:
        texto += f" Também há uma alternativa em {top[1]['bairro']}."

    if relaxamentos:
        criterio = next(
            (str(x.get("rotulo", "")).strip() for x in relaxamentos[:3]
             if isinstance(x, dict) and str(x.get("rotulo", "")).strip()),
            "",
        )
        if criterio:
            texto += (f" Caso queira comparar mais opções, "
                      f"podemos flexibilizar {criterio.lower()}.")

    if avisos:
        aviso = str(avisos[0]).strip()
        if aviso:
            texto += " Atenção: " + aviso

    obs = [str(x).strip() for x in (notas or []) if str(x).strip()]
    return " ".join([texto, *obs])


# ============================================================
# SELF-TEST — só executa se você rodar `python poa_ia.py`
# ============================================================
if __name__ == "__main__":
    print("🟢 poa_ia OK")
    print("   TIPOS_VALIDOS:", len(TIPOS_VALIDOS), "itens")
    print("   Gemini:", Gemini)
    print("   interpretar:", interpretar)
    print("   aplicar:", aplicar)
    print("   explicar:", explicar)
    print("   _nominatim_resolver:", _nominatim_resolver)
