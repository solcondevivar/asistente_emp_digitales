"""
RAG semántico para normativa digital europea.
Pipeline: encode query → Chroma dense retrieval → reranker → formateo contexto.
Sin BM25 ni RRF — solo búsqueda semántica pura con BGE-M3.
"""
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from loguru import logger
import re

CHROMA_PATH       = "./chroma_db"
COLLECTION_NAME   = "normativa_digital_eu"

DEFAULT_TOP_K_CHROMA = 30   # chunks recuperados de ChromaDB --retriever
DEFAULT_TOP_K_FINAL  = 15   # chunks devueltos tras reranking -- reranking
MAX_CONTEXT_CHARS    = 12000

logger.info("Cargando modelo de embeddings BGE-M3...")
model = SentenceTransformer("BAAI/bge-m3")
#MODELOS PROBADOS
#model = SentenceTransformer("intfloat/multilingual-e5-base")

logger.info("Cargando modelo de reranking...")
reranker_model = CrossEncoder("BAAI/bge-reranker-base")
#MODELOS PROBADOS
# "cross-encoder/ms-marco-MiniLM-L6-v2"  → más rápido, menos preciso en español
# "BAAI/bge-reranker-v2-m3" → más potente, más lento, el ordenador no lo soportaba

client     = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_collection(name=COLLECTION_NAME)


# -----------------------------------
# DETECCIÓN AUTOMÁTICA DE CELEX EN LA QUERY 
# -----------------------------------

# Mapa de nombres comunes → CELEX para detección en la query
_NOMBRE_A_CELEX = {
    "gdpr":        "32016R0679",
    "rgpd":        "32016R0679",
    "eprivacy":    "32002L0058",
    "e-privacy":   "32002L0058",
    "data act":    "32023R2854",
    "dga":         "32022R0868",
    "dsa":         "32022R2065",
    "dma":         "32022R1925",
    "ai act":      "32024R1689",
    "ley ia":      "32024R1689",
    "nis2":        "32022L2555",
    "nis 2":       "32022L2555",
    "cra":         "32024R2847",
    "dora":        "32022R2554",
}

# Mapa de nombres comunes → area para detección en la query
_NOMBRE_A_AREA = {
    "datos personales":    "datos",
    "protección de datos": "datos",
    "privacidad":          "datos",
    "cookies":             "datos",
    "plataformas":         "mercado",
    "marketplace":         "mercado",
    "servicios digitales": "mercado",
    "inteligencia artificial": "ia",
    "sistema de ia":       "ia",
    "modelo de ia":        "ia",
    "ciberseguridad":      "ciberseguridad",
    "resiliencia":         "ciberseguridad",
    "incidente":           "ciberseguridad",
}


def _detectar_filtros_query(query: str) -> dict:
    """Detecta automáticamente CELEX y área mencionados en la query.
    Si el usuario pregunta 'según el GDPR...' se filtra directamente por celex.
    """
    q = query.lower()
    filtros = {}

    # Detectar CELEX explícito en la query (ej: "32016R0679")
    celex_explicito = re.findall(
        r"\b(?:0|3)\d{4}[A-Z]\d{4}(?:-\d{8})?\b", query.upper()
    )
    if celex_explicito:
        filtros["celex"] = celex_explicito[0]
        return filtros  # CELEX explícito tiene prioridad, no buscar más

    # Detectar nombre de norma conocida
    for nombre, celex in _NOMBRE_A_CELEX.items():
        if nombre in q:
            filtros["celex"] = celex
            return filtros  # CELEX tiene prioridad sobre área

    # Detectar área temática
    for nombre, area in _NOMBRE_A_AREA.items():
        if nombre in q:
            filtros["area"] = area
            break

    return filtros


# -----------------------------------
# HELPERS DE FILTROS CHROMA
# Solo celex y area — los únicos útiles para este TFG
# -----------------------------------

def _construir_where(filtros: dict):
    if not filtros:
        return None
    if len(filtros) == 1:
        clave, valor = list(filtros.items())[0]
        return {clave: {"$eq": valor}}
    return {"$and": [{k: {"$eq": v}} for k, v in filtros.items()]}


def _normalizar_filtros(filtros: dict | None) -> dict:
    if not filtros:
        return {}
    # Solo celex y area son útiles para este TFG
    claves_validas = {"celex", "area"}
    return {k: v for k, v in filtros.items() if k in claves_validas and v not in (None, "")}


#-----------------------------------
# BÚSQUEDA SEMÁNTICA EN CHROMA
# Cascada: con filtros primero, sin filtros como fallback
#-----------------------------------

def _query_collection(query_embedding: list, top_k: int, filtros: dict):
    """Búsqueda vectorial con cascada de filtros.
    Intenta primero con filtros, cae a sin filtros si no hay resultados.
    """
    estrategias = [filtros, None] if filtros else [None]
    docs, metas, dists = [], [], []

    for estrategia in estrategias:
        where = _construir_where(estrategia)
        try:
            kwargs = {
                "query_embeddings": [query_embedding],
                "n_results":        min(top_k, collection.count()),
                "include":          ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where

            result = collection.query(**kwargs)
            docs  = result.get("documents",  [[]])[0]
            metas = result.get("metadatas",  [[]])[0]
            dists = result.get("distances",  [[]])[0]

            if docs:
                logger.info(
                    f"Chroma: {len(docs)} resultados "
                    f"(filtro: {estrategia or 'ninguno'})"
                )
                break

        except Exception as e:
            logger.warning(f"Error en Chroma con filtro {estrategia}: {e}")
            continue

    return docs, metas, dists


# -----------------------------------
# FORMATEO DEL CONTEXTO
# Opción A — truncado global: los chunks se incluyen completos hasta el límite.
# Nunca se corta un artículo a mitad — si el chunk completo no cabe, se para.
#-----------------------------------

def _formatear_contexto(resultados: list, top_k_final: int) -> str:
    bloques    = []
    chars_used = 0

    for i, item in enumerate(resultados[:top_k_final], start=1):
        texto = item["doc"]
        meta  = item["meta"] or {}

        title    = meta.get("title") or meta.get("source", "Documento")
        celex    = meta.get("celex", "")
        articulo = meta.get("articulo_ref", "Artículo no especificado")
        area     = meta.get("area", "")
        tipo     = meta.get("tipo_norma", "")
        eli_url  = meta.get("eli_url", "")

        referencia = f"{title} | {articulo}"
        if celex:
            referencia += f" | CELEX: {celex}"
        if area:
            referencia += f" | Área: {area}"
        if tipo:
            referencia += f" | Tipo: {tipo}"

        bloque = (
            f"\n{'=' * 70}\n"
            f"FRAGMENTO #{i}\n"
            f"FUENTE: {referencia}\n"
            + (f"URL: {eli_url}\n" if eli_url else "")
            + f"TEXTO REGULATORIO:\n{texto}\n"
        )

        # Opción A: incluir el chunk completo o no incluirlo — nunca cortar
        if chars_used + len(bloque) > MAX_CONTEXT_CHARS:
            logger.info(
                f"Contexto lleno tras {i-1} fragmentos "
                f"({chars_used} chars). Fragmento #{i} excluido."
            )
            break

        bloques.append(bloque)
        chars_used += len(bloque)

    return (
        "CONTEXTO REGULATORIO RECUPERADO.\n"
        "INSTRUCCIÓN: Responde SIEMPRE a la pregunta usando la información de los fragmentos. "
        "Si la respuesta está en varios fragmentos, combínalos. "
        "Si un fragmento contiene la respuesta parcial, indícalo explícitamente.\n"
        + "".join(bloques)
    )


# -----------------------------------
# FUNCIÓN PRINCIPAL
# -----------------------------------

def buscar_normativa_digital(
    query: str,
    metadatos_chroma: dict | None = None,
    top_k_final: int = DEFAULT_TOP_K_FINAL,
) -> str:
    """Retriever semántico para normativa digital europea.

    Pipeline:
        1. Detectar automáticamente CELEX o área en la query
        2. Merge con filtros manuales (metadatos_chroma) — manual tiene prioridad
        3. Encode query con BGE-M3 (sin prefijo)
        4. Dense retrieval en ChromaDB con cascada de filtros
        5. Reranking con bge-reranker-base
        6. Formateo del contexto con truncado global (chunks completos)

    Args:
        query:            Pregunta del usuario en español
        metadatos_chroma: Filtros manuales opcionales (celex, area)
        top_k_final:      Número de fragmentos a devolver (default 15)
    """
    top_k_final = int(top_k_final or DEFAULT_TOP_K_FINAL)

    # Detectar filtros automáticos desde la query y mergear con los manuales
    filtros_auto   = _detectar_filtros_query(query)
    filtros_manual = _normalizar_filtros(metadatos_chroma)
    # Los filtros manuales tienen prioridad sobre los automáticos
    filtros = {**filtros_auto, **filtros_manual}

    if filtros:
        logger.info(f"Filtros activos: {filtros}")

    # BGE-M3 no requiere prefijos — a diferencia de la familia E5
    query_embedding = model.encode(query).tolist()

    docs, metas, dists = _query_collection(
        query_embedding=query_embedding,
        top_k=DEFAULT_TOP_K_CHROMA,
        filtros=filtros,
    )

    if not docs:
        logger.error("Sin resultados en ChromaDB.")
        return "No se encontró información en la base de datos regulatoria."

    # Reranking: compara cada par (query, chunk) y puntúa relevancia
    candidatos = list(zip(docs, metas, dists))[:max(DEFAULT_TOP_K_CHROMA * 2, 40)]
    pairs      = [[query, doc] for doc, _, _ in candidatos]
    scores     = reranker_model.predict(pairs)

    ranked = []
    for (doc, meta, dist), score in zip(candidatos, scores):
        ranked.append({
            "doc":          doc,
            "meta":         meta or {},
            "rerank_score": float(score),
            "dist":         float(dist) if dist is not None else 999.0,
        })

    ranked.sort(key=lambda x: x["rerank_score"], reverse=True)

    logger.info("Top resultados tras reranking:")
    for i, item in enumerate(ranked[:top_k_final], start=1):
        meta = item["meta"]
        logger.info(
            f"#{i} | score={item['rerank_score']:.4f} | "
            f"celex={meta.get('celex', '')} | "
            f"art={meta.get('articulo_ref', '')} | "
            f"area={meta.get('area', '')}"
        )

    return _formatear_contexto(ranked, top_k_final)