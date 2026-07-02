# ingest.py lee los JSONs de outputjson/, trocea el texto en chunks por artículos, genera los embeddings con intfloat/multilingual-e5-base y los inserta en ChromaDB. Es el puente entre los documentos parseados y la base de datos vectorial que usa el RAG.
"""
Chunking por artículos y vectorización en ChromaDB.
Fuente exclusiva: CELLAR/EUR-Lex en español (FMX4).
"""
import re
import chromadb
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer

from cellarMain import search_download_parse, save_results, COLLECTION_NAME as _COLLECTION_NAME

try:
    from loguru import logger
except Exception:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


# -----------------------------------
# CONFIGURACIÓN
# -----------------------------------
CHROMA_PATH     = "./chroma_db"
COLLECTION_NAME = _COLLECTION_NAME   # "normativa_digital_eu"
MAX_CHUNK_SIZE  = 1500   # chars — óptimo para artículos regulatorios densos (≈400 tokens)
OVERLAP         = 150    # chars de solapamiento entre sub-chunks
MIN_CHUNK_LEN   = 10     # chars mínimos para que un chunk sea válido
BATCH_SIZE      = 100    # chunks por llamada a collection.upsert()

# modelo de embedding local
model = SentenceTransformer("BAAI/bge-m3")
# MODELOS PROBADOS 
#model = SentenceTransformer("intfloat/multilingual-e5-base")
#model = SentenceTransformer("intfloat/multilingual-e5-larg

# ChromaDB persistente
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(name=COLLECTION_NAME)


# -----------------------------------
# BLOQUE 1 — CHUNKER POR ARTÍCULOS (EUR-Lex / CELEX)
#-----------------------------------
# Detecta el inicio de cada artículo en múltiples variantes en español:
#   "Artículo 1", "Artículo 1 bis", "Art. 12 ter"
_ARTICLE_HEADER_PATTERN = re.compile(
    r"(?=^\s*(?:Article|Artículo|Art\.)\s+\d+[a-z]{0,4}"
    r"(?:\s+(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|"
    r"decies|undecies|duodecies|terdecies|vicies|tricies))?\s*$)",
    re.IGNORECASE | re.MULTILINE,
)
 
_ARTICLE_REF_HEAD = re.compile(
    r"^\s*((?:Article|Artículo|Art\.)\s+\d+[a-z]{0,4}"
    r"(?:\s+(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|"
    r"decies|undecies|duodecies|terdecies|vicies|tricies))?)\s*$",
    re.IGNORECASE,
)
 
 
def _extract_article_ref(block: str) -> str:
    first_line = block.split("\n", 1)[0].strip()
    m = _ARTICLE_REF_HEAD.match(first_line)
    if m:
        return m.group(1).strip()
    return "Preámbulo"
 
 
def chunk_by_articles(text: str) -> List[Dict[str, str]]:
    """Trocea el texto por artículos. Si un artículo supera MAX_CHUNK_SIZE
    se subdivide preservando la jerarquía semántica.
 
    Cada chunk devuelto es un dict con:
        - 'text'         : contenido del chunk
        - 'articulo_ref' : referencia del artículo origen (constante para
                           todos los subchunks de un mismo artículo)
        - 'subchunk_idx' : índice del subchunk dentro del artículo (0 si entero)
        - 'is_subchunk'  : bool
    """
    results: List[Dict[str, str]] = []
    splits = _ARTICLE_HEADER_PATTERN.split(text)
 
    for split in splits:
        split = (split or "").strip()
        if not split:
            continue
 
        ref = _extract_article_ref(split)
 
        if len(split) <= MAX_CHUNK_SIZE:
            results.append({
                "text": split,
                "articulo_ref": ref,
                "subchunk_idx": 0,
                "is_subchunk":  False,
            })
        else:
            for sub_idx, (chunk_text, _ref) in enumerate(
                _sub_chunk(split, ref, MAX_CHUNK_SIZE, OVERLAP)
            ):
                results.append({
                    "text": chunk_text,
                    "articulo_ref": ref,
                    "subchunk_idx": sub_idx,
                    "is_subchunk":  True,
                })
 
    return results
 
 
# -----------------------------------
# BLOQUE 2 — SUB-CHUNKER (artículos > MAX_CHUNK_SIZE)
# -----------------------------------
 
def _sub_chunk(text: str, ref: str, max_size: int, overlap: int) -> List[Tuple[str, str]]:
    """Divide un bloque grande respetando jerarquía semántica:
    apartados numerados → letras → numerales romanos → frases → corte por tamaño.
 
    Retorna lista de tuplas (texto_subchunk, ref_articulo).
    """
    separators = [
        r"\n\s*\d+\.\s",  # "1. ", "2. "
        r"\n\s*[a-z]\)\s",   # "a) ", "b) "
        r"\n\s*[ivxlc]+\)\s", # "i) ", "ii) "
        r"\.\s+(?=[A-ZÁÉÍÓÚ])",   # fin de frase + mayúscula
    ]
 
    results: List[Tuple[str, str]] = []
 
    for sep_pattern in separators:
        if len(text) <= max_size:
            break
        parts = re.split(sep_pattern, text)
        if len(parts) <= 1:
            continue
 
        buffer = ""
        for part in parts:
            if len(buffer) + len(part) <= max_size:
                buffer += part
            else:
                if buffer.strip():
                    results.append((buffer.strip(), ref))
                buffer = (buffer[-overlap:] + part) if (overlap and buffer) else part
        if buffer.strip():
            results.append((buffer.strip(), ref))
        return results
 
    # Último recurso: corte por tamaño con overlap, respetando palabras
    start = 0
    while start < len(text):
        end = start + max_size
        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space
        chunk = text[start:end].strip()
        if chunk:
            results.append((chunk, ref))
        start = end - overlap
        if start < 0:
            start = 0
        if end >= len(text):
            break
 
    return results
 
 
# -----------------------------------
# BLOQUE 3 — SMART CHUNK PRINCIPAL
# -----------------------------------
 
def smart_chunk(text: str, document_id: str = "") -> List[Dict[str, str]]:
    """Aplica chunking por artículos (única estrategia,
    ya que la fuente es exclusivamente CELLAR/EUR-Lex).
 
    Filtra chunks demasiado cortos al final.
    Aplica un límite absoluto de emergencia: si algún chunk supera
    MAX_CHUNK_SIZE * 3 (normalmente tablas de Anexos muy largas),
    se fuerza una división por tamaño independientemente del contenido.
    """
    chunks = chunk_by_articles(text)
 
    # Límite absoluto de emergencia — fuerza división de chunks anómalos
    HARD_LIMIT = MAX_CHUNK_SIZE * 3
    resultado_final = []
    for c in chunks:
        if len(c["text"].strip()) < MIN_CHUNK_LEN:
            continue
        if len(c["text"]) <= HARD_LIMIT:
            resultado_final.append(c)
        else:
            # Forzar división por tamaño para chunks que superan el límite absoluto
            sub_partes = _sub_chunk(c["text"], c["articulo_ref"], MAX_CHUNK_SIZE, OVERLAP)
            for sub_idx, (sub_texto, ref) in enumerate(sub_partes):
                if len(sub_texto.strip()) >= MIN_CHUNK_LEN:
                    resultado_final.append({
                        "text":         sub_texto,
                        "articulo_ref": ref,
                        "subchunk_idx": sub_idx,
                        "is_subchunk":  True,
                    })
 
    return resultado_final
 
 
# -----------------------------------
# BLOQUE 4 — METADATOS REGULATORIOS POR CELEX (estáticos)
# -----------------------------------
# Metadatos fijos por norma: área temática, tipo, ámbito y sector objetivo.
# Se asignan en ingesta para permitir filtrado directo en ChromaDB durante el RAG,
# especialmente útil para el caso de uso de clasificación por perfil de empresa.
 
CELEX_METADATA: Dict[str, Dict[str, str]] = {
    "02016R0679-20160504": {   # GDPR (consolidado)
        "area":               "datos",
        "tipo_norma":         "reglamento",
        "ambito_aplicacion":  "universal",
        "sector_objetivo":    "todos",
        "fecha_aplicacion":   "2018-05-25",
        "estado_vigencia":    "vigente",
    },
    "02002L0058-20091219": {   # ePrivacy (consolidado)
        "area":               "datos",
        "tipo_norma":         "directiva",
        "ambito_aplicacion":  "universal",
        "sector_objetivo":    "todos",
        "fecha_aplicacion":   "2003-10-31",
        "estado_vigencia":    "vigente",
    },
    "02023R2854-20231222": {   # Data Act (consolidado)
        "area":               "datos",
        "tipo_norma":         "reglamento",
        "ambito_aplicacion":  "condicional",
        "sector_objetivo":    "fabricantes",
        "fecha_aplicacion":   "2025-09-12",
        "estado_vigencia":    "vigente",
    },
    "02022R0868-20220603": {   # DGA (consolidado)
        "area":               "datos",
        "tipo_norma":         "reglamento",
        "ambito_aplicacion":  "condicional",
        "sector_objetivo":    "intermediarios",
        "fecha_aplicacion":   "2023-09-24",
        "estado_vigencia":    "vigente",
    },
    "32022R2065": {            # DSA (sin consolidado)
        "area":               "mercado",
        "tipo_norma":         "reglamento",
        "ambito_aplicacion":  "condicional",
        "sector_objetivo":    "plataformas",
        "fecha_aplicacion":   "2024-02-17",
        "estado_vigencia":    "vigente",
    },
    "02022R1925-20221012": {   # DMA (consolidado)
        "area":               "mercado",
        "tipo_norma":         "reglamento",
        "ambito_aplicacion":  "condicional",
        "sector_objetivo":    "plataformas",
        "fecha_aplicacion":   "2023-05-02",
        "estado_vigencia":    "vigente",
    },
    "02024R1689-20240712": {   # AI Act (consolidado)
        "area":               "ia",
        "tipo_norma":         "reglamento",
        "ambito_aplicacion":  "condicional",
        "sector_objetivo":    "todos",
        "fecha_aplicacion":   "2025-02-02",  # prohibiciones; GPAI: 2025-08-02; alto riesgo: 2026-08-02
        "estado_vigencia":    "en_transicion",
    },
    "32022L2555": {            # NIS2 (sin consolidado)
        "area":               "ciberseguridad",
        "tipo_norma":         "directiva",
        "ambito_aplicacion":  "condicional",
        "sector_objetivo":    "todos",
        "fecha_aplicacion":   "2024-10-18",
        "estado_vigencia":    "vigente",
    },
    "02024R2847-20241120": {   # CRA (consolidado)
        "area":               "ciberseguridad",
        "tipo_norma":         "reglamento",
        "ambito_aplicacion":  "condicional",
        "sector_objetivo":    "fabricantes",
        "fecha_aplicacion":   "2027-12-11",
        "estado_vigencia":    "en_transicion",
    },
    "32022R2554": {            # DORA (sin consolidado)
        "area":               "ciberseguridad",
        "tipo_norma":         "reglamento",
        "ambito_aplicacion":  "sectorial",
        "sector_objetivo":    "financiero",
        "fecha_aplicacion":   "2025-01-17",
        "estado_vigencia":    "vigente",
    },
}
 
 
def get_celex_metadata(celex: str) -> Dict[str, str]:
    """Devuelve los metadatos regulatorios estáticos para un CELEX dado.
    Si el CELEX no está en el diccionario, devuelve valores por defecto.
    """
    return CELEX_METADATA.get(celex, {
        "area": "otros",
        "tipo_norma": "desconocido",
        "ambito_aplicacion": "desconocido",
        "sector_objetivo":   "todos",
        "fecha_aplicacion":  "",
        "estado_vigencia":   "vigente",
    })
 
 
# Mapeo de CELEX original → CELEX consolidado.
# Necesario porque el parser devuelve el CELEX del acto original (ej: 32016R0679)
# pero CELEX_METADATA usa el CELEX consolidado (ej: 02016R0679-20160504).
# También corrige el CELEX truncado de ePrivacy (302L0058 → 32002L0058).
CELEX_ORIGINAL_MAP: Dict[str, str] = {
    "32016R0679": "02016R0679-20160504",  # GDPR
    "32002L0058": "02002L0058-20091219",  # ePrivacy
    "302L0058":   "02002L0058-20091219",  # ePrivacy (CELEX truncado por el parser)
    "32023R2854": "02023R2854-20231222",  # Data Act
    "32022R0868": "02022R0868-20220603",  # DGA
    "32022R1925": "02022R1925-20221012",  # DMA
    "32024R1689": "02024R1689-20240712",  # AI Act
    "32024R2847": "02024R2847-20241120",  # CRA
}
 
 
def get_celex_metadata(celex: str) -> Dict[str, str]:
    """Devuelve los metadatos regulatorios estáticos para un CELEX dado.
 
    Busca en este orden:
      1. Directo en CELEX_METADATA (para DSA, NIS2, DORA y consolidados)
      2. Mapeo inverso CELEX_ORIGINAL_MAP (para los 7 consolidados cuyo
         parser devuelve el CELEX original o truncado)
      3. Fallback con valores por defecto
    """
    if celex in CELEX_METADATA:
        return CELEX_METADATA[celex]
    mapped = CELEX_ORIGINAL_MAP.get(celex)
    if mapped and mapped in CELEX_METADATA:
        return CELEX_METADATA[mapped]
    return {
        "area":              "otros",
        "tipo_norma":        "desconocido",
        "ambito_aplicacion": "desconocido",
        "sector_objetivo":   "todos",
        "fecha_aplicacion":  "",
        "estado_vigencia":   "vigente",
    }
 
 
# -----------------------------------
# BLOQUE 5 — HELPERS DE INGESTA 
# -----------------------------------
 
def safe_slug(value: str) -> str:
    """Limpia un string para usarlo como parte de un ID de chunk."""
    value = str(value or "").strip()
    value = re.sub(r"\s+", "-", value)
    value = re.sub(r"[^A-Za-z0-9\-]", "", value)
    return value[:80] or "na"
 
 
def _normalizar_celex(celex: str) -> str:
    """Normaliza CELEX malformados que devuelve el parser FMX4.
    Caso conocido: ePrivacy aparece como '302L0058' en lugar de '32002L0058'
    porque el XML de CELLAR omite el dígito del siglo en el año.
    Patrón: si el CELEX tiene 8 chars y empieza por '3' seguido de año de 2 dígitos
    → insertar '0' para completar el año a 4 dígitos.
    """
    if not celex:
        return celex
    # Mapeo directo para casos conocidos
    _CELEX_FIXES = {
        "302L0058": "32002L0058",
    }
    return _CELEX_FIXES.get(celex, celex)
 
 
def build_base_metadata(doc: dict, collection_name: str) -> dict:
    meta  = doc.get("metadata") or {}
    dates = meta.get("dates") or {}
    oj    = meta.get("oj") or {}
    return {
        "source":   doc.get("document_id", "unknown"),
        "document_id":  doc.get("document_id", "unknown"),
        "collection":  collection_name,
        "celex": _normalizar_celex(meta.get("celex", "")),
        "eli":  meta.get("eli") or "",
        "eli_url": meta.get("eli_url") or "",
        "title": meta.get("title", ""),
        "language":meta.get("language", ""),
        "doc_number": meta.get("doc_number") or "",
        "date_document": dates.get("document") or "",
        "date_other": dates.get("other") or "",
        "creation_date": meta.get("creation_date") or "",
        "modification_date": meta.get("modification_date") or "",
        "date_force": meta.get("date_force") or "",
        "oj_collection": oj.get("collection") or "",
        "oj_number": oj.get("number") or "",
        "oj_year": oj.get("year") or "",
        "oj_language":  oj.get("language") or "",
    }
 
 
def make_chunk_id(document_id: str, chunk_type: str, articulo_ref: Optional[str], idx: int) -> str:
    art = safe_slug(articulo_ref or "noarticle")
    ctype = safe_slug(chunk_type or "content")
    docid = safe_slug(document_id)
    return f"{docid}-{ctype}-{art}-{idx:05d}"
 
 
# -----------------------------------
# BLOQUE 6 — INSERTAR EN CHROMADB
# -----------------------------------
 
def add_chunks_to_chroma(chunks, metadatas, ids, collection_name=COLLECTION_NAME):
    """Inserta chunks preparados en la colección ChromaDB indicada.
    Usa .upsert en lugar de .add para evitar duplicados en re-ingestas.
    BGE-M3 no requiere prefijos de query/passage — se encodea directamente.
    """
    collection = client.get_or_create_collection(name=collection_name)
 
    embeddings = model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=False,
    ).tolist()
 
    for start in range(0, len(ids), BATCH_SIZE):
        end = start + BATCH_SIZE
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
            documents=chunks[start:end],
        )
 
    logger.info(f"{len(ids)} chunks insertados en '{collection_name}'")
 
 
# -----------------------------------
# BLOQUE 7 — NÚMERO DE CHUNKS EN LA COLECCIÓN
# -----------------------------------
 
def get_collection_count(collection_name: str = COLLECTION_NAME) -> int:
    """Devuelve el número de chunks almacenados en la colección."""
    try:
        col = client.get_or_create_collection(name=collection_name)
        return col.count()
    except Exception:
        return 0
 
 
# -----------------------------------
# BLOQUE 8 — INGESTA DE DOCUMENTOS PARSEADOS EN CHROMADB
# -----------------------------------
def ingest_parsed_documents(parsed_output: dict, collection_name: str = COLLECTION_NAME):
    """Trocea, vectoriza e inserta en ChromaDB los documentos parseados.
 
    Pipeline por cada documento:
        1. smart_chunk(content) → chunks por artículos
        2. get_celex_metadata   → metadatos regulatorios estáticos por CELEX
        3. build_base_metadata  → metadatos del documento
        4. add_chunks_to_chroma → embeddings + upsert en ChromaDB
    """
    total_docs   = 0
    total_chunks = 0
 
    for doc in parsed_output.get("parsed_documents", []):
        if not isinstance(doc, dict):
            continue
 
        document_id = doc.get("document_id", "unknown")
        full_text   = str(doc.get("content") or "").strip()
 
        if not full_text:
            logger.warning(f"Documento sin content: {document_id}")
            continue
 
        total_docs += 1
 
        # Metadatos regulatorios estáticos por CELEX
        celex        = (doc.get("metadata") or {}).get("celex", "")
        reg_metadata = get_celex_metadata(celex)
 
        try:
            chunk_dicts = smart_chunk(full_text, document_id) or []
        except Exception as e:
            logger.error(f"smart_chunk falló en {document_id}: {e}")
            chunk_dicts = []
 
        if not chunk_dicts:
            logger.warning(f"0 chunks generados para {document_id}")
            continue
 
        ids, documents, metadatas = [], [], []
 
        for i, c in enumerate(chunk_dicts):
            if not isinstance(c, dict):
                continue
            text = str(c.get("text") or "").strip()
            if not text:
                continue
 
            articulo_ref = c.get("articulo_ref") or ""
            is_subchunk  = bool(c.get("is_subchunk", False))
            subchunk_idx = int(c.get("subchunk_idx", 0) or 0)
 
            chunk_id = make_chunk_id(
                document_id=document_id,
                chunk_type="content",
                articulo_ref=articulo_ref,
                idx=i,
            )
 
            metadata = {
                **build_base_metadata(doc, collection_name),
                **reg_metadata,   # area, tipo_norma, ambito_aplicacion, sector_objetivo, estado_vigencia
                "chunk_index":  i,
                "chunk_type":   "content",
                "articulo_ref": articulo_ref,
                "chunk_len":    len(text),
                "is_subchunk":  is_subchunk,
                "subchunk_idx": subchunk_idx,
            }
 
            ids.append(chunk_id)
            documents.append(text)
            metadatas.append(metadata)
 
        if not ids:
            logger.warning(f"0 chunks válidos para {document_id}")
            continue
 
        add_chunks_to_chroma(documents, metadatas, ids, collection_name)
        total_chunks += len(ids)
        logger.info(f"Ingerido: {document_id} ({len(ids)} chunks)")
 
    logger.info(f"Ingesta finalizada: {total_docs} docs, {total_chunks} chunks")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# BLOQUE 9 — ORQUESTACIÓN DE INGESTA (entrypoint principal)
# ══════════════════════════════════════════════════════════════════════════════
 
def ingest_from_celex(
    celex_list: List[str],
    lang: str = "SPA",
    filetype: str = "fmx4",
    limit: int = 5,
    save_json: bool = True,
):
    """Ingesta end-to-end desde CELLAR para una lista de CELEX.
 
    Pipeline por cada CELEX:
        1. cellarMain.search_download_parse → SPARQL → descarga ZIP → parsea FMX4 → JSON
        2. cellarMain.save_results  → guarda JSON en outputjson/
        3. ingest_parsed_documents  → smart_chunk + embeddings → ChromaDB
    """
    if not celex_list:
        logger.info("No hay CELEX que procesar")
        return
 
    print("\n" + "═" * 60)
    print(f"  INGESTA CELLAR — {len(celex_list)} CELEX")
    print(f"  Colección : {COLLECTION_NAME}")
    print(f"  DB path : {CHROMA_PATH}")
    print(f"  Lang/Type : {lang} / {filetype}")
    print(f"  Estado inicial: {get_collection_count(COLLECTION_NAME)} chunks")
    print("═" * 60 + "\n")
 
    for i, celex in enumerate(celex_list, start=1):
        celex = (celex or "").strip()
        if not celex:
            continue
 
        print(f"[{i}/{len(celex_list)}] CELEX: {celex}")
 
        try:
            result = search_download_parse(celex=celex, lang=lang, filetype=filetype, limit=limit)
        except Exception as e:
            logger.error(f"Error en search_download_parse({celex}): {e}")
            continue
 
        n_parsed = len(result.get("parsed_documents", []) or [])
        print(f"  Documentos parseados: {n_parsed}")
 
        if save_json and n_parsed > 0:
            try:
                save_results(result)
            except Exception as e:
                logger.warning(f"save_results falló: {e}")
 
        if n_parsed == 0:
            continue
 
        try:
            ingest_parsed_documents(result, collection_name=COLLECTION_NAME)
        except Exception as e:
            logger.error(f"Error en ingest_parsed_documents({celex}): {e}")
            continue
 
    total = get_collection_count(COLLECTION_NAME)
    print("\n" + "═" * 60)
    print(f"  INGESTA COMPLETADA")
    print(f"  Total chunks en '{COLLECTION_NAME}': {total}")
    print("═" * 60 + "\n")
 
 
# -----------------------------------
# BLOQUE 10 — CELEX A INGERIR
# -----------------------------------
 
CELEX_TO_INGEST: List[str] = [
    "02016R0679-20160504",  # GDPR (consolidado)
    "02002L0058-20091219",  # ePrivacy (consolidado)
    "02023R2854-20231222",  # Data Act (consolidado)
    "02022R0868-20220603",  # DGA (consolidado)
    "32022R2065",   # DSA (sin consolidado)
    "02022R1925-20221012",  # DMA (consolidado)
    "02024R1689-20240712",  # AI Act (consolidado)
    "32022L2555",  # NIS2 (sin consolidado)
    "02024R2847-20241120",  # CRA (consolidado)
    "32022R2554",  # DORA (sin consolidado)
]
 
if __name__ == "__main__":
    # Ingesta completa de los 10 CELEX del TFG.
    # Si quieres reconstruir desde cero, borra manualmente ./chroma_db/ antes.
    ingest_from_celex(
        celex_list=CELEX_TO_INGEST,
        lang="SPA",
        filetype="fmx4",
        limit=5,
        save_json=True,
    )
 