from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Optional

import requests
from SPARQLWrapper import JSON, SPARQLWrapper

from parser import FMX4Parser
from utils import format_table, format_list

try:
    from loguru import logger
except Exception:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


# -----------------------------------
# CONFIGURACIÓN
# -----------------------------------

SPARQL_ENDPOINT = "https://publications.europa.eu/webapi/rdf/sparql"
COLLECTION_NAME= "normativa_digital_eu"
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

LANG_DEFAULT= "SPA"
FILETYPE_DEFAULT = "fmx4"

CELEX_LIST = [
    "02016R0679-20160504", # GDPR (consolidado)
    "02002L0058-20091219", # ePrivacy (consolidado)
    "02023R2854-20231222", # Data Act (consolidado)
    "02022R0868-20220603", # DGA (consolidado)
    "32022R2065", # DSA (sin consolidado)
    "02022R1925-20221012", # DMA (consolidado)
    "02024R1689-20240712", # AI Act (consolidado)
    "32022L2555", # NIS2 (sin consolidado)
    "02024R2847-20241120", # CRA (consolidado)
    "32022R2554", # DORA (sin consolidado)
]


# -----------------------------------
# SPARQL
# -----------------------------------

def run_sparql_query(query: str) -> list:
    sparql = SPARQLWrapper(SPARQL_ENDPOINT)
    sparql.setReturnFormat(JSON)
    sparql.setQuery(query)
    result = sparql.query().convert()
    if isinstance(result, bytes):
        result = json.loads(result.decode("utf-8"))
    bindings = result.get("results", {}).get("bindings", [])
    logger.info(f"Resultados SPARQL: {len(bindings)}")
    return bindings


def safe_filename(name: str) -> str:
    name = (name or "").strip()
    name = re.sub(r'[\\/*?:"<>|]+', "_", name)
    name = re.sub(r"\s+", "_", name)
    return name[:180] if name else "document"


def content_type_to_extension(content_type: str) -> str:
    ct = (content_type or "").lower().split(";")[0].strip()
    mapping = {
        "application/pdf": "pdf",
        "application/xml":"xml",
        "text/xml": "xml",
        "application/xhtml+xml": "xhtml",
        "text/html":  "html",
        "application/zip":"zip",
        "application/fmx4+xml":"xml",
        "text/plain": "txt",
    }
    if ct in mapping: return mapping[ct]
    if "xml"  in ct:  return "xml"
    if "html" in ct:  return "html"
    if "zip"  in ct:  return "zip"
    if "pdf"  in ct:  return "pdf"
    if "text" in ct:  return "txt"
    return "bin"


# ═════════════════════════════════════════════════════════════════════════════
# BÚSQUEDAS SPARQL
# ═════════════════════════════════════════════════════════════════════════════

def search_cellar_by_celex(
    celex: str,
    lang: str = LANG_DEFAULT,
    filetype: str = FILETYPE_DEFAULT,
    limit: int = 20,
) -> list:
    safe_celex = celex.replace('"', '\\"')
    query = f"""
    PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
    PREFIX purl: <http://purl.org/dc/elements/1.1/>
    PREFIX cmr: <http://publications.europa.eu/ontology/cdm/cmr#>

    SELECT DISTINCT ?work ?celex ?title ?date ?manifType ?item ?eli ?creationDate ?modDate ?dateForce
    WHERE {{
      ?work cdm:resource_legal_id_celex ?celex .
      FILTER(STR(?celex) = "{safe_celex}")
      ?expr cdm:expression_belongs_to_work ?work ;
            cdm:expression_uses_language ?langRes .
      ?langRes purl:identifier "{lang}" .
      ?manif cdm:manifestation_manifests_expression ?expr ;
             cdm:manifestation_type ?manifType .
      ?item cdm:item_belongs_to_manifestation ?manif .
      OPTIONAL {{ ?work cdm:work_date_document ?date . }}
      OPTIONAL {{ ?work cdm:resource_legal_eli ?eli . }}
      OPTIONAL {{ ?expr cdm:expression_title ?title . }}
      OPTIONAL {{ ?expr cmr:creationDate ?creationDate . }}
      OPTIONAL {{ ?expr cmr:lastModificationDate ?modDate . }}
      OPTIONAL {{ ?work cdm:resource_legal_date_entry-into-force ?dateForce . }}
      FILTER(STR(?manifType) = "{filetype}")
    }}
    ORDER BY DESC(?modDate) DESC(?date)
    LIMIT {limit}
    """
    return run_sparql_query(query)

# ORDER BY DESC(?modDate) DESC(?date) --  ordena las manifestaciones que CELLAR tiene de un mismo documento por fecha de modificación

# -----------------------------------
# DESCARGA Y CACHÉ
# -----------------------------------

def download_files_cached(results: list, cache_dir: Path = CACHE_DIR) -> list[Path]:
    downloaded_files = []
    cache_dir.mkdir(parents=True, exist_ok=True)

    for i, result in enumerate(results, start=1):
        item_url = result.get("item", {}).get("value")
        if not item_url:
            logger.warning(f"Saltando resultado {i}: sin item URL")
            continue

        celex = result.get("celex", {}).get("value")
        title = result.get("title", {}).get("value")

        try:
            response = requests.get(item_url, allow_redirects=True, timeout=60)
            response.raise_for_status()
            basename = f"{celex or title or 'document'}_{item_url.rstrip('/').split('/')[-1]}"
            ext      = content_type_to_extension(response.headers.get("Content-Type", ""))
            filename = safe_filename(basename) + "." + ext
            filepath = cache_dir / filename

            if filepath.exists():
                logger.info(f"Cache hit: {filename}")
                downloaded_files.append(filepath)
                continue

            with open(filepath, "wb") as f:
                f.write(response.content)
            logger.info(f"Descargado: {filename}")
            downloaded_files.append(filepath)

        except requests.RequestException as e:
            logger.error(f"Error descargando {item_url}: {e}")

    return downloaded_files


def extract_zip_to_cache(zip_path: Path, cache_dir: Path = CACHE_DIR) -> list[Path]:
    """Descomprime un ZIP FMX4 en cache/. Sin carpeta de imágenes (no aplica al TFG)."""
    extracted = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            target = cache_dir / Path(member).name
            if not target.exists():
                with open(target, "wb") as f:
                    f.write(zf.read(member))
                logger.info(f"Extraído: {target.name}")
            extracted.append(target)
    return extracted


# -----------------------------------
# PARSEO Y ENRIQUECIMIENTO
# -----------------------------------

def parse_cached_file(filepath: Path, parser: Optional[FMX4Parser] = None):
    """Parsea un fichero cacheado (ZIP o XML) con FMX4Parser."""
    parser = parser or FMX4Parser()

    if filepath.suffix.lower() == ".zip":
        extracted_files= extract_zip_to_cache(filepath)
        parsed_documents = []
        for extracted_file in extracted_files:
            if extracted_file.suffix.lower() == ".xml":
                parsed = parse_cached_file(extracted_file, parser)
                if parsed:
                    parsed_documents.append(parsed)
        return parsed_documents

    if filepath.suffix.lower() != ".xml":
        logger.warning(f"Archivo no soportado: {filepath.name}")
        return None

    try:
        return parser.parse_file(str(filepath))
    except Exception as e:
        logger.error(f"Error parseando {filepath.name}: {e}")
        return None


def enrich_parsed_document(doc: dict) -> dict:
    """Resuelve placeholders {{table:tbl_N}} y {{list:lst_N}} en el content."""
    if not isinstance(doc, dict):
        return doc

    content= doc.get("content", "")
    tables = doc.get("tables", {})
    lists = doc.get("lists", {})

    def replacer(match):
        tag_type = match.group(1)
        tag_id   = match.group(2)
        if tag_type == "table":
            obj = tables.get(tag_id)
            return format_table(obj) if obj else match.group(0)
        if tag_type == "list":
            obj = lists.get(tag_id)
            return format_list(obj) if obj else match.group(0)
        return match.group(0)

    doc["content"] = re.sub(r"\{\{(\w+):([^}]+)\}\}", replacer, content)
    return doc


def is_annex_document(doc: dict) -> bool:
    """Detecta si un documento es un Anexo para excluirlo de la ingesta."""
    if not isinstance(doc, dict):
        return False
    document_id = str(doc.get("document_id") or "").upper().strip()
    doc_type = str((doc.get("metadata") or {}).get("document_type") or "").upper().strip()
    title = str((doc.get("metadata") or {}).get("title") or "").upper().strip()
    return (
        document_id.startswith("ANNEX-")
        or doc_type == "ANNEX"
        or title.startswith("ANNEX")
        or title.startswith("ANEXO")
    )


# -----------------------------------
# PIPELINE PRINCIPAL
# -----------------------------------

def search_download_parse(
    celex: str,
    lang: str = LANG_DEFAULT,
    filetype: str = FILETYPE_DEFAULT,
    limit: int = 20,
) -> dict:
    # CELEX_LIST ya contiene el CELEX correcto para cada norma:
    # consolidado (02XXXXXX-YYYYMMDD) si existe, original (32XXXXXX) si no.
    results = search_cellar_by_celex(celex=celex, lang=lang, filetype=filetype, limit=limit)

    downloaded_files = download_files_cached(results)
    parser = FMX4Parser()
    candidate_docs = []   # acumula todos los ACT válidos antes de filtrar

    for idx, filepath in enumerate(downloaded_files):
        parsed = parse_cached_file(filepath, parser)
        if parsed is None:
            continue

        docs = parsed if isinstance(parsed, list) else [parsed]
        sparql_meta = results[idx] if idx < len(results) else {}

        creation_date  = sparql_meta.get("creationDate", {}).get("value", "")
        modification_date = sparql_meta.get("modDate",{}).get("value", "")
        celex_value = sparql_meta.get("celex", {}).get("value", "")
        date_force = sparql_meta.get("dateForce", {}).get("value", "")
        eli_value = sparql_meta.get("eli", {}).get("value", "")

        for doc in docs:
            if not isinstance(doc, dict):
                continue

            # Descartar documentos de metadatos/cabecera (DOC sin language)
            doc_type = (doc.get("metadata") or {}).get("document_type", "")
            language = (doc.get("metadata") or {}).get("language")
            if doc_type == "DOC" or not language:
                logger.info(f"Documento de cabecera excluido: {doc.get('document_id', 'unknown')}")
                continue

            if is_annex_document(doc):
                logger.info(f"Anexo excluido: {doc.get('document_id', 'unknown')}")
                continue

            doc = enrich_parsed_document(doc)
            doc.setdefault("metadata", {})
            doc["metadata"]["creation_date"]  = creation_date
            doc["metadata"]["modification_date"] = modification_date
            doc["metadata"]["date_force"]  = date_force
            doc["metadata"]["eli"] = eli_value
            doc["metadata"]["eli_url"] = (
                eli_value if eli_value.startswith("http")
                else (f"http://data.europa.eu/eli/{eli_value.lstrip('/')}" if eli_value else "")
            )
            if celex_value and not doc["metadata"].get("celex"):
                doc["metadata"]["celex"] = celex_value

            candidate_docs.append(doc)

    # Quedarse solo con el ACT más reciente por modification_date
    best_doc = max(
        candidate_docs,
        key=lambda d: d.get("metadata", {}).get("modification_date", ""),
        default=None,
    )
    parsed_documents = [best_doc] if best_doc else []

    if best_doc:
        logger.info(
            f"Seleccionado: {best_doc.get('document_id')} "
            f"(modification_date: {best_doc.get('metadata', {}).get('modification_date', '?')}) "
            f"de {len(candidate_docs)} candidatos"
        )

    return {
        "query":{"celex": celex, "lang": lang, "filetype": filetype, "limit": limit},
        "results":  results,
        "downloaded_files": [str(p) for p in downloaded_files],
        "parsed_documents": parsed_documents,
    }


def save_results(output: dict, output_dir: str = "outputjson"):
    """Guarda cada documento parseado como JSON individual en outputjson/."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_file = out / "summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    for i, doc in enumerate(output.get("parsed_documents", []), start=1):
        if not isinstance(doc, dict):
            continue
        doc_id = doc.get("document_id", f"doc_{i}")
        name = re.sub(r'[<>:"/\\|?*]', "_", str(doc_id))[:180]
        filepath = out / f"{name}.json"

        if filepath.exists():
            logger.info(f"Ya existe, se salta: {filepath.name}")
            continue

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        logger.info(f"Guardado: {filepath.name}")


# -----------------------------------
# MAIN
# -----------------------------------

if __name__ == "__main__":
    for celex in CELEX_LIST:
        logger.info(f"Procesando CELEX: {celex}")
        try:
            result = search_download_parse(celex=celex)
            save_results(result)
            logger.info(f"CELEX completado: {celex}")
        except Exception as e:
            logger.error(f"Error procesando {celex}: {e}")
            continue