from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# -----------------------------------
# HELPERS XML
# -----------------------------------

def local_name(tag) -> str:
    """Devuelve el nombre XML sin namespace. Ej: '{ns}TITLE' → 'TITLE'."""
    if tag is None or not isinstance(tag, str):
        return ""
    return tag.split("}", 1)[1] if "}" in tag else tag


def clean_text(text: Optional[str]) -> str:
    """Normaliza espacios y elimina saltos múltiples."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def is_real_element(node) -> bool:
    """Comprueba que el nodo es un elemento XML real (no comentario ni PI)."""
    return hasattr(node, "tag") and isinstance(node.tag, str)


def get_all_text(elem) -> str:
    """Extrae todo el texto de un elemento y sus descendientes, normalizado."""
    if elem is None or not is_real_element(elem):
        return ""
    try:
        return clean_text(" ".join(elem.itertext()))
    except Exception:
        return ""


# -----------------------------------
# FORMATEADORES DE TABLAS Y LISTAS
# -----------------------------------

def format_table(table: Dict[str, Any]) -> str:
    """Convierte una tabla extraída del parser a texto estructurado plano.

    Formato de salida:
        BeginTable <título>:
        BeginHeaders: Col1 | Col2 | Col3 EndHeaders
        BeginRow: V1 | V2 | V3 EndRow
        ...
        EndTable <título>
    """
    table_title = table.get("title", "table")
    headers = " | ".join(table.get("headers", []))
    rows = "\n".join(
        "BeginRow: " + " | ".join(row) + " EndRow"
        for row in table.get("data", [])
    )
    return (
        f"BeginTable {table_title}:\n"
        f"BeginHeaders: {headers} EndHeaders\n"
        f"{rows}\n"
        f"EndTable {table_title}"
    )


def format_list(lst: Dict[str, Any]) -> str:
    """Convierte una lista extraída del parser a texto plano, un ítem por línea."""
    return "\n".join(lst.get("items", []))


# -----------------------------------
# CONTEXTO DEL PARSER
#-----------------------------------

@dataclass
class ParseContext:
    # Assets extraídos, clave = ID generado (ej: "tbl_1", "lst_2")
    tables:   Dict[str, Dict[str, Any]] = field(default_factory=dict)
    lists:    Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Mapeo nodo XML : ID para evitar extracciones duplicadas
    extracted_tables_by_node: Dict[int, str] = field(default_factory=dict)
    extracted_lists_by_node:  Dict[int, str] = field(default_factory=dict)

    # Contadores para generación de IDs secuenciales
    counters: Dict[str, int] = field(default_factory=lambda: {
        "tbl": 0,
        "lst": 0,
    })

    def next_id(self, prefix: str) -> str:
        """Incrementa el contador del prefijo y devuelve un ID como 'tbl_1'."""
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        return f"{prefix}_{self.counters[prefix]}"