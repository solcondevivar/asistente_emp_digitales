# El parser.py convierte el XML FMX4 descargado de CELLAR en el JSON estándar que luego consume el ingest.py para trocear y vectorizar. Sin él, tienes el XML crudo de EUR-Lex pero no puedes meterlo en ChromaDB.
from __future__ import annotations

import os
import json
import re
import uuid
from typing import Any, Dict, List, Optional

from utils import (
    ParseContext,
    clean_text,
    get_all_text,
    is_real_element,
    local_name,
)
from lxml import etree


class FMX4Parser:
    """
    Parser FMX4 → JSON para el TFG de normativa digital europea.

    Igual que el proyecto de referencia Regulatoria_LLM con dos diferencias:
      1. Eliminados: fórmulas (_extract_formula) e imágenes (_extract_image)
         → las 10 normas del TFG son texto + tablas, sin fórmulas ni imágenes.
      2. Fallback de artículo en español: "Artículo {n}" en lugar de "Article {n}"
         → para que el chunker de ingest.py detecte el patrón correctamente.

    Estructura del JSON de salida:
    {
      "document_id": "32016R0679-SPA",
      "metadata": { title, language, celex, doc_number, dates, oj },
      "content":   "texto plano con {{table:tbl_1}} y {{list:lst_1}}",
      "tables":    { "tbl_1": { title, headers, data, ... } },
      "lists":     { "lst_1": { type, items } }
    }
    """

    def __init__(self):
        self.context = ParseContext()

    def _safe_int(self, value: Optional[str]) -> Optional[int]:
        try:
            return int(value) if value not in (None, "") else None
        except Exception:
            return None

    # -----------------------------------
    # PARSEO PRINCIPAL
    # -----------------------------------

    def parse_file(self, file_path: str) -> Dict[str, Any]:
        """Parsea un fichero XML FMX4 desde disco."""
        self.context = ParseContext()
        parser = etree.XMLParser(remove_blank_text=False, recover=False)
        tree = etree.parse(file_path, parser)
        root = tree.getroot()
        return self.parse_root(root, file_name=os.path.basename(file_path))

    def parse_string(self, xml_content: str, file_name: str = "<memory>") -> Dict[str, Any]:
        """Parsea XML proporcionado como string."""
        self.context = ParseContext()
        parser = etree.XMLParser(remove_blank_text=False, recover=False)
        root = etree.fromstring(xml_content.encode("utf-8"), parser=parser)
        return self.parse_root(root, file_name=file_name)

    def parse_root(self, root: etree._Element, file_name: str) -> Dict[str, Any]:
        """Extrae metadatos y contenido del root XML y devuelve el JSON estándar."""
        metadata    = self._extract_metadata(root)
        document_id = self._build_document_id(local_name(root.tag), metadata)
        content     = self._extract_main_content(root)
        content     = self._normalize_content(content)

        return {
            "document_id": document_id,
            "metadata":    metadata,
            "content":     content,
            "tables":      self.context.tables,
            "lists":       self.context.lists,
        }

    # -----------------------------------
    # EXTRACCIÓN DE METADATOS
    # -----------------------------------

    def _extract_metadata(self, root) -> Dict[str, Any]:
        metadata = {
            "title":         None,
            "document_type": local_name(root.tag),
            "language":      None,
            "celex":         None,
            "doc_number":    None,
            "dates":         {},
            "oj":            {},
        }

        metadata["title"] = self._extract_best_title(root)

        celex_elems = self._find_all_by_local_name(root, "NO.CELEX")
        if celex_elems:
            metadata["celex"] = get_all_text(celex_elems[0])

        bib_instance_cons_list = self._find_all_by_local_name(root, "BIB.INSTANCE.CONS")
        bib_instance_list      = self._find_all_by_local_name(root, "BIB.INSTANCE")

        bib      = None
        bib_kind = None

        if bib_instance_cons_list:
            bib      = bib_instance_cons_list[0]
            bib_kind = "CONS"
        elif bib_instance_list:
            bib      = bib_instance_list[0]
            bib_kind = "NORMAL"

        if bib is not None:
            lg_doc = self._find_first_child(bib, "LG.DOC")
            if lg_doc is not None:
                metadata["language"] = get_all_text(lg_doc)

            date_children = self._find_all_children(bib, "DATE")
            if date_children:
                metadata["dates"]["document"] = (
                    date_children[0].get("ISO") or get_all_text(date_children[0])
                )

            no_doc_children = self._find_all_children(bib, "NO.DOC")
            if no_doc_children:
                metadata["doc_number"] = self._normalize_no_doc(no_doc_children[0])

            if bib_kind == "CONS":
                doc_ref = self._find_first_child(bib, "DOCUMENT.REF.CONS")
            else:
                doc_ref = self._find_first_child(bib, "DOCUMENT.REF")

            if doc_ref is not None:
                metadata["oj"] = {
                    "collection":  self._child_text(doc_ref, "COLL"),
                    "number":  self._child_text(doc_ref, "NO.OJ"),
                    "year":  self._child_text(doc_ref, "YEAR"),
                    "page_first":  self._child_text(doc_ref, "PAGE.FIRST"),
                    "page_seq": self._child_text(doc_ref, "PAGE.SEQ"),
                    "language": self._child_text(doc_ref, "LG.OJ"),
                    "file": doc_ref.get("FILE"),
                    "volume_ref":  self._child_text(doc_ref, "VOLUME.REF"),
                }

        all_dates   = self._find_all_by_local_name(root, "DATE")
        date_values = []
        for d in all_dates:
            iso = d.get("ISO") or get_all_text(d)
            if iso:
                date_values.append(iso)

        if date_values and "document" not in metadata["dates"]:
            metadata["dates"]["document"] = date_values[0]

        uniq_dates = list(dict.fromkeys(date_values))
        if len(uniq_dates) > 1:
            metadata["dates"]["other"] = uniq_dates[1]

        return metadata

    def _extract_best_title(self, root) -> Optional[str]:
        for bib_data in self._find_all_by_local_name(root, "BIB.DATA"):
            title = self._find_first_child(bib_data, "TITLE")
            if title is not None:
                txt = get_all_text(title)
                if txt:
                    return txt

        for t in self._find_all_by_local_name(root, "TITLE"):
            txt = get_all_text(t)
            if txt:
                return txt

        return None

    def _normalize_no_doc(self, no_doc_elem) -> Optional[str]:
        if no_doc_elem is None:
            return None
        no_current = self._child_text(no_doc_elem, "NO.CURRENT")
        year       = self._child_text(no_doc_elem, "YEAR")
        com        = self._child_text(no_doc_elem, "COM")
        if no_current or year or com:
            return "/".join([p for p in [no_current, year, com] if p])
        return get_all_text(no_doc_elem) or None

    def _build_document_id(self, root_tag: str, metadata: Dict[str, Any]) -> str:
        celex = metadata.get("celex")
        lang  = metadata.get("language") or "UNK"
        if celex:
            return f"{celex}-{lang}"
        return f"{root_tag}-{uuid.uuid4().hex[:8]}"

    # -----------------------------------
    # EXTRACCIÓN DE CONTENIDO PRINCIPAL
    # -----------------------------------
    def _extract_main_content(self, root) -> str:
        root_tag = local_name(root.tag)

        if root_tag == "CONS.ACT":
            cons_doc = self._find_first_descendant(root, "CONS.DOC")
            if cons_doc is not None:
                return self._extract_text_from_container(cons_doc)

        if root_tag == "CONS.OTH":
            cons_oth_doc = self._find_first_descendant(root, "CONS.OTH.DOC")
            if cons_oth_doc is not None:
                return self._extract_text_from_container(cons_oth_doc)

        return self._extract_text_from_container(root)

    def _extract_text_from_container(self, elem) -> str:
        parts = []
        skip_tags = {
            "BIB.INSTANCE", "BIB.INSTANCE.CONS", "BIB.DATA", "FAM.COMP",
            "INFO.CONSLEG", "INFO.PROD", "DOCUMENT.REF", "DOCUMENT.REF.CONS",
            "INCLUSIONS", "NO.CELEX",
        }
        for child in self._iter_element_children(elem):
            if local_name(child.tag) in skip_tags:
                continue
            chunk = self._extract_node_text(child)
            if chunk:
                parts.append(chunk)
        return "\n\n".join([p for p in parts if p])

    def _extract_node_text(self, elem) -> str:
        """Despacha la extracción según el tipo de etiqueta XML."""
        tag = local_name(elem.tag)

        # ── assets estructurados ──────────────────────────────────────────
        if tag == "TBL":
            tid = self._extract_table(elem)
            return f"{{{{table:{tid}}}}}"

        if tag == "LIST":
            lid = self._extract_list(elem)
            return f"{{{{list:{lid}}}}}"

     

        # ── encabezados estructurales ─────────────────────────────────────
        if tag == "TITLE":
            return get_all_text(elem)

        if tag == "ARTICLE":
            return self._render_article(elem)

        if tag == "PARAG":
            return self._render_parag(elem)

        if tag == "SUBDIV":
            return self._render_subdiv(elem)

        if tag == "DIVISION":
            return self._render_division(elem)

        if tag == "GR.SEQ":
            return self._render_gr_seq(elem)

        if tag in {"PREAMBLE", "ENACTING.TERMS", "FINAL", "PROLOG", "CONTENTS"}:
            return self._render_children_joined(elem)

        if tag in {"P", "TXT", "ALINEA", "NP", "ANNOTATION", "COMMENT", "NOTICE"}:
            return self._render_inline_mixed(elem)

        if tag == "TOC":
            return self._render_toc(elem)

        # ── fallback genérico ─────────────────────────────────────────────
        if len(list(self._iter_element_children(elem))) == 0:
            return get_all_text(elem)

        return self._render_children_joined(elem)

    def _normalize_content(self, content: str) -> str:
        """Normaliza el contenido final: separa placeholders y colapsa líneas vacías."""
        # Solo table y list — formula e image eliminados
        content = re.sub(r"\s*\{\{(table|list):", r"\n{{\1:", content)
        content = re.sub(r"\}\}\s*", "}}\n", content)
        content = re.sub(r"\n{3,}", "\n\n", content)
        return content.strip()

    # -----------------------------------
    # EXTRACCIÓN DE ASSETS (tablas y listas)
    # -----------------------------------

    def _extract_table(self, elem) -> str:
        node_id = id(elem)
        if node_id in self.context.extracted_tables_by_node:
            return self.context.extracted_tables_by_node[node_id]

        table_id = self.context.next_id("tbl")
        self.context.extracted_tables_by_node[node_id] = table_id

        title   = self._child_text(elem, "TITLE")
        rows    = []
        headers = None

        corpus = self._find_first_child(elem, "CORPUS")
        if corpus is not None:
            flat_rows = []
            for child in self._iter_element_children(corpus):
                tag = local_name(child.tag)
                if tag == "ROW":
                    flat_rows.append(self._extract_row_simple(child))
                elif tag == "BLK":
                    flat_rows.extend(self._extract_blk_rows_simple(child))

            if flat_rows:
                headers = flat_rows[0]
                rows    = flat_rows[1:] if len(flat_rows) > 1 else []

        self.context.tables[table_id] = {
            "title":           title,
            "columns_count":   self._safe_int(elem.get("COLS")),
            "headers":         headers,
            "data":            rows,
            "page_size":       elem.get("PAGE.SIZE"),
            "sequence_number": elem.get("NO.SEQ"),
        }
        return table_id

    def _extract_blk_rows_simple(self, blk_elem) -> List[List[str]]:
        rows = []
        for child in self._iter_element_children(blk_elem):
            tag = local_name(child.tag)
            if tag == "ROW":
                rows.append(self._extract_row_simple(child))
            elif tag == "BLK":
                rows.extend(self._extract_blk_rows_simple(child))
        return rows

    def _extract_row_simple(self, row_elem) -> List[str]:
        return [get_all_text(cell) for cell in self._find_all_children(row_elem, "CELL")]

    def _extract_list(self, elem) -> str:
        node_id = id(elem)
        if node_id in self.context.extracted_lists_by_node:
            return self.context.extracted_lists_by_node[node_id]

        list_id = self.context.next_id("lst")
        self.context.extracted_lists_by_node[node_id] = list_id

        items = []
        for child in self._iter_element_children(elem):
            tag = local_name(child.tag)
            if tag in {"ITEM", "QUOT.S"}:
                items.append(get_all_text(child))

        self.context.lists[list_id] = {
            "type":  elem.get("TYPE"),
            "items": [i for i in items if i],
        }
        return list_id

    # -----------------------------------
    # RENDERERS
    # -----------------------------------

    def _render_article(self, elem) -> str:
        parts        = []
        ti_art       = self._child_text(elem, "TI.ART")
        sti_art      = self._child_text(elem, "STI.ART")
        identifier   = elem.get("IDENTIFIER")

        header_parts = []
        if ti_art:
            header_parts.append(ti_art)
        elif identifier:
            # único cambio respecto al original: "Artículo" en lugar de "Article"
            # para que el patrón del chunker en ingest.py lo detecte en español
            header_parts.append(f"Artículo {identifier}")

        if sti_art:
            header_parts.append(sti_art)

        if header_parts:
            parts.append("\n".join(header_parts))

        for child in self._iter_element_children(elem):
            if local_name(child.tag) in {"TI.ART", "STI.ART"}:
                continue
            txt = self._extract_node_text(child)
            if txt:
                parts.append(txt)

        return "\n".join(parts)

    def _render_parag(self, elem) -> str:
        parts    = []
        no_parag = self._child_text(elem, "NO.PARAG")
        if no_parag:
            parts.append(no_parag)
        for child in self._iter_element_children(elem):
            if local_name(child.tag) == "NO.PARAG":
                continue
            txt = self._extract_node_text(child)
            if txt:
                parts.append(txt)
        return "\n".join(parts)

    def _render_subdiv(self, elem) -> str:
        parts = []
        title = self._child_text(elem, "TITLE")
        if title:
            parts.append(title)
        for child in self._iter_element_children(elem):
            if local_name(child.tag) == "TITLE":
                continue
            txt = self._extract_node_text(child)
            if txt:
                parts.append(txt)
        return "\n".join(parts)

    def _render_division(self, elem) -> str:
        parts = []
        title = self._child_text(elem, "TITLE")
        if title:
            parts.append(title)
        for child in self._iter_element_children(elem):
            if local_name(child.tag) == "TITLE":
                continue
            txt = self._extract_node_text(child)
            if txt:
                parts.append(txt)
        return "\n".join(parts)

    def _render_gr_seq(self, elem) -> str:
        parts = []
        title = self._child_text(elem, "TITLE") or self._child_text(elem, "NO.GR.SEQ")
        if title:
            parts.append(title)
        for child in self._iter_element_children(elem):
            if local_name(child.tag) in {"TITLE", "NO.GR.SEQ", "LOC.NOTES"}:
                continue
            txt = self._extract_node_text(child)
            if txt:
                parts.append(txt)
        return "\n".join(parts)

    def _render_toc(self, elem) -> str:
        txt = get_all_text(elem)
        return txt if txt else ""

    def _render_children_joined(self, elem) -> str:
        parts = []
        for child in self._iter_element_children(elem):
            txt = self._extract_node_text(child)
            if txt:
                parts.append(txt)
        return "\n".join(parts)

    def _render_inline_mixed(self, elem) -> str:
        """Renderiza contenido inline mixto: texto, tablas, listas y tails."""
        parts = []

        if getattr(elem, "text", None):
            txt = clean_text(elem.text)
            if txt:
                parts.append(txt)

        for child in self._iter_element_children(elem):
            tag = local_name(child.tag)

            if tag == "TBL":
                tid = self._extract_table(child)
                parts.append(f"{{{{table:{tid}}}}}")

            elif tag == "LIST":
                lid = self._extract_list(child)
                parts.append(f"{{{{list:{lid}}}}}")

            # FORMULA, FORMULA.S e INCL.ELEMENT eliminados del TFG

            elif tag in {"HT", "FT", "DATE", "REF.DOC.OJ", "REF.DOC.ECR", "ITEM.REF"}:
                child_text = get_all_text(child)
                if child_text:
                    parts.append(child_text)

            elif tag == "NOTE":
                note_text = get_all_text(child)
                if note_text:
                    parts.append(f"[NOTE: {note_text}]")

            else:
                child_text = self._extract_node_text(child)
                if child_text:
                    parts.append(child_text)

            if getattr(child, "tail", None):
                tail = clean_text(child.tail)
                if tail:
                    parts.append(tail)

        return clean_text(" ".join(parts))

    # -----------------------------------
    # HELPERS XML
    # -----------------------------------

    def _iter_element_children(self, parent):
        for child in parent:
            if is_real_element(child):
                yield child

    def _find_first_child(self, parent, name: str):
        for child in self._iter_element_children(parent):
            if local_name(child.tag) == name:
                return child
        return None

    def _find_all_children(self, parent, name: str):
        return [
            child for child in self._iter_element_children(parent)
            if local_name(child.tag) == name
        ]

    def _find_all_by_local_name(self, elem, name: str):
        return [
            d for d in elem.iter()
            if is_real_element(d) and local_name(d.tag) == name
        ]

    def _find_first_descendant(self, elem, name: str):
        results = self._find_all_by_local_name(elem, name)
        return results[0] if results else None

    def _child_text(self, parent, child_name: str) -> Optional[str]:
        child = self._find_first_child(parent, child_name)
        txt   = get_all_text(child)
        return txt or None