"""
Clasificador determinista de normativas europeas para empresas digitales.
Implementa la tabla de aplicabilidad verificada: cada norma tiene su criterio
legal exacto extraído del articulado oficial.
El LLM extrae los parámetros del texto del usuario y llama a esta función —
la lógica de clasificación está en código, no en el LLM.
"""
import json
from typing import Any


# ══════════════════════════════════════════════════════════════════════════════
# CATÁLOGO DE NORMAS
# ══════════════════════════════════════════════════════════════════════════════

CATALOGO = {
    "GDPR": {
        "nombre": "Reglamento General de Protección de Datos",
        "celex": "32016R0679",
        "area":"datos",
        "tipo":"Reglamento (UE) 2016/679",
        "aplicacion":"2018-05-25",
    },
    "ePrivacy": {
        "nombre":"Directiva sobre privacidad en comunicaciones electrónicas",
        "celex":"32002L0058",
        "area":"datos",
        "tipo":"Directiva 2002/58/CE",
        "aplicacion":"2003-10-31",
    },
    "DataAct": {
        "nombre": "Reglamento de Datos (Data Act)",
        "celex": "32023R2854",
        "area":"datos",
        "tipo": "Reglamento (UE) 2023/2854",
        "aplicacion":  "2025-09-12",
    },
    "DGA": {
        "nombre":"Reglamento de Gobernanza de Datos",
        "celex":"32022R0868",
        "area": "datos",
        "tipo": "Reglamento (UE) 2022/868",
        "aplicacion":  "2023-09-24",
    },
    "DSA": {
        "nombre": "Ley de Servicios Digitales",
        "celex": "32022R2065",
        "area": "mercado",
        "tipo": "Reglamento (UE) 2022/2065",
        "aplicacion":  "2024-02-17",
    },
    "DMA": {
        "nombre":"Ley de Mercados Digitales",
        "celex":"32022R1925",
        "area":"mercado",
        "tipo":"Reglamento (UE) 2022/1925",
        "aplicacion": "2023-05-02",
    },
    "AIAct": {
        "nombre": "Reglamento de Inteligencia Artificial (AI Act)",
        "celex":"32024R1689",
        "area": "ia",
        "tipo":  "Reglamento (UE) 2024/1689",
        "aplicacion":  "2025-02-02",
    },
    "NIS2": {
        "nombre":"Directiva de Seguridad de Redes y Sistemas de Información",
        "celex": "32022L2555",
        "area":"ciberseguridad",
        "tipo": "Directiva (UE) 2022/2555",
        "aplicacion":  "2024-10-18",
    },
    "CRA": {
        "nombre":"Reglamento de Ciberresiliencia (CRA)",
        "celex": "32024R2847",
        "area": "ciberseguridad",
        "tipo": "Reglamento (UE) 2024/2847",
        "aplicacion": "2027-12-11",
    },
    "DORA": {
        "nombre":"Reglamento de Resiliencia Operativa Digital",
        "celex": "32022R2554",
        "area": "ciberseguridad",
        "tipo": "Reglamento (UE) 2022/2554",
        "aplicacion":  "2025-01-17",
    },
}

# Sectores cubiertos por NIS2 Anexo I y II relevantes para empresas digitales
_SECTORES_NIS2 = {
    "tecnologia", "fintech", "salud", "ecommerce", "medios", "industria"
}

# Tamaños que superan el umbral NIS2 (mediana y grande)
_TAMANOS_NIS2 = {"mediana", "grande"}


# -----------------------------------
# HELPERS
# -----------------------------------

def _norma_aplica(clave: str, criterio: str, articulo: str, obligaciones: list[str]) -> dict:
    """Construye un dict de norma aplicable."""
    n = CATALOGO[clave]
    return {
        "norma":  n["nombre"],
        "celex": n["celex"],
        "area":  n["area"],
        "tipo": n["tipo"],
        "criterio": criterio,
        "articulo_ref": articulo,
        "obligaciones": obligaciones,
        "fecha_aplicacion": n["aplicacion"],
    }


def _norma_no_aplica(clave: str, razon: str) -> dict:
    """Construye un dict de norma no aplicable."""
    n = CATALOGO[clave]
    return {
        "norma": n["nombre"],
        "celex": n["celex"],
        "area": n["area"],
        "razon": razon,
    }


# -----------------------------------
# FUNCIÓN PRINCIPAL
# -----------------------------------

def clasificar_empresa(
    sector: str,
    tamano:  str,
    trata_datos_personales: bool,
    usa_cookies:  bool,
    es_plataforma_intermediaria: bool,
    vende_productos_digitales: bool,
    tiene_iot:  bool,
    es_sector_financiero: bool,
    usa_ia:  bool,
    descripcion: str = "",
) -> str:
    """Clasifica qué normativas europeas aplican a una empresa digital.

    Aplica la tabla de aplicabilidad verificada con los criterios legales
    exactos de cada norma. Devuelve un JSON con normas aplicables y no aplicables.

    Args:
        sector:                     Sector de actividad (tecnologia, fintech, etc.)
        tamano:                     Tamaño empresa (micro, pequena, mediana, grande)
        trata_datos_personales:     Recoge o trata datos personales de usuarios UE
        usa_cookies:                Usa cookies o técnicas de seguimiento online
        es_plataforma_intermediaria: Opera como marketplace, red social o hosting
        vende_productos_digitales:  Fabrica o distribuye software/apps/hardware digital
        tiene_iot:                  Fabrica o vende dispositivos IoT
        es_sector_financiero:       Es entidad financiera regulada
        usa_ia:                     Desarrolla, despliega o distribuye sistemas de IA
        descripcion:                Descripción libre adicional de la empresa
    """
    aplicables     = []
    no_aplicables  = []

    # ── GDPR ─────────────────────────────────────────────────────────────────
    # Art. 3: aplica a toda organización que trate datos de personas en la UE
    if trata_datos_personales:
        aplicables.append(_norma_aplica(
            "GDPR",
            criterio="Trata datos personales de personas físicas en la UE (Art. 3)",
            articulo="Art. 3, 6, 13",
            obligaciones=[
                "Base legal para el tratamiento (Art. 6)",
                "Informar a los interesados (Arts. 13-14)",
                "Respetar derechos de acceso, rectificación y supresión (Arts. 15-17)",
                "Notificar brechas de seguridad en 72h (Art. 33)",
                "DPO si procesa datos a gran escala o categorías especiales (Art. 37)",
            ]
        ))
    else:
        no_aplicables.append(_norma_no_aplica(
            "GDPR",
            "La empresa no trata datos personales de personas físicas en la UE"
        ))

    # ── ePrivacy ──────────────────────────────────────────────────────────────
    # Art. 5.3: aplica a cualquier entidad que use cookies o comunicaciones electrónicas
    if usa_cookies or trata_datos_personales:
        aplicables.append(_norma_aplica(
            "ePrivacy",
            criterio="Usa cookies o técnicas de seguimiento en dispositivos de usuarios UE (Art. 5.3)",
            articulo="Art. 5.3",
            obligaciones=[
                "Consentimiento previo e informado para cookies no esenciales (Art. 5.3)",
                "Política de cookies clara y accesible",
                "Respetar la configuración de privacidad del navegador",
            ]
        ))
    else:
        no_aplicables.append(_norma_no_aplica(
            "ePrivacy",
            "La empresa no usa cookies ni servicios de comunicaciones electrónicas"
        ))

    # ── Data Act ──────────────────────────────────────────────────────────────
    # Art. 3-5: aplica a fabricantes de productos IoT y proveedores de servicios cloud
    # Excepción: microempresas y pequeñas empresas exentas del capítulo IoT (Art. 7)
    if tiene_iot and tamano not in ("micro", "pequena"):
        aplicables.append(_norma_aplica(
            "DataAct",
            criterio="Fabrica dispositivos IoT y supera el umbral de microempresa (Arts. 3-5, 7)",
            articulo="Arts. 3, 4, 5",
            obligaciones=[
                "Dar acceso a datos generados por el dispositivo al usuario (Art. 4)",
                "Facilitar acceso a datos en tiempo real (Art. 5)",
                "Permitir al usuario compartir datos con terceros (Art. 5)",
            ]
        ))
    elif tiene_iot and tamano in ("micro", "pequena"):
        no_aplicables.append(_norma_no_aplica(
            "DataAct",
            "Fabrica IoT pero está exenta como micro o pequeña empresa (Art. 7)"
        ))
    else:
        no_aplicables.append(_norma_no_aplica(
            "DataAct",
            "No fabrica dispositivos IoT ni presta servicios cloud en la UE"
        ))

    # ── DGA ───────────────────────────────────────────────────────────────────
    # Art. 2: solo intermediarios de datos, organizaciones altruistas o reutilización
    # de datos del sector público — no aplica a la mayoría de empresas digitales
    if sector in ("tecnologia",) and es_plataforma_intermediaria:
        aplicables.append(_norma_aplica(
            "DGA",
            criterio="Opera como intermediario de datos ofreciendo servicios B2B o B2C (Art. 2.11)",
            articulo="Arts. 2, 10, 11",
            obligaciones=[
                "Registrarse como servicio de intermediación de datos (Art. 10)",
                "Notificar actividad a autoridad competente (Art. 11)",
                "Garantizar neutralidad e imparcialidad (Art. 12)",
            ]
        ))
    else:
        no_aplicables.append(_norma_no_aplica(
            "DGA",
            "No opera como intermediario de datos ni reutiliza datos del sector público"
        ))

    # ── DSA ───────────────────────────────────────────────────────────────────
    # Art. 2: aplica a proveedores de servicios intermediarios online en la UE
    if es_plataforma_intermediaria:
        aplicables.append(_norma_aplica(
            "DSA",
            criterio="Opera como proveedor de servicios intermediarios online en la UE (Art. 2)",
            articulo="Arts. 2, 11, 12, 13, 14, 15",
            obligaciones=[
                "Designar punto de contacto único (Art. 11)",
                "Publicar condiciones de servicio claras (Art. 12)",
                "Mecanismo de notificación de contenido ilegal (Art. 16)",
                "Informes de transparencia anuales (Art. 15)",
                "Obligaciones reforzadas si supera 45M usuarios/mes (Art. 33)",
            ]
        ))
    else:
        no_aplicables.append(_norma_no_aplica(
            "DSA",
            "No opera como servicio intermediario online (marketplace, red social, hosting…)"
        ))

    # ── DMA ───────────────────────────────────────────────────────────────────
    # Art. 3: solo gatekeepers designados por la Comisión — grandes tech
    # Umbrales: >45M usuarios/mes, >10.000 usuarios empresariales, >75.000M€ capitalización
    if tamano == "grande" and es_plataforma_intermediaria:
        no_aplicables.append(_norma_no_aplica(
            "DMA",
            "Solo aplica a 'gatekeepers' designados formalmente por la Comisión Europea "
            "(Google, Apple, Meta, Amazon, Microsoft, ByteDance). "
            "Umbral: >45M usuarios/mes UE, >10.000 usuarios empresariales y >75.000M€ capitalización (Art. 3)"
        ))
    else:
        no_aplicables.append(_norma_no_aplica(
            "DMA",
            "Solo aplica a grandes plataformas designadas como 'gatekeeper' por la Comisión (Art. 3). "
            "No aplica a la inmensa mayoría de empresas digitales"
        ))

    # ── AI Act ────────────────────────────────────────────────────────────────
    # Art. 2: aplica a proveedores, desplegadores, importadores y distribuidores de IA en la UE
    if usa_ia:
        aplicables.append(_norma_aplica(
            "AIAct",
            criterio="Desarrolla, despliega o distribuye sistemas de IA en la UE (Art. 2)",
            articulo="Art. 2, 5, 6, 9-15, Anexo III",
            obligaciones=[
                "Clasificar el sistema de IA por nivel de riesgo (Arts. 5-6, Anexo III)",
                "Sistemas prohibidos: no usar (Art. 5)",
                "Alto riesgo: sistema de gestión de riesgos, documentación técnica, "
                "supervisión humana (Arts. 9-14)",
                "Riesgo limitado: obligaciones de transparencia (Art. 50)",
                "Modelos GPAI: documentación técnica y política de derechos de autor (Art. 53)",
            ]
        ))
    else:
        no_aplicables.append(_norma_no_aplica(
            "AIAct",
            "La empresa no desarrolla, despliega ni distribuye sistemas de IA en la UE"
        ))

    # ── NIS2 ─────────────────────────────────────────────────────────────────
    # Art. 2-3: entidades medianas o grandes (+50 empleados o +10M€) en sectores Anexo I/II
    es_sector_nis2 = sector in _SECTORES_NIS2 or es_plataforma_intermediaria
    supera_umbral  = tamano in _TAMANOS_NIS2

    if es_sector_nis2 and supera_umbral:
        aplicables.append(_norma_aplica(
            "NIS2",
            criterio=(
                f"Entidad {'esencial' if tamano == 'grande' else 'importante'} "
                f"en sector cubierto por Anexo I/II con umbral de tamaño superado "
                f"(Arts. 2, 3)"
            ),
            articulo="Arts. 2, 3, 21, 23",
            obligaciones=[
                "Medidas de gestión de riesgos de ciberseguridad (Art. 21)",
                "Notificación de incidentes graves en 24h (alerta temprana) y 72h (Art. 23)",
                "Seguridad de la cadena de suministro (Art. 21.2.d)",
                "Autenticación multifactor (Art. 21.2.j)",
                "Registrarse ante autoridad nacional competente",
            ]
        ))
    elif es_sector_nis2 and not supera_umbral:
        no_aplicables.append(_norma_no_aplica(
            "NIS2",
            f"Opera en sector cubierto pero no supera el umbral de tamaño "
            f"(requiere +50 empleados o +10M€ facturación, Art. 2)"
        ))
    else:
        no_aplicables.append(_norma_no_aplica(
            "NIS2",
            "El sector de actividad no está cubierto por los Anexos I y II de NIS2"
        ))

    # ── CRA ───────────────────────────────────────────────────────────────────
    # Art. 2: fabricantes, importadores y distribuidores de productos con elementos digitales
    # Excepción: open source sin ánimo de lucro, SaaS puro
    if vende_productos_digitales or tiene_iot:
        aplicables.append(_norma_aplica(
            "CRA",
            criterio="Fabrica, importa o distribuye productos con elementos digitales en la UE (Art. 2)",
            articulo="Art. 2, 13, Anexo I",
            obligaciones=[
                "Seguridad por diseño: sin vulnerabilidades conocidas explotables (Anexo I)",
                "Configuración segura por defecto (Anexo I)",
                "Actualizaciones de seguridad durante el ciclo de vida del producto (Art. 13)",
                "Documentación técnica y declaración de conformidad CE (Art. 28)",
                "Notificación de vulnerabilidades activamente explotadas en 24h (Art. 14)",
            ]
        ))
    else:
        no_aplicables.append(_norma_no_aplica(
            "CRA",
            "No fabrica ni distribuye productos con elementos digitales en la UE. "
            "El SaaS puro está excluido del CRA (cubierto por NIS2)"
        ))

    # ── DORA ─────────────────────────────────────────────════════════════════
    # Art. 2: exclusivamente entidades financieras reguladas
    if es_sector_financiero:
        aplicables.append(_norma_aplica(
            "DORA",
            criterio="Es entidad financiera regulada en la UE (Art. 2)",
            articulo="Arts. 2, 6, 19, 24, 28",
            obligaciones=[
                "Marco de gestión del riesgo TIC (Art. 6)",
                "Clasificación y notificación de incidentes TIC graves (Art. 19)",
                "Pruebas de resiliencia operativa digital (Art. 24)",
                "Gestión del riesgo de terceros proveedores TIC (Art. 28)",
                "Compartición de inteligencia sobre ciberamenazas (Art. 45)",
            ]
        ))
    else:
        no_aplicables.append(_norma_no_aplica(
            "DORA",
            "Solo aplica a entidades financieras reguladas: bancos, aseguradoras, "
            "gestoras de fondos, fintechs de pago, proveedores de criptoactivos (Art. 2)"
        ))

    # ── Resultado ─────────────────────────────────────────────────────────────
    resultado = {
        "perfil": {
            "sector":  sector,
            "tamano":    tamano,
            "trata_datos_personales":  trata_datos_personales,
            "usa_cookies":  usa_cookies,
            "es_plataforma_intermediaria": es_plataforma_intermediaria,
            "vende_productos_digitales":  vende_productos_digitales,
            "tiene_iot":   tiene_iot,
            "es_sector_financiero":  es_sector_financiero,
            "usa_ia":   usa_ia,
            "descripcion":  descripcion,
        },
        "resumen": {
            "total_aplicables":  len(aplicables),
            "total_no_aplicables": len(no_aplicables),
            "areas_afectadas":  list({n["area"] for n in aplicables}),
        },
        "normativas_aplicables": aplicables,
        "normativas_no_aplicables":  no_aplicables,
    }

    return json.dumps(resultado, ensure_ascii=False, indent=2)