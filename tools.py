# El archivo que le explica al LLM qué herramientas tiene disponibles y cómo usarlas.
from rag import buscar_normativa_digital
from clasificador import clasificar_empresa

TOOLS = [
# TOOL 1= BUSCAR_NORMATIVA_DIGITAL 
    {
        "type": "function",
        "function": {
            "name": "buscar_normativa_digital",
            "description": (
                "Búsqueda semántica en ChromaDB (colección 'normativa_digital_eu') "
                "sobre las 10 normativas europeas para empresas digitales: "
                "GDPR, ePrivacy, Data Act, DGA, DSA, DMA, AI Act, NIS2, CRA y DORA. "
                "Usa esta herramienta SIEMPRE que el usuario pregunte sobre leyes, normativas, artículos, obligaciones, plazos o requisitos regulatorios. "
                "NO usar para saludos, conversación general o clasificación de empresas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Pregunta del usuario para buscar en la base de datos. "
                            "Conserva nombres de normas, artículos, fechas y términos técnicos. "
                            "Solo elimina saludos o muletillas conversacionales."
                        )
                    },
                    "metadatos_chroma": {
                        "type": "object",
                        "description": (
                            "Filtros opcionales para acotar la búsqueda. "
                            "Úsalos solo cuando el usuario mencione explícitamente "
                            "una norma concreta o un área temática. No inventes valores."
                        ),
                        "properties": {
                            "celex": {
                                "type": "string",
                                "enum": [
                                    "32016R0679",  # GDPR
                                    "32002L0058",  # ePrivacy
                                    "32023R2854",  # Data Act
                                    "32022R0868",  # DGA
                                    "32022R2065",  # DSA
                                    "32022R1925",  # DMA
                                    "32024R1689",  # AI Act
                                    "32022L2555",  # NIS2
                                    "32024R2847",  # CRA
                                    "32022R2554",  # DORA
                                ],
                                "description": "CELEX de la norma concreta. Solo si el usuario la menciona explícitamente."
                            },
                            "area": {
                                "type": "string",
                                "enum": ["datos", "mercado", "ia", "ciberseguridad"],
                                "description": "Área temática. Solo si la pregunta está claramente acotada a un área."
                            }
                        }
                    },
                    "top_k_final": {
                        "type": "integer",
                        "default": 15,
                        "description": "Fragmentos a devolver. Subir a 20-25 para preguntas compuestas."
                    }
                },
                "required": ["query"]
            }
        }
    },
# TOOL 2 = CLASIFICAR_EMPRESA
    {
        "type": "function",
        "function": {
            "name": "clasificar_empresa",
            "description": (
                "Clasifica qué normativas europeas aplican a una empresa digital "
                "en función de sus características. "
                "Usar SIEMPRE que el usuario describa su empresa y pregunte qué normas le aplican, "
                "qué debe cumplir, o pida una clasificación regulatoria. "
                "NO usar para preguntas sobre el contenido de una norma concreta."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sector": {
                        "type": "string",
                        "enum": [
                            "tecnologia", "fintech", "ecommerce", "salud",
                            "educacion", "medios", "industria", "otro"
                        ],
                        "description": "Sector principal de actividad de la empresa."
                    },
                    "tamano": {
                        "type": "string",
                        "enum": ["micro", "pequena", "mediana", "grande"],
                        "description": "Tamaño: micro (<10 empleados), pequeña (<50), mediana (<250), grande (≥250)."
                    },
                    "trata_datos_personales": {
                        "type": "boolean",
                        "description": "Si la empresa recoge o trata datos personales de usuarios."
                    },
                    "usa_cookies": {
                        "type": "boolean",
                        "description": "Si la empresa usa cookies o técnicas de seguimiento online."
                    },
                    "es_plataforma_intermediaria": {
                        "type": "boolean",
                        "description": "Si opera como marketplace, red social, hosting o motor de búsqueda."
                    },
                    "vende_productos_digitales": {
                        "type": "boolean",
                        "description": "Si fabrica o distribuye software, apps o dispositivos con elementos digitales."
                    },
                    "tiene_iot": {
                        "type": "boolean",
                        "description": "Si fabrica o vende dispositivos conectados (IoT)."
                    },
                    "es_sector_financiero": {
                        "type": "boolean",
                        "description": "Si es banco, fintech, aseguradora, gestora de fondos o similar."
                    },
                    "usa_ia": {
                        "type": "boolean",
                        "description": "Si desarrolla, despliega o distribuye sistemas de inteligencia artificial."
                    },
                    "descripcion": {
                        "type": "string",
                        "description": "Descripción libre de la actividad de la empresa para contexto adicional."
                    }
                },
                "required": [
                    "sector", "tamano", "trata_datos_personales", "usa_cookies",
                    "es_plataforma_intermediaria", "vende_productos_digitales",
                    "tiene_iot", "es_sector_financiero", "usa_ia"
                ]
            }
        }
    }
]

AVAILABLE_TOOLS = {
    "buscar_normativa_digital": buscar_normativa_digital,
    "clasificar_empresa":       clasificar_empresa,
}