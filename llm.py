import json
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv
from groq import Groq
from loguru import logger

from prompts import PROMPT_BASE, PROMPT_CIERRE, PROMPT_CLASIFICACION, PROMPT_CIERRE_CLASIFICACION,PROMPTS_AGENTES

from tools import AVAILABLE_TOOLS, TOOLS


class AsistenteRegulatorioDEU:
    def __init__(self): #inicializar
        env_path = os.path.join(ROOT_DIR, ".env")
        load_dotenv(dotenv_path=env_path)
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.modelo  = "openai/gpt-oss-120b"
        #self.modelo = "llama-3.3-70b-versatile"
        # CONVERSACIÓN LIMPIA (user-assistant, user-assistant)
        self.historial = []
        self.max_turnos_historial = 2   # 2 turnos completos = 4 mensajes
        self.max_tool_chars = 15000  # límite defensivo para outputs enormes


    # -----------------------------------
    # MOTOR BASE — Groq con Retry + Exponential Backoffa
    # -----------------------------------
    def _llamar_api(self, mensajes, tools=None):
        """Motor base para comunicarse con Groq — con Retry + Exponential Backoff."""
        intentos_maximos = 2
        espera = 5

        for intento in range(intentos_maximos):
            try:
                params = {
                    "model":  self.modelo,
                    "messages":    mensajes,
                    "temperature": 0.05,  # determinista (pero no tanto como 0.0)
                }
                if tools:
                    params["tools"]   = tools
                    params["tool_choice"] = "auto"

                response = self.client.chat.completions.create(**params)

                if hasattr(response, "usage") and response.usage:
                    usage = response.usage
                    logger.info(
                        f"Tokens — Prompt: {usage.prompt_tokens} | "
                        f"Generados: {usage.completion_tokens} | "
                        f"Total: {usage.total_tokens}"
                    )

                return response.choices[0].message

            except Exception as e:
                if "429" in str(e):
                    if intento < intentos_maximos - 1:
                        logger.warning(
                            "[429] Rate limit. Esperando %ss... (intento %s/%s)",
                            espera, intento + 1, intentos_maximos,
                        )
                        time.sleep(espera)
                        espera *= 2
                    else:
                        logger.error("[429] Rate limit agotado. No quedan reintentos.")
                        return None
                else:
                    logger.error(f"Error en API del modelo: {e}")
                    return None


    # -----------------------------------
    # GESTIÓN DEL HISTORIAL
    # -----------------------------------
    def _limpiar_historial(self):
        """Mantener solo mensajes user/assistant con content de dos turnos completos."""
        historial_limpio = []
        for msg in self.historial:
            role    = msg.get("role")
            content = msg.get("content")
            if role in ("user", "assistant") and content:
                historial_limpio.append({"role": role, "content": content})
        # Se queda con los últimos 4 elementos (2 turnos × 2 mensajes)
        self.historial = historial_limpio[-(self.max_turnos_historial * 2):]


    def _compactar_tool_output(self, resultado):
        """Compacta outputs enormes de tools para evitar errores por tamaño."""
        if resultado is None:
            return ""
        if not isinstance(resultado, str):
            try:
                resultado = json.dumps(resultado, ensure_ascii=False)
            except Exception:
                resultado = str(resultado)
        if len(resultado) <= self.max_tool_chars:
            return resultado
        logger.warning(
            f"[TOOL OUTPUT] Resultado demasiado largo ({len(resultado)} chars). "
            f"Se compacta a {self.max_tool_chars} chars."
        )
        return (
            resultado[:self.max_tool_chars]
            + "\n\n[TRUNCADO POR TAMAÑO PARA EVITAR EXCESO DE TOKENS]"
        )


    def _guardar_turno_en_historial(self, query, respuesta):
        """Guarda SOLO pregunta del usuario + respuesta final del asistente."""
        self.historial.append({"role": "user",      "content": query})
        self.historial.append({"role": "assistant", "content": respuesta})
        self._limpiar_historial()


    # -----------------------------------
    # FASE 1 — ENRUTADOR
    # -----------------------------------
    def _enrutar(self, query):
        """Llamada rápida sin herramientas para decidir la ruta del agente."""
        logger.info("[FASE 1] Analizando la consulta (Enrutador)...")
        mensajes = [
            {"role": "system", "content": PROMPTS_AGENTES},
            {"role": "user",   "content": query},
        ]
        respuesta_enrutador = self._llamar_api(mensajes, tools=None)

        if not respuesta_enrutador or not respuesta_enrutador.content:
            logger.warning("[Enrutador] Sin respuesta válida. Se usa ruta AGENTE_3_ESTANDAR.")
            return "AGENTE_3_ESTANDAR"

        decision = respuesta_enrutador.content.upper().strip()
        logger.info(f"[Enrutador] Decisión: {decision}")

        if "AGENTE_1_QA" in decision:
            return "AGENTE_1_QA"
        if "AGENTE_2_CLASIFICACION" in decision:
            return "AGENTE_2_CLASIFICACION"
        return "AGENTE_3_ESTANDAR"


    # ═-----------------------------------
    # FASE 2 + 3 — AGENTE CON TOOLS + CIERRE
    # -----------------------------------
    def _chat_con_tools(self, query, historial_base, prompt_activo, prompt_cierre):
        """Ejecuta el agente con tools y la fase de cierre.

        Reutiliza el patrón exacto del proyecto de referencia:
        - Fase 2: LLM con tools decide qué buscar y ejecuta la tool
        - Fase 3: LLM sin tools redacta la respuesta final con el contexto recuperado
        """
        mensaje_usuario = {"role": "user", "content": query}
        turn_context    = historial_base + [mensaje_usuario]

        for paso in range(1):  # una sola ronda de tools por turno
            mensajes = [{"role": "system", "content": prompt_activo}] + turn_context
            message  = self._llamar_api(mensajes, tools=TOOLS)

            if not message:
                return "Error al conectar con la API."

            # ¿El LLM quiere usar herramientas?
            if getattr(message, "tool_calls", None):
                turn_context.append(message.model_dump(exclude_none=True))

                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name

                    try:
                        tool_args = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError as e:
                        logger.error(f"Error parseando tool args: {e}")
                        tool_args = {"query": query}

                    logger.info(f"[Paso {paso+1}] Tool: {tool_name}")
                    if tool_name == "buscar_normativa_digital":
                        logger.info(f"[RAG] Query: {tool_args.get('query')}")
                        if "metadatos_chroma" in tool_args:
                            logger.info(f"[Filtros LLM] {tool_args['metadatos_chroma']}")
                    elif tool_name == "clasificar_empresa":
                        logger.info(f"[CLASIFICADOR] Perfil: {tool_args}")

                    func      = AVAILABLE_TOOLS.get(tool_name)
                    resultado = func(**tool_args) if func else "Tool no encontrada."

                    # Log del output RAG completo para depuración
                    if tool_name == "buscar_normativa_digital":
                        logger.info("=" * 80)
                        logger.info("[RAG OUTPUT] Resultado de buscar_normativa_digital:")
                        logger.info(str(resultado))
                        logger.info("=" * 80)

                    resultado_compactado = self._compactar_tool_output(resultado)
                    logger.success(f"[{tool_name}] Ejecutada con éxito.")

                    # El mensaje tool SOLO vive en turn_context (no en historial permanente)
                    turn_context.append({
                        "role":         "tool",
                        "tool_call_id": tool_call.id,
                        "name":         tool_name,
                        "content":      resultado_compactado,
                    })

                time.sleep(1.5)
                continue

            # Si no hay tools, esta ya es la respuesta final directa
            logger.info(f"[Directo] Respuesta sin tools (Paso {paso+1})")
            respuesta = (message.content or "").strip()
            self._guardar_turno_en_historial(query, respuesta)
            return respuesta

        # FASE 3 — CIERRE: redacción final con el contexto de tools acumulado
        logger.info("[FASE 3] Redactando respuesta final con prompt de cierre...")
        mensajes_cierre = [
            {"role": "system", "content": prompt_cierre},
        ] + turn_context + [
            {
                "role": "user",
                "content": (
                    f"Pregunta original: {query}\n\n"
                    "Redacta ahora la respuesta final para el usuario. "
                    "Sé claro, directo y cita la fuente."
                ),
            }
        ]

        respuesta_final_msg = self._llamar_api(mensajes_cierre, tools=None)

        if not respuesta_final_msg or not respuesta_final_msg.content:
            respuesta_final = (
                "Con base en la información recuperada, no fue posible generar "
                "una respuesta completa. Intenta reformular la pregunta."
            )
        else:
            respuesta_final = respuesta_final_msg.content.strip()

        self._guardar_turno_en_historial(query, respuesta_final)
        return respuesta_final


    # -----------------------------------
    # CHAT PRINCIPAL
    # -----------------------------------
    def chat(self, query):
        """Flujo principal del asistente regulatorio digital."""
        self._limpiar_historial()
        historial_base = list(self.historial)

        # FASE 1 — Enrutador
        ruta = self._enrutar(query)
        time.sleep(1)

        # ── RUTA ESTÁNDAR ─────────────────────────────────────────────────
        if ruta == "AGENTE_3_ESTANDAR":
            logger.info("[FASE 2] Ruta Estándar.")
            mensajes = [
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente cordial especializado en normativa digital europea. "
                        "Responde de forma breve, clara y educada. "
                        "Si la pregunta es sobre normativa específica, sugiere al usuario "
                        "que haga una pregunta concreta para consultar la base de datos oficial."
                    ),
                }
            ] + historial_base + [{"role": "user", "content": query}]

            respuesta_msg = self._llamar_api(mensajes)
            if not respuesta_msg:
                return "Error al conectar con la API."
            respuesta = (respuesta_msg.content or "").strip()
            self._guardar_turno_en_historial(query, respuesta)
            return respuesta

        # ── RUTA Q&A ──────────────────────────────────────────────────────
        elif ruta == "AGENTE_1_QA":
            logger.info("[FASE 2] Ruta Q&A: Consultando base de datos regulatoria...")
            return self._chat_con_tools(
                query          = query,
                historial_base = historial_base,
                prompt_activo  = PROMPT_BASE,
                prompt_cierre  = PROMPT_CIERRE,
            )

        # ── RUTA CLASIFICACIÓN ────────────────────────────────────────────
        elif ruta == "AGENTE_2_CLASIFICACION":
            logger.info("[FASE 2] Ruta Clasificación: Analizando perfil de empresa...")
            return self._chat_con_tools(
                query          = query,
                historial_base = historial_base,
                prompt_activo  = PROMPT_CLASIFICACION,
                prompt_cierre  = PROMPT_CIERRE_CLASIFICACION,
            )

        # ── FALLBACK ──────────────────────────────────────────────────────
        else:
            logger.warning("[FASE 2] Ruta desconocida. Usando Q&A por defecto.")
            return self._chat_con_tools(
                query          = query,
                historial_base = historial_base,
                prompt_activo  = PROMPT_BASE,
                prompt_cierre  = PROMPT_CIERRE,
            )


# ═════════════════════════════════════════════════════════════════════════════
# MAIN — Bucle de terminal
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    asistente = AsistenteRegulatorioDEU()
    print("\n" + "=" * 60)
    print("  ASISTENTE DE NORMATIVA DIGITAL EUROPEA")
    print("  Escribe 'salir' o 'exit' para cerrar")
    print("=" * 60)

    while True:
        user_input = input("\nPregunta: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ["salir", "exit"]:
            print("Hasta luego.")
            break

        start_time = time.time()
        respuesta  = asistente.chat(user_input)
        print(f"\nAgente: {respuesta}\n" + "—" * 60)
        logger.success(f"Consulta resuelta en {round(time.time() - start_time, 2)}s")