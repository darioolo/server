import os
import ast
import re
import io
import json
import time
import shutil
import socket
import struct
import base64
import hashlib
import zipfile
import subprocess
import threading
import urllib.request
import urllib.parse
import urllib.error
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

try:
    from google import genai
    HAS_GENAI_SDK = True
except ImportError:
    genai = None
    HAS_GENAI_SDK = False

# ==============================================================================
# CONFIGURACIÓN DEL SERVIDOR Y ALMACENAMIENTO LOCAL
# ==============================================================================
PORT = int(os.environ.get("DEVHUB_PORT", 8080))
BASE_DIR = Path(__file__).resolve().parent
VAULT_DIR = BASE_DIR / "shared_vault"
VAULT_DIR.mkdir(exist_ok=True)
ENV_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

def get_local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip

LOCAL_IP = get_local_ip()

def safe_vault_path(rel_path: str) -> Path:
    """Protección contra Directory Traversal: restringe operaciones dentro de VAULT_DIR."""
    clean_rel = rel_path.strip().lstrip("/\\")
    target = (VAULT_DIR / clean_rel).resolve()
    if VAULT_DIR not in target.parents and target != VAULT_DIR:
        raise ValueError("Acceso denegado: ruta fuera del directorio compartido.")
    return target

def build_tree(directory: Path) -> list:
    items = []
    try:
        entries = sorted(directory.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
        for entry in entries:
            rel = entry.relative_to(VAULT_DIR).as_posix()
            if entry.is_dir():
                items.append({
                    "name": entry.name,
                    "path": rel,
                    "type": "folder",
                    "children": build_tree(entry)
                })
            else:
                items.append({
                    "name": entry.name,
                    "path": rel,
                    "type": "file",
                    "size": entry.stat().st_size
                })
    except Exception:
        pass
    return items

# ==============================================================================
# MOTOR DE ANÁLISIS IA (INTERACTIONS API + FALLBACK REST + ANALIZADOR OFFLINE)
# ==============================================================================
def offline_static_analyzer(filename: str, code: str, question: str) -> str:
    lines = code.splitlines()
    ext = Path(filename).suffix.lower()
    report = [
        f"### Análisis Local Offline de `{filename}`",
        f"- **Líneas totales:** {len(lines)} ({sum(1 for l in lines if l.strip())} con código)",
        f"- **Pregunta:** _{question}_\n"
    ]

    if ext == ".py":
        try:
            tree = ast.parse(code)
            imports, funcs, classes = [], [], []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
                elif isinstance(node, ast.FunctionDef):
                    args = [a.arg for a in node.args.args]
                    funcs.append(f"`{node.name}({', '.join(args)})` (línea {node.lineno})")
                elif isinstance(node, ast.ClassDef):
                    classes.append(f"`{node.name}` (línea {node.lineno})")

            report.append(f"**Librerías importadas:** {', '.join(set(imports)) if imports else 'Ninguna'}")
            report.append(f"**Clases definidas:** {', '.join(classes) if classes else 'Ninguna'}")
            report.append("**Funciones detectadas:**\n" + ("\n".join(f"  * {f}" for f in funcs) if funcs else "  * Ninguna"))
        except SyntaxError as se:
            report.append(f"⚠️ **Error de sintaxis Python detectado:** Línea {se.lineno}: `{se.msg}`")
    else:
        funcs_js = re.findall(r'(?:function\s+(\w+)|const\s+(\w+)\s*=\s*(?:async\s*)?\()', code)
        names = [a or b for a, b in funcs_js if (a or b)]
        report.append(f"**Funciones / Métodos detectados:** {', '.join(f'`{n}()`' for n in names) if names else 'No detectados'}")

    report.append("\n> 💡 *Configura tu `GEMINI_API_KEY` para usar la Interactions API con `gemini-3.8-flash` / `gemini-4-hydrogen`.*")
    return "\n".join(report)

def _extract_interaction_text(interaction) -> str:
    if getattr(interaction, "output_text", None):
        return interaction.output_text
    outputs = getattr(interaction, "outputs", None) or []
    parts = []
    for item in outputs:
        txt = getattr(item, "text", None)
        if txt:
            parts.append(txt)
    return "\n".join(parts).strip()

def discover_available_models(client) -> list:
    """Consulta a la API qué modelos tiene habilitados esta API Key en caso de error."""
    found = []
    try:
        for m in client.models.list():
            name = getattr(m, "name", "")
            if name.startswith("models/"):
                name = name.split("/", 1)[1]
            if "gemini" in name and not any(x in name for x in ("embedding", "imagen", "veo", "aqa", "tts")):
                found.append(name)
    except Exception:
        pass
    return found

def ask_ai_about_code(filename: str, code: str, question: str, api_key: str, selected_model: str = "gemini-3.8-flash", prev_interaction_id: str = None) -> dict:
    effective_key = (api_key or "").strip() or ENV_API_KEY
    if not effective_key:
        return {
            "answer": offline_static_analyzer(filename, code, question),
            "interaction_id": None
        }

    # Modelos vigentes reales sin alias hacia 2.5
    models_to_try = []
    for m in (selected_model, "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.8-flash-lite"):
        if m and m not in models_to_try and not m.startswith("gemini-2."):
            models_to_try.append(m)

    trimmed_code = code[:14000]
    if len(code) > 14000:
        trimmed_code += "\n# ... [archivo truncado a 14.000 caracteres para respuesta rápida] ..."

    if prev_interaction_id:
        user_input = f"Sobre el mismo archivo '{filename}', responde a esto:\n{question}"
    else:
        user_input = (
            f"Eres un ingeniero de software senior experto. Analiza el archivo '{filename}' "
            f"y responde de forma clara, técnica y estructurada en español.\n\n"
            f"PREGUNTA: {question}\n\n"
            f"CÓDIGO:\n```\n{trimmed_code}\n```"
        )

    last_error = ""

    if HAS_GENAI_SDK:
        try:
            # En google-genai el timeout se mide en SEGUNDOS (20s), no en ms
            client = genai.Client(
                api_key=effective_key,
                http_options={"timeout": 20}
            )
            tried = set()
            idx = 0
            while idx < len(models_to_try):
                model_name = models_to_try[idx]
                idx += 1
                if model_name in tried:
                    continue
                tried.add(model_name)

                # 1A. Intentar Interactions API (client.interactions.create)
                try:
                    kwargs = {"model": model_name, "input": user_input}
                    if prev_interaction_id:
                        kwargs["previous_interaction_id"] = prev_interaction_id

                    interaction = client.interactions.create(**kwargs)
                    reply_text = _extract_interaction_text(interaction) or "(Respuesta vacía)"
                    return {
                        "answer": f"*(Interactions API · `{model_name}`)*\n\n{reply_text}",
                        "interaction_id": getattr(interaction, "id", None)
                    }
                except Exception as exc1:
                    last_error = f"{model_name} (interactions): {exc1}"

                # 1B. Intentar generate_content en el mismo modelo
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=user_input
                    )
                    if getattr(resp, "text", None):
                        return {
                            "answer": f"*(Gemini SDK · `{model_name}`)*\n\n{resp.text}",
                            "interaction_id": None
                        }
                except Exception as exc2:
                    last_error = f"{model_name}: {exc2}"
                    # Si todos los modelos iniciales fallan, autodescubrir modelos vivos en la cuenta
                    if idx == len(models_to_try) and len(tried) <= 4:
                        live_models = discover_available_models(client)
                        for lm in live_models:
                            if lm not in tried:
                                models_to_try.append(lm)
        except Exception as client_err:
            last_error = str(client_err)

    return {
        "answer": f"⚠️ La API devolvió error o saturación temporal ({last_error[:220]}).\n\n" + offline_static_analyzer(filename, code, question),
        "interaction_id": None
    }
# ==============================================================================
# GESTOR WEBSOCKET RFC 6455 (MULTIPLEXADO EN EL MISMO PUERTO HTTP)
# ==============================================================================
class RealtimeHub:
    def __init__(self):
        self.clients = set()
        self.history = []
        self.lock = threading.Lock()

    def encode_frame(self, text: str) -> bytes:
        payload = text.encode("utf-8")
        n = len(payload)
        if n <= 125:
            header = struct.pack("!BB", 0x81, n)
        elif n <= 65535:
            header = struct.pack("!BBH", 0x81, 126, n)
        else:
            header = struct.pack("!BBQ", 0x81, 127, n)
        return header + payload

    def decode_frame(self, conn):
        try:
            hdr = conn.recv(2)
            if not hdr or len(hdr) < 2:
                return None
            opcode = hdr[0] & 0x0F
            if opcode == 0x8:
                return None
            if opcode == 0x9:  # Ping -> responder Pong
                conn.sendall(struct.pack("!BB", 0x8A, 0))
                return ""
            masked = (hdr[1] & 0x80) != 0
            length = hdr[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", conn.recv(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", conn.recv(8))[0]

            mask = conn.recv(4) if masked else b"\x00\x00\x00\x00"
            data = bytearray()
            while len(data) < length:
                chunk = conn.recv(length - len(data))
                if not chunk:
                    return None
                data.extend(chunk)
            if masked:
                data = bytes(data[i] ^ mask[i % 4] for i in range(length))
            return bytes(data).decode("utf-8", errors="ignore")
        except Exception:
            return None

    def broadcast(self, payload_dict: dict, store_in_history: bool = False):
        with self.lock:
            if store_in_history:
                self.history.append(payload_dict)
                if len(self.history) > 120:
                    self.history.pop(0)

            frame = self.encode_frame(json.dumps(payload_dict))
            dead = []
            for c in self.clients:
                try:
                    c.sendall(frame)
                except Exception:
                    dead.append(c)
            for c in dead:
                self.clients.discard(c)

    def upgrade_and_loop(self, conn, ws_key: str, client_ip: str):
        accept = base64.b64encode(
            hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
        ).decode()
        conn.sendall((
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("utf-8"))

        with self.lock:
            self.clients.add(conn)
            hist_copy = list(self.history)
            count = len(self.clients)

        try:
            conn.sendall(self.encode_frame(json.dumps({"type": "history", "messages": hist_copy})))
            self.broadcast({"type": "peers", "count": count})

            while True:
                raw = self.decode_frame(conn)
                if raw is None:
                    break
                if raw == "":
                    continue
                msg = json.loads(raw)
                now = time.strftime("%H:%M")

                if msg.get("type") == "join":
                    self.broadcast({
                        "type": "system",
                        "text": f"{msg.get('user', 'Equipo')} conectado ({client_ip})",
                        "time": now
                    }, store_in_history=True)
                elif msg.get("type") == "chat":
                    self.broadcast({
                        "type": "chat",
                        "user": msg.get("user", "Anonimo"),
                        "text": msg.get("text", ""),
                        "file_path": msg.get("file_path"),
                        "time": now
                    }, store_in_history=True)
        except Exception:
            pass
        finally:
            with self.lock:
                self.clients.discard(conn)
                count = len(self.clients)
            self.broadcast({"type": "peers", "count": count})

hub = RealtimeHub()

# ==============================================================================
# CLIENTE WEB INTEGRADO (SOPORTA TANTO RED LOCAL COMO TÚNEL HTTPS PÚBLICO)
# ==============================================================================
HTML_APP = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LAN DevHub PRO // Web & Local IDE</title>
    <style>
        :root {{
            --bg-dark: #0b0e14;
            --bg-panel: #131720;
            --bg-card: #1a202c;
            --bg-hover: #242c3a;
            --border: #2a3241;
            --accent: #3b82f6;
            --accent-purple: #8b5cf6;
            --accent-green: #10b981;
            --accent-amber: #f59e0b;
            --accent-red: #ef4444;
            --text-main: #f1f5f9;
            --text-muted: #94a3b8;
            --font-mono: 'Consolas', 'Fira Code', 'Courier New', monospace;
            --font-sans: system-ui, -apple-system, sans-serif;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            background: var(--bg-dark);
            color: var(--text-main);
            font-family: var(--font-sans);
            height: 100vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }}
        header {{
            height: 52px;
            background: var(--bg-panel);
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 16px;
            flex-shrink: 0;
            gap: 10px;
        }}
        .brand {{ font-weight: 800; font-size: 15px; display: flex; align-items: center; gap: 8px; }}
        .badge {{
            font-family: var(--font-mono);
            font-size: 11px;
            padding: 3px 8px;
            border-radius: 12px;
            background: rgba(59, 130, 246, 0.15);
            color: #60a5fa;
            border: 1px solid rgba(59, 130, 246, 0.35);
        }}
        .badge.web {{
            background: rgba(16, 185, 129, 0.15);
            color: #34d399;
            border-color: rgba(16, 185, 129, 0.4);
        }}
        .header-right {{ display: flex; align-items: center; gap: 7px; }}
        input, select, textarea {{
            background: var(--bg-dark);
            border: 1px solid var(--border);
            color: var(--text-main);
            padding: 6px 10px;
            border-radius: 6px;
            font-size: 12.5px;
            outline: none;
        }}
        input:focus, textarea:focus {{ border-color: var(--accent); }}
        button {{
            background: var(--bg-card);
            color: var(--text-main);
            border: 1px solid var(--border);
            padding: 6px 11px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: 0.15s;
            display: inline-flex;
            align-items: center;
            gap: 5px;
        }}
        button:hover {{ background: var(--bg-hover); }}
        button.primary {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
        button.purple {{ background: var(--accent-purple); border-color: var(--accent-purple); color: #fff; }}
        button.success {{ background: var(--accent-green); border-color: var(--accent-green); color: #fff; }}
        button.warning {{ background: rgba(245, 158, 11, 0.15); border-color: var(--accent-amber); color: #fbbf24; }}
        button.danger {{ color: #f87171; border-color: rgba(239, 68, 68, 0.35); }}

        .workspace {{
            display: grid;
            grid-template-columns: 270px 1fr 400px;
            flex: 1;
            overflow: hidden;
        }}
        @media (max-width: 1100px) {{
            .workspace {{ grid-template-columns: 230px 1fr; }}
            .right-pane {{ display: none; }}
        }}

        .sidebar {{
            background: var(--bg-panel);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }}
        .pane-header {{
            padding: 10px 12px;
            font-size: 11.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: var(--text-muted);
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .folder-actions {{
            padding: 10px;
            border-bottom: 1px solid var(--border);
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
        }}
        .current-path {{
            width: 100%;
            font-family: var(--font-mono);
            font-size: 11px;
            color: #60a5fa;
            background: var(--bg-dark);
            padding: 5px 8px;
            border-radius: 4px;
            border: 1px solid var(--border);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            margin-bottom: 2px;
        }}
        .search-box {{ padding: 8px 10px; border-bottom: 1px solid var(--border); }}
        .search-box input {{ width: 100%; font-size: 12px; }}
        .tree-container {{
            flex: 1;
            overflow-y: auto;
            padding: 8px;
        }}
        .tree-container.dragover {{
            background: rgba(59, 130, 246, 0.12);
            outline: 2px dashed var(--accent);
            outline-offset: -4px;
        }}
        .tree-item {{
            padding: 5px 8px;
            border-radius: 5px;
            cursor: pointer;
            font-size: 12.5px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
        }}
        .tree-item:hover {{ background: var(--bg-hover); }}
        .tree-item.active {{ background: rgba(59, 130, 246, 0.22); color: #60a5fa; font-weight: 600; }}
        .tree-children {{ padding-left: 14px; border-left: 1px solid var(--border); margin-left: 8px; }}
        .file-meta {{ font-size: 10px; color: var(--text-muted); font-family: var(--font-mono); }}

        .center-pane {{
            display: flex;
            flex-direction: column;
            background: var(--bg-dark);
            overflow: hidden;
        }}
        .editor-toolbar {{
            padding: 8px 14px;
            background: var(--bg-panel);
            border-bottom: 1px solid var(--border);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }}
        .editor-wrapper {{
            flex: 1;
            display: flex;
            position: relative;
            overflow: hidden;
        }}
        .line-numbers {{
            width: 46px;
            background: #080a0f;
            color: #475569;
            font-family: var(--font-mono);
            font-size: 13px;
            line-height: 1.55;
            padding: 12px 6px;
            text-align: right;
            user-select: none;
            border-right: 1px solid var(--border);
            overflow: hidden;
        }}
        #code-editor {{
            flex: 1;
            border: none;
            border-radius: 0;
            font-family: var(--font-mono);
            font-size: 13px;
            line-height: 1.55;
            resize: none;
            background: #080a0f;
            color: #e2e8f0;
            padding: 12px;
            tab-size: 4;
            white-space: pre;
            overflow: auto;
        }}
        .terminal-drawer {{
            height: 170px;
            background: #05070a;
            border-top: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            flex-shrink: 0;
        }}
        .terminal-header {{
            padding: 5px 12px;
            background: var(--bg-panel);
            border-bottom: 1px solid var(--border);
            font-size: 11px;
            font-weight: 700;
            color: var(--text-muted);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        #terminal-output {{
            flex: 1;
            padding: 10px 12px;
            font-family: var(--font-mono);
            font-size: 12px;
            color: #34d399;
            overflow-y: auto;
            white-space: pre-wrap;
        }}

        .right-pane {{
            background: var(--bg-panel);
            border-left: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }}
        .tabs-bar {{
            display: flex;
            border-bottom: 1px solid var(--border);
            background: #0f131b;
        }}
        .tab-btn {{
            flex: 1;
            padding: 11px;
            border: none;
            border-radius: 0;
            background: transparent;
            color: var(--text-muted);
            font-size: 12px;
            font-weight: 700;
            justify-content: center;
            border-bottom: 2px solid transparent;
        }}
        .tab-btn.active {{
            color: #fff;
            background: var(--bg-panel);
            border-bottom-color: var(--accent);
        }}
        .tab-btn.active.ai-tab {{
            border-bottom-color: var(--accent-purple);
            color: #c4b5fd;
        }}
        .tab-content {{
            flex: 1;
            display: none;
            flex-direction: column;
            overflow: hidden;
        }}
        .tab-content.active {{ display: flex; }}

        .chat-messages {{
            flex: 1;
            overflow-y: auto;
            padding: 12px;
            display: flex;
            flex-direction: column;
            gap: 9px;
        }}
        .msg {{
            background: var(--bg-dark);
            border: 1px solid var(--border);
            padding: 8px 11px;
            border-radius: 8px;
            font-size: 12.5px;
            word-break: break-word;
        }}
        .msg.system {{
            background: rgba(59, 130, 246, 0.08);
            border-color: rgba(59, 130, 246, 0.25);
            font-size: 11.5px;
            color: var(--text-muted);
        }}
        .msg-header {{
            display: flex;
            justify-content: space-between;
            font-size: 11px;
            margin-bottom: 4px;
            color: var(--text-muted);
        }}
        .msg-author {{ font-weight: 700; color: #60a5fa; }}
        .file-chip {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            margin-top: 6px;
            padding: 4px 8px;
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 5px;
            font-family: var(--font-mono);
            font-size: 11.5px;
            color: #34d399;
            cursor: pointer;
        }}
        .file-chip:hover {{ border-color: #34d399; }}
        .chat-input-box {{
            padding: 10px;
            border-top: 1px solid var(--border);
            display: flex;
            gap: 6px;
        }}
        .chat-input-box input {{ flex: 1; }}

        .ai-quick-actions {{
            padding: 10px;
            border-bottom: 1px solid var(--border);
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            background: rgba(139, 92, 246, 0.05);
        }}
        .ai-response-area {{
            flex: 1;
            overflow-y: auto;
            padding: 14px;
            font-size: 13px;
            line-height: 1.55;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }}
        .ai-bubble {{
            background: var(--bg-dark);
            border: 1px solid rgba(139, 92, 246, 0.35);
            padding: 12px;
            border-radius: 8px;
            white-space: pre-wrap;
        }}
        .ai-bubble code {{
            font-family: var(--font-mono);
            background: #1e2533;
            padding: 1px 5px;
            border-radius: 4px;
            color: #93c5fd;
        }}
        .ai-input-box {{
            padding: 10px;
            border-top: 1px solid var(--border);
            display: flex;
            gap: 6px;
        }}
        .ai-input-box input {{ flex: 1; }}
    </style>
</head>
<body>
    <header>
        <div class="brand">
            <span>⚡ DevHub Cloud/LAN</span>
            <span class="badge" id="host-mode-badge">Detectando...</span>
            <span class="badge" id="net-status">Conectando...</span>
            <span class="badge" id="peers-badge">1 equipo</span>
        </div>
        <div class="header-right">
            <button class="success" onclick="copyShareLink()" title="Copiar enlace de esta sesión para invitar a otros">🔗 Copiar Enlace</button>
            <button onclick="downloadProjectZip()" title="Descargar todo el repositorio en ZIP">📦 ZIP</button>
            <select id="ai-model-select" title="Modelo Gemini para Interactions API">
                <option value="gemini-3.8-flash">gemini-3.8-flash</option>
                <option value="gemini-4-hydrogen">gemini-4-hydrogen</option>
                <option value="gemini-3.8-flash-lite">gemini-3.8-flash-lite</option>
            </select>
            <button class="purple" onclick="configureAIKey()" id="btn-ai-key">🔑 API Key IA</button>
            <input type="text" id="username" maxlength="20" style="width:110px;" title="Tu alias">
        </div>
    </header>

    <div class="workspace">
        <!-- COLUMNA 1: EXPLORADOR DE CARPETAS -->
        <aside class="sidebar">
            <div class="pane-header">
                <span>Explorador Remoto</span>
                <div style="display:flex;gap:4px;">
                    <button onclick="selectRoot()" title="Ir a raíz">/</button>
                    <button class="danger" onclick="deleteCurrentFolder()" id="btn-del-folder" style="display:none;" title="Borrar carpeta seleccionada">🗑</button>
                </div>
            </div>
            <div class="folder-actions">
                <div class="current-path" id="active-folder-label">Ruta: /</div>
                <button onclick="createNewFolder()">+ Carpeta</button>
                <button onclick="newBlankFile()">+ Archivo</button>
                <button class="primary" onclick="document.getElementById('file-upload').click()">⬆ Archivos</button>
                <button onclick="document.getElementById('folder-upload').click()" title="Subir carpeta completa">📂 Subir Carpeta</button>
                <input type="file" id="file-upload" multiple style="display:none" onchange="handleFilesUpload(this.files)">
                <input type="file" id="folder-upload" webkitdirectory directory multiple style="display:none" onchange="handleFolderUpload(this.files)">
            </div>
            <div class="search-box">
                <input type="text" id="search-files" placeholder="🔍 Filtrar archivos..." oninput="filterTree(this.value)">
            </div>
            <div class="tree-container" id="file-tree" title="Arrastra y suelta archivos aquí"></div>
        </aside>

        <!-- COLUMNA 2: EDITOR + CONSOLA -->
        <main class="center-pane">
            <div class="editor-toolbar">
                <div style="display:flex;align-items:center;gap:8px;flex:1;min-width:210px;">
                    <input type="text" id="file-name-input" placeholder="ejemplo.py" style="width:185px;font-family:var(--font-mono);">
                    <span class="file-meta" id="editor-status">Nuevo archivo</span>
                </div>
                <div style="display:flex;flex-wrap:wrap;gap:6px;">
                    <button class="warning" onclick="runCodeOnHost()" title="Ejecutar este archivo en el PC host">▶ Ejecutar</button>
                    <button class="purple" onclick="quickAskAI('Explica paso a paso qué hace este archivo, su arquitectura y sus funciones principales.')">🤖 Explicar IA</button>
                    <button onclick="shareCurrentFileToChat()">📢 Enviar al Chat</button>
                    <button onclick="downloadCurrentFile()" id="btn-download" style="display:none;">⬇ Bajar</button>
                    <button class="danger" onclick="deleteCurrentFile()" id="btn-delete" style="display:none;">🗑</button>
                    <button class="success" onclick="saveCodeFile()">💾 Guardar</button>
                </div>
            </div>

            <div class="editor-wrapper">
                <div class="line-numbers" id="line-numbers">1</div>
                <textarea id="code-editor" spellcheck="false" placeholder="// Escribe código, abre un archivo o arrastra archivos desde tu PC..."></textarea>
            </div>

            <div class="terminal-drawer">
                <div class="terminal-header">
                    <span>TERMINAL DEL HOST (Salida en tiempo real)</span>
                    <button onclick="document.getElementById('terminal-output').textContent=''" style="padding:2px 7px;font-size:10px;">Limpiar</button>
                </div>
                <pre id="terminal-output">Listo. Pulsa "▶ Ejecutar" para correr scripts .py o .js en el PC que hostea esta web.</pre>
            </div>
        </main>

        <!-- COLUMNA 3: CHAT EN VIVO + ASISTENTE IA -->
        <section class="right-pane">
            <div class="tabs-bar">
                <button class="tab-btn active" id="tab-btn-chat" onclick="switchRightTab('chat')">💬 Chat en Vivo</button>
                <button class="tab-btn ai-tab" id="tab-btn-ai" onclick="switchRightTab('ai')">🤖 Asistente IA</button>
            </div>

            <div class="tab-content active" id="tab-chat">
                <div class="chat-messages" id="chat-messages"></div>
                <form class="chat-input-box" onsubmit="sendChatMessage(event)">
                    <input type="text" id="chat-input" placeholder="Mensaje en tiempo real..." autocomplete="off">
                    <button type="submit" class="primary">Enviar</button>
                </form>
            </div>

            <div class="tab-content" id="tab-ai">
                <div class="ai-quick-actions">
                    <button onclick="quickAskAI('Explica detalladamente qué hace este archivo y cómo funciona cada parte.')">📖 ¿Qué hace?</button>
                    <button onclick="quickAskAI('Busca posibles bugs, errores de lógica o vulnerabilidades de seguridad en este código.')">🐞 Buscar Bugs</button>
                    <button onclick="quickAskAI('Propón cómo optimizar el rendimiento y limpiar este código aplicando buenas prácticas.')">⚡ Optimizar</button>
                    <button onclick="resetAIThread()">🔄 Nuevo Hilo</button>
                    <button onclick="shareLastAIResponseToChat()">📤 Compartir</button>
                </div>
                <div class="ai-response-area" id="ai-messages">
                    <div class="ai-bubble">👋 <b>Interactions API lista (`{("SDK v2.3+ activo" if HAS_GENAI_SDK else "Modo REST/Offline")}`).</b><br><br>Abre o escribe cualquier archivo en el editor y pregúntame qué hace, cómo depurarlo o cómo mejorarlo.</div>
                </div>
                <form class="ai-input-box" onsubmit="sendCustomAIQuestion(event)">
                    <input type="text" id="ai-input" placeholder="Pregunta sobre el archivo abierto..." autocomplete="off">
                    <button type="submit" class="purple">Preguntar</button>
                </form>
            </div>
        </section>
    </div>

    <script>
        const hasEnvKey = {"true" if ENV_API_KEY else "false"};
        let ws = null;
        let currentFolder = "";
        let openedFilePath = null;
        let fullTreeCache = [];
        let lastAIResponseText = "";
        let currentInteractionId = null;

        // Detectar si estamos entrando por Internet (HTTPS/dominio público) o por LAN local
        const isLocalHost = /^(localhost|127\\.0\\.0\\.1|192\\.168\\.|10\\.|172\\.(1[6-9]|2\\d|3[01])\\.)/.test(window.location.hostname);
        const modeBadge = document.getElementById('host-mode-badge');
        if (isLocalHost) {{
            modeBadge.textContent = '🏠 RED LOCAL';
        }} else {{
            modeBadge.textContent = '🌐 WEB PÚBLICA';
            modeBadge.classList.add('web');
        }}

        function copyShareLink() {{
            const url = window.location.href;
            navigator.clipboard.writeText(url).then(() => {{
                alert('Enlace copiado al portapapeles:\\n' + url);
            }}).catch(() => {{
                prompt('Copia este enlace para compartirlo:', url);
            }});
        }}

        const userInput = document.getElementById('username');
        userInput.value = localStorage.getItem('lan_alias') || ('Dev-' + Math.floor(100 + Math.random() * 900));
        userInput.addEventListener('change', () => {{
            localStorage.setItem('lan_alias', userInput.value.trim() || 'Anonimo');
        }});

        function updateAIKeyBadge() {{
            const localKey = localStorage.getItem('gemini_api_key') || '';
            const btn = document.getElementById('btn-ai-key');
            if (localKey) btn.textContent = '🔑 IA Activa';
            else if (hasEnvKey) btn.textContent = '🔑 IA Host (ENV)';
            else btn.textContent = '🔑 API Key IA';
        }}
        updateAIKeyBadge();

        function configureAIKey() {{
            const current = localStorage.getItem('gemini_api_key') || '';
            const val = prompt('Introduce tu GEMINI_API_KEY (AIza...) o déjala vacía:', current);
            if (val !== null) {{
                localStorage.setItem('gemini_api_key', val.trim());
                currentInteractionId = null;
                updateAIKeyBadge();
            }}
        }}

        function resetAIThread() {{
            currentInteractionId = null;
            appendAIBubble('🔄 <i>Hilo de interacción reiniciado.</i>');
        }}

        function switchRightTab(tab) {{
            document.getElementById('tab-btn-chat').classList.toggle('active', tab === 'chat');
            document.getElementById('tab-btn-ai').classList.toggle('active', tab === 'ai');
            document.getElementById('tab-chat').classList.toggle('active', tab === 'chat');
            document.getElementById('tab-ai').classList.toggle('active', tab === 'ai');
        }}

        const codeEditor = document.getElementById('code-editor');
        const lineNumbers = document.getElementById('line-numbers');

        function syncLineNumbers() {{
            const count = codeEditor.value.split('\\n').length;
            lineNumbers.innerHTML = Array.from({{ length: count }}, (_, i) => i + 1).join('<br>');
        }}

        codeEditor.addEventListener('input', () => {{
            syncLineNumbers();
            currentInteractionId = null;
        }});
        codeEditor.addEventListener('scroll', () => {{ lineNumbers.scrollTop = codeEditor.scrollTop; }});
        codeEditor.addEventListener('keydown', function(e) {{
            if (e.key === 'Tab') {{
                e.preventDefault();
                const start = this.selectionStart;
                const end = this.selectionEnd;
                this.value = this.value.substring(0, start) + "    " + this.value.substring(end);
                this.selectionStart = this.selectionEnd = start + 4;
                syncLineNumbers();
            }}
        }});

        // ======================================================================
        // WEBSOCKET UNIFICADO (SOPORTA TANTO WS:// COMO WSS:// POR TÚNEL HTTPS)
        // ======================================================================
        function connectWS() {{
            const wsProto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            const wsUrl = `${{wsProto}}//${{window.location.host}}/ws`;
            ws = new WebSocket(wsUrl);
            const statusEl = document.getElementById('net-status');

            ws.onopen = () => {{
                statusEl.textContent = 'CONECTADO';
                statusEl.style.color = '#34d399';
                statusEl.style.borderColor = '#34d399';
                ws.send(JSON.stringify({{ type: 'join', user: userInput.value }}));
            }};

            ws.onclose = () => {{
                statusEl.textContent = 'RECONECTANDO...';
                statusEl.style.color = '#f87171';
                setTimeout(connectWS, 2000);
            }};

            ws.onmessage = (event) => {{
                const data = JSON.parse(event.data);
                if (data.type === 'history') {{
                    const box = document.getElementById('chat-messages');
                    box.innerHTML = '';
                    data.messages.forEach(appendChatMessage);
                }} else if (data.type === 'chat' || data.type === 'system') {{
                    appendChatMessage(data);
                }} else if (data.type === 'tree_update') {{
                    loadFileTree();
                }} else if (data.type === 'peers') {{
                    document.getElementById('peers-badge').textContent = `${{data.count}} conectado(s)`;
                }} else if (data.type === 'exec_output') {{
                    const term = document.getElementById('terminal-output');
                    term.textContent = `[Ejecutado por ${{data.user}} -> /${{data.file}}]\\n` + data.output;
                }}
            }};
        }}

        function appendChatMessage(msg) {{
            const box = document.getElementById('chat-messages');
            const div = document.createElement('div');
            div.className = 'msg' + (msg.type === 'system' ? ' system' : '');

            const timeStr = msg.time || new Date().toLocaleTimeString([], {{ hour: '2-digit', minute: '2-digit' }});
            let fileHtml = '';
            if (msg.file_path) {{
                const safePath = msg.file_path.replace(/'/g, "\\\\'");
                fileHtml = `<div class="file-chip" onclick="openFile('${{safePath}}')">📄 Abrir: ${{msg.file_path}}</div>`;
            }}

            if (msg.type === 'system') {{
                div.innerHTML = `<span>[${{timeStr}}] ${{escapeHtml(msg.text)}}</span>${{fileHtml}}`;
            }} else {{
                div.innerHTML = `
                    <div class="msg-header">
                        <span class="msg-author">${{escapeHtml(msg.user)}}</span>
                        <span>${{timeStr}}</span>
                    </div>
                    <div style="white-space:pre-wrap;">${{escapeHtml(msg.text)}}</div>
                    ${{fileHtml}}
                `;
            }}
            box.appendChild(div);
            box.scrollTop = box.scrollHeight;
        }}

        function sendChatMessage(e) {{
            e.preventDefault();
            const input = document.getElementById('chat-input');
            const text = input.value.trim();
            if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;

            ws.send(JSON.stringify({{
                type: 'chat',
                user: userInput.value.trim() || 'Anonimo',
                text: text
            }}));
            input.value = '';
        }}

        function shareCurrentFileToChat() {{
            if (!openedFilePath) return alert('Guarda o abre un archivo primero.');
            switchRightTab('chat');
            ws.send(JSON.stringify({{
                type: 'chat',
                user: userInput.value.trim() || 'Anonimo',
                text: 'Compartió un archivo de código:',
                file_path: openedFilePath
            }}));
        }}

        function shareLastAIResponseToChat() {{
            if (!lastAIResponseText) return alert('Aún no hay ninguna respuesta de la IA.');
            switchRightTab('chat');
            ws.send(JSON.stringify({{
                type: 'chat',
                user: `${{userInput.value.trim() || 'Dev'}} (vía IA)`,
                text: lastAIResponseText.slice(0, 1500),
                file_path: openedFilePath
            }}));
        }}

        async function quickAskAI(question) {{
            switchRightTab('ai');
            const code = codeEditor.value;
            const fname = document.getElementById('file-name-input').value.trim() || openedFilePath || 'sin_titulo.txt';
            const selectedModel = document.getElementById('ai-model-select').value;

            if (!code.trim()) {{
                appendAIBubble('⚠️ El editor está vacío.');
                return;
            }}

            appendAIBubble(`🧑 <b>Pregunta sobre <code>${{escapeHtml(fname)}}</code>:</b><br>${{escapeHtml(question)}}`);
            const loadingEl = appendAIBubble('⏳ <i>Consultando Interactions API...</i>');

            try {{
                const res = await fetch('/api/ai', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{
                        filename: fname,
                        code: code,
                        question: question,
                        model: selectedModel,
                        previous_interaction_id: currentInteractionId,
                        api_key: localStorage.getItem('gemini_api_key') || ''
                    }})
                }});
                const data = await res.json();
                lastAIResponseText = data.answer || 'Sin respuesta.';
                if (data.interaction_id) currentInteractionId = data.interaction_id;
                loadingEl.innerHTML = formatBasicMarkdown(lastAIResponseText);
            }} catch (err) {{
                loadingEl.textContent = '❌ Error comunicando con el servidor.';
            }}
        }}

        function sendCustomAIQuestion(e) {{
            e.preventDefault();
            const input = document.getElementById('ai-input');
            const q = input.value.trim();
            if (!q) return;
            input.value = '';
            quickAskAI(q);
        }}

        function appendAIBubble(htmlContent) {{
            const area = document.getElementById('ai-messages');
            const div = document.createElement('div');
            div.className = 'ai-bubble';
            div.innerHTML = htmlContent;
            area.appendChild(div);
            area.scrollTop = area.scrollHeight;
            return div;
        }}

        function formatBasicMarkdown(text) {{
            let safe = escapeHtml(text);
            safe = safe.replace(/```([a-zA-Z0-9]*)[\\r\\n]+([\\s\\S]*?)```/g, '<pre style="background:#05070a;padding:8px;border-radius:5px;overflow-x:auto;margin:6px 0;font-family:var(--font-mono);font-size:12px;">$2</pre>');
            safe = safe.replace(/`([^`]+)`/g, '<code>$1</code>');
            safe = safe.replace(/\\*\\*([^*]+)\\*\\*/g, '<b>$1</b>');
            return safe;
        }}

        async function runCodeOnHost() {{
            if (!openedFilePath) {{
                await saveCodeFile();
                if (!openedFilePath) return;
            }}
            const term = document.getElementById('terminal-output');
            term.textContent = `Ejecutando /${{openedFilePath}} en el servidor...`;

            const res = await fetch('/api/run', {{
                method: 'POST',
                headers: {{ 'Content-Type': 'application/json' }},
                body: JSON.stringify({{ path: openedFilePath, user: userInput.value.trim() || 'Dev' }})
            }});
            const data = await res.json();
            term.textContent = data.output || '(Sin salida)';
        }}

        async function loadFileTree() {{
            const res = await fetch('/api/tree');
            fullTreeCache = await res.json();
            filterTree(document.getElementById('search-files').value);
        }}

        function filterTree(query) {{
            const container = document.getElementById('file-tree');
            container.innerHTML = '';
            const q = (query || '').trim().toLowerCase();
            renderTreeNodes(fullTreeCache, container, q);
        }}

        function renderTreeNodes(nodes, container, query) {{
            nodes.forEach(node => {{
                if (node.type === 'folder') {{
                    const item = document.createElement('div');
                    item.className = 'tree-item' + (currentFolder === node.path ? ' active' : '');
                    item.innerHTML = `<span>📁 ${{escapeHtml(node.name)}}</span>`;
                    item.onclick = (e) => {{
                        e.stopPropagation();
                        currentFolder = node.path;
                        updateFolderUI();
                        filterTree(query);
                    }};
                    container.appendChild(item);

                    if (node.children && node.children.length > 0) {{
                        const childWrap = document.createElement('div');
                        childWrap.className = 'tree-children';
                        renderTreeNodes(node.children, childWrap, query);
                        container.appendChild(childWrap);
                    }}
                }} else {{
                    if (query && !node.name.toLowerCase().includes(query) && !node.path.toLowerCase().includes(query)) return;
                    const item = document.createElement('div');
                    item.className = 'tree-item' + (openedFilePath === node.path ? ' active' : '');
                    const kb = (node.size / 1024).toFixed(1);
                    item.innerHTML = `<span>📄 ${{escapeHtml(node.name)}}</span><span class="file-meta">${{kb}}KB</span>`;
                    item.onclick = (e) => {{
                        e.stopPropagation();
                        openFile(node.path);
                    }};
                    container.appendChild(item);
                }}
            }});
        }}

        function updateFolderUI() {{
            document.getElementById('active-folder-label').textContent = `Ruta: /${{currentFolder}}`;
            document.getElementById('btn-del-folder').style.display = currentFolder ? 'inline-flex' : 'none';
        }}

        function selectRoot() {{
            currentFolder = "";
            updateFolderUI();
            loadFileTree();
        }}

        async function createNewFolder() {{
            const name = prompt(`Nombre de la carpeta dentro de "/${{currentFolder}}":`);
            if (!name || !name.trim()) return;
            const fullPath = currentFolder ? `${{currentFolder}}/${{name.trim()}}` : name.trim();
            const res = await fetch('/api/mkdir', {{
                method: 'POST',
                headers: {{ 'Content-Type': 'application/json' }},
                body: JSON.stringify({{ path: fullPath, user: userInput.value }})
            }});
            if (res.ok) {{
                currentFolder = fullPath;
                updateFolderUI();
                loadFileTree();
            }}
        }}

        async function deleteCurrentFolder() {{
            if (!currentFolder || !confirm(`¿Eliminar carpeta "/${{currentFolder}}" y su contenido?`)) return;
            const res = await fetch('/api/rmdir', {{
                method: 'POST',
                headers: {{ 'Content-Type': 'application/json' }},
                body: JSON.stringify({{ path: currentFolder, user: userInput.value }})
            }});
            if (res.ok) {{
                selectRoot();
                newBlankFile();
            }}
        }}

        function newBlankFile() {{
            openedFilePath = null;
            currentInteractionId = null;
            document.getElementById('file-name-input').value = '';
            codeEditor.value = '';
            syncLineNumbers();
            document.getElementById('editor-status').textContent = `Creando en /${{currentFolder}}`;
            document.getElementById('btn-download').style.display = 'none';
            document.getElementById('btn-delete').style.display = 'none';
            loadFileTree();
        }}

        async function openFile(relPath) {{
            const res = await fetch(`/api/file?path=${{encodeURIComponent(relPath)}}`);
            if (!res.ok) return alert('No se pudo abrir el archivo.');
            const data = await res.json();

            openedFilePath = data.path;
            currentInteractionId = null;
            const parts = data.path.split('/');
            document.getElementById('file-name-input').value = parts.pop();
            currentFolder = parts.join('/');
            updateFolderUI();
            codeEditor.value = data.content;
            syncLineNumbers();
            document.getElementById('editor-status').textContent = `/${{openedFilePath}}`;
            document.getElementById('btn-download').style.display = 'inline-flex';
            document.getElementById('btn-delete').style.display = 'inline-flex';
            loadFileTree();
        }}

        async function saveCodeFile() {{
            const fileName = document.getElementById('file-name-input').value.trim();
            if (!fileName) return alert('Escribe un nombre para el archivo.');

            const targetPath = currentFolder ? `${{currentFolder}}/${{fileName}}` : fileName;
            const res = await fetch('/api/save', {{
                method: 'POST',
                headers: {{ 'Content-Type': 'application/json' }},
                body: JSON.stringify({{ path: targetPath, content: codeEditor.value, user: userInput.value }})
            }});

            if (res.ok) {{
                openedFilePath = targetPath;
                document.getElementById('editor-status').textContent = `Guardado: /${{openedFilePath}}`;
                document.getElementById('btn-download').style.display = 'inline-flex';
                document.getElementById('btn-delete').style.display = 'inline-flex';
                loadFileTree();
            }}
        }}

        async function handleFilesUpload(fileList) {{
            if (!fileList || fileList.length === 0) return;
            for (const file of fileList) {{
                const text = await file.text();
                const targetPath = currentFolder ? `${{currentFolder}}/${{file.name}}` : file.name;
                await fetch('/api/save', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ path: targetPath, content: text, user: userInput.value }})
                }});
            }}
            document.getElementById('file-upload').value = '';
            loadFileTree();
        }}

        async function handleFolderUpload(fileList) {{
            if (!fileList || fileList.length === 0) return;
            for (const file of fileList) {{
                const rel = file.webkitRelativePath || file.name;
                const targetPath = currentFolder ? `${{currentFolder}}/${{rel}}` : rel;
                const text = await file.text();
                await fetch('/api/save', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ path: targetPath, content: text, user: userInput.value, silent: true }})
                }});
            }}
            document.getElementById('folder-upload').value = '';
            loadFileTree();
        }}

        const treeBox = document.getElementById('file-tree');
        treeBox.addEventListener('dragover', (e) => {{ e.preventDefault(); treeBox.classList.add('dragover'); }});
        treeBox.addEventListener('dragleave', () => treeBox.classList.remove('dragover'));
        treeBox.addEventListener('drop', (e) => {{
            e.preventDefault();
            treeBox.classList.remove('dragover');
            if (e.dataTransfer.files.length) handleFilesUpload(e.dataTransfer.files);
        }});

        async function deleteCurrentFile() {{
            if (!openedFilePath || !confirm(`¿Eliminar "${{openedFilePath}}"?`)) return;
            const res = await fetch('/api/delete', {{
                method: 'POST',
                headers: {{ 'Content-Type': 'application/json' }},
                body: JSON.stringify({{ path: openedFilePath, user: userInput.value }})
            }});
            if (res.ok) newBlankFile();
        }}

        function downloadCurrentFile() {{
            if (openedFilePath) window.open(`/api/download?path=${{encodeURIComponent(openedFilePath)}}`, '_blank');
        }}

        function downloadProjectZip() {{
            window.open('/api/zip', '_blank');
        }}

        function escapeHtml(str) {{
            return String(str)
                .replace(/&/g, "&amp;")
                .replace(/</g, "&lt;")
                .replace(/>/g, "&gt;")
                .replace(/"/g, "&quot;");
        }}

        connectWS();
        loadFileTree();
    </script>
</body>
</html>
"""

# ==============================================================================
# SERVIDOR UNIFICADO HTTP + WEBSOCKET EN UN SOLO PUERTO (APTO PARA WEB PÚBLICA)
# ==============================================================================
class UnifiedDevHubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw else {}

    def do_GET(self):
        # Detectar petición WebSocket Upgrade en el mismo puerto (ruta /ws)
        upgrade_hdr = self.headers.get("Upgrade", "").lower()
        ws_key = self.headers.get("Sec-WebSocket-Key")
        if upgrade_hdr == "websocket" and ws_key:
            forwarded_ip = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            client_ip = forwarded_ip or self.client_address[0]
            hub.upgrade_and_loop(self.connection, ws_key, client_ip)
            self.close_connection = True
            return

        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            body = HTML_APP.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/api/tree":
            self._send_json(build_tree(VAULT_DIR))

        elif parsed.path == "/api/file":
            try:
                rel = params.get("path", [""])[0]
                target = safe_vault_path(rel)
                if not target.is_file():
                    return self._send_json({"error": "No existe"}, 404)
                content = target.read_text(encoding="utf-8", errors="replace")
                self._send_json({"path": target.relative_to(VAULT_DIR).as_posix(), "content": content})
            except Exception as e:
                self._send_json({"error": str(e)}, 400)

        elif parsed.path == "/api/download":
            try:
                rel = params.get("path", [""])[0]
                target = safe_vault_path(rel)
                if not target.is_file():
                    return self.send_error(404)
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception:
                self.send_error(400)

        elif parsed.path == "/api/zip":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for root, _, files in os.walk(VAULT_DIR):
                    for file in files:
                        full = Path(root) / file
                        zf.write(full, full.relative_to(VAULT_DIR).as_posix())
            zip_bytes = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="devhub_backup.zip"')
            self.send_header("Content-Length", str(len(zip_bytes)))
            self.end_headers()
            self.wfile.write(zip_bytes)
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        try:
            body = self._read_json_body()
            user = body.get("user", "Alguien")
            now = time.strftime("%H:%M")

            if parsed.path == "/api/mkdir":
                target = safe_vault_path(body.get("path", ""))
                target.mkdir(parents=True, exist_ok=True)
                rel = target.relative_to(VAULT_DIR).as_posix()
                hub.broadcast({"type": "tree_update"})
                hub.broadcast({
                    "type": "system",
                    "text": f"{user} creó carpeta /{rel}",
                    "time": now
                }, store_in_history=True)
                self._send_json({"ok": True})

            elif parsed.path == "/api/rmdir":
                target = safe_vault_path(body.get("path", ""))
                if target != VAULT_DIR and target.is_dir():
                    rel = target.relative_to(VAULT_DIR).as_posix()
                    shutil.rmtree(target)
                    hub.broadcast({"type": "tree_update"})
                    hub.broadcast({
                        "type": "system",
                        "text": f"{user} eliminó carpeta /{rel}",
                        "time": now
                    }, store_in_history=True)
                self._send_json({"ok": True})

            elif parsed.path == "/api/save":
                target = safe_vault_path(body.get("path", ""))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(body.get("content", ""), encoding="utf-8")
                rel = target.relative_to(VAULT_DIR).as_posix()
                hub.broadcast({"type": "tree_update"})
                if not body.get("silent"):
                    hub.broadcast({
                        "type": "system",
                        "text": f"{user} guardó /{rel}",
                        "file_path": rel,
                        "time": now
                    }, store_in_history=True)
                self._send_json({"ok": True})

            elif parsed.path == "/api/delete":
                target = safe_vault_path(body.get("path", ""))
                if target.is_file():
                    rel = target.relative_to(VAULT_DIR).as_posix()
                    target.unlink()
                    hub.broadcast({"type": "tree_update"})
                    hub.broadcast({
                        "type": "system",
                        "text": f"{user} eliminó /{rel}",
                        "time": now
                    }, store_in_history=True)
                self._send_json({"ok": True})

            elif parsed.path == "/api/ai":
                result = ask_ai_about_code(
                    filename=body.get("filename", "archivo.txt"),
                    code=body.get("code", ""),
                    question=body.get("question", "¿Qué hace este código?"),
                    api_key=body.get("api_key", ""),
                    selected_model=body.get("model", "gemini-3.8-flash"),
                    prev_interaction_id=body.get("previous_interaction_id")
                )
                self._send_json(result)

            elif parsed.path == "/api/run":
                target = safe_vault_path(body.get("path", ""))
                if not target.is_file():
                    return self._send_json({"output": "Archivo no encontrado."}, 404)

                ext = target.suffix.lower()
                if ext == ".py":
                    cmd = ["python", str(target)]
                elif ext == ".js":
                    cmd = ["node", str(target)]
                else:
                    return self._send_json({"output": f"Ejecución directa soportada para .py y .js (actual: {ext})."})

                try:
                    proc = subprocess.run(cmd, cwd=str(target.parent), capture_output=True, text=True, timeout=10)
                    out = (proc.stdout or "") + ("\n[STDERR]\n" + proc.stderr if proc.stderr else "")
                    out = out.strip() or "(Ejecutado correctamente sin salida en consola)"
                except subprocess.TimeoutExpired:
                    out = "⏱ Tiempo límite excedido (10 segundos máximo por ejecución)."
                except Exception as ex:
                    out = f"Error al ejecutar: {ex}"

                rel = target.relative_to(VAULT_DIR).as_posix()
                hub.broadcast({"type": "exec_output", "user": user, "file": rel, "output": out})
                self._send_json({"output": out})
            else:
                self.send_error(404)
        except Exception as e:
            self._send_json({"error": str(e)}, 400)

    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    httpd = ThreadingHTTPServer(("0.0.0.0", PORT), UnifiedDevHubHandler)

    print("=" * 72)
    print(" DEVHUB PRO // SERVIDOR UNIFICADO WEB & RED LOCAL (PUERTO ÚNICO)")
    print("=" * 72)
    print(f" SDK google-genai           : {'Detectado' if HAS_GENAI_SDK else 'No instalado (respaldo REST/Offline)'}")
    print(f" Directorio compartido      : {VAULT_DIR}")
    print(f" Acceso en ESTE PC          : http://localhost:{PORT}")
    print(f" Acceso en RED LOCAL (LAN)  : http://{LOCAL_IP}:{PORT}")
    print("=" * 72)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")