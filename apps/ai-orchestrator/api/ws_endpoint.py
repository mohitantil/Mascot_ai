# api/ws_endpoint.py
# Binary frame protocol:
#   - vision_prompt : Text JSON metadata -> Binary JPEG -> Text token stream
#   - text_prompt   : Text JSON metadata -> Text token stream (Groq-first + optional Tavily search)
import asyncio
import json

from fastapi import WebSocket, WebSocketDisconnect
from inference.engine import LocalLLM
from inference.prompts import SYSTEM_PROMPT
from inference.vision_parser import VisionPreprocessor
from inference.web_search import format_search_context, is_tavily_configured, search_tavily_with_status


def _trim_history(session_history: list[dict]) -> list[dict]:
    """Keep system prompt + last 16 messages (8 user/model pairs)."""
    if len(session_history) > 17:
        return [session_history[0]] + session_history[-16:]
    return session_history


async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    llm = LocalLLM()
    preprocessor = VisionPreprocessor(max_dimension=1024, diff_threshold=0.03)

    # Persistent chat session history using dictionary format with roles:
    # 'system', 'model_response', and 'User_query' up to 8 continuous message pairs (16 turns).
    session_history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    active_task: asyncio.Task | None = None
    print(f"[WS] Client connected: {websocket.client}")

    async def _run_search_if_needed(prompt: str) -> str:
        """Optionally run Tavily web search when configured and router/heuristic says it helps."""
        if not prompt.strip() or not is_tavily_configured():
            return ""
        should_search, search_query = await llm.decide_web_search(prompt)
        if not should_search:
            return ""
        await websocket.send_json({
            "type": "token",
            "payload": f"🔎 *Searching the web for:* `{search_query}`\n\n",
        })
        data, status = await search_tavily_with_status(search_query)
        if status == "ok":
            context = format_search_context(data)
            if context:
                return context
            status = "no_results"

        if status == "no_results":
            await websocket.send_json({
                "type": "token",
                "payload": "ℹ️ *No live web search results found; answering without live web verification.*\n\n",
            })
            return (
                "[LIVE WEB SEARCH STATUS: A live web search returned no results. "
                "Explicitly tell the user that no live results were found and do not "
                "present unverified current facts (prices, news, latest versions) as verified by search.]"
            )

        reason = status.replace("http_error:", "HTTP ").replace("_", " ")
        await websocket.send_json({
            "type": "token",
            "payload": f"⚠️ *Web search failed ({reason}); answering without live web verification.*\n\n",
        })
        return (
            f"[LIVE WEB SEARCH STATUS: Live web search failed ({reason}). "
            "Explicitly tell the user that live web verification was unavailable and do not "
            "present unverified current facts (prices, news, latest versions) as verified by search.]"
        )

    try:
        while True:
            raw_meta = await websocket.receive_text()
            try:
                data = json.loads(raw_meta)
            except Exception:
                continue
            msg_type = data.get("type")

            if msg_type in ("start_session", "close_session", "reset_session"):
                if active_task and not active_task.done():
                    active_task.cancel()
                session_history = [{"role": "system", "content": SYSTEM_PROMPT}]
                print(f"[WS] Session event '{msg_type}'. Chat history cleared (system prompt retained).")
                await websocket.send_json({"type": "session_reset", "status": msg_type})

            elif msg_type == "vision_prompt":
                prompt = str(data.get("prompt", ""))
                roi = data.get("roi")  # Optional tuple [x, y, w, h]

                # Step 2: Receive binary image frame
                raw_image_bytes = await websocket.receive_bytes()

                # Step 3: Process image via ROI cropping and pixel diff check
                processed_bytes, has_changed = preprocessor.process_and_check_diff(
                    raw_image_bytes,
                    tuple(roi) if roi and len(roi) == 4 else None,
                )

                # Store clean User_query in session history (search context is ephemeral per turn).
                session_history.append({"role": "User_query", "content": prompt})
                session_history = _trim_history(session_history)

                if active_task and not active_task.done():
                    active_task.cancel()
                    await websocket.send_json({"type": "stream_cancelled"})

                async def stream_vision_response(
                    turn_prompt: str = prompt,
                    turn_bytes: bytes = processed_bytes,
                    turn_changed: bool = has_changed,
                ):
                    nonlocal session_history
                    await websocket.send_json({"type": "stream_start"})
                    if not turn_changed and turn_prompt.strip() == "":
                        msg = "[No visual change detected on screen since last capture.]"
                        await websocket.send_json({"type": "token", "payload": msg})
                        session_history.append({"role": "model_response", "content": msg})
                        session_history = _trim_history(session_history)
                    else:
                        search_context = await _run_search_if_needed(turn_prompt)
                        full_ai_response = ""
                        async for token in llm.stream_vision(
                            turn_prompt,
                            turn_bytes,
                            SYSTEM_PROMPT,
                            session_history=session_history,
                            extra_user_context=search_context,
                        ):
                            full_ai_response += token
                            await websocket.send_json({"type": "token", "payload": token})
                        if full_ai_response:
                            session_history.append({"role": "model_response", "content": full_ai_response})
                            session_history = _trim_history(session_history)
                    await websocket.send_json({"type": "stream_end"})

                active_task = asyncio.create_task(stream_vision_response())

            elif msg_type == "text_prompt":
                prompt = str(data.get("prompt", "")).strip()
                if not prompt:
                    continue

                session_history.append({"role": "User_query", "content": prompt})
                session_history = _trim_history(session_history)

                if active_task and not active_task.done():
                    active_task.cancel()
                    await websocket.send_json({"type": "stream_cancelled"})

                async def stream_text_response(turn_prompt: str = prompt):
                    nonlocal session_history
                    await websocket.send_json({"type": "stream_start"})
                    search_context = await _run_search_if_needed(turn_prompt)
                    full_ai_response = ""
                    async for token in llm.stream_text(
                        turn_prompt,
                        SYSTEM_PROMPT,
                        session_history=session_history,
                        extra_user_context=search_context,
                    ):
                        full_ai_response += token
                        await websocket.send_json({"type": "token", "payload": token})
                    if full_ai_response:
                        session_history.append({"role": "model_response", "content": full_ai_response})
                        session_history = _trim_history(session_history)
                    await websocket.send_json({"type": "stream_end"})

                active_task = asyncio.create_task(stream_text_response())

            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})
            elif msg_type == "cancel_stream":
                if active_task and not active_task.done():
                    active_task.cancel()
                    await websocket.send_json({"type": "stream_cancelled"})

    except WebSocketDisconnect:
        print("[WS] Client disconnected.")
        if active_task:
            active_task.cancel()
    except Exception as e:
        print(f"[WS] Unhandled error: {e}")
        try:
            await websocket.send_json({"type": "error", "payload": str(e)})
        except Exception:
            pass
