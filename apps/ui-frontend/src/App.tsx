// apps/ui-frontend/src/App.tsx
import React, { useState, useCallback, useRef, useEffect } from 'react';
import { useNativeBridge } from './hooks/useNativeBridge';
import { useAIStream } from './hooks/useAIStream';
import PetCanvas from './components/pet/PetCanvas';
import type { HitRect } from './components/pet/PetModel';
import ChatBubble from './components/chat/ChatBubble';
import InputBar from './components/chat/InputBar';
import type { NativeMessage } from './types/ipc';

type PetState = 'idle' | 'thinking' | 'talking';

// Exact tight canvas bounds for the character + pedestal ring (zero extra padding)
const PET_W = 180;
const PET_H = 260;
const FALLBACK_HIT_RECTS: HitRect[] = [[48, 18, PET_W - 96, PET_H - 28]];

function rectFromEl(el: HTMLElement | null): HitRect | null {
  if (!el) return null;
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return null;
  return [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)];
}

export default function App() {
  const [petState, setPetState] = useState<PetState>('idle');
  const [isOffline, setIsOffline] = useState<boolean>(false);
  const [isChatOpen, setIsChatOpen] = useState<boolean>(false);
  const [modelHitRects, setModelHitRects] = useState<HitRect[]>([]);

  const chatPanelRef = useRef<HTMLDivElement>(null);
  const modelRectsRef = useRef<HitRect[]>([]);
  const isDraggingRef = useRef<boolean>(false);
  const dragRef = useRef({
    isPointerDown: false,
    hasMoved: false,
    lastScreenX: 0,
    lastScreenY: 0,
    startScreenX: 0,
    startScreenY: 0,
    lastDragEndTime: 0,
  });

  const { response, isStreaming, startStream, appendChunk, endStream, resetStream } = useAIStream();

  const handleNativeMessage = useCallback((msg: NativeMessage) => {
    switch (msg.type) {
      case 'ai_chunk':
        if (!isStreaming) {
          startStream();
          setPetState('talking');
          setIsChatOpen(true);
        }
        appendChunk(msg.payload);
        break;
      case 'status':
        setIsOffline(msg.payload === 'reconnecting');
        if (msg.payload === 'connected') setPetState(isChatOpen ? 'thinking' : 'idle');
        break;
      case 'capture_complete':
        setPetState('thinking');
        break;
      case 'stream_end':
        endStream();
        setPetState(isChatOpen ? 'thinking' : 'idle');
        break;
      case 'session_reset':
        resetStream();
        setPetState('idle');
        break;
      case 'error':
        appendChunk(`\n\n[Error] ${msg.payload}`);
        endStream();
        setPetState(isChatOpen ? 'thinking' : 'idle');
        break;
    }
  }, [isStreaming, isChatOpen, startStream, appendChunk, endStream, resetStream]);

  const { postToNative } = useNativeBridge(handleNativeMessage);

  const sendRegions = useCallback((dragging?: boolean, overrideChatOpen?: boolean, overrideModelRects?: HitRect[]) => {
    const chatIsOpen = overrideChatOpen !== undefined ? overrideChatOpen : isChatOpen;
    const activeDragging = dragging !== undefined ? dragging : isDraggingRef.current;
    const mRects = overrideModelRects !== undefined ? overrideModelRects : modelRectsRef.current;
    const effectiveModelRects = mRects.length > 0 ? mRects : FALLBACK_HIT_RECTS;

    postToNative({
      type: 'update_regions',
      regions: {
        modelRects: effectiveModelRects,
        chatRect: chatIsOpen ? (rectFromEl(chatPanelRef.current) ?? [186, 8, 366, 444]) : null,
        isDragging: activeDragging,
      },
    });
  }, [isChatOpen, postToNative]);

  const handleHitRectsChange = useCallback((rects: HitRect[]) => {
    modelRectsRef.current = rects;
    setModelHitRects(rects);
    sendRegions(undefined, undefined, rects);
  }, [sendRegions]);

  useEffect(() => {
    postToNative({ type: 'set_chat_open', isOpen: isChatOpen });
    const id = requestAnimationFrame(() => sendRegions(undefined, isChatOpen));
    const t1 = setTimeout(() => sendRegions(undefined, isChatOpen), 100);
    const t2 = setTimeout(() => sendRegions(undefined, isChatOpen), 300);
    const onResize = () => sendRegions(undefined, isChatOpen);
    window.addEventListener('resize', onResize);

    let ro: ResizeObserver | null = null;
    if (chatPanelRef.current && typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(() => sendRegions(undefined, isChatOpen));
      ro.observe(chatPanelRef.current);
    }

    return () => {
      cancelAnimationFrame(id);
      clearTimeout(t1);
      clearTimeout(t2);
      ro?.disconnect();
      window.removeEventListener('resize', onResize);
    };
  }, [isChatOpen, postToNative, sendRegions]);

  useEffect(() => {
    if (!isChatOpen) return;
    const id = requestAnimationFrame(() => sendRegions(undefined, true));
    return () => cancelAnimationFrame(id);
  }, [response, isChatOpen, sendRegions]);

  const handleSend = useCallback((prompt: string) => {
    if (!prompt.trim()) return;
    startStream();
    setPetState('thinking');
    setIsChatOpen(true);
    postToNative({ type: 'capture_and_ask', prompt });
  }, [startStream, postToNative]);

  const handleManualCapture = useCallback(() => {
    startStream();
    setPetState('thinking');
    setIsChatOpen(true);
    postToNative({
      type: 'capture_and_ask',
      prompt: 'Please analyze the current screen capture and highlight any notable UI bugs, code details, or layout elements.',
    });
  }, [startStream, postToNative]);

  const handlePetPointerDown = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {}
    dragRef.current = {
      isPointerDown: true,
      hasMoved: false,
      lastScreenX: e.screenX,
      lastScreenY: e.screenY,
      startScreenX: e.screenX,
      startScreenY: e.screenY,
      lastDragEndTime: dragRef.current.lastDragEndTime,
    };
  }, []);

  const handlePetPointerMove = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current.isPointerDown) return;
    const dx = e.screenX - dragRef.current.lastScreenX;
    const dy = e.screenY - dragRef.current.lastScreenY;
    if (dx === 0 && dy === 0) return;

    if (Math.hypot(e.screenX - dragRef.current.startScreenX, e.screenY - dragRef.current.startScreenY) > 5) {
      if (!dragRef.current.hasMoved) {
        dragRef.current.hasMoved = true;
        isDraggingRef.current = true;
        sendRegions(true);
      }
    }

    dragRef.current.lastScreenX = e.screenX;
    dragRef.current.lastScreenY = e.screenY;
    postToNative({ type: 'move_window', dx, dy });
  }, [postToNative, sendRegions]);

  const endDrag = useCallback((e?: React.PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current.isPointerDown && !isDraggingRef.current) return;
    if (dragRef.current.hasMoved) {
      dragRef.current.lastDragEndTime = Date.now();
    }
    dragRef.current.isPointerDown = false;
    dragRef.current.hasMoved = false;
    isDraggingRef.current = false;
    sendRegions(false);
    if (e) {
      try {
        if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {}
    }
  }, [sendRegions]);

  const handlePetDoubleClick = useCallback((e: React.MouseEvent) => {
    e.stopPropagation();
    if (dragRef.current.hasMoved || Date.now() - dragRef.current.lastDragEndTime < 300) {
      dragRef.current.hasMoved = false;
      return;
    }
    const next = !isChatOpen;
    setIsChatOpen(next);
    if (next) {
      resetStream();
      setPetState('thinking');
      postToNative({ type: 'start_session' });
    } else {
      setPetState('idle');
      postToNative({ type: 'close_session' });
    }
  }, [isChatOpen, postToNative, resetStream]);

  const handleCloseChat = useCallback(() => {
    setIsChatOpen(false);
    resetStream();
    setPetState('idle');
    postToNative({ type: 'close_session' });
  }, [postToNative, resetStream]);

  const handleStreamEnd = useCallback(() => {
    setPetState('thinking');
  }, []);

  // Shared fallback hitbox until the first skeleton projection frame arrives
  const activeHitZones: HitRect[] = modelHitRects.length > 0
    ? modelHitRects
    : FALLBACK_HIT_RECTS;

  return (
    <div className="overlay-root">
      <div
        className="pet-container"
        style={{ width: `${PET_W}px`, height: `${PET_H}px` }}
      >
        <PetCanvas animState={petState} onHitRectsChange={handleHitRectsChange} />
      </div>

      {activeHitZones.map(([x, y, w, h], idx) => (
        <div
          key={idx}
          className="pet-hit-zone"
          style={{ left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px` }}
          onPointerDown={handlePetPointerDown}
          onPointerMove={handlePetPointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          onLostPointerCapture={endDrag}
          onDoubleClick={handlePetDoubleClick}
        />
      ))}

      {isChatOpen && (
        <div ref={chatPanelRef} className="chat-panel">
          <div className="chat-header">
            <button
              className="share-screenshot-btn"
              onClick={handleManualCapture}
              disabled={isStreaming || isOffline}
            >
              <span>📸</span> Share Screenshot & Analyze
            </button>
            <button className="close-panel-btn" onClick={handleCloseChat}>
              ×
            </button>
          </div>

          <ChatBubble
            response={response}
            isStreaming={isStreaming}
            onStreamEnd={handleStreamEnd}
          />
          <InputBar
            onSend={handleSend}
            disabled={isStreaming || isOffline}
          />
        </div>
      )}
    </div>
  );
}
