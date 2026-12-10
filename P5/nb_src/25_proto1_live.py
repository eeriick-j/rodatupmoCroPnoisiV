# ══════════════════════════════════════════════════════════════════════════
#  4.5 · MODO EN VIVO (opcional, requiere webcam)
#  No se ejecuta en la entrega: el vídeo de demostración se genera sin cámara.
# ══════════════════════════════════════════════════════════════════════════
def run_moodmirror_live(camera: int = 0, max_seconds: float | None = None):
    """Abre la webcam y muestra MoodMirror en una ventana de OpenCV.

    Teclas:  L = alternar landmarks · S = guardar captura · ESC/Q = salir.
    """
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW if sys.platform == "win32" else 0)
    if not cap.isOpened():
        print("⚠️  No se encontró cámara. Usa la demo de vídeo (sección anterior).")
        return
    mirror = MoodMirror(model, mode="VIDEO", seed=CFG["seed"])
    show_lm = False
    fps_ema = 0.0
    t0, n = time.perf_counter(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            if frame.shape[1] > 960:
                frame = cv2.resize(frame, (960, int(frame.shape[0] * 960 / frame.shape[1])))
            t = time.perf_counter()
            out, _ = mirror.process(frame, show_landmarks=show_lm,
                                    timestamp_ms=int(1000 * (t - t0)))
            n += 1
            dt = max(1e-6, time.perf_counter() - t)
            fps_ema = 0.9 * fps_ema + 0.1 * (1 / dt) if fps_ema else 1 / dt
            put_text(out, f"{fps_ema:4.1f} fps", (out.shape[1] - 92, 26), 0.5, (200, 220, 255), 1)
            cv2.imshow("MoodMirror · P5", out)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("l"):
                show_lm = not show_lm
            if key == ord("s"):
                shot = DEMOS / f"moodmirror_live_{datetime.now():%H%M%S}.png"
                imwrite(shot, out)
                print(f"📸 {shot.relative_to(ROOT)}")
            if max_seconds and (time.perf_counter() - t0) > max_seconds:
                break
    finally:
        mirror.close()
        cap.release()
        cv2.destroyAllWindows()


print("▶  Para probar con cámara:  run_moodmirror_live()")
print("   El vídeo de la entrega ya está generado arriba sin necesidad de webcam.")

