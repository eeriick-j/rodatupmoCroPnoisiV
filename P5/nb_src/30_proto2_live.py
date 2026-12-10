# ══════════════════════════════════════════════════════════════════════════
#  5.4 · MODO EN VIVO DE CARETO VIVO (opcional, requiere webcam)
# ══════════════════════════════════════════════════════════════════════════
def run_caretovivo_live(camera: int = 0, max_seconds: float | None = None):
    """Ventana de OpenCV con el avatar espejo. Teclas: L landmarks · ESC/Q salir."""
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW if sys.platform == "win32" else 0)
    if not cap.isOpened():
        print("⚠️  No se encontró cámara. Usa la demo de vídeo (celda anterior).")
        return
    app = CaretoVivo(mode="VIDEO")
    show_lm, t0 = False, time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            if frame.shape[1] < 900:                      # el panel necesita anchura
                frame = cv2.resize(frame, (1280, int(frame.shape[0] * 1280 / frame.shape[1])))
            t = time.perf_counter()
            out, _ = app.process(frame, timestamp_ms=int(1000 * (t - t0)),
                                 show_landmarks=show_lm)
            cv2.imshow("Careto Vivo · P5", out)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("l"):
                show_lm = not show_lm
            if key == ord("s"):
                shot = DEMOS / f"caretovivo_live_{datetime.now():%H%M%S}.png"
                imwrite(shot, out)
                print(f"📸 {shot.relative_to(ROOT)}")
            if max_seconds and (time.perf_counter() - t0) > max_seconds:
                break
    finally:
        app.close()
        cap.release()
        cv2.destroyAllWindows()


print("▶  Para probar con cámara:  run_caretovivo_live()")

