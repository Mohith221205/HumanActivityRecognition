"""Local web dashboard."""

import json
import time

from flask import Flask, Response, jsonify, request

from .data import load_all


def create_app(engine, bundle, mode, sessions=load_all):
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    # Only answer to local names, so another website cannot reach the camera
    # by pointing its own domain at this machine.
    app.config["TRUSTED_HOSTS"] = ["localhost", "127.0.0.1"]
    app.config["MAX_CONTENT_LENGTH"] = 10_000

    @app.after_request
    def headers(response):
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return response

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/info")
    def info():
        return jsonify(mode=mode, can_record=engine.can_record, activities=bundle["activities"],
                       model={k: bundle[k] for k in ("kind", "trained", "recordings", "people")},
                       metrics=bundle["metrics"])

    @app.get("/api/sessions")
    def list_sessions():
        return jsonify([{"name": s.name, "activity": s.activity, "person": s.person,
                         "seconds": round(s.seconds, 1)} for s in sessions()])

    @app.get("/api/events")
    def events():
        def stream():
            seen = -1
            while True:
                seen, state, _ = engine.wait(seen)
                yield f"data: {json.dumps(state)}\n\n"
                if not state["running"]:
                    return
                time.sleep(0.1)
        return Response(stream(), mimetype="text/event-stream", headers={"Cache-Control": "no-store"})

    @app.get("/stream.mjpg")
    def video():
        def stream():
            seen = -1
            while True:
                seen, state, jpeg = engine.wait(seen)
                if jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                if not state["running"]:
                    return
        return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    # Requiring JSON makes browsers block these requests from other websites.
    @app.post("/api/recording/start")
    def start_recording():
        body = request.get_json()
        if not engine.can_record:
            return jsonify(error="Recording needs a camera."), 409
        try:
            with engine.changed:
                engine.recorder.start(body["person"], body["activity"],
                                      float(body.get("seconds", 30)), float(body.get("countdown", 5)))
        except (KeyError, TypeError, ValueError) as e:
            return jsonify(error=str(e) if type(e) is ValueError else "Invalid request."), 400
        except RuntimeError as e:
            return jsonify(error=str(e)), 409
        return jsonify(ok=True)

    @app.post("/api/recording/cancel")
    def cancel_recording():
        request.get_json()
        with engine.changed:
            engine.recorder.cancel()
        return jsonify(ok=True)

    return app
