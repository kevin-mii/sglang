"""Admin HTTP endpoint for the hot-swap lab (trusted, local use only).

    python -m sglang_hotswap_lab.server --model-path M --port 31000 [server args...]

    POST   /hotswap/variants          {"name", "path", "capture_bs"?}   load (captures graphs)
    POST   /hotswap/activate          {"name"}                          switch (ms)
    DELETE /hotswap/variants/{name}                                     unload
    GET    /hotswap/status
    POST   /experiments               job spec (see experiment_queue)   -> {"id"}
    GET    /experiments/{id}          ?wait=1 blocks until done
    GET    /experiments
    POST   /generate                  {"text", "sampling_params"} on the active variant

The engine is owned by the main thread; HTTP handlers enqueue work for it, so
admin calls, experiments and generate calls never overlap.
"""

import argparse
import os
import signal
import threading

os.environ.setdefault("SGLANG_HOTSWAP_LAB", "1")


def build_app(q):
    from fastapi import Body, FastAPI, HTTPException

    from . import activate, load_variant, status, unload_variant

    app = FastAPI(title="sglang hotswap lab")
    eng = q.engine

    def admin(fn):
        try:
            return q.run_admin(fn)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/hotswap/variants")
    def load(body: dict = Body(...)):
        def fn():
            out = load_variant(eng, body["name"], body["path"], capture_bs=body.get("capture_bs"))
            q.resident[body["name"]] = (out["sha256"], 0.0)
            return out

        return admin(fn)

    @app.post("/hotswap/activate")
    def act(body: dict = Body(...)):
        def fn():
            out = activate(eng, body["name"])
            q.active = body["name"]
            return out

        return admin(fn)

    @app.delete("/hotswap/variants/{name}")
    def unload(name: str):
        def fn():
            if q.active == name:
                q.active = "base"
            q.resident.pop(name, None)
            return unload_variant(eng, name)

        return admin(fn)

    @app.get("/hotswap/status")
    def stat():
        return {"engine": admin(lambda: status(eng)), "queue": q.snapshot()}

    @app.post("/experiments")
    def submit(spec: dict = Body(...)):
        return {"id": q.submit(spec).id}

    @app.get("/experiments/{job_id}")
    def get(job_id: str, wait: int = 0):
        job = q.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404)
        if wait:
            job.done.wait(3600)
        return job.view()

    @app.get("/experiments")
    def listing():
        return [j.view() for j in q.jobs.values() if j.spec.get("kind") != "admin"]

    @app.post("/generate")
    def generate(body: dict = Body(...)):
        return admin(lambda: eng.generate(body["text"], body.get("sampling_params", {})))

    return app


def main():
    import sglang as sgl
    import uvicorn
    from sglang.srt.server_args import prepare_server_args

    from .experiment_queue import ExperimentQueue

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--max-resident", type=int, default=8)
    args, rest = ap.parse_known_args()
    engine = sgl.Engine(server_args=prepare_server_args(rest))
    q = ExperimentQueue(engine, max_resident=args.max_resident)
    app = build_app(q)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    try:
        q.run_forever(stop)
    finally:
        server.should_exit = True
        # Engine.shutdown() can block after a signal; bound it, then exit hard.
        t = threading.Thread(target=engine.shutdown, daemon=True)
        t.start()
        t.join(timeout=30)
        os._exit(0)


if __name__ == "__main__":
    main()
