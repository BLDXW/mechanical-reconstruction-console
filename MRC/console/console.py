"""Loopback-only reconstruction console. No remote services or shell command input."""

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import json, subprocess, threading, time, os, sys, uuid

BASE = Path(__file__).resolve().parent
from settings import ROOT, ENV

REPO = ROOT / "2d-sugar"
LOCK = threading.Lock()
STATE = {"running": False, "steps": [], "log": "", "error": ""}
PROC = None
LABELS = [
    "环境检查",
    "COLMAP场景",
    "Metric3D先验",
    "2D训练",
    "渲染到FA",
    "TSDF + FA 局部校正",
    "网格颜色",
    "SuGaR精化",
]


def plan(c):
    w = Path(c["workspace"]).resolve()
    if not str(w).isascii() or w.drive.upper() != "D:" or len(w.parts) < 2:
        raise ValueError("工作目录须为D盘英文子目录")
    n = int(c["iterations"])
    v = float(c["voxel"])
    size = int(c["size"])
    if not 2 <= n <= 30000 or not 0.0001 <= v <= 1 or size not in (224, 336, 448):
        raise ValueError("参数超出允许范围")
    photo = Path(c["photos"]).resolve()
    if not photo.is_dir():
        raise ValueError("照片目录不存在")
    sid = c.get("run", "").strip()
    if not sid or any(
        ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for ch in sid
    ):
        raise ValueError("运行名称只允许英文、数字、_、-")
    run = w / sid
    scene = run / "scene"
    model = run / "model"
    frames = run / "frames"
    fa = run / "fa"
    colored = fa / "colored.ply"
    refined = run / "refined"
    G = str(ENV / "geometry/Scripts/python.exe")
    S = str(ENV / "sugar/python.exe")

    def pos(p):
        return p.as_posix()

    steps = [
        ([G, BASE / "run.py", "check"], BASE),
        ([G, "-m", "ogcad.colmap", "--images", photo, "--output", scene], BASE),
        (
            [
                S,
                "-m",
                "ogcad.metric",
                "--root",
                ROOT,
                "--sugar",
                REPO,
                "--scene",
                scene,
            ],
            BASE,
        ),
        (
            [
                S,
                REPO / "gaussian_splatting_2d/train.py",
                "-s",
                scene,
                "-m",
                model,
                "--iterations",
                n,
                "--save_iterations",
                n,
                "--test_iterations",
                "-1",
                "-r",
                "1",
                "--initialization_prior",
                "monocular_depth_normal",
            ],
            REPO,
        ),
        (
            [
                S,
                "-m",
                "ogcad",
                "render",
                "--scene",
                pos(scene),
                "--model",
                pos(model),
                "--iteration",
                n,
                "--output",
                frames,
            ],
            BASE,
        ),
        (
            [
                S,
                "-m",
                "ogcad",
                "fuse",
                "--input",
                frames,
                "--output",
                fa,
                "--voxel-size",
                v,
            ],
            BASE,
        ),
        (
            [
                S,
                BASE / "color_fa_mesh.py",
                "--mesh",
                fa / "selected.ply",
                "--points",
                scene / "sparse/0/points3D.ply",
                "--output",
                colored,
            ],
            BASE,
        ),
        (
            [
                S,
                REPO / "train_sugar.py",
                "-s",
                pos(scene) + "/",
                "-c",
                pos(model) + "/",
                "-i",
                n,
                "-m",
                pos(colored),
                "-o",
                pos(refined) + "/",
                "-f",
                int(c.get("refine", 2)),
                "-t",
                "False",
                "--postprocess_iterations",
                "0",
                "--export_ply",
                "False",
            ],
            REPO,
        ),
    ]
    return run, steps


def worker(c, chosen):
    global PROC
    try:
        run, steps = plan(c)
        run.mkdir(parents=True, exist_ok=True)
        STATE["output"] = str(run)
        (run / "parameters.json").write_text(
            json.dumps(c, ensure_ascii=False, indent=2), encoding="utf8"
        )
        for i in chosen:
            STATE["steps"].append({"stage": LABELS[i], "status": "运行中"})
            cmd, cwd = steps[i]
            cmd = list(map(str, cmd))
            log = run / f"{i:02d}.log"
            STATE["logfile"] = str(log)
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            with log.open("w", encoding="utf8") as f:
                f.write(subprocess.list2cmdline(cmd) + "\n")
                f.flush()
                PROC = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                rc = PROC.wait()
            STATE["steps"][-1]["status"] = "通过" if rc == 0 else "失败"
            if rc:
                raise RuntimeError(f"{LABELS[i]}退出码 {rc}；请查看日志")
        STATE["message"] = "已结束；成功表示命令完成，不代表网格精度或完整性合格。"
    except Exception as e:
        STATE["error"] = str(e)
    finally:
        PROC = None
        with LOCK:
            STATE["running"] = False


def status():
    d = dict(STATE)
    if d.get("logfile"):
        try:
            d["log"] = Path(d["logfile"]).read_text(encoding="utf8", errors="replace")[
                -18000:
            ]
        except OSError:
            pass
    out = Path(d.get("output", "__none__"))
    try:
        d["quality"] = json.loads((out / "fa/quality.json").read_text(encoding="utf8"))
    except Exception:
        d["quality"] = None
    try:
        d["files"] = (
            [str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()][:150]
            if out.exists()
            else []
        )
    except OSError:
        d["files"] = []
    return d


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            data = (BASE / "console.html").read_bytes()
            typ = "text/html; charset=utf-8"
        elif self.path == "/status":
            data = json.dumps(status(), ensure_ascii=False).encode()
            typ = "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", typ)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        try:
            if self.headers.get("Origin") not in (None, "http://127.0.0.1:8765"):
                raise ValueError("仅接受本机页面请求")
            if self.headers.get("Content-Type") != "application/json":
                raise ValueError("JSON required")
            c = json.loads(
                self.rfile.read(min(int(self.headers["Content-Length"]), 16384))
            )
            if self.path == "/start":
                run, steps = plan(c)
                selected = c.get("stage", "all")
                chosen = list(range(8)) if selected == "all" else [int(selected)]
                if any(i not in range(8) for i in chosen):
                    raise ValueError("invalid stage")
                with LOCK:
                    if STATE["running"]:
                        raise ValueError("已有任务运行中")
                    if selected == "all" and run.exists():
                        raise ValueError("一键运行必须使用新运行名称，避免覆盖")
                    STATE.clear()
                    STATE.update(
                        running=True, steps=[], log="", error="", output=str(run)
                    )
                threading.Thread(target=worker, args=(c, chosen), daemon=True).start()
            elif self.path == "/open":
                out = Path(STATE.get("output", str(BASE)))
                if out.exists():
                    os.startfile(str(out))
            else:
                raise ValueError("unknown action")
            data = json.dumps({"ok": True}).encode()
            self.send_response(200)
        except Exception as e:
            data = json.dumps({"error": str(e)}, ensure_ascii=False).encode()
            self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    print("http://127.0.0.1:8765", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
