# -*- coding: utf-8 -*-
"""Связь Slicer ↔ мост камеры: запуск процесса bridge.py и приём UDP-кадров (без блокировки интерфейса)."""
import json
import os
import shutil
import socket
import sys
import time

import slicer

HERE = os.path.dirname(os.path.abspath(__file__))
BRIDGE = os.path.join(HERE, "bridge.py")
LOG_PATH = os.path.join(os.path.dirname(HERE), "журнал_моста.txt")   # рядом с модулем — удобно прислать


def slicer_python():
    exe = "PythonSlicer.exe" if os.name == "nt" else "PythonSlicer"
    for p in (os.path.join(slicer.app.slicerHome, "bin", exe), shutil.which("PythonSlicer") or ""):
        if p and os.path.exists(p):
            return p
    return sys.executable


class CameraLink:
    def __init__(self, port=18950, on_log=None):
        self.port = port
        self.on_log = on_log or (lambda s: print(s))
        self.sock = None
        self.proc = None
        self.frame = None          # последний кадр
        self.frame_t = 0.0
        self.device = None
        self.last_error = ""
        self.fps = 0.0
        self._cnt, self._t0 = 0, time.time()
        self.replay = False

    # ---------------- приём
    def open_socket(self):
        if self.sock is None:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
            s.bind(("127.0.0.1", self.port))
            s.setblocking(False)
            self.sock = s

    def poll(self):
        """Забрать все пришедшие датаграммы; вернуть последний кадр (или None, если новых нет)."""
        self.check_process()
        if self.sock is None:
            return None
        newest = None
        while True:
            try:
                data, _ = self.sock.recvfrom(1 << 16)
            except (BlockingIOError, OSError):
                break
            try:
                msg = json.loads(data.decode("utf-8"))
            except Exception:
                continue
            tp = msg.get("type")
            if tp == "frame":
                newest = msg
                self._cnt += 1
            elif tp == "info":
                if msg.get("device"):
                    self.device = msg["device"]
                self.on_log(msg.get("text", ""))
            elif tp == "error":
                self.last_error = msg.get("text", "")
                self.on_log("Ошибка камеры: " + self.last_error)
            elif tp == "bye":
                self.on_log("Мост камеры остановлен")
        now = time.time()
        if now - self._t0 >= 1.0:
            self.fps = self._cnt / (now - self._t0)
            self._cnt, self._t0 = 0, now
        if newest is not None:
            self.frame, self.frame_t = newest, now
            self.replay = bool(newest.get("replay"))
        return newest

    def alive(self, max_age=0.5):
        return self.frame is not None and (time.time() - self.frame_t) <= max_age

    # ---------------- процесс моста
    def start(self, dll="", iface="usb", ip="", replay=""):
        self.stop()
        self.open_socket()
        args = [BRIDGE, "--port", str(self.port), "--iface", iface]
        if dll:
            args += ["--dll", dll]
        if ip:
            args += ["--ip", ip]
        if replay:
            args += ["--replay", os.path.abspath(replay)]
        import subprocess
        py = slicer_python()
        self.log_path = LOG_PATH
        self.device = None
        self.last_error = ""
        self._dead_reported = False
        try:
            logf = open(self.log_path, "w", encoding="utf-8")
            logf.write(f"python: {py}\nargs: {args}\n")
            logf.flush()
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUNBUFFERED"] = "1"
            flags = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW
            # Путь к модулю содержит кириллицу («Рабочий стол»), а лаунчер PythonSlicer портит не-ASCII
            # аргументы командной строки. Поэтому путь к скрипту и все аргументы передаём через окружение.
            env["KOBO_BRIDGE_SCRIPT"] = BRIDGE
            env["KOBO_BRIDGE_ARGS"] = json.dumps(args[1:], ensure_ascii=True)
            code = ("import os,sys,json,runpy; sys.argv=['bridge.py']+json.loads(os.environ['KOBO_BRIDGE_ARGS']); "
                    "runpy.run_path(os.environ['KOBO_BRIDGE_SCRIPT'], run_name='__main__')")
            import tempfile
            self.proc = subprocess.Popen([py, "-u", "-c", code], stdout=logf, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, cwd=tempfile.gettempdir(), env=env,
                                         creationflags=flags)
            self._logf = logf
        except Exception as e:
            self.proc = None
            self.last_error = f"мост не запустился: {e} (python: {py})"
            self.on_log(self.last_error)
            return
        self.on_log("Запуск моста: " + " ".join(args[1:]))

    def log_tail(self, n=6):
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            return lines[-n:]
        except Exception:
            return []

    def check_process(self):
        """Если мост завершился — показать причину из журнала."""
        if self.proc is not None and self.proc.poll() is not None and not self._dead_reported:
            self._dead_reported = True
            tail = self.log_tail(4)
            self.last_error = f"мост завершился (код {self.proc.returncode}): " + " | ".join(tail[-3:])
            self.on_log(self.last_error)

    def command(self, **cmd):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.sendto(json.dumps(cmd).encode("utf-8"), ("127.0.0.1", self.port + 1))
            s.close()
        except OSError:
            pass

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.command(cmd="quit")
                try:
                    self.proc.wait(1.5)
                except Exception:
                    self.proc.kill()
            self.proc = None
        if getattr(self, "_logf", None):
            try:
                self._logf.close()
            except Exception:
                pass
            self._logf = None
        self.frame = None

    def close(self):
        self.stop()
        if self.sock is not None:
            self.sock.close()
            self.sock = None
