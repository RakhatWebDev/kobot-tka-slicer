# -*- coding: utf-8 -*-
"""
Мост «камера AimPosition → Slicer».

Запуск (Slicer делает это сам кнопкой «Подключить камеру»):
    PythonSlicer bridge.py --dll "<папка AimToolBox или путь к AimPosition3.1.2.dll>" --iface usb --port 18950

Каждый кадр (≈60 Гц) отправляется одной UDP-датаграммой JSON на 127.0.0.1:<port>:
    {"type":"frame","t":<время>,"id":<номер кадра>,"n":<число шаров>,"m":[x,y,z,...] (мм, система камеры),
     "warn":[...], "ph":[...], "bg":0|1, "edge":0..2, "st":{fps,tcpu,tpcb,coll,hw}}
Служебные сообщения: {"type":"info"|"error"|"bye", ...}.
Команды принимаются на <port>+1 (JSON): {"cmd":"laser","on":true}, {"cmd":"exposure","mm":1200},
{"cmd":"record","path":"...jsonl"}, {"cmd":"stop_record"}, {"cmd":"quit"}.

--replay <файл.jsonl> — проигрывает ранее записанный сеанс с камеры (для разбора без прибора).
Только стандартная библиотека Python — работает под Python самого Slicer.
"""
import argparse
import json
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aimsdk  # noqa: E402


class Bridge:
    def __init__(self, port, host="127.0.0.1"):
        self.addr = (host, port)
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.ctl.bind((host, port + 1))
        self.ctl.setblocking(False)
        self.rec = None
        self.running = True
        self.cam = None

    def send(self, obj):
        try:
            self.out.sendto(json.dumps(obj, separators=(",", ":")).encode("utf-8"), self.addr)
        except OSError:
            pass

    def info(self, text, **kw):
        print(text, flush=True)
        self.send(dict(type="info", text=text, **kw))

    def error(self, text):
        print("ОШИБКА:", text, flush=True)
        self.send(dict(type="error", text=text))

    def poll_commands(self):
        while True:
            try:
                data, _ = self.ctl.recvfrom(65536)
            except (BlockingIOError, OSError):
                return
            try:
                c = json.loads(data.decode("utf-8"))
            except Exception:
                continue
            cmd = c.get("cmd")
            try:
                if cmd == "quit":
                    self.running = False
                elif cmd == "record":
                    self.stop_record()
                    self.rec = open(c["path"], "w", encoding="utf-8")
                    self.info("Запись сеанса: " + c["path"])
                elif cmd == "stop_record":
                    self.stop_record()
                elif self.cam is None:
                    pass
                elif cmd == "laser":
                    self.cam.command("LASER_ON" if c.get("on") else "LASER_OFF")
                elif cmd == "ir":
                    self.cam.command("IRLED_ON" if c.get("on") else "IRLED_OFF")
                elif cmd == "exposure":
                    self.cam.exposure_by_distance(c.get("mm", 1500))
                    time.sleep(0.6)      # «памятная» настройка — прибору нужно время сохранить
                elif cmd == "beep_clear":
                    self.cam.command("COLLISION_INFO_CLEAR")
            except Exception as e:
                self.error(f"Команда {cmd}: {e}")

    def stop_record(self):
        if self.rec:
            self.rec.close()
            self.rec = None
            self.info("Запись остановлена")

    def emit(self, frame):
        frame["type"] = "frame"
        frame["t"] = round(time.time(), 4)
        self.send(frame)
        if self.rec:
            self.rec.write(json.dumps(frame, separators=(",", ":")) + "\n")

    # ------------------------------------------------------------------ камера
    def run_camera(self, dll, iface, ip):
        path = aimsdk.find_dll(dll)
        if not path:
            self.error("Не найдена AimPosition*.dll. Укажите папку AimToolBox (там же libusb0.dll и wpcap.dll).")
            return 2
        try:
            self.cam = aimsdk.AimCamera(path)
            self.info("DLL загружена: " + path, api=self.cam.version())
        except Exception as e:
            self.error(f"DLL не загрузилась: {e}")
            return 2
        while self.running:
            try:
                dev = self.cam.connect(iface, ip)
                self.info("Камера подключена", device=dev)
                for c in ("IRLED_ON", "LCD_PAGE_SUBPIXEL"):     # подсветка шаров включена, экран — страница шаров
                    try:
                        self.info(f"команда {c}: {aimsdk.RET.get(self.cam.command(c), '?')}")
                    except Exception as e:
                        self.error(f"команда {c}: {e}")
                break
            except Exception as e:
                self.error(str(e))
                for _ in range(20):          # повтор раз в 2 с, пока не закроют
                    self.poll_commands()
                    if not self.running:
                        return 1
                    time.sleep(0.1)
        fails = 0
        t_log, cnt = time.time(), 0
        while self.running:
            self.poll_commands()
            r, frame = self.cam.read()
            if r == aimsdk.OK:
                fails = 0
                cnt += 1
                self.emit(frame)
                if time.time() - t_log > 2.0:          # раз в 2 с — сводка в журнал (для разбора)
                    st = frame["st"]
                    pts = " ".join("(%.0f %.0f %.0f)" % tuple(frame["m"][i:i + 3]) for i in range(0, min(len(frame["m"]), 24), 3))
                    print(f"кадр {frame['id']}: {cnt / (time.time() - t_log):.0f} к/с, шаров {frame['n']}, фон {frame['bg']}, "
                          f"край {frame['edge']}, камеры {st['fps']}/{st.get('fpsR')} Гц, экспозиция {st.get('expL')}/"
                          f"{st.get('expR')}, CPU {st['tcpu']}° {pts}", flush=True)
                    t_log, cnt = time.time(), 0
            elif r == aimsdk.NOT_REFLASH:
                time.sleep(0.002)
            else:
                fails += 1
                if fails in (1, 30):
                    self.error("Чтение кадра: " + aimsdk.RET.get(r, str(r)))
                time.sleep(0.05)
                if fails >= 60:              # ~3 с без данных — переподключаемся
                    try:
                        self.cam.connect(iface, ip)
                        self.info("Камера переподключена")
                        fails = 0
                    except Exception as e:
                        self.error(str(e))
                        time.sleep(1.0)
        self.cam.close()
        return 0

    # ------------------------------------------------------------------ воспроизведение записи
    def run_replay(self, path, loop=True, speed=1.0):
        self.info("Воспроизведение записи: " + path)
        while self.running:
            t_prev = None
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not self.running:
                        break
                    self.poll_commands()
                    try:
                        fr = json.loads(line)
                    except Exception:
                        continue
                    t = fr.get("t")
                    if t_prev is not None and t is not None:
                        time.sleep(max(0.0, min(0.2, (t - t_prev) / speed)))
                    t_prev = t
                    fr.pop("type", None)
                    self.send(dict(fr, type="frame", t=round(time.time(), 4), replay=True))
            if not loop:
                break
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Мост камеры AimPosition → Slicer (UDP)")
    ap.add_argument("--dll", default="", help="папка AimToolBox или путь к AimPosition3.1.2.dll")
    ap.add_argument("--iface", default="usb", choices=["usb", "ethernet", "wifi"])
    ap.add_argument("--ip", default="", help="IP камеры для Ethernet (по умолчанию 192.168.31.10)")
    ap.add_argument("--port", type=int, default=18950)
    ap.add_argument("--replay", default="", help="проиграть записанный сеанс .jsonl")
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args(argv)
    b = Bridge(a.port)
    try:
        if a.replay:
            code = b.run_replay(a.replay, speed=a.speed)
        else:
            code = b.run_camera(a.dll, a.iface, a.ip or None)
    except KeyboardInterrupt:
        code = 0
    finally:
        b.stop_record()
        b.send(dict(type="bye"))
    return code


if __name__ == "__main__":
    sys.exit(main())
