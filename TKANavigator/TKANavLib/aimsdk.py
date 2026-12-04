# -*- coding: utf-8 -*-
"""
Обёртка ctypes над AimPosition3.1.2.dll (AIMOOE, SDK 3.1.2) — только функции с простыми C-структурами.
Без numpy и без Slicer: модуль запускается в отдельном процессе-мосте (bridge.py).

Используем «режим 2» из руководства API: данные берутся напрямую с прибора
(Aim_GetMarkerAndStatusFromHardware), Aim_SetAcquireData остаётся DT_NONE.
Инструменты распознаются на стороне Slicer (tracking.py), поэтому функции поиска
инструментов SDK (в них std::vector/std::map) не нужны.
"""
import ctypes as C
import os
import sys

PtMaxNUM = 200

# E_Interface
I_USB, I_ETHERNET, I_WIFI = 0, 1, 2
IFACE = {"usb": I_USB, "ethernet": I_ETHERNET, "wifi": I_WIFI}

# E_ReturnValue
RET = {-1: "AIMOOE_ERROR", 0: "AIMOOE_OK", 1: "AIMOOE_CONNECT_ERROR", 2: "AIMOOE_NOT_CONNECT",
       3: "AIMOOE_READ_FAULT", 4: "AIMOOE_WRITE_FAULT", 5: "AIMOOE_NOT_REFLASH",
       6: "AIMOOE_INITIAL_FAIL", 7: "AIMOOE_HANDLE_IS_NULL"}
OK, NOT_REFLASH = 0, 5

# E_SystemCommand (порядок из AimPositionDef.h)
_CMDS = ["COLLISION_DISABLE", "COLLISION_ENABLE", "COLLISION_INFO_CLEAR", "COLLISION_CONTROL",
         "IRLED_ON", "IRLED_OFF", "IRLED_MODE_ON", "IRLED_MODE_OFF", "LASER_ON", "LASER_OFF",
         "LASER_MODE_ON", "LASER_MODE_OFF", "LCD_PAGE_SUBPIXEL", "LCD_PAGE_COLOR", "LCD_ON", "LCD_OFF",
         "LCD_MODE_ON", "LCD_MODE_OFF", "AF_CONTINUOUSLY_ON", "AF_CONTINUOUSLY_OFF", "AF_SINGLE",
         "AF_FIX_INFINITY", "AF_EXP_AUTO_ON", "AF_EXP_AUTO_OFF", "AF_RESTART", "DUALCAM_AUTO_EXP_ON",
         "DUALCAM_AUTO_EXP_OFF", "DUALCAM_POWER_ON", "DUALCAM_POWER_OFF", "DUALCAM_SYNC_TRIG",
         "LOGO_MODE_ON", "LOGO_MODE_OFF", "FPGA_STATUS", "NONE"]
SC = {name: i for i, name in enumerate(_CMDS)}

DEV_TYPES = {0: "AP Basic", 1: "AP Standard", 2: "AP Industry", 3: "AP Lite", 4: "AP Ultimate",
             5: "OP-M31", 6: "OP-M321", 7: "OP-M322", 8: "OP-M62", 9: "OP-M631", 10: "OP-M632",
             11: "OP-I61", 12: "OP-I621", 13: "OP-I622", 14: "OP-I81", 15: "OP-I821", 16: "OP-I822",
             17: "OP-I520", 18: "OP-I520A", 19: "OP-M631H", 20: "OP-M33", 100: "—"}


class T_Img_Info(C.Structure):
    _fields_ = [("width", C.c_uint), ("height", C.c_uint), ("channel", C.c_ubyte)]


class T_AIMPOS_DATAPARA(C.Structure):
    _fields_ = [("devtype", C.c_int), ("dualimg", T_Img_Info), ("colorimg", T_Img_Info),
                ("hardwareinfo", C.c_char * 30)]


class T_ManufactureInfo(C.Structure):
    _fields_ = [("Year", C.c_ushort), ("Month", C.c_ubyte), ("Day", C.c_ubyte),
                ("Version", C.c_char * 30), ("VersionLength", C.c_ubyte)]


class T_AimPosStatusInfo(C.Structure):
    _fields_ = [("Tcpu", C.c_float), ("Tpcb", C.c_float), ("TLeftCam", C.c_float), ("TRightCam", C.c_float),
                ("TLeftCamPcb", C.c_float), ("TRightCamPcb", C.c_float),
                ("TLeftCamSensor", C.c_float), ("TRightCamSensor", C.c_float),
                ("LeftCamFps", C.c_ushort), ("RightCamFps", C.c_ushort),
                ("ColorCamFps", C.c_ubyte), ("LCDFps", C.c_ubyte),
                ("ExposureTimeLeftCam", C.c_ushort), ("ExposureTimeRightCam", C.c_ushort),
                ("CollisionStatus", C.c_int), ("HardwareStatus", C.c_int)]


class T_MarkerInfo(C.Structure):
    _fields_ = [("ID", C.c_uint), ("MarkerNumber", C.c_int),
                ("MarkerCoordinate", C.c_double * (PtMaxNUM * 3)),
                ("PhantomMarkerWarning", C.c_int * PtMaxNUM), ("PhantomMarkerGroupNumber", C.c_int),
                ("MarkerBGLightStatus", C.c_int), ("MarkWarn", C.c_int * PtMaxNUM),
                ("bLeftOutWarnning", C.c_int), ("bRightOutWarning", C.c_int)]


# Ожидаемые размеры под MSVC x64 (проверяются в тесте)
EXPECTED_SIZES = {"T_Img_Info": 12, "T_AIMPOS_DATAPARA": 60, "T_ManufactureInfo": 36,
                  "T_AimPosStatusInfo": 52, "T_MarkerInfo": 8 + 4800 + 800 + 4 + 4 + 800 + 4 + 4}


def default_dll_dirs():
    """Где обычно лежит DLL. Нужны рядом libusb0.dll и wpcap.dll — они есть в папке AimToolBox."""
    home = os.path.expanduser("~")
    base = os.path.join(home, "OneDrive", "Рабочий стол", "Проект", "OTS programs")
    return [os.path.join(base, "AimPositionDevPackageV3_2026-4-20", "Aimtoolbox_release-v3.1.2e"),
            os.path.join(base, "SDK_EN_2026", "SDK_EN_2026", "Aimtoolbox_release-v3.1.2e")]


DEPS = ("libusb0.dll", "wpcap.dll", "Packet.dll")


def dep_dirs(dll_dir):
    """Папки, где искать зависимости DLL (libusb0, wpcap/Packet — из SDK или Npcap)."""
    home = os.path.expanduser("~")
    base = os.path.join(home, "OneDrive", "Рабочий стол", "Проект", "OTS programs")
    win = os.environ.get("SystemRoot", r"C:\Windows")
    cands = [dll_dir] + default_dll_dirs() + [
        os.path.join(base, "SDK_EN_2026", "SDK_EN_2026", "AimPosDll", "Auto_IP"),
        os.path.join(base, "SDK_EN_2026", "SDK_EN_2026", "AimPosDll", "AimPosDll_3.1.2", "Auto_IP"),
        os.path.join(base, "AimPositionDevPackageV3_2026-4-20", "AimPosDll_3.1.2", "Auto_IP"),
        os.path.join(win, "System32", "Npcap")]
    out = []
    for d in cands:
        if d and os.path.isdir(d) and d not in out:
            out.append(d)
    return out


def missing_deps(dirs):
    return [n for n in DEPS if not any(os.path.isfile(os.path.join(d, n)) for d in dirs)]


def find_dll(folder):
    if folder and os.path.isfile(folder):
        return folder
    for d in ([folder] if folder else []) + default_dll_dirs():
        if d and os.path.isdir(d):
            for name in sorted(os.listdir(d)):
                if name.lower().startswith("aimposition") and name.lower().endswith(".dll") \
                        and not name.lower().endswith("d.dll"):
                    return os.path.join(d, name)
    return None


class AimError(RuntimeError):
    pass


class AimCamera:
    """Камера AimPosition через DLL. Все вызовы — из одного потока."""

    def __init__(self, dll_path):
        if sys.platform != "win32":
            raise AimError("DLL AimPosition работает только под Windows")
        if not dll_path or not os.path.isfile(dll_path):
            raise AimError(f"Не найдена DLL AimPosition: {dll_path}")
        d = os.path.dirname(os.path.abspath(dll_path))
        dirs = dep_dirs(d)
        self._dll_dirs = [os.add_dll_directory(x) for x in dirs] if hasattr(os, "add_dll_directory") else []
        os.environ["PATH"] = os.pathsep.join(dirs) + os.pathsep + os.environ.get("PATH", "")
        self.dep_dirs = dirs
        miss = missing_deps(dirs)
        try:
            self.lib = C.CDLL(dll_path)
        except OSError as e:
            hint = (" Не найдены: " + ", ".join(miss) + " — положите их рядом с DLL (есть в SDK_EN_2026\\AimPosDll\\Auto_IP "
                    "и в SDK_EN_2026\\Aimtoolbox_release-v3.1.2e) или установите Npcap.") if miss else \
                " Возможно, не установлен Microsoft Visual C++ 2015–2022 x64."
            raise AimError(f"{e}.{hint}")
        self.dll_path = dll_path
        L = self.lib
        H = C.c_void_p
        L.Aim_API_Initial.argtypes = [C.POINTER(H)]
        L.Aim_API_Close.argtypes = [C.POINTER(H)]
        L.Aim_ConnectDevice.argtypes = [H, C.c_int, C.POINTER(T_AIMPOS_DATAPARA)]
        L.Aim_API_GetLibVersion.argtypes = []
        L.Aim_API_GetLibVersion.restype = C.c_char_p
        L.Aim_GetMarkerAndStatusFromHardware.argtypes = [H, C.c_int, C.POINTER(T_MarkerInfo),
                                                         C.POINTER(T_AimPosStatusInfo)]
        L.Aim_SetAcquireData.argtypes = [H, C.c_int, C.c_int]
        L.Aim_SetSystemCommand.argtypes = [H, C.c_int, C.c_int]
        L.Aim_GetManufactureInfo.argtypes = [H, C.c_int, C.POINTER(T_ManufactureInfo)]
        L.Aim_SetDualExpTimeByDistance.argtypes = [H, C.c_int, C.c_int]
        L.Aim_SetEthernetConnectIP.argtypes = [H, C.c_ubyte, C.c_ubyte, C.c_ubyte, C.c_ubyte]
        for f in ("Aim_API_Initial", "Aim_API_Close", "Aim_ConnectDevice", "Aim_GetMarkerAndStatusFromHardware",
                  "Aim_SetAcquireData", "Aim_SetSystemCommand", "Aim_GetManufactureInfo",
                  "Aim_SetDualExpTimeByDistance", "Aim_SetEthernetConnectIP"):
            getattr(L, f).restype = C.c_int
        self.h = H()
        self.iface = I_USB
        self.connected = False
        self.para = T_AIMPOS_DATAPARA()
        self.marker = T_MarkerInfo()
        self.status = T_AimPosStatusInfo()
        r = L.Aim_API_Initial(C.byref(self.h))
        if r != OK:
            raise AimError("Aim_API_Initial: " + RET.get(r, str(r)))

    def version(self):
        try:
            v = self.lib.Aim_API_GetLibVersion()
            return v.decode("ascii", "replace") if v else ""
        except Exception:
            return ""

    def connect(self, iface="usb", ip=None):
        self.iface = IFACE.get(str(iface).lower(), I_USB)
        if self.iface == I_ETHERNET and ip:
            a = [int(x) for x in ip.split(".")]
            self.lib.Aim_SetEthernetConnectIP(self.h, *a)
        r = self.lib.Aim_ConnectDevice(self.h, self.iface, C.byref(self.para))
        if r != OK:
            raise AimError("Камера не подключилась (" + RET.get(r, str(r)) + "). Проверьте кабель, питание "
                           "и драйвер AimooeUSB; закройте AimToolBox, если он открыт.")
        self.connected = True
        self.lib.Aim_SetAcquireData(self.h, self.iface, 0)   # DT_NONE — читаем напрямую с прибора
        return self.device_info()

    def device_info(self):
        info = dict(model=DEV_TYPES.get(self.para.devtype, str(self.para.devtype)),
                    hardware=bytes(self.para.hardwareinfo).split(b"\0")[0].decode("ascii", "replace"),
                    api=self.version(), iface=self.iface)
        m = T_ManufactureInfo()
        if self.lib.Aim_GetManufactureInfo(self.h, self.iface, C.byref(m)) == OK:
            info["firmware"] = bytes(m.Version)[:m.VersionLength or 30].split(b"\0")[0].decode("ascii", "replace")
            info["made"] = f"{m.Year}-{m.Month:02d}-{m.Day:02d}"
        return info

    def read(self):
        """Один кадр: (код, кадр-словарь или None). Блокирует до прихода кадра (~1/60 с)."""
        r = self.lib.Aim_GetMarkerAndStatusFromHardware(self.h, self.iface, C.byref(self.marker),
                                                         C.byref(self.status))
        if r != OK:
            return r, None
        mk, st = self.marker, self.status
        n = max(0, min(int(mk.MarkerNumber), PtMaxNUM))
        xyz = [round(float(v), 3) for v in mk.MarkerCoordinate[:n * 3]]
        frame = dict(id=int(mk.ID), n=n, m=xyz,
                     ph=[int(v) for v in mk.PhantomMarkerWarning[:n]],
                     warn=[int(v) for v in mk.MarkWarn[:n]],
                     bg=int(mk.MarkerBGLightStatus),
                     edge=max(int(mk.bLeftOutWarnning), int(mk.bRightOutWarning)),
                     st=dict(fps=int(st.LeftCamFps), fpsR=int(st.RightCamFps), expL=int(st.ExposureTimeLeftCam),
                             expR=int(st.ExposureTimeRightCam), tcpu=round(float(st.Tcpu), 1),
                             tpcb=round(float(st.Tpcb), 1), coll=int(st.CollisionStatus),
                             hw=int(st.HardwareStatus)))
        return OK, frame

    def command(self, name):
        if name not in SC:
            raise AimError("Неизвестная команда " + name)
        return self.lib.Aim_SetSystemCommand(self.h, self.iface, SC[name])

    def exposure_by_distance(self, mm):
        return self.lib.Aim_SetDualExpTimeByDistance(self.h, self.iface, int(mm))

    def close(self):
        try:
            if self.h:
                self.lib.Aim_API_Close(C.byref(self.h))
        finally:
            self.connected = False
