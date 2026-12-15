"""Alt süreç: test edilen kodu yükler, çağrıları çalıştırıp geçilen satırları bildirir.

stdin/stdout üzerinden satır başına bir JSON mesajı kullanır. Çağrılar sırasında
dosya yazma/silme, alt süreç açma ve ağ bağlantısı engellenir. Bu bir önlemdir,
tam bir güvenlik kum havuzu değildir.
"""
import ast
import io
import json
import os
import sys
import time

FILENAME = "<solution>"
MAX_EVENTS = 30_000
MAX_SECONDS = 0.5
MAX_RESULT = 300
BLOCKED = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate",
           "os.link", "os.symlink", "os.system", "os.exec", "os.fork", "os.forkpty", "os.kill",
           "os.posix_spawn", "os.spawn", "os.startfile", "os.putenv", "os.unsetenv", "shutil.",
           "subprocess.", "socket.connect", "socket.bind", "socket.sendto", "webbrowser.", "winreg.",
           "ctypes.", "signal.", "ftplib.", "smtplib.", "urllib.")
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


class StopCall(BaseException):
    """Adım sınırı aşılan veya engellenen çağrıyı keser."""


STATE = {"active": False, "blocked": False, "events": 0}


def guard(event, args):
    """Çağrı sırasında yan etkili işlemleri engelleyen denetim kancası."""
    if not STATE["active"]:
        return
    writing = event == "open" and (
        set(str(args[1] or "")) & set("wax+") or (args[2] or 0) & WRITE_FLAGS)
    if writing or event.startswith(BLOCKED):
        STATE["blocked"] = True
        raise StopCall(event)


def make_tracer(lines, limit):
    """Yalnızca test edilen dosyanın satırlarını toplayan izleyici."""
    def local(frame, event, _arg):
        if event == "line":
            lines.add(frame.f_lineno)
            STATE["events"] += 1
            if STATE["events"] > limit:
                raise StopCall("limit")
        return local

    def tracer(frame, _event, _arg):
        return local if frame.f_code.co_filename == FILENAME else None
    return tracer


def literal(value):
    """Değer kaynak koda yazılıp birebir geri okunabiliyorsa repr'i, yoksa None."""
    try:
        text = repr(value)
        if len(text) <= MAX_RESULT:
            back = ast.literal_eval(text)
            if type(back) is type(value) and back == value:
                return text
    except Exception:
        return None
    return None


def load(source):
    """Kodu yükler; import sırasında geçilen satırları döndürür."""
    space, lines = {"__name__": "solution"}, set()
    code = compile(source, FILENAME, "exec")
    sys.settrace(make_tracer(lines, float("inf")))
    try:
        exec(code, space)
    except BaseException as exc:
        return space, {"status": "error", "error": type(exc).__name__, "lines": sorted(lines)}
    finally:
        sys.settrace(None)
    return space, {"status": "ok", "lines": sorted(lines)}


def call(space, text):
    """Tek bir çağrıyı çalıştırır; durum, satırlar ve sonucu döndürür."""
    lines, reply = set(), {"status": "ok", "result": None, "error": None}
    STATE.update(active=True, blocked=False, events=0)
    start = time.perf_counter()
    sys.settrace(make_tracer(lines, MAX_EVENTS))
    try:
        value = eval(compile(text, "<call>", "eval"), space)
        sys.settrace(None)
        reply["result"] = literal(value)
    except (StopCall, SystemExit, KeyboardInterrupt, RecursionError, MemoryError):
        reply["status"] = "discard"
    except Exception as exc:
        reply.update(status="raise", error=type(exc).__name__)
    except BaseException:
        reply["status"] = "discard"
    finally:
        sys.settrace(None)
        STATE["active"] = False
    if STATE["blocked"] or STATE["events"] > MAX_EVENTS or time.perf_counter() - start > MAX_SECONDS:
        reply["status"] = "discard"
    reply["lines"] = sorted(lines)
    return reply


def main():
    """Mesaj döngüsü."""
    channel, requests = sys.stdout, sys.stdin
    sys.stdout, sys.stderr, sys.stdin = io.StringIO(), io.StringIO(), io.StringIO()
    sys.addaudithook(guard)
    space = {}
    for line in requests:
        message = json.loads(line)
        if "source" in message:
            space, reply = load(message["source"])
        else:
            reply = call(space, message["call"])
        sys.stdout.seek(0)
        sys.stdout.truncate()
        channel.write(json.dumps(reply) + "\n")
        channel.flush()


if __name__ == "__main__":
    main()
