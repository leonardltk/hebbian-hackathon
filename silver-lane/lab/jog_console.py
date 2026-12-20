"""Short commands for Silver Lane. Default is a local, hardware-free demo.

./jog                      offline console
./jog left 3               offline geometry for a single command
./jog --timings            read the local timing log without connecting to the arm
./jog --codex              offline console with local command socket
./jog --codex left 3       send to the running offline console
./jog --live               local, supervised terminal (starts locked)
./jog --live --codex       also accept commands via a private local socket
./jog --live --codex --overhead   add read-only USB camera observations with look
./jog --live left 3        send once to that already running console
"""

import argparse
import asyncio
import fcntl
import json
import os
import stat
import sys
import time
from contextlib import AsyncExitStack, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".rua-tools" / "jog"
HELP = "left 3 | right 3 | up 2 | down 2 | status | stop | ready | quit"
NOTICE = (
    "LIVE · one operator at the cutoff, no other controller. Empty jaws only.\n"
    "Clear the full ±12° base pan and ±6° wrist tilt around the current high view.\n"
    "Type ready here once to confirm for 120s. RUA records control sessions.\n"
    "Stop cancels this console's jog. Torque can remain on. Use the local cutoff for danger."
)


def failure(exc):
    # Never relay transport payloads, header values or credentials to another process.
    if type(exc) in (ValueError, RuntimeError):
        return str(exc)[:140]
    if isinstance(exc, TimeoutError):
        return "Timed out"
    return type(exc).__name__


class Console:
    def __init__(self, backend):
        self.backend = backend
        self.active = None
        self.stopping = False
        self.closed = False
        self.finished = 0.0

    async def halt(self):
        if self.stopping:
            return "STOP already requested"
        self.stopping = True
        try:
            if self.active is not None:
                was_running = self.backend.stage == "running"
                if not self.active.cancelling():
                    self.active.cancel()
                (result,) = await asyncio.gather(self.active, return_exceptions=True)
                if was_running and not isinstance(result, asyncio.CancelledError):
                    return "CHECK ARM · stop not confirmed · use the local controls"
            return "LOCKED · check actual motion and torque locally"
        finally:
            self.backend.disarm()
            self.finished = time.monotonic()
            self.stopping = False

    async def issue(self, line, *, remote=False, issued=None):
        from .jog import Jog

        now = time.monotonic()
        issued = now if issued is None else issued
        line = line.strip().lower()
        if line == "stop":
            return await self.halt()
        if self.closed or self.stopping or self.active is not None:
            return "BLOCKED busy or closed · discarded"
        if issued <= self.finished or not 0 <= now - issued <= 0.5:
            return "BLOCKED expired input · discarded"
        if line == "help":
            return HELP + (" | resume" if hasattr(self.backend, "resume") else "")
        if line == "ready" and remote:
            return "BLOCKED only the person at the console can confirm"
        if line == "look":
            if not hasattr(self.backend, "look"):
                return "UNAVAILABLE · demo has no camera"
            work = self.backend.look()
        elif line == "status":
            work = self.backend.status()
        elif line == "resume":
            if remote or not hasattr(self.backend, "resume"):
                return "BLOCKED resume is read-only at the live terminal only"
            work = self.backend.resume()
        elif line == "ready":
            work = self.backend.confirm()
        else:
            try:
                jog = Jog.parse(line)
            except ValueError as exc:
                return "BLOCKED " + str(exc)
            work = self.backend.move(jog, issued)
        self.active = asyncio.create_task(work)
        try:
            return await self.active
        except asyncio.CancelledError:
            self.backend.disarm()
            return "INTERRUPTED · confirm the arm is stationary locally"
        except Exception as exc:  # noqa: BLE001 - redact SDK exceptions
            if line == "look":
                return f"UNAVAILABLE · {failure(exc)}"
            stage = self.backend.stage
            self.backend.disarm()
            if stage in ("running", "verifying"):
                return f"CHECK ARM · {stage} · {failure(exc)} · no retry"
            return f"BLOCKED {failure(exc)} · no move sent"
        finally:
            self.finished = time.monotonic()
            self.backend.stage = "idle"
            self.active = None

    async def peer(self, reader, writer):
        """Exactly one short local request. Never accept enabling, raw code or a batch."""
        disconnect = None
        try:
            raw = await asyncio.wait_for(reader.readline(), 0.5)
            issued, line = json.loads(raw)
            if not isinstance(line, str) or type(issued) is not float or len(line) > 40:
                raise ValueError
            if line.strip().lower() == "stop":
                result = await self.halt()
            else:
                if reader.at_eof():
                    return
                request = asyncio.create_task(
                    self.issue(line, remote=True, issued=issued)
                )
                disconnect = asyncio.create_task(reader.read(1))
                await asyncio.wait(
                    (request, disconnect), return_when=asyncio.FIRST_COMPLETED
                )
                if not request.done() and not self.stopping:
                    # Closing the client (or sending more data) cancels its own
                    # jog. The shared runner requests a stop if already submitted.
                    request.cancel()
                result = await request
            print("Codex ·", result)
            writer.write((result + "\n").encode())
            await writer.drain()
        except (ValueError, TypeError, OSError, TimeoutError):
            pass
        finally:
            if disconnect is not None:
                disconnect.cancel()
                await asyncio.gather(disconnect, return_exceptions=True)
            writer.close()

    async def terminal(self):
        reader = asyncio.StreamReader(limit=256)
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), sys.stdin
        )
        pending = set()

        async def respond(line, when):
            print(await self.issue(line, issued=when))

        try:
            while True:
                raw = await reader.readline()
                if not raw or raw.strip().lower() == b"quit":
                    return
                if not raw.strip():
                    continue
                # Keep reading while a job runs, so stop can preempt it and
                # any extra movement input is refused instead of saved.
                task = asyncio.create_task(
                    respond(raw.decode(errors="replace"), time.monotonic())
                )
                pending.add(task)
                task.add_done_callback(pending.discard)
                await asyncio.sleep(0)
        finally:
            self.closed = True
            transport.close()
            await self.halt()
            await asyncio.gather(*pending, return_exceptions=True)


def socket_path(live):
    return LOCAL / ("live.sock" if live else "demo.sock")


def private_folder():
    LOCAL.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = LOCAL.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise RuntimeError("Use a private, owned jog directory")


@contextmanager
def owner(live):
    private_folder()
    path = socket_path(live)
    with path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another console is already running") from None
        yield path


async def send(path, line):
    issued = time.monotonic()
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(path), 0.5)
    except PermissionError:
        return "BLOCKED no permission to open local socket · no command sent"
    except (OSError, TimeoutError):
        return "BLOCKED no shared console · no command sent"
    try:
        writer.write((json.dumps([issued, line]) + "\n").encode())
        await writer.drain()
        data = await asyncio.wait_for(reader.readline(), 22)
        if data:
            return data.decode().strip()
    except (OSError, TimeoutError):
        pass
    finally:
        writer.close()
    return "CHECK ARM · result unknown, do not resend"


async def run(args):
    line = " ".join(args.command)
    if line and (args.live or args.codex):
        private_folder()
        return await send(socket_path(args.live), line)

    from .jog import Demo, Live

    async with AsyncExitStack() as stack:
        if args.live or args.codex:
            path = stack.enter_context(owner(args.live))
        if args.live:
            from silver_lane import API, ROBOT, read_token

            from .motion_timing import LOG
            from .resume import CHECKPOINT
            from .telemetry import BenchClient
            from .video import WarmWrist

            print(NOTICE)
            client = await stack.enter_async_context(
                BenchClient(API, robot=ROBOT, bearer_token=read_token())
            )
            video = await stack.enter_async_context(WarmWrist(client))
            overhead = None
            if args.overhead:
                from .overhead import Overhead

                print("USB overhead camera · look reports pixels only. No microphone.")
                overhead = await stack.enter_async_context(Overhead())
            backend = Live(
                client, video, overhead=overhead, timing_path=LOG, checkpoint=CHECKPOINT
            )
            if backend.warning():
                print(backend.warning())
        else:
            backend = Demo()
        console = Console(backend)
        if line:
            return await console.issue(line)
        if args.codex:
            server = await asyncio.start_unix_server(console.peer, path, limit=256)
            await stack.enter_async_context(server)
            print(
                "Local command socket open to this Mac account. Only this terminal can confirm."
            )
        print(
            HELP
            + (" | resume" if args.live else "")
            + (" | look" if args.overhead else "")
        )
        print(await console.issue("status"))
        await console.terminal()
        return "Closed · verify motor state locally" if args.live else "Demo closed"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--live", action="store_true", help="Use the actual arm. Never enables motors."
    )
    parser.add_argument(
        "--timings", action="store_true", help="Summarize recorded timings offline"
    )
    parser.add_argument(
        "--codex",
        action="store_true",
        help="Allow local commands from this Mac account",
    )
    parser.add_argument("command", nargs="*")
    parser.add_argument(
        "--overhead",
        action="store_true",
        help="Add the local USB camera to a live console",
    )
    args = parser.parse_args()
    if args.timings:
        if args.live or args.codex or args.overhead or args.command:
            parser.error("Use --timings by itself")
        from .jog_report import report
        from .motion_timing import LOG

        print(report(LOG))
        return
    if args.overhead and (not args.live or args.command):
        parser.error("--overhead is only for starting a supervised live console")
    if args.live and not args.command and not sys.stdin.isatty():
        parser.error("Live control requires a supervised foreground terminal")
    os.umask(0o077)
    try:
        result = asyncio.run(run(args))
    except KeyboardInterrupt:
        result = "INTERRUPTED · verify actual pose and torque locally"
    except Exception as exc:  # noqa: BLE001
        result = "BLOCKED " + failure(exc)
    print(result)
    if result.startswith(("BLOCKED", "CHECK ARM", "INTERRUPTED", "UNAVAILABLE")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
