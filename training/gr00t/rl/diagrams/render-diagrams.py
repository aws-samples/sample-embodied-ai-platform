"""Render the architecture diagrams with the bundled AWS icon pack."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import threading

ROOT = Path(__file__).resolve().parent


class IconHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--puppeteer-config", type=Path)
    parser.add_argument(
        "--diagram", action="append",
        choices=("part2-03-architecture", "part2-03b-hyperpod"),
        help="Render only the selected diagram; repeat to select more than one.",
    )
    args = parser.parse_args()
    cli = shutil.which("mmdc")
    if not cli:
        raise SystemExit("Install Mermaid CLI and make mmdc available on PATH.")
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(IconHandler, directory=str(ROOT))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def render(job):
        stem, extension = job
        command = [
            cli, "-i", str(ROOT / f"{stem}.mmd"),
            "-o", str(ROOT / f"{stem}.{extension}"),
            "-c", str(ROOT / "aws-diagrams-config.json"),
            "-b", "white", "-w", "1800",
        ]
        if extension == "png":
            command += ["-s", "2"]
        if args.puppeteer_config:
            command += ["-p", str(args.puppeteer_config.resolve())]
        command += [
            "--iconPacksNamesAndUrls",
            f"aws#http://127.0.0.1:{server.server_port}/aws-icons.json",
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        return stem, extension, result

    try:
        jobs = [(stem, extension)
                for stem in (args.diagram or ("part2-03-architecture", "part2-03b-hyperpod"))
                for extension in ("svg", "png")]
        failed = False
        with ThreadPoolExecutor(max_workers=2) as pool:
            for stem, extension, result in pool.map(render, jobs):
                print(f"{stem}.{extension}: exit {result.returncode}")
                if result.returncode:
                    failed = True
                    print(result.stdout)
                    print(result.stderr)
        if failed:
            raise SystemExit("One or more diagram renders failed.")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    main()
