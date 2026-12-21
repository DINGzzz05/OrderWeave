"""Launch the local OrderWeave demo from the project root."""
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
import webbrowser

import httpx
from dotenv import load_dotenv


def ready(url):
    try:
        return httpx.get(url, timeout=2, trust_env=False).is_success
    except httpx.RequestError:
        return False


def ensure_service(url, command, started):
    if ready(url):
        return
    process = subprocess.Popen([sys.executable, *command])
    started.append(process)
    for _ in range(120):
        if process.poll() is not None:
            break
        if ready(url):
            return
        time.sleep(0.5)
    raise RuntimeError(f"服务启动失败，请检查端口及上方日志：{url}")


def launch(started):
    load_dotenv(".env")
    if not Path("web/dist/index.html").exists():
        print("正在构建控制台…", flush=True)
        if not Path("web/node_modules").exists():
            subprocess.run(["npm.cmd", "ci"], cwd="web", check=True)
        subprocess.run(["npm.cmd", "run", "build"], cwd="web", check=True)

    corpus = os.getenv("RETAIL_MANUAL_CORPUS_PATH", "").strip()
    from core import pg_storage

    if pg_storage.enabled():
        subprocess.run(["docker", "compose", "-f", "compose.yml", "up", "-d", "--wait", "postgres", "redis"],
                       check=True)
    if corpus:
        from mcp_tools.dashscope_embedding import manual_embedding_from_env
        from mcp_tools.manual_retrieval import manual_collection, read_jsonl

        passages = read_jsonl(Path(corpus))
        print("正在检查手册索引…", flush=True)
        if pg_storage.enabled():
            collection = manual_collection(passages, "", 0, build=True,
                                           cloud_embedding=manual_embedding_from_env())
            from mcp_tools.manual_pipeline import parent_store

            parent_store(Path(corpus).parent, passages)
            print(f"pgvector 手册索引已就绪: {collection.count()} 个片段", flush=True)
        else:
            host = os.getenv("CHROMA_HOST", "127.0.0.1")
            port = os.getenv("CHROMA_PORT", "8002")
            heartbeat = f"http://{host}:{port}/api/v2/heartbeat"
            if host in ("127.0.0.1", "localhost"):
                ensure_service(heartbeat, [
                    "-c", "from chromadb.cli.cli import app; app()", "run",
                    "--path", "data/demo-chroma", "--host", host, "--port", port,
                ], started)
            manual_collection(passages, host, int(port), build=True,
                              cloud_embedding=manual_embedding_from_env())

    base = "http://127.0.0.1:" + os.getenv("ORDERWEAVE_WEB_PORT", "8010")
    ensure_service(base + "/api/web/scenarios", ["-m", "api.web_console"], started)
    print(f"演示已就绪 {base}", flush=True)
    webbrowser.open(base)
    if started:
        print("请保留此窗口，按 Ctrl+C 停止本次启动的服务。", flush=True)
        while all(process.poll() is None for process in started):
            time.sleep(1)
        raise RuntimeError("演示服务意外退出，请检查上方日志。")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("mcp_tools.manual_retrieval").setLevel(logging.INFO)
    children = []
    try:
        launch(children)
    except KeyboardInterrupt:
        pass
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
            child.wait()
