"""
Phase 1 Verification Script
Run this to confirm project structure and dependencies are set up correctly.

Usage:
    python test_phase1.py
"""

import importlib
import os
import sys


def check_structure():
    """Verify all project files exist."""
    print("=" * 50)
    print("📁 Checking project structure...")
    print("=" * 50)

    expected_files = [
        "config.py",
        "ingestion.py",
        "vector_store.py",
        "watchdog_monitor.py",
        "rag_chain.py",
        "app.py",
        "requirements.txt",
        "templates/chat.html",
    ]

    all_ok = True
    for f in expected_files:
        exists = os.path.exists(f)
        status = "OK" if exists else "MISSING"
        print(f"  {status:>7}  {f}")
        if not exists:
            all_ok = False

    # Check company_files directory
    exists = os.path.isdir("company_files")
    status = "OK" if exists else "MISSING"
    print(f"  {status:>7}  company_files/")
    if not exists:
        all_ok = False

    return all_ok


def check_dependencies():
    """Verify all required packages are importable."""
    print("\n" + "=" * 50)
    print("📦 Checking dependencies...")
    print("=" * 50)

    packages = {
        "watchdog": "watchdog",
        "openai": "openai",
        "tiktoken": "tiktoken",
        "qdrant_client": "qdrant-client",
        "PyPDF2": "PyPDF2",
        "docx": "python-docx",
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "jinja2": "jinja2",
    }

    all_ok = True
    for module_name, pip_name in packages.items():
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "installed")
            print(f"       OK  {pip_name} ({version})")
        except ImportError:
            print(f"  MISSING  {pip_name}  →  pip install {pip_name}")
            all_ok = False

    return all_ok


def check_config():
    """Verify config.py loads and has required values."""
    print("\n" + "=" * 50)
    print("⚙️  Checking config...")
    print("=" * 50)

    try:
        import config

        required = [
            "OPENAI_API_KEY", "EMBEDDING_MODEL", "EMBEDDING_DIMENSION",
            "CHAT_MODEL", "QDRANT_HOST", "QDRANT_PORT", "COLLECTION_NAME",
            "WATCH_DIRECTORY", "SUPPORTED_EXTENSIONS", "CHUNK_SIZE",
            "CHUNK_OVERLAP", "TOP_K",
        ]

        all_ok = True
        for attr in required:
            if hasattr(config, attr):
                value = getattr(config, attr)
                # Mask API key
                display = "***" if "KEY" in attr else repr(value)
                print(f"       OK  {attr} = {display}")
            else:
                print(f"  MISSING  {attr}")
                all_ok = False

        # Warn if API key is default
        if config.OPENAI_API_KEY == "your-api-key-here":
            print("\n  ⚠️  OPENAI_API_KEY is still the default placeholder.")
            print("     Set it via: export OPENAI_API_KEY='sk-...'")

        return all_ok

    except Exception as e:
        print(f"  ERROR loading config: {e}")
        return False


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    s = check_structure()
    d = check_dependencies()
    c = check_config()

    print("\n" + "=" * 50)
    if s and d and c:
        print("✅ Phase 1 PASSED — Ready to build Phase 2!")
    else:
        print("❌ Phase 1 has issues — fix the items above.")
    print("=" * 50)
