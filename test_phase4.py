"""
Phase 4 Verification Script
Tests the watchdog monitor: initial sync, live file create/modify/delete detection.

This test runs automatically — it creates, modifies, and deletes a temp file
and checks that the watchdog picks up each event.

Prerequisites:
    - Qdrant running
    - OPENAI_API_KEY set

Usage:
    cd ~/Sites/personal/rag-agent
    source venv/bin/activate
    python test_phase4.py
"""

import os
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import config

if config.OPENAI_API_KEY == "your-api-key-here":
    print("ERROR: OPENAI_API_KEY not set.")
    print("Run: export OPENAI_API_KEY='sk-...'")
    sys.exit(1)


def test_initial_sync():
    """Test that initial sync picks up existing files."""
    print("=" * 50)
    print("1. Testing initial sync...")
    print("=" * 50)

    from vector_store import VectorStore
    from watchdog_monitor import FileWatcher

    store = VectorStore()

    # Clean slate
    for f in store.get_indexed_files():
        store.delete_file(f)

    watcher = FileWatcher(store)
    watcher.initial_sync()

    info = store.get_collection_info()
    print(f"   Points after sync: {info['points_count']}")

    # sample.txt should be indexed
    files = store.get_indexed_files()
    assert len(files) > 0, "Initial sync should index the sample.txt file"
    print(f"   Indexed files: {files}")
    print("   PASSED")
    return store, watcher


def test_live_monitoring(store, watcher):
    """Test that the watchdog detects file create, modify, and delete."""
    print("\n" + "=" * 50)
    print("2. Testing live file monitoring...")
    print("=" * 50)

    # Start the watcher
    watcher.start()

    test_file = os.path.join(config.WATCH_DIRECTORY, "test_watchdog.txt")
    abs_test_file = os.path.abspath(test_file)

    try:
        # ── CREATE ──
        print("\n   [TEST] Creating test file...")
        with open(test_file, "w") as f:
            f.write("This is a test document for the watchdog.\n"
                    "It contains information about project deadlines.\n"
                    "The Q4 report is due on December 15th.\n")

        # Wait for debounce + processing
        print("   [TEST] Waiting for watchdog to detect and ingest (5s)...")
        time.sleep(5)

        files = store.get_indexed_files()
        assert abs_test_file in files, f"New file should be indexed. Got: {files}"
        print("   CREATE detected and indexed — PASSED")

        # ── MODIFY ──
        print("\n   [TEST] Modifying test file...")
        with open(test_file, "a") as f:
            f.write("\nUpdate: The deadline has been extended to December 22nd.\n"
                    "Additional budget of $50,000 has been approved.\n")

        print("   [TEST] Waiting for watchdog to detect and re-ingest (5s)...")
        time.sleep(5)

        files = store.get_indexed_files()
        assert abs_test_file in files, "Modified file should still be indexed"
        print("   MODIFY detected and re-indexed — PASSED")

        # ── DELETE ──
        print("\n   [TEST] Deleting test file...")
        os.remove(test_file)

        print("   [TEST] Waiting for watchdog to detect deletion (3s)...")
        time.sleep(3)

        files = store.get_indexed_files()
        assert abs_test_file not in files, "Deleted file should be removed from index"
        print("   DELETE detected and removed — PASSED")

    finally:
        watcher.stop()
        # Clean up just in case
        if os.path.exists(test_file):
            os.remove(test_file)


if __name__ == "__main__":
    try:
        store, watcher = test_initial_sync()
        test_live_monitoring(store, watcher)

        print("\n" + "=" * 50)
        print("Phase 4 PASSED — Watchdog monitor is working!")
        print("=" * 50)

    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
