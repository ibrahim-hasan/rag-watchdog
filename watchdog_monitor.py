"""
Phase 4: Watchdog File Monitor
Watches a directory for file changes and automatically re-indexes into Qdrant.
"""

import os
import time
import threading
from pathlib import Path

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

import config
from ingestion import ingest_file
from vector_store import VectorStore


class IngestionHandler(FileSystemEventHandler):
    """
    Handles file system events by triggering the ingestion pipeline.
    Includes a debounce mechanism to avoid re-indexing on rapid saves.
    """

    def __init__(self, store: VectorStore, debounce_seconds: float = 2.0):
        super().__init__()
        self.store = store
        self.debounce_seconds = debounce_seconds
        # Tracks pending debounce timers per file path
        self._timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()

    def _is_supported(self, path: str) -> bool:
        """Check if the file extension is one we should index."""
        ext = Path(path).suffix.lower()
        return ext in config.SUPPORTED_EXTENSIONS

    def _debounced_ingest(self, file_path: str):
        """Schedule an ingestion after the debounce period."""
        with self._lock:
            # Cancel any existing timer for this file
            if file_path in self._timers:
                self._timers[file_path].cancel()

            timer = threading.Timer(
                self.debounce_seconds,
                self._run_ingest,
                args=[file_path],
            )
            self._timers[file_path] = timer
            timer.start()

    def _run_ingest(self, file_path: str):
        """Run the ingestion pipeline for a single file."""
        with self._lock:
            self._timers.pop(file_path, None)

        abs_path = os.path.abspath(file_path)

        try:
            if not os.path.exists(file_path):
                print(f"\n[WATCHDOG] File no longer exists, skipping: {file_path}")
                return

            print(f"\n[WATCHDOG] Ingesting: {file_path}")
            result = ingest_file(file_path)

            if result:
                self.store.upsert_file(result)
                print(f"[WATCHDOG] Indexed: {file_path}")
            else:
                print(f"[WATCHDOG] No content to index: {file_path}")

        except Exception as e:
            print(f"[WATCHDOG] Error ingesting {file_path}: {e}")

    def _run_delete(self, file_path: str):
        """Remove a file's chunks from the vector store."""
        abs_path = os.path.abspath(file_path)

        try:
            print(f"\n[WATCHDOG] Deleting from index: {file_path}")
            self.store.delete_file(abs_path)
            print(f"[WATCHDOG] Removed: {file_path}")
        except Exception as e:
            print(f"[WATCHDOG] Error deleting {file_path}: {e}")

    # ─── Event Handlers ──────────────────────────────────

    def on_created(self, event):
        if event.is_directory:
            return
        if self._is_supported(event.src_path):
            print(f"\n[WATCHDOG] File created: {event.src_path}")
            self._debounced_ingest(event.src_path)

    def on_modified(self, event):
        if event.is_directory:
            return
        if self._is_supported(event.src_path):
            print(f"\n[WATCHDOG] File modified: {event.src_path}")
            self._debounced_ingest(event.src_path)

    def on_deleted(self, event):
        if event.is_directory:
            return
        if self._is_supported(event.src_path):
            print(f"\n[WATCHDOG] File deleted: {event.src_path}")
            self._run_delete(event.src_path)

    def on_moved(self, event):
        if event.is_directory:
            return

        # Delete the old path
        if self._is_supported(event.src_path):
            print(f"\n[WATCHDOG] File moved from: {event.src_path}")
            self._run_delete(event.src_path)

        # Ingest the new path
        if self._is_supported(event.dest_path):
            print(f"[WATCHDOG] File moved to: {event.dest_path}")
            self._debounced_ingest(event.dest_path)


class FileWatcher:
    """
    Manages the watchdog observer and provides initial sync on startup.
    """

    def __init__(self, store: VectorStore, watch_dir: str = None):
        self.store = store
        self.watch_dir = os.path.abspath(watch_dir or config.WATCH_DIRECTORY)
        self.handler = IngestionHandler(store)
        self.observer = Observer()

    def initial_sync(self):
        """
        Sync on startup: index any new/modified files, remove stale entries.
        Compares files on disk vs. what's in Qdrant.
        """
        print(f"\n[SYNC] Starting initial sync of: {self.watch_dir}")

        # Get files currently on disk
        disk_files = set()
        for root, _, files in os.walk(self.watch_dir):
            for f in files:
                full_path = os.path.abspath(os.path.join(root, f))
                ext = Path(full_path).suffix.lower()
                if ext in config.SUPPORTED_EXTENSIONS:
                    disk_files.add(full_path)

        # Get files currently in Qdrant
        indexed_files = self.store.get_indexed_files()

        # Index new or updated files
        new_files = disk_files - indexed_files
        if new_files:
            print(f"[SYNC] Found {len(new_files)} files to index")
            for file_path in sorted(new_files):
                try:
                    result = ingest_file(file_path)
                    if result:
                        self.store.upsert_file(result)
                except Exception as e:
                    print(f"[SYNC] Error indexing {file_path}: {e}")
        else:
            print("[SYNC] All files already indexed")

        # Remove stale entries (files deleted while watchdog was off)
        stale_files = indexed_files - disk_files
        if stale_files:
            print(f"[SYNC] Removing {len(stale_files)} stale entries")
            for file_path in stale_files:
                self.store.delete_file(file_path)
                print(f"[SYNC] Removed: {file_path}")

        info = self.store.get_collection_info()
        print(f"[SYNC] Done. Collection has {info['points_count']} points.\n")

    def start(self):
        """Start watching the directory for changes."""
        self.observer.schedule(self.handler, self.watch_dir, recursive=True)
        self.observer.start()
        print(f"[WATCHDOG] Watching: {self.watch_dir}")
        print("[WATCHDOG] Press Ctrl+C to stop.\n")

    def stop(self):
        """Stop the observer."""
        self.observer.stop()
        self.observer.join()
        print("\n[WATCHDOG] Stopped.")


# ─── Standalone runner ────────────────────────────────────

if __name__ == "__main__":
    print("Starting watchdog monitor...\n")

    store = VectorStore()
    watcher = FileWatcher(store)

    # Sync existing files first
    watcher.initial_sync()

    # Start watching for changes
    watcher.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        watcher.stop()
