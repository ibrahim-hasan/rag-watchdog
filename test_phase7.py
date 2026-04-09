"""
Phase 7 Verification Script
Tests the full integrated system: startup, sync, watchdog + chat, live update.

This test starts the full app, verifies initial sync, asks a question,
then creates a new file and verifies the chatbot picks up the new knowledge.

Prerequisites:
    - Qdrant running
    - OPENAI_API_KEY set

Usage:
    cd ~/Sites/personal/rag-agent
    source venv/bin/activate
    python test_phase7.py
"""

import os
import sys
import time
import threading

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import config

if config.OPENAI_API_KEY == "your-api-key-here":
    print("ERROR: OPENAI_API_KEY not set.")
    sys.exit(1)


def test_full_integration():
    import uvicorn
    import requests

    # ── Start the full app ──
    print("=" * 50)
    print("1. Starting integrated app...")
    print("=" * 50)

    server = uvicorn.Server(uvicorn.Config(
        "app:app", host="127.0.0.1", port=8765, log_level="warning"
    ))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    time.sleep(3)

    base = "http://127.0.0.1:8765"

    try:
        # ── Check status after startup sync ──
        print("\n" + "=" * 50)
        print("2. Checking status after initial sync...")
        print("=" * 50)
        r = requests.get(f"{base}/status")
        data = r.json()
        print(f"   Status: {data['status']}")
        print(f"   Points: {data['collection']['points_count']}")
        print(f"   Files: {len(data['indexed_files'])}")
        assert data["collection"]["points_count"] > 0, "Should have indexed files"
        print("   PASSED")

        # ── Ask a question about existing docs ──
        print("\n" + "=" * 50)
        print("3. Asking about existing documents...")
        print("=" * 50)
        r = requests.post(f"{base}/chat", json={
            "message": "What are the core business hours?"
        })
        data = r.json()
        print(f"   Q: What are the core business hours?")
        print(f"   A: {data['answer']}")
        assert "answer" in data
        print("   PASSED")

        # ── Add a NEW file and test live knowledge update ──
        print("\n" + "=" * 50)
        print("4. Testing live knowledge update...")
        print("=" * 50)

        new_file = "company_files/leave_policy.txt"
        print(f"   Creating new file: {new_file}")

        with open(new_file, "w") as f:
            f.write(
                "Leave Policy\n\n"
                "Annual Leave: All employees receive 25 days of paid annual leave per year.\n"
                "Sick Leave: Up to 10 days of paid sick leave per year.\n"
                "Parental Leave: 16 weeks paid parental leave for primary caregivers, "
                "4 weeks for secondary caregivers.\n"
                "Bereavement Leave: 5 days for immediate family members.\n"
                "Public Holidays: Employees observe all national public holidays.\n"
            )

        # Wait for watchdog to detect + debounce + ingest
        print("   Waiting for watchdog to ingest (8s)...")
        time.sleep(8)

        # Ask about the NEW document
        print("   Asking about the new document...")
        r = requests.post(f"{base}/chat", json={
            "message": "How many days of parental leave do primary caregivers get?"
        })
        data = r.json()
        print(f"   Q: How many days of parental leave do primary caregivers get?")
        print(f"   A: {data['answer']}")
        assert "16" in data["answer"], "Should mention 16 weeks from the new document"
        print("   Live update detected — PASSED")

        # ── Verify the new file shows in status ──
        print("\n" + "=" * 50)
        print("5. Verifying updated index...")
        print("=" * 50)
        r = requests.get(f"{base}/status")
        data = r.json()
        print(f"   Points: {data['collection']['points_count']}")
        print(f"   Files: {len(data['indexed_files'])}")
        assert data["collection"]["points_count"] >= 2, "Should have points from both files"
        print("   PASSED")

        # ── Clean up the test file ──
        print("\n   Cleaning up test file...")
        os.remove(new_file)
        time.sleep(4)  # Let watchdog handle the deletion

    finally:
        server.should_exit = True
        thread.join(timeout=3)
        # Clean up just in case
        if os.path.exists("company_files/leave_policy.txt"):
            os.remove("company_files/leave_policy.txt")


if __name__ == "__main__":
    try:
        test_full_integration()

        print("\n" + "=" * 50)
        print("Phase 7 PASSED — Full integration working!")
        print("=" * 50)
        print("\nTo run the full app:")
        print("  python main.py")
        print("  Then open http://localhost:8000")
        print("  Drop files into ./company_files/ and ask questions!")

    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
