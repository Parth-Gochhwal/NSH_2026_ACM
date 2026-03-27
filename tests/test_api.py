"""Quick endpoint verification for Phase 3/5 API using HTTPX connection pooling."""

import json
import time
import httpx

# Use 127.0.0.1 to avoid Windows DNS resolution delays
BASE_URL = "http://127.0.0.1:8000"


def main():
    with httpx.Client(base_url=BASE_URL, timeout=60.0) as client:
        # 0. Warm-up
        try:
            client.get("/")
        except httpx.RequestError:
            print(f"Failed to connect to {BASE_URL}. Is the server running?")
            return

        # 1. Health
        t0 = time.perf_counter()
        resp = client.get("/")
        dt = (time.perf_counter() - t0) * 1000
        print(f"=== Health === {resp.json()} ({dt:.2f}ms)\n")

        # 2. Simulate Step (POST /api/simulate/step)
        payload = {"step_seconds": 60.0}
        t0 = time.perf_counter()
        resp = client.post("/api/simulate/step", json=payload)
        dt = (time.perf_counter() - t0) * 1000
        print(f"=== POST /api/simulate/step === {resp.status_code} ({dt:.2f}ms)")
        if resp.status_code == 200:
            data = resp.json()
            print(f"  collisions_detected: {data.get('collisions_detected')}")
            print(f"  maneuvers_executed: {data.get('maneuvers_executed')}")
            print(f"  new_timestamp: {data.get('new_timestamp')}")
        else:
            print(f"  Error: {resp.text}")
        print()

        # 3. Visualization Snapshot (GET /api/visualization/snapshot)
        t0 = time.perf_counter()
        resp = client.get("/api/visualization/snapshot")
        dt = (time.perf_counter() - t0) * 1000
        print(
            f"=== GET /api/visualization/snapshot === {resp.status_code} ({dt:.2f}ms)"
        )
        if resp.status_code == 200:
            data = resp.json()
            num_sats = len(data.get("satellites", []))
            num_debris = len(data.get("debris_cloud", []))
            print(f"  Satellites: {num_sats}, Debris: {num_debris}")
            print(f"  Timestamp: {data.get('timestamp')}")
        else:
            print(f"  Error: {resp.text}")
        print()


if __name__ == "__main__":
    main()
