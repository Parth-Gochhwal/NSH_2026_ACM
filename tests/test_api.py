"""Quick endpoint verification for Phase 3 API using HTTPX connection pooling."""

import json
import time
import httpx

# Use 127.0.0.1 instead of localhost to bypass potential Windows DNS/IPv6 resolution delays
BASE_URL = "http://127.0.0.1:8000"


def main():
    # Use httpx.Client as a context manager for HTTP Keep-Alive connection pooling
    with httpx.Client(base_url=BASE_URL, timeout=10.0) as client:
        
        # 0. Warm-up request to establish the TCP connection
        try:
            client.get("/sim/status")
        except httpx.RequestError as e:
            print(f"Failed to connect to {BASE_URL}. Is the server running?")
            return

        # 1. /sim/status
        t0 = time.perf_counter()
        resp = client.get("/sim/status")
        dt = (time.perf_counter() - t0) * 1000
        status = resp.json()
        print(f"=== /sim/status === ({dt:.2f}ms)")
        print(f"  Satellites: {status['num_satellites']}, Debris: {status['num_debris']}")
        print(f"  sim_time: {status['sim_time']:.1f}s, ticks: {status['tick_count']}")
        print(f"  running: {status['is_running']}")
        print()

        # 2. /telemetry
        t0 = time.perf_counter()
        resp = client.get("/telemetry")
        dt = (time.perf_counter() - t0) * 1000
        sats = resp.json()
        print(f"=== /telemetry === ({len(sats)} satellites in {dt:.2f}ms)")
        s = sats[0]
        print(f"  First: id={s['sat_id']}, status={s['status']}, fuel={s['fuel_fraction']*100:.1f}%")
        print()

        # 3. /telemetry/SAT-001
        t0 = time.perf_counter()
        resp = client.get("/telemetry/SAT-001")
        dt = (time.perf_counter() - t0) * 1000
        sat = resp.json()
        print(f"=== /telemetry/SAT-001 === ({dt:.2f}ms)")
        print(f"  status={sat['status']}, burns={sat['burns_executed']}")
        print()

        # 4. /debris
        t0 = time.perf_counter()
        resp = client.get("/debris")
        dt = (time.perf_counter() - t0) * 1000
        debris = resp.json()
        print(f"=== /debris === ({len(debris)} objects in {dt:.2f}ms)")
        print()

        # 5. /conjunctions
        t0 = time.perf_counter()
        resp = client.get("/conjunctions")
        dt = (time.perf_counter() - t0) * 1000
        conj = resp.json()
        print(f"=== /conjunctions === ({len(conj)} events in {dt:.2f}ms)")
        print()

        # 6. POST /maneuver (valid RTN burn on SAT-001)
        payload_valid = {
            "sat_id": "SAT-001",
            "delta_v": [0.001, 0.0, 0.0],
            "frame": "RTN",
        }
        t0 = time.perf_counter()
        resp = client.post("/maneuver", json=payload_valid)
        dt = (time.perf_counter() - t0) * 1000
        data = resp.json()
        print(f"=== POST /maneuver (valid) === ({dt:.2f}ms)")
        print(f"  result={data['result']}, detail={data['detail']}")
        print(f"  execute_at={data['execute_at_epoch']}")
        print()

        # 7. POST /maneuver (excessive dv)
        payload_invalid = {
            "sat_id": "SAT-001",
            "delta_v": [0.020, 0.0, 0.0],
            "frame": "ECI",
        }
        t0 = time.perf_counter()
        resp = client.post("/maneuver", json=payload_invalid)
        dt = (time.perf_counter() - t0) * 1000
        print(f"=== POST /maneuver (excess dv) === {resp.status_code} ({dt:.2f}ms)")
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            print(f"  detail: {resp.json().get('detail', '')}")
        print()

        # 8. 404 on invalid sat
        t0 = time.perf_counter()
        resp = client.get("/telemetry/INVALID-999")
        dt = (time.perf_counter() - t0) * 1000
        print(f"=== GET /telemetry/INVALID-999 === {resp.status_code} (expected 404) ({dt:.2f}ms)")
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError:
            pass
        print()

        # 9. Health
        t0 = time.perf_counter()
        resp = client.get("/")
        dt = (time.perf_counter() - t0) * 1000
        h = resp.json()
        print(f"=== Health === {h} ({dt:.2f}ms)")


if __name__ == "__main__":
    main()
