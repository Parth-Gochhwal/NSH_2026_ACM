import httpx
import json

BASE_URL = "http://127.0.0.1:8000"

def test_endpoints():
    with httpx.Client(base_url=BASE_URL) as client:
        print("1. Testing POST /api/telemetry")
        payload1 = {
            "timestamp": "2026-03-12T08:00:00.000Z",
            "objects": [
                {
                    "id": "DEB-99421",
                    "type": "DEBRIS",
                    "r": {"x": 4500.2, "y": -2100.5, "z": 4800.1},
                    "v": {"x": -1.25, "y": 6.84, "z": 3.12}
                }
            ]
        }
        res1 = client.post("/api/telemetry", json=payload1)
        print("Response:", res1.status_code, res1.json())
        print()

        print("2. Testing POST /api/maneuver/schedule")
        payload2 = {
            "satelliteId": "SAT-001",
            "maneuver_sequence": [
                {
                    "burn_id": "EVASION_BURN_1",
                    "burnTime": "2026-03-12T14:15:30.000Z",
                    "deltaV_vector": {"x": 0.002, "y": 0.015, "z": -0.001}
                }
            ]
        }
        res2 = client.post("/api/maneuver/schedule", json=payload2)
        print("Response:", res2.status_code, res2.json())
        print()

        print("3. Testing POST /api/simulate/step")
        payload3 = {"step_seconds": 3600}
        res3 = client.post("/api/simulate/step", json=payload3)
        print("Response:", res3.status_code, res3.json())
        print()

        print("4. Testing GET /api/visualization/snapshot")
        res4 = client.get("/api/visualization/snapshot")
        print("Response:", res4.status_code)
        data = res4.json()
        print("Timestamp:", data.get("timestamp"))
        print("Sats returned:", len(data.get("satellites", [])))
        if data.get("satellites"):
            print("First sat:", data["satellites"][0])
        print("Debris returned:", len(data.get("debris_cloud", [])))
        print()

if __name__ == "__main__":
    test_endpoints()
