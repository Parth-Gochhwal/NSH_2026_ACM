import requests
import time
import numpy as np
import random

# ================================
# CONFIG
# ================================
BASE_URL = "http://localhost:8000"

STEP_SECONDS = 1  # simulation step size
SLEEP_TIME = 0.02  # ~50 Hz updates
DENSE_DEBRIS = True  # Option A
FORCED_COLLISIONS = True  # Option B


# ================================
# UTIL: Generate circular orbit state
# ================================
def generate_circular_orbit_state(alt_km=500.0):
    MU = 398600.4418  # km^3/s^2
    R_EARTH = 6378.137

    r = R_EARTH + alt_km
    v = np.sqrt(MU / r)

    # random orientation
    theta = random.uniform(0, 2 * np.pi)
    phi = random.uniform(-np.pi / 2, np.pi / 2)

    x = r * np.cos(phi) * np.cos(theta)
    y = r * np.cos(phi) * np.sin(theta)
    z = r * np.sin(phi)

    # simple perpendicular velocity (approx)
    vx = -v * np.sin(theta)
    vy = v * np.cos(theta)
    vz = 0

    return np.array([x, y, z, vx, vy, vz], dtype=float)


# ================================
# STEP 1: Inject Dense Debris (Option A)
# ================================
def inject_dense_debris(n=2000):
    print("🚀 Injecting dense debris field...")

    objects = []

    altitude = 500
    spread = 5

    for i in range(n):
        state = generate_circular_orbit_state(
            altitude + random.uniform(-spread, spread)
        )

        # small velocity noise
        state[3:] += np.random.normal(0, 0.01, 3)

        objects.append(
            {
                "id": f"DENSE-DEB-{i}",
                "type": "DEBRIS",
                "r": {"x": state[0], "y": state[1], "z": state[2]},
                "v": {"x": state[3], "y": state[4], "z": state[5]},
            }
        )

    payload = {"timestamp": "2026-03-12T08:00:00.000Z", "objects": objects}

    requests.post(f"{BASE_URL}/api/telemetry", json=payload)
    print(f"✅ Injected {n} dense debris objects")


# ================================
# STEP 2: Inject Forced Collisions (Option B)
# ================================
def inject_collision_debris(n_per_sat=2):
    print("💥 Injecting forced collision scenarios...")

    # get current snapshot
    snap = requests.get(f"{BASE_URL}/api/visualization/snapshot3d").json()

    objects = []
    count = 0

    for sat in snap["satellites"]:
        pos = np.array(sat["pos"])
        vel = np.array(sat["vel"])

        for _ in range(n_per_sat):
            offset = np.random.normal(0, 0.05, 3)  # ~50m

            debris_pos = pos + offset
            debris_vel = -vel + np.random.normal(0, 0.01, 3)

            objects.append(
                {
                    "id": f"COLL-DEB-{count}",
                    "type": "DEBRIS",
                    "r": {
                        "x": float(debris_pos[0]),
                        "y": float(debris_pos[1]),
                        "z": float(debris_pos[2]),
                    },
                    "v": {
                        "x": float(debris_vel[0]),
                        "y": float(debris_vel[1]),
                        "z": float(debris_vel[2]),
                    },
                }
            )
            count += 1

    payload = {"timestamp": "2026-03-12T08:00:00.000Z", "objects": objects}

    requests.post(f"{BASE_URL}/api/telemetry", json=payload)
    print(f"✅ Injected {count} collision debris")


# ================================
# STEP 3: Continuous Simulation Loop (Option C)
# ================================
def run_simulation():
    print("⚡ Starting high-frequency simulation... (CTRL+C to stop)")

    step_count = 0

    while True:
        try:
            res = requests.post(
                f"{BASE_URL}/api/simulate/step", json={"step_seconds": STEP_SECONDS}
            )

            if step_count % 50 == 0:
                print(f"⏱ Step {step_count} | Response:", res.json())

            step_count += 1
            time.sleep(SLEEP_TIME)

        except KeyboardInterrupt:
            print("\n🛑 Simulation stopped.")
            break
        except Exception as e:
            print("❌ Error:", e)
            time.sleep(1)


# ================================
# MAIN
# ================================
if __name__ == "__main__":
    print("🚀 LIVE ACM STRESS TEST STARTING...\n")

    # Inject debris once at start
    if DENSE_DEBRIS:
        inject_dense_debris(n=3000)

    time.sleep(1)

    if FORCED_COLLISIONS:
        inject_collision_debris(n_per_sat=2)

    time.sleep(1)

    # Run continuous simulation
    run_simulation()
