# 🛰️ AETHER: Autonomous Constellation Manager
**A high-performance Satellite Conjunction Detection & Autonomous Collision Avoidance System.**

## 🚀 Overview
The sheer volume of orbital debris is driving near-Earth space toward the Kessler Syndrome threshold. AETHER is a state-of-the-art simulation and management platform designed to confront this crisis directly.

AETHER models 50 active satellites and 10,000 hyperkinetic debris objects in real-time. By leveraging parallelized orbital propagation and precise Time of Closest Approach (TCA) estimations, the system actively identifies conjunction risks and autonomously executes evasive maneuvers, ensuring constellation survivability without human intervention.

## ✨ Key Features
* **High-Density Debris Modeling:** Real-time simulation of 10,000 independent debris kinematics alongside 50 controlled satellites.
* **TCA-Based Conjunction Detection:** Continuous screening using rigorous Time of Closest Approach math to isolate sub-millimeter risk windows.
* **Autonomous Maneuvering:** Deep integration of Clohessy-Wiltshire approximations and Tsiolkovsky mass-adjusted burn calculations for optimal evasion.
* **Shadow Propagation:** Look-ahead orbital mechanics caching to rapidly predict future states and validate avoidance trajectories.
* **Real-time Simulation:** 60 FPS visualization rendering synchronized dynamically with backend physics steps.
* **API-Driven Architecture:** Decoupled FastAPI backend powering the complete state and simulation lifecycle.

## 🧠 System Architecture
AETHER is built on a loosely coupled, high-throughput pipeline designed for low-latency decision-making:

1. **Simulation Engine:** The core loop. Advances time, propagates orbits using J2 perturbations, and updates the spatial hash map of all objects.
2. **Conjunction Manager:** Continuously polls the spatial index to identify potential close approaches within customizable safety buffers, computing precision TCA for flagged pairs.
3. **Mission Planner:** The autonomous pilot. When a valid conjunction breaches the critical threshold, it evaluates fuel-efficient burn vectors and schedules targeted ΔV maneuvers.
4. **API Layer (FastAPI):** Exposes system state and controls asynchronously, allowing the simulation to run uninterrupted at maximum tick rate.
5. **Frontend Interface (Vite/React/Three.js):** Consumes the API to render complex 3D orbital mechanics, risk bullseyes, and real-time telemetry.

**Data Flow:** Simulation Engine ➔ Spatial Hash ➔ Conjunction Manager ➔ Mission Planner (if risk detected) ➔ Updated Trajectory ➔ API ➔ Frontend.

## 📂 Project Structure
```text
NSH_2026_ACM/
├── backend/            # Core Python physics engine, FastAPI server, and autonomous logic
│   ├── main.py         # App entry point, API routes, and static file serving
│   └── decision_engine.py  # Conjunction logic and autonomous maneuver planning
├── frontend/           # Vite + React single-page application
│   ├── public/         # Static assets
│   ├── src/            # React components (visualization, control panels)
│   └── dist/           # Compiled frontend bundle
├── scripts/            # Utility and testing scripts
├── simulate_live.py    # Headless simulation step driver
└── Dockerfile          # Multi-stage Ubuntu-based container definition
```

---

## ⚙️ How to Run
AETHER is fully containerized to ensure absolute reproducibility across all environments.

### 🪟 Windows (Primary Target)
Ensure **Docker Desktop** is installed and running.

1. Clone or extract the project.
2. Open a terminal (PowerShell or Command Prompt) in the project root directory.
3. Build the Docker image:
```bash
docker build -t nsh_acm .
```
4. Run the container:
```bash
docker run -p 8000:8000 nsh_acm
```

### 🧪 Running the Simulation (CRITICAL)
The Docker container starts the FastAPI server and serves the frontend, but the simulation is deterministic and must be stepped actively.

---

### 🌐 Accessing the System
Once the container is running, open your web browser and navigate to:
```text
http://localhost:8000
```
**What you will see:**
* A high-performance 3D visualization of the complete constellation and tracked debris field.
* Interactive satellite telemetry. You can click on individual satellites to view their current orbital parameters, fuel reserves, and active conjunction warnings.

---

## 📡 API Endpoints
AETHER's backend is fully exposed via a REST API:
* `POST /api/simulate/step` - Advances the physics simulation by a discrete timestep, propagating all objects and triggering risk evaluations.
* `GET /api/state` - Returns the comprehensive telemetry snapshot of all active satellites and tracked debris objects.
* `GET /api/conjunctions` - Retrieves the active list of detected critical close approaches, their calculated TCA, and probabilistic risk thresholds.

---

## ⚡ Performance & Optimization
To maintain latency constraints while tracking 10,050 independent orbital bodies:
* **Vectorized Propagation:** Underlying physics calculations utilize heavily optimized NumPy matrix operations, bypassing standard Python loop overhead.
* **Bisection TCA Refinement:** Conjunction searches use a coarse-to-fine bisection algorithm, rapidly isolating the exact millisecond of closest approach without continuous micro-stepping.
* **Trajectory Caching:** Safe orbital paths are aggressively cached; the system only recalculates state vectors entirely when an evasion maneuver invalidates the previous ephemeris. 
* **Tradeoffs:** We sacrifice minor precision (e.g., ignoring minimal solar radiation pressure) to gain the massive computational speed required for real-time 10,000+ object collision checking.

---

## 🧪 Testing Strategy
AETHER's reliability is validated through aggressive simulation parameters:
* **Dense Debris Injection:** Artificially increasing local debris density to force complex, multi-body conjunction scenarios simultaneously.
* **Forced Conjunctions:** Injecting deterministic intersection vectors to guarantee TCA events and validate the Mission Planner's evasion logic in isolation.
* **Real-time Stress Testing:** API load tests combined with sustained multi-hour simulation runs to ensure system stability under heavy concurrent polling.

---

## 🛰️ Simulation Details
* **Orbital Assumptions:** The system relies on two-body propagation enhanced with J2 perturbation modeling to simulate realistic orbital drift over time.
* **Coordinate System:** Computations strictly use Earth-Centered Inertial (ECI) coordinate frames to align with standard orbital state vector mathematics.
* **Propagation Logic:** Uses analytical propagation techniques rather than numerical integration, enabling extremely fast forward-prediction for conjunction screening.
* **Simplifications:** Eclipses, atmospheric drag, and 3rd-body effects (Lunar/Solar gravity) are presently omitted to maximize system throughput.

---

## 🐳 Docker Details
The entire application is bundled into a multi-stage Ubuntu-based Docker image.
* **Reproducibility:** Evaluators do not need to configure Python, Node.js, or complex dependencies on their host machines. 
* **Environment Consistency:** The physics engine executes identically regardless of the host OS architecture, ensuring that precision math and autonomous maneuvers remain perfectly deterministic.

---

## ⚠️ Known Limitations
While highly capable, the current AETHER build has deliberate structural limitations:
* **Simplified Physics:** The lack of atmospheric drag coefficients reduces decay accuracy for very low Earth orbit (VLEO) objects over multi-year horizons.
* **Limited Maneuver Modeling:** Burns are treated as instantaneous impulsive $\Delta V$s. Finite burn durations, thruster ramp-ups, and attitude control adjustments are entirely abstracted.

---

## 🔮 Future Work
* **ML-Based Risk Prediction:** Training small neural networks on historical TCA evaluations to pre-filter broad conjunction checks, further reducing CPU load.
* **Real TLE Integration:** Live-streaming Two-Line Element sets directly from Celestrak/Space-Track for real-world constellation evaluation.
* **Distributed Simulation:** Sharding the debris spatial hash map across multiple containerized nodes for 100,000+ object tracking.

---

## 🏁 Conclusion
AETHER represents a definitive leap in automated space domain awareness. By fusing rigorous astrodynamics with high-performance software architecture, it demonstrates that autonomous, machine-speed collision avoidance is not only computationally viable, but absolutely essential for the safe, scaled future of orbital operations.
