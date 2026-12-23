<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
  <img src="dashboard/public/assets/logo.svg" alt="LiveBetter logo" width="200">
  <br>
  <img src="dashboard/public/assets/univpm_logo.png" alt="UNIVPM logo" width="120">
</p>

<h1 align="center">LiveBetter — Energy & IEQ Prediction Services</h1>

<p align="center">
  <strong>s3.1.1 Energy Performance and IEQ Prediction System</strong><br>
  AI-driven forecasting of energy demand, PV generation, and indoor environmental quality for building performance optimization
</p>

<p align="center">
  <a href="https://github.com/LiveBetter-project/univpm-performance-services/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square" alt="License"></a>
  <a href="https://github.com/LiveBetter-project/univpm-performance-services/stars"><img src="https://img.shields.io/github/stars/LiveBetter-project/univpm-performance-services?style=flat-square" alt="Stars"></a>
  <a href="https://github.com/LiveBetter-project/univpm-performance-services/issues"><img src="https://img.shields.io/github/issues/LiveBetter-project/univpm-performance-services?style=flat-square" alt="Issues"></a>
</p>

---

## Overview

This repository implements **s3.1.1 Energy Performance and IEQ Prediction System** from the LiveBetter project (LIFE24-CET, Grant Agreement No 101215721). It provides AI-based prediction services for:

- **Energy consumption forecasting** using LSTM and boosting tree models
- **Indoor Environmental Quality (IEQ) prediction** for thermal comfort, air quality, acoustic comfort, and visual comfort
- **Setpoint recommendations** for optimal indoor conditions
- **Real-time sensor data collection** from IoT devices (Awair, Netatmo) and weather APIs

The services power the LiveBetter Dashboard, a role-based web interface for building occupants, facility managers, and administrators to monitor environmental conditions and receive actionable insights.

---

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- MariaDB/MySQL (for the dashboard database)

### Installation

```bash
# Clone the repository
git clone https://github.com/LiveBetter-project/univpm-performance-services.git
cd univpm-performance-services

# Set up Python environment (API + ML models)
cd api
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Set up dashboard (Next.js)
cd ../dashboard
npm install
cp .env.example .env.local  # Configure your environment variables
npm run dev
```

### Running the Services

```bash
# Start the ML prediction API (port 8000)
cd api
uvicorn api.main:app --reload --port 8000

# Start the sensor collector (5-min polling, systemd timer recommended)
cd collector
python collector.py

# Start the dashboard (port 3000)
cd dashboard
npm run dev
```

Access the dashboard at `http://localhost:3000`.

---

## Project Structure

```
univpm-performance-services/
├── api/                    # FastAPI ML prediction service
│   ├── api/               # API endpoints (thermal, energy, IEQ, setpoints)
│   ├── comfio/            # IEQ evaluation library (thermal, acoustic, IAQ domains)
│   ├── models/            # Trained ML models (thermal comfort, energy)
│   └── requirements.txt   # Python dependencies
├── bc4_ml/                # ML model training pipeline
│   ├── src/               # Training scripts, data processing
│   ├── data/              # Raw sensor data (gitignored)
│   ├── results/           # Model outputs (gitignored)
│   └── requirements.txt   # Training dependencies
├── collector/             # Sensor data polling
│   ├── collector.py       # Main polling script (Awair, Netatmo, Open-Meteo)
│   ├── sensors.db         # SQLite database (gitignored)
│   └── live_sensors.json  # JSON snapshot (gitignored)
├── dashboard/             # Next.js web dashboard
│   ├── src/app/           # Pages (overview, sensors, energy, voting, reports)
│   ├── src/components/    # React components
│   ├── src/lib/           # Utilities, API clients
│   └── package.json       # Node dependencies
└── .gitignore             # Excludes data, models, and secrets
```

---

## Services

### s3.1.1 Energy Performance and IEQ Prediction System

This service provides AI-based predictions for:

- **Thermal comfort vote classification** — predicts occupant comfort votes from sensor readings
- **Energy consumption regression** — forecasts building energy demand
- **IEQ indices** — computes air quality, acoustic, and visual comfort metrics
- **Setpoint recommendations** — suggests optimal temperature/humidity setpoints

### Sensor Data Collection

The collector polls:

- **Awair devices** — temperature, humidity, CO2, PM2.5, VOC, noise
- **Netatmo Home Coach** — indoor environmental readings
- **Open-Meteo** — outdoor weather data (temperature, humidity, weather code)

Data is stored in SQLite and exposed as a JSON snapshot for the API and dashboard.

### Dashboard

Role-based access control:

- **Occupants** — cast comfort votes, view own voting history, live sensors
- **Facility Managers** — view all votes, generate reports, access energy data
- **Administrators** — full access to all modules

---

## Configuration

Environment variables (set in `.env.local` for dashboard, `.env` for API):

```bash
# Dashboard
NEXT_PUBLIC_API_URL=http://localhost:8000
DB_HOST=localhost
DB_NAME=livebetter
DB_USER=livebetter
DB_PASSWORD=your_password
SESSION_SECRET=your_session_secret

# API
AWAIR_TOKEN=your_awair_token
NETATMO_CLIENT_ID=your_netatmo_client_id
NETATMO_CLIENT_SECRET=your_netatmo_client_secret
NETATMO_USERNAME=your_netatmo_username
NETATMO_PASSWORD=your_netatmo_password
```

---

## License

MIT License — see [LICENSE](LICENSE) file for details.

---

## Acknowledgments

This work is part of the **LiveBetter** project (LIFE24-CET, Grant Agreement No 101215721), funded by the European Union's LIFE Programme.

**Partners:**
- Università Politecnica delle Marche (UNIVPM)
- DIGIBUILD
- DEDALUS
- HelloParks (HPP)

---

## LiveBetter Project

For more information about the LiveBetter project, visit the [official website](https://livebetterproject.eu/).
