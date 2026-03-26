# Hard requirement: Must use ubuntu:22.04
FROM ubuntu:22.04

# Prevent interactive prompts during installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies, Python, and Node.js
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    curl \
    && curl -fsSL https://deb.nodesource.com/setup_18.x | bash - \
    && apt-get install -y nodejs \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /app

# Copy dependency manifests first for better caching
COPY backend/requirements.txt ./backend/
RUN pip3 install --no-cache-dir -r backend/requirements.txt

# Copy the rest of the application
COPY . .

# Build the frontend (example using Vite)
WORKDIR /app/frontend
# Note: npm install and build will be added once frontend code exists
# RUN npm install && npm run build

# Finalize setup
WORKDIR /app

# Hard requirement: Expose Port 8000
EXPOSE 8000

# Command to run the backend server
# Ensure it binds to 0.0.0.0 as per rule 8
CMD ["python3", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]