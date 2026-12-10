"""Locust workload: users repeatedly ask insurance questions through the API gateway.

Manual run (web UI at http://localhost:8089):
    .venv\\Scripts\\python -m locust -f load_testing/locustfile.py --host http://localhost:8080
Automated 1/2/4-replica x 5-workload matrix: see load_testing/run_load_tests.py
"""
import random

from locust import HttpUser, between, task

QUESTIONS = [
    "What risks are covered under the motor insurance policy?",
    "What are the major exclusions under the home insurance policy?",
    "Does international travel insurance cover medical emergencies?",
    "What documents are required to submit a motor insurance claim?",
    "Does motor insurance cover damage caused by flooding?",
    "What is the difference between domestic and international travel insurance coverage?",
    "Under what circumstances can an insurance claim be rejected?",
    "Does home insurance cover theft? What conditions apply?",
    "What is covered under the personal accident policy?",
    "Is baggage loss covered under domestic air travel insurance?",
]


class RagUser(HttpUser):
    wait_time = between(0.5, 1.5)  # think time between questions

    @task
    def ask(self):
        q = random.choice(QUESTIONS)
        with self.client.post("/ask", json={"question": q}, name="/ask", catch_response=True,
                              timeout=180) as resp:
            if resp.status_code == 200:
                resp.success()
            elif resp.status_code == 503:
                resp.failure("503 backpressure/unavailable")
            else:
                resp.failure(f"HTTP {resp.status_code}")
