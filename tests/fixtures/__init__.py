"""Small hand-built profiles that isolate one behaviour each. Real corpus is only for data/quality/perf tests."""

from __future__ import annotations

import copy


def job(desc, start="2021-01", end=None, company="Paynova", title="Senior Software Engineer"):
    return {"company": company, "title": title, "start": start, "end": end, "description": desc}


def profile(pid="F001", **kw):
    base = {
        "id": pid,
        "name": "Test Person",
        "title": "Senior Software Engineer",
        "city": "Bengaluru",
        "years_experience": 6,
        "skills": ["Java", "Kafka"],
        "summary": "Backend engineer with 6 years of experience.",
        "jobs": [
            job("Designed and built Java and Spring Boot microservices for payments, serving 5M requests a day. "
                "Built Kafka-based event pipelines for checkout processing 20K messages per second. "
                "Built horizontally scalable distributed systems spanning 3 regions with active-active failover.",
                start="2022-01"),
            job("Developed REST APIs in Java and Spring.", start="2020-07", end="2021-12", company="Ledgerwise",
                title="Software Engineer"),
        ],
    }
    base.update(kw)
    return copy.deepcopy(base)


B1_TEXT = ("Senior backend engineer in Bengaluru, 5–8 years, strong Java and Kafka, preferably product engineering "
           "experience, with experience building scalable distributed systems.")
