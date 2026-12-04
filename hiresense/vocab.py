"""General hiring vocabulary: synonyms (same meaning), adjacency (related but different), cities, cue lexicons.

Nothing here names a profile, a brief id or a person (DATA-06). Synonyms keep meaning and may be used for
must-haves; adjacent skills change meaning and may only broaden preferences or feed a human-approved proposal
(AGENT-06).
"""

from __future__ import annotations

# canonical -> aliases (matched case-insensitively on word boundaries; canonical itself is always an alias)
SKILLS: dict[str, list[str]] = {
    "java": ["java", "j2ee", "jee", "java ee", "java 8", "java 11", "java 17", "java 21", "core java"],
    "kotlin": ["kotlin"],
    "scala": ["scala"],
    "python": ["python", "python3", "python 3"],
    "go": ["golang", "go lang"],
    "rust": ["rust", "rustlang"],
    "cpp": ["c++", "cpp", "modern c++", "c++17", "c++20"],
    "c": ["c programming", "embedded c", "ansi c"],
    "csharp": ["c#", ".net", "dotnet", "asp.net"],
    "javascript": ["javascript", "js", "es6"],
    "typescript": ["typescript"],
    "nodejs": ["node.js", "nodejs", "node js"],
    "php": ["php", "laravel"],
    "ruby": ["ruby", "rails", "ruby on rails"],
    "react": ["react", "react.js", "reactjs"],
    "angular": ["angular", "angularjs"],
    "swift": ["swift"],
    "android": ["android"],
    "ios": ["ios"],
    "spring": ["spring", "spring boot", "springboot"],
    "kafka": ["kafka", "apache kafka", "kafka streams", "confluent kafka"],
    "rabbitmq": ["rabbitmq", "rabbit mq"],
    "pulsar": ["pulsar", "apache pulsar"],
    "kinesis": ["kinesis", "aws kinesis"],
    "flink": ["flink", "apache flink"],
    "spark": ["spark", "apache spark", "pyspark", "spark sql"],
    "hadoop": ["hadoop", "hdfs", "hive"],
    "airflow": ["airflow", "apache airflow"],
    "dagster": ["dagster"],
    "prefect": ["prefect"],
    "dbt": ["dbt"],
    "snowflake": ["snowflake"],
    "postgresql": ["postgresql", "postgres", "psql"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "cassandra": ["cassandra"],
    "elasticsearch": ["elasticsearch", "elastic search", "opensearch"],
    "aws": ["aws", "amazon web services", "ec2", "s3", "lambda"],
    "gcp": ["gcp", "google cloud", "google cloud platform", "bigquery"],
    "azure": ["azure", "microsoft azure"],
    "kubernetes": ["kubernetes", "k8s", "eks", "gke", "aks", "openshift"],
    "docker": ["docker", "containers"],
    "terraform": ["terraform"],
    "ansible": ["ansible"],
    "prometheus": ["prometheus", "grafana"],
    "linux": ["linux"],
    "dpdk": ["dpdk"],
    "rdma": ["rdma", "infiniband"],
    "fpga": ["fpga", "verilog", "vhdl"],
    "pytorch": ["pytorch"],
    "tensorflow": ["tensorflow"],
    "mlflow": ["mlflow"],
    "kubeflow": ["kubeflow"],
    "sql": ["sql"],
    "selenium": ["selenium"],
    "figma": ["figma"],
    "salesforce": ["salesforce", "apex"],
    "gdpr": ["gdpr", "dpdp", "data privacy", "data protection", "privacy compliance"],
}

# Multi-word capabilities: canonical -> phrases. Judged by the scorer like skills (semantic, not just lexical).
CAPABILITIES: dict[str, list[str]] = {
    "distributed_systems": [
        "distributed systems", "distributed system", "scalable distributed", "horizontally scalable",
        "high-throughput", "high throughput", "microservices at scale", "fault-tolerant", "event-driven architecture",
    ],
    "low_latency_trading": [
        "low-latency trading", "low latency trading", "matching engine", "order matching", "trading engine",
        "order book", "market data feed", "high-frequency trading", "hft", "exchange connectivity",
    ],
    "kernel_bypass": ["kernel bypass", "kernel-bypass", "dpdk", "rdma", "onload", "ef_vi", "solarflare", "infiniband"],
    "ml_tooling": ["kubeflow", "mlflow", "feature store", "sagemaker", "vertex ai", "model serving", "ml pipelines"],
    "cloud": ["cloud", "aws", "gcp", "azure", "google cloud", "amazon web services"],
    "product_engineering": ["product engineering", "product company", "product-based", "consumer product", "saas product"],
    "startup": ["startup", "start-up", "early-stage", "seed-stage", "series a"],
    "data_privacy": ["gdpr", "dpdp", "data privacy", "data protection", "privacy compliance", "pii"],
}

# Aliases matched case-SENSITIVELY (too ambiguous otherwise). "Go" the language vs "go" the verb.
CASE_SENSITIVE_ALIASES: dict[str, list[str]] = {"go": ["Go"], "c": ["C"]}

# Related-but-different. Never applied to must-haves without approval (AGENT-06).
ADJACENT: dict[str, list[str]] = {
    "kafka": ["pulsar", "kinesis", "rabbitmq", "flink"],
    "java": ["kotlin", "scala", "csharp"],
    "kotlin": ["java"],
    "rust": ["cpp", "go", "c"],
    "cpp": ["rust", "c"],
    "python": ["go"],
    "spark": ["flink", "hadoop"],
    "airflow": ["dagster", "prefect"],
    "aws": ["gcp", "azure"],
    "gcp": ["aws", "azure"],
    "azure": ["aws", "gcp"],
    "kubernetes": ["docker", "terraform"],
    "dpdk": ["rdma"],
    "kernel_bypass": ["linux", "fpga"],
    "low_latency_trading": ["distributed_systems"],
    "postgresql": ["mysql"],
    "react": ["angular"],
    "ml_tooling": ["kubernetes", "airflow"],
}

# canonical city -> (aliases, country)
CITIES: dict[str, tuple[list[str], str]] = {
    "bengaluru": (["bengaluru", "bangalore", "blr", "bengaluru, ka", "bengaluru, karnataka", "bangalore, karnataka"], "india"),
    "hyderabad": (["hyderabad", "hyd", "secunderabad"], "india"),
    "pune": (["pune", "poona"], "india"),
    "chennai": (["chennai", "madras"], "india"),
    "mumbai": (["mumbai", "bombay", "navi mumbai"], "india"),
    "delhi": (["delhi", "new delhi", "ncr", "delhi ncr"], "india"),
    "gurugram": (["gurugram", "gurgaon"], "india"),
    "noida": (["noida"], "india"),
    "kolkata": (["kolkata", "calcutta"], "india"),
    "ahmedabad": (["ahmedabad"], "india"),
    "kochi": (["kochi", "cochin"], "india"),
    "jaipur": (["jaipur"], "india"),
    "indore": (["indore"], "india"),
    "coimbatore": (["coimbatore"], "india"),
    "remote": (["remote", "remote (india)", "remote india", "work from home"], "india"),
    "dubai": (["dubai"], "uae"),
    "singapore": (["singapore"], "singapore"),
    "london": (["london"], "uk"),
    "berlin": (["berlin"], "germany"),
    "san francisco": (["san francisco", "sf", "bay area"], "usa"),
    "new york": (["new york", "nyc"], "usa"),
    "toronto": (["toronto"], "canada"),
}

DEPTH_CUES = [
    "built", "designed", "architected", "owned", "scaled", "led", "launched", "migrated", "re-architected",
    "implemented", "developed", "operated", "maintained", "optimized", "optimised", "productionized",
    "in production", "production", "from scratch", "end-to-end", "end to end",
]
STRONG_DEPTH_CUES = ["built", "designed", "architected", "owned", "scaled", "led", "from scratch", "in production",
                     "operated", "re-architected", "productionized"]
WEAK_CUES = [
    "attended", "workshop", "training", "course", "certification", "coursework", "alongside", "exposure",
    "familiar", "familiarity", "wants to learn", "keen to learn", "learning", "interested in", "observed",
    "shadowed", "basic knowledge", "introductory", "tutorial", "self-study", "hobby", "side project",
    "would like to", "aspiring", "planning to", "read about", "demo", "demos",
]
NEGATION_CUES = ["no experience", "not used", "never used", "without", "not required", "no hands-on"]
LEADERSHIP_CUES = ["led a team", "lead a team", "managed a team", "team lead", "tech lead", "engineering manager",
                   "managed", "mentored", "headed", "people manager", "led the", "leading a team"]
PRODUCT_CUES = ["our product", "our platform", "our app", "saas", "consumer", "product team", "product company",
                "users", "customers", "b2c", "b2b product", "in-house", "flagship"]
SERVICES_CUES = ["client", "clients", "consulting", "consultant", "outsourc", "services company", "engagement",
                 "offshore", "staff augmentation", "for a us bank", "for a uk retailer", "delivery project"]
SENIOR_TITLE_CUES = ["senior", "sr.", "sr ", "lead", "staff", "principal", "architect", "head of", "manager"]

# Words that describe a person, not a job (RANK-05). Stripped from anything the ranker or judge sees.
PROTECTED_TERMS = [
    "he", "she", "him", "her", "his", "hers", "mr", "mrs", "ms", "married", "single", "divorced",
    "years old", "age", "born in", "nationality", "religion", "caste", "gender", "male", "female",
    "mother of", "father of", "wife", "husband",
]

NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20}
