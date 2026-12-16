"""
Column layouts of the CSV files the package reads and writes.

One definition, shared by the NPPES reader, the record generator and the tests, so a
change to a layout is made in one place.
"""

from __future__ import annotations

# npi_registry.csv
REGISTRY_COLUMNS = [
    "npi",
    "first_name",
    "middle_name",
    "last_name",
    "suffix",
    "credential",
    "specialty",
    "practice_address",
    "practice_suite",
    "city",
    "state",
    "zip",
    "phone",
    "status",
]

# source_records.csv, hidden_npi_test.csv and no_npi_test.csv
SOURCE_COLUMNS = [
    "record_id",
    "source_system",
    "quality_tier",
    "npi",
    "first_name",
    "middle_name",
    "last_name",
    "suffix",
    "credential",
    "specialty",
    "address",
    "suite",
    "city",
    "state",
    "zip",
    "phone",
    "source_date",
]

# answer_key.csv and pool_truth.csv
ANSWER_KEY_COLUMNS = [
    "record_id",
    "true_provider_id",
    "true_npi",
    "npi_status",
    "quality_tier",
    "case_type",
    "true_npi_deactivated",
]

# labelled_pairs.csv
PAIR_COLUMNS = ["pair_id", "record_id_a", "record_id_b", "label", "case_type"]
