# Databricks notebook source
# MAGIC %md
# MAGIC # insurance-composite: Test Runner
# MAGIC
# MAGIC Runs the full pytest suite for the insurance-composite library on Databricks
# MAGIC serverless compute. This is the CI entry point.

# COMMAND ----------

# MAGIC %pip install -q uv

# COMMAND ----------

import subprocess
import sys
import os

# Clone / copy the project files
# In practice these would be imported via %pip install from PyPI or a wheel
# For development testing, we install from the uploaded source

# COMMAND ----------

# Install the package with dev dependencies
result = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-e", "/Workspace/insurance-composite[dev]"],
    capture_output=True,
    text=True,
)
print(result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
print(result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr)

# COMMAND ----------

# Run pytest
result = subprocess.run(
    [sys.executable, "-m", "pytest", "/Workspace/insurance-composite/tests/", "-v", "--tb=short", "-x"],
    capture_output=True,
    text=True,
    cwd="/Workspace/insurance-composite",
)
print(result.stdout)
if result.returncode != 0:
    print("STDERR:", result.stderr)
    raise RuntimeError(f"Tests failed with return code {result.returncode}")
else:
    print("All tests passed.")
