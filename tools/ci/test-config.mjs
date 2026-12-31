// What is this project's own: which tests exist and how one of them runs. The algorithm is test-split.mjs.
import { globSync, mkdirSync } from "node:fs";

const files = (...patterns) => () => patterns.flatMap((p) => globSync(p)).sort();
// Every run also leaves a JUnit report as an artifact.
const pytest = (file) => {
  mkdirSync("ci-summary", { recursive: true });
  return { cmd: "python3", args: ["-m", "pytest", "-q", "-rP", `--junitxml=ci-summary/${file.replace(/[^a-zA-Z0-9]+/g, "-")}.xml`, file] };
};
// The jobs run in the Python image; node (for test-split) comes from a pinned wheel.
const setup = ["pip install -r requirements.txt -r requirements-dev.txt nodejs-wheel==24.11.1"];
const python = { image: "python:3.13-bookworm", variables: { PIP_CACHE_DIR: "$CI_PROJECT_DIR/.pip-cache" } };

export default {
  default: { tags: ["rag"], image: "node:24-bookworm", cache: { key: { files: ["requirements.txt", "requirements-dev.txt"] }, paths: [".pip-cache/"] } },
  groups: {
    unit: { list: files("tests/unit/test_*.py", "tests/regression/test_*.py"), command: pytest, setup, job: python },
    integration: {
      list: files("tests/integration/test_*.py"),
      command: pytest,
      concurrency: 1,
      setup,
      job: {
        image: "python:3.13-bookworm",
        services: [{ name: "pgvector/pgvector:0.8.7-pg19", alias: "db" }],
        variables: { PIP_CACHE_DIR: "$CI_PROJECT_DIR/.pip-cache", POSTGRES_HOST: "db", POSTGRES_PORT: "5432", POSTGRES_EXPOSE_PORT: "5432", POSTGRES_DB: "rag", POSTGRES_USER: "rag", POSTGRES_PASSWORD: "rag-ci-only" },
      },
    },
  },
};
