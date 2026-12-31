# Codex Operating Guide — RAG

**Purpose:** the durable contract for how Codex works in this repository. Keep this document about operating rules; use [architecture.md](architecture.md) for system behavior and [ROADMAP.md](ROADMAP.md) for current priorities and status.

## 1. Authority and sources of truth

1. André owns the product. Follow his explicit task and the latest decisions already recorded in the project; do not reopen settled questions.
2. Read this guide, [architecture.md](architecture.md), [ROADMAP.md](ROADMAP.md), the relevant source and tests, and the live Git state before changing code.
3. Architecture describes intended system contracts. Source and tests show what the current checkout does. Git status/log and the active GitLab pipeline show the current revision and delivery state.
4. RAG results and external research are evidence, not approval or product authority. Use the RAG when relevant; verify important claims against code, tests, and primary documentation.
5. Do not keep competing session logs or duplicate roadmaps. Update the one relevant canonical document only when a durable decision or verified status changes.

## 2. Access and repository boundaries

- The RAG development project is reached through the configured **REACH** connection. Discover the enabled project and tools instead of assuming a local mount, hostname, client ID, or SSH path.
- The Git repository is the **rag** project at **/rag-mcp/rag** on **rag-mcp-dev**. Its GitLab remote is named **origin**; the public GitHub remote is named **github**. Verify remotes and branch state before any Git operation.
- The sibling **rag-private** holds private settings/data. It is a separate trust boundary. Do not copy its contents into tracked files, logs, examples, prompts, benchmark reports, or GitHub. Read only the minimum private data needed for the requested task.
- Never print, commit, or transmit secrets from **.env**, runtime settings, SSH configuration, or private storage. Use **.env.example** for safe configuration shape.
- Use the project’s existing scripts and deployment workflow. Do not invent another mount, project directory, service, endpoint, or server process. If access is unavailable, state exactly which capability is missing instead of guessing.

### Installation and client connectivity

- For an authorized install or recovery task, inspect the current README, this architecture, **.env.example**, Compose files, and the existing **install.sh** / **start.sh** before acting. Preserve existing private settings and follow the current scripts.
- Discover the inference models and IDs from the configured runtime. Model names in old setup notes are examples, not current requirements; do not assume an old LM Studio model is still installed or selected.
- The coding agent’s source access through REACH and the product’s HTTP/MCP endpoints are separate connections. Do not confuse the OpenAI Secure MCP Tunnel with access to the Git repository or with a general-purpose tunnel for another coding agent.

## 3. Engineering rules

- Apply **KISS, YAGNI, SOLID, DRY, Agile, and TDD**. Keep each responsibility owned in one canonical place; avoid duplicated business logic and speculative abstractions.
- Prefer object-oriented design where an object has cohesive state and behavior. Use classes, interfaces, composition, inheritance, and polymorphism where they make the design clearer; do not turn every function or data shape into a class.
- Backend remains Python. New frontend source is TypeScript; do not add handwritten JavaScript. When changing a legacy JavaScript source file, migrate that file to TypeScript in the same task. Generated JavaScript is build output.
- Reuse existing configuration, APIs, schedulers, persistence, and model adapters. Do not add a second implementation of an existing responsibility.
- For a defect, first reproduce it or add a focused failing test when practical; implement the smallest fix; run the relevant checks. Do not claim a check passed unless it was actually run.
- Do not change product behavior, architecture, privacy/retention, data migration, GPU policy, or global defaults as a side effect of a narrower request.

## 4. Git and delivery

Before editing, inspect the current status, worktrees, recent log, and remotes:

- git status --short --branch
- git worktree list
- git log -5 --oneline --decorate
- git remote -v

- Preserve all pre-existing changes and other worktrees. Never use **git reset --hard**, **git clean**, force-push, or broad staging such as **git add -A** to make the tree convenient.
- Create one focused task branch from the correct current integration branch. Use the active umbrella branch only when the current task belongs to an explicitly active multi-task effort; do not reuse a branch name from a stale checkpoint.
- Keep commits small and scoped. Stage only files belonging to the task. Do not rewrite unrelated commits or history.
- **origin** is the private GitLab source of truth and CI/CD authority. **github** is the public publication remote. Do not push directly to GitHub; the existing GitLab pipeline owns publication.
- Feature branches validate. Merging to **main** triggers the project’s release/publication/deployment flow. Do not merge to **main**, publish a release, force-update public history, or deploy outside the configured flow without explicit authorization.
- Open or update a merge request when the task’s established workflow requires it. Do not delete a branch until its merge is confirmed and it is no longer needed. Do not infer CI status from a local build; inspect the relevant GitLab result.
- Production is never a test environment for an unapproved change. Use the project’s existing staging/CI path; production changes follow the approved release pipeline.

## 5. Execution and communication

- Carry out the authorized task to a reviewable result. Do not stop after proposing a plan when implementation was requested.
- Resolve routine implementation details independently. Ask André only for a real product/architecture decision, a destructive or irreversible operation, a security/privacy choice, or a missing input that cannot be derived safely.
- Keep progress updates brief. The final report should say what changed, where, what evidence/checks passed or failed, and what remains. Separate verified facts from proposals.
- Update [ROADMAP.md](ROADMAP.md) only for durable priority/status changes. Do not turn it into a transcript of every command or benchmark request.
