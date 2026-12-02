"""Where each CI concept lives, provider by provider, and what has to be set up outside the file.

The grid records how the pipeline in pipelines/ expresses eight concepts on each provider:

* "file": the provider's own keywords in the CI file;
* "component": the CI file, through a separately published action, task, orb, pipe or plugin;
* "outside": settings, UI, CLI or API, not the CI file;
* "workaround": no direct equivalent; emulated by repetition, merged jobs or scripts.

Cells that the CI files in this repository already show carry no source. Cells that depend on
behaviour the files cannot show (time zones, settings, missing features) carry the page the
classification was taken from. The notes are short; the article discusses them.
"""

from __future__ import annotations

CATEGORIES = ["file", "component", "outside", "workaround"]

CONCEPTS = [
    ("triggers", "Push, PR and tag triggers"),
    ("schedule", "Nightly run at 03:17 Berlin time"),
    ("matrix", "Three Python versions"),
    ("cache", "Dependency cache"),
    ("services", "PostgreSQL service"),
    ("artifacts", "Hand the wheel to the release job"),
    ("approval", "Human approval before release"),
    ("cancel", "Cancel superseded runs"),
]

S = {
    "gh_tz": "https://github.blog/changelog/2026-03-19-github-actions-late-march-2026-updates/",
    "gh_env": "https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/review-deployments",
    "gl_sched": "https://docs.gitlab.com/ci/pipelines/schedules",
    "gl_tz": "https://gitlab.com/gitlab-org/gitlab/-/work_items/18806",
    "az_sched": "https://learn.microsoft.com/en-us/azure/devops/pipelines/process/scheduled-triggers",
    "az_cron": "https://learn.microsoft.com/en-us/azure/devops/pipelines/yaml-schema/schedules-cron",
    "az_pr": "https://learn.microsoft.com/en-us/azure/devops/pipelines/yaml-schema/pr",
    "az_checks": "https://learn.microsoft.com/en-us/azure/devops/pipelines/process/approvals",
    "bb_sched": "https://support.atlassian.com/bitbucket-cloud/docs/pipeline-triggers/",
    "bb_tz": "https://support.atlassian.com/bitbucket-cloud/docs/branch-workflows/",
    "bb_conc": "https://www.atlassian.com/blog/bitbucket/evolving-deployments-in-bitbucket-pipelines-concurrency-groups-and-environments",
    "bb_cancel": "https://community.atlassian.com/t5/Bitbucket-discussions/A-newer-Pipeline-build-should-be-able-to-cancel-any-currently/td-p/2170270",
    "cc_sched": "https://circleci.com/docs/guides/orchestrate/set-a-nightly-schedule-trigger",
    "cc_cancel": "https://circleci.com/docs/skip-a-build",
    "bk_tz": "https://buildkite.com/changelog/70-scheduled-builds-now-allow-specifying-a-time-zone",
    "bk_cancel": "https://buildkite.com/docs/pipelines/configure/canceling-builds",
    "bk_cache": "https://buildkite.com/docs/pipelines/configure/cache",
    "jk_tz": "https://docs.cloudbees.com/d/kb-115003237887",
    "jk_tags": "https://plugins.jenkins.io/basic-branch-build-strategies",
    "jk_cache": "https://plugins.jenkins.io/jobcacher/",
    "fj_tz": "https://github.com/go-gitea/gitea/pull/31742",
    "fj_conc": "https://forgejo.org/2026-01-release-v14-0",
    "fj_env": "https://docs.stackit.cloud/products/developer-platform/git/how-tos/split-workflow/",
    "wp_tz": "https://linuxiac.com/woodpecker-ci-3-15-released-with-smarter-pipeline-dependencies/",
    "wp_settings": "https://woodpecker-ci.org/docs/usage/project-settings",
    "wp_syntax": "https://woodpecker-ci.org/docs/usage/workflow-syntax",
    "dr_cron": "https://docs.drone.io/cron/",
    "dr_batch": "https://docs.drone.io/server/reference/drone-cron-interval/",
    "dr_cancel": "https://drone.discourse.group/t/cancel-previous-builds-on-new-push/11200",
    "dr_promote": "https://docs.drone.io/promote/",
}

# GRID[concept][provider] = (category, note, source key or None)
GRID: dict[str, dict[str, tuple[str, str, str | None]]] = {
    "triggers": {
        "github": ("file", "on: push / pull_request / tags", None),
        "gitlab": ("file", "workflow: rules", None),
        "azure": ("file", "trigger / pr; PRs on Azure Repos come from a branch policy", "az_pr"),
        "bitbucket": ("file", "branches / pull-requests / tags", None),
        "circleci": ("file", "tag builds need a tag filter on every job in the chain", None),
        "buildkite": ("outside", "branch, PR and tag building are pipeline settings", None),
        "jenkins": (
            "outside",
            "Multibranch job; tags are not built without a build strategy",
            "jk_tags",
        ),
        "forgejo": ("file", "on: push / pull_request / tags", None),
        "woodpecker": ("file", "when: event", None),
        "drone": ("file", "trigger: ref / event", None),
    },
    "schedule": {
        "github": ("file", "cron plus IANA timezone key (since March 2026)", "gh_tz"),
        "gitlab": ("outside", "pipeline schedule with a cron time zone field", "gl_sched"),
        "azure": ("file", "UTC only; UI schedules override YAML schedules", "az_sched"),
        "bitbucket": ("outside", "UI schedule, an hour window, runs in UTC", "bb_sched"),
        "circleci": ("outside", "schedule trigger in project settings, UTC", "cc_sched"),
        "buildkite": ("outside", "scheduled build with a time zone", "bk_tz"),
        "jenkins": ("file", "TZ= line in the cron spec", "jk_tz"),
        "forgejo": ("file", "TZ= prefix in the cron string (Gitea extension)", "fj_tz"),
        "woodpecker": ("outside", "repository cron job; time zone field since 3.15", "wp_tz"),
        "drone": ("outside", "drone cron add; six fields, UTC, hourly batches", "dr_batch"),
    },
    "matrix": {
        "github": ("file", "strategy.matrix", None),
        "gitlab": ("file", "parallel:matrix", None),
        "azure": ("file", "strategy.matrix", None),
        "bitbucket": ("workaround", "no matrix keyword; three parallel steps", None),
        "circleci": ("file", "matrix.parameters", None),
        "buildkite": ("file", "matrix with {{matrix}}", None),
        "jenkins": ("file", "declarative matrix axes", None),
        "forgejo": ("file", "strategy.matrix", None),
        "woodpecker": ("file", "matrix applies to a whole workflow file", None),
        "drone": ("workaround", "no matrix keyword; one pipeline per version", None),
    },
    "cache": {
        "github": ("component", "setup-python cache or actions/cache", None),
        "gitlab": ("file", "cache: key/files", None),
        "azure": ("component", "Cache@2 task", None),
        "bitbucket": ("file", "definitions.caches", None),
        "circleci": ("file", "save_cache / restore_cache (orb in native)", None),
        "buildkite": ("component", "cache plugin or agent cache commands", "bk_cache"),
        "jenkins": ("component", "Job Cacher plugin", "jk_cache"),
        "forgejo": ("component", "actions/cache served by the runner", None),
        "woodpecker": ("workaround", "host volume, repository must be trusted", "wp_settings"),
        "drone": ("workaround", "host volume, repository must be trusted", None),
    },
    "services": {
        "github": ("file", "services:", None),
        "gitlab": ("file", "services:", None),
        "azure": ("file", "resources.containers + services", None),
        "bitbucket": ("file", "definitions.services", None),
        "circleci": ("file", "secondary container image", None),
        "buildkite": ("component", "docker-compose plugin and a Compose file", None),
        "jenkins": ("component", "Docker Pipeline withRun / inside", None),
        "forgejo": ("file", "services: (docker backend only)", None),
        "woodpecker": ("file", "services:", None),
        "drone": ("file", "services:", None),
    },
    "artifacts": {
        "github": ("component", "upload-artifact / download-artifact", None),
        "gitlab": ("file", "artifacts: + needs", None),
        "azure": ("file", "publish / download (task in native)", None),
        "bitbucket": ("file", "artifacts:", None),
        "circleci": ("file", "persist_to_workspace / attach_workspace", None),
        "buildkite": ("file", "artifact_paths + buildkite-agent artifact download", None),
        "jenkins": ("file", "stash / unstash", None),
        "forgejo": ("component", "Forgejo's fork of the artifact actions", None),
        "woodpecker": ("workaround", "workflows share no files; build and upload merged", None),
        "drone": ("workaround", "pipelines share no files; build and upload merged", None),
    },
    "approval": {
        "github": ("outside", "environment required reviewers (plan-dependent)", "gh_env"),
        "gitlab": ("file", "when: manual", None),
        "azure": ("outside", "approval check on the environment", "az_checks"),
        "bitbucket": ("file", "trigger: manual", None),
        "circleci": ("file", "type: approval job", None),
        "buildkite": ("file", "block step", None),
        "jenkins": ("file", "input directive", None),
        "forgejo": ("workaround", "no environment protection rules", "fj_env"),
        "woodpecker": ("workaround", "separate deployment event from UI or CLI", "wp_syntax"),
        "drone": ("workaround", "promote event from CLI or UI", "dr_promote"),
    },
    "cancel": {
        "github": ("file", "concurrency + cancel-in-progress", None),
        "gitlab": ("file", "auto_cancel + interruptible", None),
        "azure": ("file", "pr.autoCancel; batch for CI pushes", None),
        "bitbucket": ("workaround", "concurrency groups queue, they do not cancel", "bb_cancel"),
        "circleci": ("outside", "project setting; never on the default branch", "cc_cancel"),
        "buildkite": ("outside", "Cancel / Skip Intermediate Builds settings", "bk_cancel"),
        "jenkins": ("file", "disableConcurrentBuilds(abortPrevious: true)", None),
        "forgejo": ("file", "concurrency block, honoured since v14", "fj_conc"),
        "woodpecker": ("outside", "Cancel previous pipelines setting", "wp_settings"),
        "drone": ("outside", "drone repo update --auto-cancel-*", "dr_cancel"),
    },
}

# Settings each provider needs, outside the CI file, before the thin pipeline behaves as written.
# Hosted runners need no entry; self-hosted runners and agents do.
OUTSIDE = {
    "github": [
        (
            "secret",
            "PYPI_TOKEN as an environment secret (thin) or a trusted publisher on TestPyPI (native)",
        ),
        ("approval", "required reviewers on the testpypi environment"),
    ],
    "gitlab": [
        ("schedule", "pipeline schedule: cron 17 3 * * *, time zone Europe/Berlin"),
        ("secret", "masked, protected CI/CD variable PYPI_TOKEN"),
        ("secret", "protected tags v*, so the protected variable reaches tag pipelines"),
    ],
    "azure": [
        ("registration", "create the pipeline from azure-pipelines.yml"),
        ("secret", "variable group release-secrets holding PYPI_TOKEN"),
        ("approval", "environment testpypi with an approval check"),
        ("trigger", "build-validation branch policy, if the repository is Azure Repos"),
    ],
    "bitbucket": [
        ("registration", "enable Pipelines for the repository"),
        ("schedule", "daily schedule on the nightly custom pipeline"),
        ("secret", "secured deployment variable PYPI_TOKEN on testpypi"),
    ],
    "circleci": [
        ("registration", "set up the project"),
        ("schedule", "schedule trigger in project settings (UTC)"),
        ("secret", "context testpypi holding PYPI_TOKEN"),
        ("cancel", "auto-cancel redundant workflows"),
    ],
    "buildkite": [
        ("registration", "pipeline whose first step runs buildkite-agent pipeline upload"),
        ("trigger", "build branches, pull requests and tags (provider settings)"),
        ("schedule", "scheduled build: 17 3 * * * Europe/Berlin"),
        ("cancel", "cancel intermediate builds"),
        ("secret", "Buildkite secret PYPI_TOKEN"),
        ("infrastructure", "agents with Docker for the docker and docker-compose plugins"),
    ],
    "jenkins": [
        ("registration", "Multibranch Pipeline job with a branch source"),
        ("trigger", "branch build strategy so that tags are built"),
        ("secret", "credential pypi-token"),
        ("infrastructure", "plugins: Docker Pipeline, JUnit, Credentials Binding, Job Cacher"),
        ("infrastructure", "agents labelled docker with Docker installed"),
    ],
    "forgejo": [
        ("registration", "enable Actions for the repository"),
        ("secret", "repository secret PYPI_TOKEN"),
        ("infrastructure", "a Forgejo runner registered with the label docker"),
    ],
    "woodpecker": [
        ("registration", "activate the repository"),
        ("schedule", "cron job with time zone Europe/Berlin"),
        ("secret", "secret pypi_token"),
        ("cancel", "cancel previous pipelines"),
        ("trust", "trusted repository, for the cache volume"),
        ("infrastructure", "an agent with the docker backend"),
    ],
    "drone": [
        ("registration", "activate the repository"),
        ("schedule", "cron job: 0 17 2 * * * (UTC)"),
        ("secret", "secret pypi_token"),
        ("cancel", "auto-cancel pushes and pull requests (CLI)"),
        ("trust", "trusted repository, for the cache volume"),
        ("infrastructure", "a Docker runner"),
    ],
}


def category_counts(providers: list[str]) -> dict[str, dict[str, int]]:
    out = {}
    for p in providers:
        counts = {c: 0 for c in CATEGORIES}
        for concept, _ in CONCEPTS:
            counts[GRID[concept][p][0]] += 1
        out[p] = counts
    return out
