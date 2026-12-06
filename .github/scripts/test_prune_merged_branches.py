"""Tests for the branch selection rule in prune_merged_branches.py (no network, no git)."""

from __future__ import annotations

import unittest

from prune_merged_branches import Branch, deletion_reason

DEFAULT_TIP = "a" * 40


def reason(
    branch: Branch, keep: set[str] | None = None, open_refs: set[str] | None = None
) -> str | None:
    return deletion_reason(
        branch,
        default_tip=DEFAULT_TIP,
        keep=frozenset(keep or {"main"}),
        open_refs=frozenset(open_refs or set()),
        grace_days=3,
    )


class DeletionReasonTest(unittest.TestCase):
    def test_merged_old_branch_is_deleted(self) -> None:
        self.assertIsNotNone(reason(Branch("feature", "b" * 40, 10, merged=True)))

    def test_branch_with_unmerged_commits_is_kept(self) -> None:
        self.assertIsNone(reason(Branch("feature", "b" * 40, 10, merged=False)))

    def test_recent_branch_is_kept(self) -> None:
        self.assertIsNone(reason(Branch("feature", "b" * 40, 1, merged=True)))

    def test_branch_at_default_tip_is_kept(self) -> None:
        self.assertIsNone(reason(Branch("new-work", DEFAULT_TIP, 10, merged=True)))

    def test_open_pull_request_keeps_branch(self) -> None:
        self.assertIsNone(
            reason(Branch("feature", "b" * 40, 10, merged=True), open_refs={"feature"})
        )

    def test_keep_list_and_default_branch_are_kept(self) -> None:
        self.assertIsNone(reason(Branch("main", "b" * 40, 10, merged=True)))
        self.assertIsNone(
            reason(
                Branch("ci-results", "b" * 40, 10, merged=True),
                keep={"main", "ci-results"},
            )
        )

    def test_closed_dependabot_branch_is_deleted(self) -> None:
        branch = Branch(
            "dependabot/pip/idna-3.20",
            "b" * 40,
            30,
            merged=False,
            dependabot_prs_closed=True,
        )
        self.assertIsNotNone(reason(branch))

    def test_dependabot_branch_without_closed_pull_request_is_kept(self) -> None:
        branch = Branch(
            "dependabot/pip/idna-3.20",
            "b" * 40,
            30,
            merged=False,
            dependabot_prs_closed=False,
        )
        self.assertIsNone(reason(branch))

    def test_closed_flag_does_not_apply_to_other_branches(self) -> None:
        branch = Branch(
            "feature", "b" * 40, 30, merged=False, dependabot_prs_closed=True
        )
        self.assertIsNone(reason(branch))


if __name__ == "__main__":
    unittest.main()
