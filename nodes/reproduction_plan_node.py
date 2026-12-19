"""Build a reproduction shortlist from saved contribution links."""


def reproduction_plan(report: dict) -> dict:
    if "contributions" not in report:
        raise ValueError("The analysis report does not contain contribution links.")

    experiments = {
        experiment["id"]: experiment for experiment in report["experiments"]
        if experiment["required_runs"]
    }
    links = {}
    proposals = {}
    unlinked = []
    for contribution in report["contributions"]:
        contribution_id = contribution["id"]
        for evidence in contribution["evidence"]:
            for experiment_id in evidence["experiment_ids"]:
                if experiment_id in experiments:
                    links.setdefault(experiment_id, {}).setdefault(contribution_id, []).append(evidence)
        for proposal in contribution.get("proposals", []):
            experiment_id = proposal["experiment_id"]
            if contribution_id in links.get(experiment_id, {}):
                proposals.setdefault(experiment_id, []).append({**proposal, "contribution_id": contribution_id})
        if not any(contribution_id in group for group in links.values()):
            unlinked.append(contribution)

    # Reports describe runs in prose. Keep run lists scoped to their experiment.
    candidates = []
    for experiment_id, experiment in experiments.items():
        if experiment_id not in links:
            continue
        candidates.append({
            "experiment_id": experiment_id,
            "experiment": experiment["experiment"],
            "importance": experiment["importance"],
            "contribution_ids": list(links[experiment_id]),
            "evidence_by_contribution": links[experiment_id],
            "proposals": proposals.get(experiment_id, []),
            "required_runs": list(dict.fromkeys(experiment["required_runs"])),
            "reproduction_scope": experiment["reproduction_scope"],
            "hardware_fit": experiment["hardware_fit"],
            "artifacts": experiment.get("artifacts", []),
            "missing_information": experiment["missing_information"],
        })

    # Prefer experiments that add the most new links. This is a review order,
    # since a link can support only part of the author's claim.
    remaining = {contribution_id for group in links.values() for contribution_id in group}
    suggested_ids = []
    while remaining:
        candidate = max(candidates, key=lambda item: (
            len(remaining.intersection(item["contribution_ids"])),
            bool(item["proposals"]),
            item["importance"] == "main",
        ))
        suggested_ids.append(candidate["experiment_id"])
        remaining.difference_update(candidate["contribution_ids"])

    return {
        "paper_id": report.get("paper_id"),
        "title": report.get("title"),
        "contributions": [
            {"id": item["id"], "claim": item["claim"], "sources": item["sources"]}
            for item in report["contributions"]
        ],
        "suggested_experiment_ids": suggested_ids,
        "candidate_experiments": candidates,
        "contributions_without_linked_runs": unlinked,
    }


HARDWARE_FIT_RANK = {"fits": 0, "likely_fits": 1, "unknown": 2, "does_not_fit": 3}


def rerank_plans(plans: list[dict]) -> list[dict]:
    """Order paper plans offline for full-reproducibility screening."""
    def _sort_key(indexed_plan: tuple[int, dict]) -> tuple:
        index, plan = indexed_plan
        candidates = plan.get("candidate_experiments", [])
        if not candidates:
            return (4, 1, 1, 10**6, index)
        best_hw = min(
            HARDWARE_FIT_RANK.get(fit.get("status", "unknown"), 2)
            for candidate in candidates
            for fit in candidate.get("hardware_fit", [])
        ) if any(c.get("hardware_fit") for c in candidates) else 2
        has_verified_code = any(
            artifact.get("kind") == "code" and artifact.get("access_verified") is True
            for candidate in candidates
            for artifact in candidate.get("artifacts", [])
        )
        top_id = (plan.get("suggested_experiment_ids") or [None])[0]
        top_candidate = next((c for c in candidates if c["experiment_id"] == top_id), candidates[0])
        has_proposal = any(c.get("proposals") for c in candidates)
        run_count = len(top_candidate.get("required_runs", []))
        return (best_hw, 0 if has_verified_code else 1, 0 if has_proposal else 1, run_count, index)

    ranked = []
    for rank, (_, plan) in enumerate(sorted(enumerate(plans), key=_sort_key), start=1):
        candidates = plan.get("candidate_experiments", [])
        top_id = (plan.get("suggested_experiment_ids") or [None])[0]
        top_candidate = next((c for c in candidates if c["experiment_id"] == top_id), None)
        statuses = [fit.get("status", "unknown") for c in candidates for fit in c.get("hardware_fit", [])]
        best_status = min(statuses, key=lambda s: HARDWARE_FIT_RANK.get(s, 2)) if statuses else "unknown"
        ranked.append({
            "rank": rank,
            "paper_id": plan.get("paper_id"),
            "title": plan.get("title"),
            "best_hardware_fit": best_status,
            "has_verified_code": any(
                a.get("kind") == "code" and a.get("access_verified") is True
                for c in candidates for a in c.get("artifacts", [])
            ),
            "suggested_experiment_id": top_id,
            "suggested_run_count": len(top_candidate.get("required_runs", [])) if top_candidate else 0,
            "has_proposal": any(c.get("proposals") for c in candidates),
        })
    return ranked
