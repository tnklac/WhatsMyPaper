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
            "missing_information": experiment["missing_information"],
        })

    # Prefer experiments that add the most new links. This is a review order,
    # since a link can support only part of the author's claim.
    remaining = {contribution_id for group in links.values() for contribution_id in group}
    suggested_ids = []
    while remaining:
        candidate = max(candidates, key=lambda item: (
            len(remaining.intersection(item["contribution_ids"])),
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
